"""KIRI-LRQ: Closed-Form Weighted Low-Rank Quantization Residual (KIRI v5.0).

Implements:
  - `LRQLinear`: drop-in wrapper computing `base(x) + lrq_u(lrq_v(x))`.
  - `LRQConv1d`: 1x1 pointwise wrapper computing `base(x) + lrq_u(lrq_v(x.T)).T`.
  - `fit_lrq_linear` / `fit_lrq_conv1d`: closed-form alternating residual solver
    using `dw_causal_svd`, `apply_factorized_gauge`, Theorem 2 micro-refit on
    `v_hat @ cov_d @ v_hat.T`, and OBQ quantization with a strict 2% monotonic
    improvement guard over the plain base-quantized layer.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri_runtime.layers.lrq import (
    LRQConv1d,
    LRQLinear,
    _apply_lrq_branch,
    _mod_physical_bytes,
    _mod_weight_2d,
)
from kiri.quant import (
    QuantSpec,
    QuantizedConv1d,
    QuantizedLinear,
    apply_factorized_gauge,
    reverse_cholesky_obq,
)
from kiri.seed_vq import (
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    encode_seed_vq_block_obq,
)


from kiri.trellis_vq import (
    TrellisVQLinear,
    TrellisVQSpec,
    encode_trellis_vq_obq,
)
from kiri.solvers import _safe_cholesky, dw_causal_svd


def _weighted_err(
    diff: torch.Tensor,
    cov_d: torch.Tensor,
    pb_d: Optional[torch.Tensor] = None,
) -> float:
    row_e = ((diff @ cov_d) * diff).sum(dim=1)
    if pb_d is not None:
        row_e = row_e * pb_d
    return float(row_e.sum().item())


def _quantize_base_res(
    w_target: torch.Tensor,
    L_f: torch.Tensor,
    g_raw: torch.Tensor,
    pb_f: Optional[torch.Tensor],
    base_spec: Any,
    scale_refit_sweeps: int,
) -> Tuple[Any, torch.Tensor, int]:
    if isinstance(base_spec, TrellisVQSpec):
        res_t = encode_trellis_vq_obq(
            w_target.detach().to(device="cpu", dtype=torch.float32),
            base_spec,
            L_gram=L_f.detach().to(device="cpu", dtype=torch.float64),
            gram_raw=g_raw.detach().to(device="cpu", dtype=torch.float64),
            scale_refit_sweeps=scale_refit_sweeps,
            rtn_guard=False,
        )
        return res_t, res_t.weight_hat.to(device=w_target.device, dtype=w_target.dtype), int(res_t.fallback_rows)
    if isinstance(base_spec, SeedVQSpec):
        res = encode_seed_vq_block_obq(
            w_target,
            base_spec,
            L_gram=L_f,
            pullback_diag=pb_f,
            gram_raw=g_raw,
            scale_refit_sweeps=scale_refit_sweeps,
        )
        return res, res.weight_hat.to(device=w_target.device, dtype=w_target.dtype), int(res.fallback_rows)
    res = reverse_cholesky_obq(
        w_target,
        L_f,
        base_spec,
        pullback_diag=pb_f,
        gram_raw=g_raw,
        scale_refit_sweeps=scale_refit_sweeps,
    )
    return res, res.weight_hat.to(device=w_target.device, dtype=w_target.dtype), int(res.fallback_rows)


def _build_fp_linear(w: torch.Tensor, dtype: torch.dtype = torch.float16) -> nn.Linear:
    out_f, in_f = w.shape
    lin = nn.Linear(in_f, out_f, bias=False, device=w.device, dtype=dtype)
    with torch.no_grad():
        if dtype == torch.float16:
            fp16_max = float(torch.finfo(torch.float16).max)
            lin.weight.copy_(w.clamp(-fp16_max, fp16_max).to(torch.float16))
        else:
            lin.weight.copy_(w.to(dtype))
    return lin


def _safe_to(t: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    target_dt = torch.float32 if (device.type == "mps" and dtype == torch.float64) else dtype
    if t.device.type == "mps" and target_dt == torch.float64:
        return t.to(device=device).to(dtype=target_dt)
    if device.type == "mps" and t.dtype == torch.float64:
        return t.to(dtype=target_dt).to(device=device)
    return t.to(device=device, dtype=target_dt)


def _fit_lrq_core(
    w: torch.Tensor,
    cov_d: torch.Tensor,
    L_gram: torch.Tensor,
    pb_d: Optional[torch.Tensor],
    base_spec: Any,
    rank: int,
    *,
    lrq_bits: int = 8,
    n_alt_iters: int = 2,
    damping_alpha: float = 1e-2,
    group_size: int = 128,
    scale_refit_sweeps: int = 2,
) -> Tuple[bool, Any, Optional[nn.Module], Optional[nn.Module], int, float, int]:
    """Run closed-form alternating LRQ solver; returns `(use_lrq, base_res, qv, qu, r_eff, err, fb)`."""
    dev = w.device
    dt = torch.float64 if ((w.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32
    n_out, n_in = w.shape
    w_f = _safe_to(w.detach(), dev, dt)
    g_raw = _safe_to(cov_d.detach(), dev, dt)
    g_raw = 0.5 * (g_raw + g_raw.T)
    L_f = _safe_to(L_gram.detach(), dev, dt)
    if pb_d is not None:
        pb_f: Optional[torch.Tensor] = _safe_to(pb_d.detach(), dev, dt).clamp_min(0.0)
    else:
        pb_f = None

    # Step 0: baseline quantized weight
    res0, w_base0, fb0 = _quantize_base_res(w_f, L_f, g_raw, pb_f, base_spec, scale_refit_sweeps)
    err0 = _weighted_err(w_base0 - w_f, g_raw, pb_f)

    r_eff = min(int(rank), n_out, n_in)
    if r_eff <= 0 or n_alt_iters <= 0:
        return False, res0, None, None, 0, err0, fb0

    res_base = res0
    w_base_hat = w_base0
    fb_base = fb0
    uv_hat = torch.zeros_like(w_f)
    qv_mod: Optional[nn.Module] = None
    qu_mod: Optional[nn.Module] = None
    eye_r = torch.eye(r_eff, dtype=dt, device=dev)

    for it in range(int(n_alt_iters)):
        delta = w_f - w_base_hat
        svd = dw_causal_svd(delta, g_raw, rank=r_eff, pullback_diag=pb_f)
        u_t, v_t, _ = apply_factorized_gauge(
            svd.weight_b,
            svd.weight_a,
            g_raw,
            pullback_diag=pb_f,
            use_orthogonal=True,
        )
        u_t = u_t.to(device=dev, dtype=dt)
        v_t = v_t.to(device=dev, dtype=dt)

        # Quantize V (r_eff, n_in)
        if lrq_bits < 16:
            v_spec = QuantSpec(
                bits=int(lrq_bits),
                group_size=max(1, min(int(group_size), n_in)),
                symmetric=True,
                scale_bits=16,
            )
            res_v = reverse_cholesky_obq(
                v_t,
                L_f,
                v_spec,
                pullback_diag=None,
                gram_raw=g_raw,
                scale_refit_sweeps=scale_refit_sweeps,
            )
            v_hat = res_v.weight_hat.to(device=dev, dtype=dt)
            qv_mod = QuantizedLinear.from_obq_result(res_v, v_spec, bias=None)
        else:
            qv_mod = _build_fp_linear(v_t, dtype=torch.float16)
            v_hat = qv_mod.weight.detach().to(device=dev, dtype=dt)

        # Theorem 2 micro-refit of U on G_u = v_hat @ cov_d @ v_hat.T
        g_u = v_hat @ g_raw @ v_hat.T
        g_u = 0.5 * (g_u + g_u.T)
        tr_u = float(torch.diagonal(g_u).clamp_min(0.0).sum().item())
        lam_u = max(float(damping_alpha), 0.0) * max(tr_u / float(max(1, r_eff)), 1e-12)
        g_u_reg = g_u + lam_u * eye_r
        L_u = _safe_cholesky(g_u_reg, base_rel=1e-6)
        t_u = delta @ g_raw @ v_hat.T
        u_refit = torch.cholesky_solve((t_u + lam_u * u_t).T, L_u).T

        # Quantize U (n_out, r_eff)
        if lrq_bits < 16:
            u_spec = QuantSpec(
                bits=int(lrq_bits),
                group_size=max(1, min(int(group_size), r_eff)),
                symmetric=True,
                scale_bits=16,
            )
            res_u = reverse_cholesky_obq(
                u_refit,
                L_u,
                u_spec,
                pullback_diag=pb_f,
                gram_raw=g_u,
                scale_refit_sweeps=scale_refit_sweeps,
            )
            u_hat = res_u.weight_hat.to(device=dev, dtype=dt)
            qu_mod = QuantizedLinear.from_obq_result(res_u, u_spec, bias=None)
        else:
            qu_mod = _build_fp_linear(u_refit, dtype=torch.float16)
            u_hat = qu_mod.weight.detach().to(device=dev, dtype=dt)

        uv_hat = u_hat @ v_hat
        if it + 1 < int(n_alt_iters):
            res_base, w_base_hat, fb_base = _quantize_base_res(
                w_f - uv_hat, L_f, g_raw, pb_f, base_spec, scale_refit_sweeps
            )

    err_lrq = _weighted_err((w_base_hat + uv_hat) - w_f, g_raw, pb_f)
    if err_lrq < err0 * 0.98 and qv_mod is not None and qu_mod is not None:
        return True, res_base, qv_mod, qu_mod, r_eff, err_lrq, fb_base
    return False, res0, None, None, 0, err0, fb0


def fit_lrq_linear(
    w: torch.Tensor,
    cov_d: torch.Tensor,
    L_gram: torch.Tensor,
    pb_d: Optional[torch.Tensor],
    base_spec: Any,
    rank: int,
    *,
    lrq_bits: int = 8,
    n_alt_iters: int = 2,
    damping_alpha: float = 1e-2,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    scale_refit_sweeps: int = 2,
) -> Tuple[nn.Module, float, int]:
    """Fit a closed-form KIRI-LRQ linear layer with strict 2% monotonic fallback guard."""
    n_out, n_in = w.shape
    use_lrq, res_base, qv_mod, qu_mod, r_eff, err, fb = _fit_lrq_core(
        w,
        cov_d,
        L_gram,
        pb_d,
        base_spec,
        rank,
        lrq_bits=lrq_bits,
        n_alt_iters=n_alt_iters,
        damping_alpha=damping_alpha,
        group_size=group_size,
        scale_refit_sweeps=scale_refit_sweeps,
    )
    if isinstance(base_spec, TrellisVQSpec):
        base_mod: nn.Module = TrellisVQLinear(
            in_features=n_in,
            out_features=n_out,
            spec=base_spec,
            codes_packed=res_base.codes_packed,
            scales=res_base.scales,
            scale_row=res_base.scale_row,
            bias=bias.detach() if bias is not None else None,
            sp_row_ptr=res_base.sp_row_ptr,
            sp_col_idx=res_base.sp_col_idx,
            sp_vals=res_base.sp_vals,
        )
    elif isinstance(base_spec, SeedVQSpec):
        base_mod = SeedVQLinear.from_encode_result(res_base, n_in, n_out, base_spec, bias=bias)
    else:
        base_mod = QuantizedLinear.from_obq_result(res_base, base_spec, bias=bias)

    if use_lrq and qv_mod is not None and qu_mod is not None:
        return LRQLinear(base_mod, qv_mod, qu_mod, rank=r_eff, lrq_bits=lrq_bits), err, fb
    return base_mod, err, fb


def fit_lrq_conv1d(
    w: torch.Tensor,
    cov_d: torch.Tensor,
    L_gram: torch.Tensor,
    pb_d: Optional[torch.Tensor],
    base_spec: Any,
    rank: int,
    *,
    in_channels: int,
    out_channels: int,
    stride: int | Tuple[int, ...] = 1,
    padding: int | Tuple[int, ...] | str = 0,
    dilation: int | Tuple[int, ...] = 1,
    lrq_bits: int = 8,
    n_alt_iters: int = 2,
    damping_alpha: float = 1e-2,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    scale_refit_sweeps: int = 2,
) -> Tuple[nn.Module, float, int]:
    """Fit a closed-form KIRI-LRQ 1x1 pointwise Conv1d with strict 2% monotonic fallback guard."""
    w_2d = w.squeeze(-1) if w.ndim == 3 and w.shape[-1] == 1 else w
    use_lrq, res_base, qv_mod, qu_mod, r_eff, err, fb = _fit_lrq_core(
        w_2d,
        cov_d,
        L_gram,
        pb_d,
        base_spec,
        rank,
        lrq_bits=lrq_bits,
        n_alt_iters=n_alt_iters,
        damping_alpha=damping_alpha,
        group_size=group_size,
        scale_refit_sweeps=scale_refit_sweeps,
    )
    if isinstance(base_spec, SeedVQSpec):
        base_conv: nn.Module = SeedVQConv1d.from_encode_result(
            res_base,
            in_channels,
            out_channels,
            base_spec,
            kernel_size=1,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=1,
            bias=bias,
        )
    else:
        base_conv = QuantizedConv1d.from_obq_result(
            res_base,
            base_spec,
            in_channels=in_channels,
            kernel_size=1,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=1,
            bias=bias,
        )

    is_unit_pointwise = (
        stride in (1, (1,))
        and padding in (0, (0,), "valid")
        and dilation in (1, (1,))
    )
    if use_lrq and is_unit_pointwise and qv_mod is not None and qu_mod is not None:
        return LRQConv1d(base_conv, qv_mod, qu_mod, rank=r_eff, lrq_bits=lrq_bits), err, fb
    return base_conv, err, fb
