"""KIRI-Q Extreme Compression Core (Track A, KIRI v4.0).

Implements:
  - Canonical `QuantSpec` (`QuantConfig` alias) and exact `weight_bytes()`
  - Groupwise RTN quantization with optional 1D MSE clip-ratio search
  - Theorem 3: Zero-refactorization Reverse-Order Cholesky-OBQ (exact `act_order`
    support with zero `g_idx` overhead, block BLAS-3 updates, per-row RTN guard)
  - Gauge-invariant outlier suppression:
      * Exact sign-flipped orthonormal DCT-II matrix for any integer r >= 1
      * Factorized gauge R = D* Q_DCT-sign preserving B @ A to < 1e-12
      * Neuron gauge: always permutes ascending; diagonal scaling ONLY on
        provably homogeneous activations (strictly forbidden on GELU/SiLU/Mish/Tanh)
      * Single-consumer Pre-Norm scale fold (requires explicit residual proof)
  - Physical packed modules: `QuantizedLinear` and `QuantizedConv1d`
    with exact 0-byte footprint match and zero-jump LSQ QAT-STE mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kernels import fused_w4_linear, fused_w8_linear
from kiri.solvers import _safe_cholesky


_HOMOGENEOUS_GATED_ACTS = frozenset({"swiglu", "geglu", "reglu"})
_HOMOGENEOUS_1H_ACTS = frozenset({"relu", "leaky_relu"})
_HOMOGENEOUS_2H_ACTS = frozenset({"squared_relu"})


from kiri_runtime.layers.quant import (
    QuantConfig,
    QuantSpec,
    QuantizedConv1d,
    QuantizedEmbedding,
    QuantizedLinear,
    _PACKED_BUFFER_NAMES,
    _QuantizedModuleBase,
    _effective_group_size,
    _expand_group_params,
    _min_scale,
    _num_groups,
    dct_sign_orthogonal,
    pack_int4,
    unpack_int4,
    weight_bytes,
)

@dataclass
class OBQResult:
    """Result container from Reverse-Order Cholesky-OBQ or groupwise RTN."""

    weight_hat: torch.Tensor
    q_int: torch.Tensor
    scales: torch.Tensor
    zeros: Optional[torch.Tensor]
    weight_comp: torch.Tensor
    reg_distortion: float
    data_distortion: float
    fallback_rows: int


_DEFAULT_CLIP_RATIOS: Tuple[float, ...] = (
    1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60,
)
_CLIP_RATIOS_CACHE: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_CUDA_SCALAR_BACKEND_AVAILABLE: Optional[bool] = None


def _get_clip_ratios_tensor(
    clip_ratios: Sequence[float],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if len(clip_ratios) == 11 and tuple(clip_ratios) == _DEFAULT_CLIP_RATIOS:
        key = (device, dtype)
        t = _CLIP_RATIOS_CACHE.get(key)
        if t is None:
            t = torch.tensor(_DEFAULT_CLIP_RATIOS, dtype=dtype, device=device)
            _CLIP_RATIOS_CACHE[key] = t
        return t
    return torch.tensor(list(clip_ratios), dtype=dtype, device=device)


def _cuda_scalar_backend():
    global _CUDA_SCALAR_BACKEND_AVAILABLE
    if _CUDA_SCALAR_BACKEND_AVAILABLE is False:
        return None
    try:
        from kiri.kernels import cuda_backend
        if _CUDA_SCALAR_BACKEND_AVAILABLE is None:
            _CUDA_SCALAR_BACKEND_AVAILABLE = bool(cuda_backend.is_available())
        return cuda_backend if _CUDA_SCALAR_BACKEND_AVAILABLE else None
    except Exception:
        _CUDA_SCALAR_BACKEND_AVAILABLE = False
        return None


def _cast_scale(scale: torch.Tensor, spec: QuantSpec, check_finite: bool = True) -> torch.Tensor:
    if check_finite:
        if not bool(torch.isfinite(scale).all().item()):
            raise FloatingPointError("Non-finite quantization scale encountered before casting")
        s_raw = scale.to(spec.scale_dtype)
        if not bool(torch.isfinite(s_raw).all().item()):
            raise FloatingPointError(
                f"Quantization scale overflowed or became non-finite when cast to {spec.scale_dtype}"
            )
        min_pos = _min_scale(spec)
        s_raw = torch.where(s_raw > 0, s_raw, torch.full_like(s_raw, min_pos))
        if not bool(torch.isfinite(s_raw).all().item()):
            raise FloatingPointError(
                f"Quantization scale non-finite after clamping for {spec.scale_dtype}"
            )
        return s_raw
    s_raw = scale.to(spec.scale_dtype)
    min_pos = _min_scale(spec)
    finite_mask = torch.isfinite(scale) & torch.isfinite(s_raw)
    s_clamped = torch.where(s_raw > 0, s_raw, torch.full_like(s_raw, min_pos))
    return torch.where(finite_mask, s_clamped, torch.full_like(s_raw, float("inf")))


def _cast_zero(zero: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    if spec.zp_dtype == torch.int8:
        return torch.round(zero).clamp(-128, 127).to(torch.int8)
    return zero.to(spec.zp_dtype)


def _compute_group_params(
    w_grp: torch.Tensor,
    spec: QuantSpec,
    clip_ratios: Sequence[float] = _DEFAULT_CLIP_RATIOS,
    check_finite: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute per-row (scale, zero) tensors for a group slice (n_out, g_len)."""
    dt = w_grp.dtype
    dev = w_grp.device
    n_out = w_grp.shape[0]
    qmin, qmax = spec.qmin, spec.qmax

    if spec.symmetric:
        max_abs = w_grp.abs().amax(dim=1)
        denom = float(spec.q_pos)
        base_scale = max_abs / denom
        safe_scale = torch.where(base_scale > 0, base_scale, torch.ones_like(base_scale))
        if not spec.mse_scale_search or w_grp.shape[1] <= 1 or len(clip_ratios) == 0:
            res_s = _cast_scale(safe_scale, spec, check_finite=False)
            nonfin_w = ~torch.isfinite(w_grp).all(dim=1)
            res_s = torch.where(nonfin_w, torch.full_like(res_s, float("inf")), res_s)
            if check_finite and not bool(torch.isfinite(res_s).all().item()):
                raise FloatingPointError(
                    f"Quantization scale overflowed or became non-finite for {spec.scale_dtype}"
                )
            return res_s, None

        ratios = _get_clip_ratios_tensor(clip_ratios, dev, dt)
        s_raw_all = safe_scale.unsqueeze(0) * ratios.unsqueeze(1)  # (R, n_out)
        s_cast_all = _cast_scale(s_raw_all, spec, check_finite=False)  # (R, n_out)
        s_eff_all = s_cast_all.to(dt)
        s_div = s_eff_all.unsqueeze(2).clamp_min(1e-30)  # (R, n_out, 1)
        w_exp = w_grp.unsqueeze(0)  # (1, n_out, g_len)
        q = torch.round(w_exp / s_div).clamp(qmin, qmax)
        err = (q * s_div - w_exp).square().sum(dim=2)  # (R, n_out)
        err_safe = torch.where(torch.isfinite(err), err, torch.full_like(err, float("inf")))
        best_idx = torch.argmin(err_safe, dim=0)  # (n_out,) first minimum wins
        row_idx = torch.arange(n_out, device=dev)
        best_scale = s_cast_all[best_idx, row_idx]
        any_bad = (~torch.isfinite(s_cast_all)).any(dim=0) | (~torch.isfinite(w_grp).all(dim=1))
        best_scale = torch.where(any_bad, torch.full_like(best_scale, float("inf")), best_scale)
        if check_finite and not bool(torch.isfinite(best_scale).all().item()):
            raise FloatingPointError(
                f"Quantization scale overflowed or became non-finite for {spec.scale_dtype}"
            )
        return best_scale, None

    # Asymmetric
    w_min = w_grp.amin(dim=1)
    w_max = w_grp.amax(dim=1)
    span = w_max - w_min
    q_span = float(qmax - qmin)

    def _asym_from_range(mn: torch.Tensor, mx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Ensure 0 is representable so all-positive / all-negative / single-value groups don't collapse
        zeros_like = torch.zeros_like(mn)
        mn = torch.minimum(mn, zeros_like)
        mx = torch.maximum(mx, zeros_like)
        s = (mx - mn) / q_span
        s_safe = torch.where(s > 0, s, torch.ones_like(s))
        s_cast = _cast_scale(s_safe, spec, check_finite=False)
        s_eff = s_cast.to(dt).clamp_min(1e-30)
        z = torch.round(qmin - mn / s_eff).clamp(qmin, qmax)
        z_cast = _cast_zero(z, spec)
        return s_cast, z_cast

    if not spec.mse_scale_search or w_grp.shape[1] <= 1 or len(clip_ratios) == 0:
        s_out, z_out = _asym_from_range(w_min, w_max)
        nonfin_w = ~torch.isfinite(w_grp).all(dim=1)
        s_out = torch.where(nonfin_w, torch.full_like(s_out, float("inf")), s_out)
        if check_finite and not bool(torch.isfinite(s_out).all().item()):
            raise FloatingPointError(
                f"Quantization scale overflowed or became non-finite for {spec.scale_dtype}"
            )
        return s_out, z_out

    ratios = _get_clip_ratios_tensor(clip_ratios, dev, dt)
    mid = 0.5 * (w_min + w_max)
    half = 0.5 * span
    mn_all = mid.unsqueeze(0) - half.unsqueeze(0) * ratios.unsqueeze(1)  # (R, n_out)
    mx_all = mid.unsqueeze(0) + half.unsqueeze(0) * ratios.unsqueeze(1)  # (R, n_out)
    s_all, z_all = _asym_from_range(mn_all, mx_all)
    s_eff = s_all.to(dt).unsqueeze(2).clamp_min(1e-30)  # (R, n_out, 1)
    z_eff = z_all.to(dt).unsqueeze(2)  # (R, n_out, 1)
    w_exp = w_grp.unsqueeze(0)  # (1, n_out, g_len)
    q = torch.round(w_exp / s_eff + z_eff).clamp(qmin, qmax)
    err = ((q - z_eff) * s_eff - w_exp).square().sum(dim=2)  # (R, n_out)
    err_safe = torch.where(torch.isfinite(err), err, torch.full_like(err, float("inf")))
    best_idx = torch.argmin(err_safe, dim=0)
    row_idx = torch.arange(n_out, device=dev)
    best_s = s_all[best_idx, row_idx]
    best_z = z_all[best_idx, row_idx]
    any_bad = (~torch.isfinite(s_all)).any(dim=0) | (~torch.isfinite(w_grp).all(dim=1))
    best_s = torch.where(any_bad, torch.full_like(best_s, float("inf")), best_s)
    if check_finite and not bool(torch.isfinite(best_s).all().item()):
        raise FloatingPointError(
            f"Quantization scale overflowed or became non-finite for {spec.scale_dtype}"
        )
    return best_s, best_z


def _quantize_col_with_params(
    w_col: torch.Tensor,
    scale: torch.Tensor,
    zero: Optional[torch.Tensor],
    spec: QuantSpec,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 1D vector (n_out,) using stored group (scale, zero)."""
    dt = w_col.dtype
    s = scale.to(dt).clamp_min(1e-30)
    if spec.symmetric or zero is None:
        q = torch.round(w_col / s).clamp(spec.qmin, spec.qmax)
        w_hat = q * s
    else:
        z = zero.to(dt)
        q = torch.round(w_col / s + z).clamp(spec.qmin, spec.qmax)
        w_hat = (q - z) * s
    return q.to(torch.int8), w_hat


def _fwht_ops():
    from kiri.seed_vq import _fwht_transform_gram, fwht_transform
    return fwht_transform, _fwht_transform_gram


def _refit_quant_group_scales_hessian(
    w_space: torch.Tensor,
    q_int: torch.Tensor,
    scales_init: torch.Tensor,
    zeros: Optional[torch.Tensor],
    spec: QuantSpec,
    g_eval: torch.Tensor,
    n_sweeps: int = 2,
    w_g_precomp: Optional[torch.Tensor] = None,
    check_finite: bool = True,
) -> torch.Tensor:
    """Coordinate-descent Hessian-optimal group scale refit for symmetric INT4/INT8."""
    if n_sweeps <= 0 or not spec.symmetric or spec.bits not in (4, 8):
        return scales_init
    dev = w_space.device
    dt = w_space.dtype
    n_out, m = w_space.shape
    g_size = _effective_group_size(m, spec)
    n_g = _num_groups(m, spec)

    g_mat = g_eval if (g_eval.device == dev and g_eval.dtype == dt) else g_eval.to(device=dev, dtype=dt)
    g_mat = 0.5 * (g_mat + g_mat.T)
    u = q_int.to(device=dev, dtype=dt)
    scales = scales_init.clone().contiguous()
    w_g = w_g_precomp if w_g_precomp is not None else (w_space @ g_mat)
    min_s = _min_scale(spec)
    fp16_max = float(torch.finfo(torch.float16).max) if spec.scale_dtype == torch.float16 else None

    # Fast single-group closed-form path (no multi-sweep loop needed when n_g == 1)
    if n_g == 1:
        s_old_cast = scales[:, 0]
        s_old = s_old_cast.to(dt)
        u_gg = u @ g_mat
        num = (w_g * u).sum(dim=1)
        den = (u_gg * u).sum(dim=1).clamp_min(1e-24)
        s_raw = (num / den).clamp_min(min_s)
        s_raw = torch.where(torch.isfinite(s_raw), s_raw, s_old)
        if fp16_max is not None:
            s_raw = s_raw.clamp(max=fp16_max)
        s_cand_cast = _cast_scale(s_raw, spec, check_finite=False)
        s_cand = s_cand_cast.to(dt)
        ds = s_cand - s_old
        delta_e = ds * ds * den - 2.0 * ds * (num - s_old * den)
        accept = (num > 0) & (delta_e <= 0.0)
        scales[:, 0] = torch.where(accept, s_cand_cast, s_old_cast)
        if check_finite and not bool(torch.isfinite(scales).all().item()):
            raise FloatingPointError(f"Non-finite quantization scale after Hessian refit for {spec.scale_dtype}")
        return scales

    # Fast CUDA FP32 fused coordinate-descent path when groups divide m evenly
    cuda_be = _cuda_scalar_backend() if (dev.type == "cuda" and dt == torch.float32) else None
    if (
        cuda_be is not None
        and n_g <= 64
        and m == n_g * g_size
        and n_out * n_g * m * 4 <= 256 * 1024 * 1024
    ):
        # B[i, g] = <w_g[i, g], u[i, g]>, A[i, g1, g2] = <(u[i, g1] @ G[g1, g2]), u[i, g2]>
        u_blk = u.reshape(n_out, n_g, g_size)
        B_mat = (w_g.reshape(n_out, n_g, g_size) * u_blk).sum(dim=2).contiguous()
        u_t = u_blk.transpose(0, 1).contiguous()  # (n_g, n_out, g_size)
        g_t = g_mat.reshape(n_g, g_size, m).contiguous()  # (n_g, g_size, m)
        u_G = torch.bmm(u_t, g_t).reshape(n_g, n_out, n_g, g_size)
        A_mat = (u_G * u_blk.unsqueeze(0)).sum(dim=3).permute(1, 0, 2).contiguous()  # (n_out, n_g, n_g)
        cuda_be.refit_scales_cd_f32(A_mat, B_mat, scales, int(n_sweeps), spec.scale_bits == 16)
        if check_finite and not bool(torch.isfinite(scales).all().item()):
            raise FloatingPointError(f"Non-finite quantization scale after Hessian refit for {spec.scale_dtype}")
        return scales

    s_cols = _expand_group_params(scales, m, g_size, dt)
    w_hat = u * s_cols
    wh_g = w_hat @ g_mat

    u_g_gg_cache: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * n_g

    for sweep_idx in range(int(n_sweeps)):
        for gi in range(n_g):
            c0 = gi * g_size
            c1 = min(m, c0 + g_size)
            if c1 <= c0:
                continue
            u_g = u[:, c0:c1]
            s_old_cast = scales[:, gi]
            s_old = s_old_cast.to(dt)
            cached = u_g_gg_cache[gi]
            if cached is None:
                u_g_gg = u_g @ g_mat[c0:c1, c0:c1]
                den = (u_g_gg * u_g).sum(dim=1).clamp_min(1e-24)
                if n_sweeps > 1:
                    u_g_gg_cache[gi] = (u_g_gg, den)
            else:
                u_g_gg, den = cached
            res_g = w_g[:, c0:c1] - wh_g[:, c0:c1] + s_old.unsqueeze(1) * u_g_gg
            num = (res_g * u_g).sum(dim=1)
            s_raw = (num / den).clamp_min(min_s)
            s_raw = torch.where(torch.isfinite(s_raw), s_raw, s_old)
            if fp16_max is not None:
                s_raw = s_raw.clamp(max=fp16_max)
            s_cand_cast = _cast_scale(s_raw, spec, check_finite=False)
            s_cand = s_cand_cast.to(dt)
            ds = s_cand - s_old
            delta_e = ds * ds * den - 2.0 * ds * (num - s_old * den)
            accept = (num > 0) & (delta_e <= 0.0)
            s_new_cast = torch.where(accept, s_cand_cast, s_old_cast)
            scales[:, gi] = s_new_cast
            ds_eff = s_new_cast.to(dt) - s_old
            if sweep_idx + 1 < int(n_sweeps) or gi + 1 < n_g:
                wh_g.addmm_(ds_eff.unsqueeze(1) * u_g, g_mat[c0:c1, :])

    if check_finite and not bool(torch.isfinite(scales).all().item()):
        raise FloatingPointError(f"Non-finite quantization scale after Hessian refit for {spec.scale_dtype}")
    return scales


def _quantize_groupwise_rtn_plain(
    w: torch.Tensor,
    spec: QuantSpec,
    check_finite: bool = True,
) -> OBQResult:
    """Groupwise round-to-nearest quantization in the given frame (no FWHT)."""
    n_out, n_in = w.shape
    dt = w.dtype
    g = _effective_group_size(n_in, spec)
    ng = _num_groups(n_in, spec)
    q_int = torch.empty((n_out, n_in), dtype=torch.int8, device=w.device)
    w_hat = torch.empty((n_out, n_in), dtype=dt, device=w.device)
    scales = torch.empty((n_out, ng), dtype=spec.scale_dtype, device=w.device)
    zeros = None if spec.symmetric else torch.empty((n_out, ng), dtype=spec.zp_dtype, device=w.device)

    cuda_be = _cuda_scalar_backend() if (w.is_cuda and dt == torch.float32) else None
    if cuda_be is not None and n_out > 0 and n_in > 0:
        clip_t = _get_clip_ratios_tensor(_DEFAULT_CLIP_RATIOS, w.device, dt) if spec.mse_scale_search else None
        cuda_be.rtn_groupwise_f32(
            w,
            scales,
            zeros,
            q_int,
            w_hat,
            g,
            spec.qmin,
            spec.qmax,
            spec.q_pos,
            spec.symmetric,
            spec.scale_bits == 16,
            spec.zp_bits,
            spec.mse_scale_search,
            clip_t,
        )
    else:
        for gi in range(ng):
            c0 = gi * g
            c1 = min(n_in, c0 + g)
            wg = w[:, c0:c1]
            s_g, z_g = _compute_group_params(wg, spec, check_finite=False)
            scales[:, gi] = s_g
            s_eff = s_g.to(dt).unsqueeze(1).clamp_min(1e-30)
            if spec.symmetric or z_g is None:
                q_g = torch.round(wg / s_eff).clamp(spec.qmin, spec.qmax)
                wh_g = q_g * s_eff
            else:
                zeros[:, gi] = z_g
                z_eff = z_g.to(dt).unsqueeze(1)
                q_g = torch.round(wg / s_eff + z_eff).clamp(spec.qmin, spec.qmax)
                wh_g = (q_g - z_eff) * s_eff
            q_int[:, c0:c1] = q_g.to(torch.int8)
            w_hat[:, c0:c1] = wh_g

    if check_finite and not bool(torch.isfinite(scales).all().item()):
        raise FloatingPointError(
            f"Quantization scale overflowed or became non-finite for {spec.scale_dtype}"
        )

    return OBQResult(w_hat, q_int, scales, zeros, w.clone(), 0.0, 0.0, 0)


def quantize_groupwise_rtn(weight: torch.Tensor, spec: QuantSpec) -> OBQResult:
    """Groupwise round-to-nearest quantization (supports 1D MSE clip-ratio search and FWHT)."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
    n_out, n_in = weight.shape
    dt = torch.float32 if weight.device.type == "mps" else (
        weight.dtype if weight.dtype in (torch.float32, torch.float64) else torch.float32
    )
    w = weight.detach().to(dt)

    if spec.bits == 16:
        w_hat = w.to(torch.float16).to(dt)
        empty_q = torch.empty((n_out, n_in), dtype=torch.int8, device=w.device)
        empty_s = torch.empty((n_out, 0), dtype=spec.scale_dtype, device=w.device)
        return OBQResult(w_hat, empty_q, empty_s, None, w.clone(), 0.0, 0.0, 0)

    if spec.use_fwht:
        fwht_transform, _ = _fwht_ops()
        w_space = fwht_transform(w, seed=spec.fwht_seed, inverse=False, block_size=spec.fwht_block_size)
        res = _quantize_groupwise_rtn_plain(w_space, spec)
        w_hat_out = fwht_transform(res.weight_hat, seed=spec.fwht_seed, inverse=True, block_size=spec.fwht_block_size)
        return OBQResult(w_hat_out, res.q_int, res.scales, res.zeros, res.weight_comp, 0.0, 0.0, 0)

    return _quantize_groupwise_rtn_plain(w, spec)


def _compute_weighted_row_err(
    delta: torch.Tensor,
    gram: torch.Tensor,
    pullback_diag: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-row error delta[i] @ gram @ delta[i]^T (optionally weighted by pullback_diag[i])."""
    row_e = ((delta @ gram) * delta).sum(dim=1)
    if pullback_diag is not None:
        if pullback_diag.ndim != 1 or pullback_diag.shape[0] != delta.shape[0]:
            raise ValueError(
                f"pullback_diag must be 1D with shape ({delta.shape[0]},), got {tuple(pullback_diag.shape)}"
            )
        h = pullback_diag.to(device=delta.device, dtype=delta.dtype).clamp_min(0.0)
        row_e = row_e * h
    return row_e


def _validate_group_perm(
    perm: torch.Tensor,
    m: int,
    g_size: int,
    check_groups: bool = True,
) -> torch.Tensor:
    """Validate group_perm is a bijection over [0, m) and (when check_groups=True) preserves every group."""
    if perm.shape != (m,):
        raise ValueError(f"group_perm shape {tuple(perm.shape)} != ({m},)")
    expected = torch.arange(m, device=perm.device, dtype=torch.long)
    if not torch.equal(torch.sort(perm).values, expected):
        raise ValueError("group_perm must be a bijection (permutation) of 0..n_in-1")
    if check_groups:
        ng = int(math.ceil(m / g_size))
        perm_list = perm.tolist()
        seen = set()
        for gi in range(ng):
            c0 = gi * g_size
            c1 = min(m, c0 + g_size)
            orig_idxs = perm_list[c0:c1]
            orig_groups = {idx // g_size for idx in orig_idxs}
            if len(orig_groups) != 1:
                raise ValueError(
                    f"group_perm splits quantization groups at permuted group {gi} "
                    f"(cols {c0}:{c1} map to original groups {sorted(orig_groups)})"
                )
            og = next(iter(orig_groups))
            if og >= ng or og in seen:
                raise ValueError(f"group_perm maps multiple permuted groups to original group {og}")
            orig_c0 = og * g_size
            orig_c1 = min(m, orig_c0 + g_size)
            if len(orig_idxs) != (orig_c1 - orig_c0):
                raise ValueError(
                    f"group_perm changes cardinality of original group {og} "
                    f"(expected {orig_c1 - orig_c0}, got {len(orig_idxs)})"
                )
            seen.add(og)
    return perm


def _unpermute_group_tensor(
    t: torch.Tensor,
    group_perm: torch.Tensor,
    g_size: int,
) -> Optional[torch.Tensor]:
    """Unpermute group-indexed tensor (n_out, n_groups) if group_perm rearranges whole groups."""
    m = int(group_perm.numel())
    ng = t.shape[1]
    if ng * g_size != m:
        # Handle partial final group only if tail stays at tail
        pass
    perm_list = group_perm.tolist()
    seen = set()
    out = torch.empty_like(t)
    for gi in range(ng):
        c0 = gi * g_size
        c1 = min(m, c0 + g_size)
        orig_idxs = perm_list[c0:c1]
        orig_groups = {idx // g_size for idx in orig_idxs}
        if len(orig_groups) != 1:
            return None
        og = next(iter(orig_groups))
        if og >= ng or og in seen:
            return None
        # Also verify contiguous cardinality matches
        orig_c0 = og * g_size
        orig_c1 = min(m, orig_c0 + g_size)
        if len(orig_idxs) != (orig_c1 - orig_c0):
            return None
        seen.add(og)
        out[:, og] = t[:, gi]
    return out


def reverse_cholesky_obq(
    weight: torch.Tensor,
    L_gram: torch.Tensor,
    spec: QuantSpec,
    pullback_diag: Optional[torch.Tensor] = None,
    gram_raw: Optional[torch.Tensor] = None,
    block_size: int = 128,
    group_perm: Optional[torch.Tensor] = None,
    scale_refit_sweeps: int = 2,
) -> OBQResult:
    """Zero-Refactorization Reverse-Order Cholesky-OBQ (Theorem 3).

    Reuses KIRI's strictly lower-triangular Cholesky factor `L_gram` satisfying
    `L_gram @ L_gram.T = G + lam * I`, sweeping columns right-to-left:
        W_work[:, :j] += outer(L_diag[j] * delta_j, K[j, :j])
    where `K = solve_triangular(L_gram, I, upper=False)`.

    When `group_perm` is provided, `weight` is permuted before the sweep (and
    `L_gram` is assumed to correspond to the permuted column order), then
    `weight_hat`, `q_int`, `weight_comp`, and whole-group `scales`/`zeros` are
    unpermuted back to the original column order.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
    n_out, m = weight.shape
    if L_gram.shape != (m, m):
        raise ValueError(f"L_gram shape {tuple(L_gram.shape)} does not match weight in_dim={m}")

    dev = weight.device
    dt = torch.float32 if dev.type == "mps" else (
        torch.float64 if (weight.dtype == torch.float64 or L_gram.dtype == torch.float64) else torch.float32
    )
    w_orig = weight.detach().to(device=dev, dtype=dt)
    L_in = L_gram.detach().to(device=dev, dtype=dt)
    if pullback_diag is not None:
        if pullback_diag.ndim != 1 or pullback_diag.shape[0] != n_out:
            raise ValueError(
                f"pullback_diag must be 1D with shape ({n_out},), got {tuple(pullback_diag.shape)}"
            )
        h = pullback_diag.detach().to(device=dev, dtype=dt).clamp_min(0.0)
    else:
        h = None
    g_raw_orig = (
        0.5 * (gram_raw.detach().to(device=dev, dtype=dt) + gram_raw.detach().to(device=dev, dtype=dt).T)
        if gram_raw is not None
        else None
    )

    g_size = _effective_group_size(m, spec)
    if group_perm is not None:
        perm = _validate_group_perm(
            group_perm.to(device=dev, dtype=torch.long),
            m,
            g_size,
            check_groups=(spec.bits < 16),
        )
        inv_perm = torch.argsort(perm)
    else:
        perm = None
        inv_perm = None

    if spec.bits == 16:
        w_hat = w_orig.to(torch.float16).to(dt)
        delta = w_hat - w_orig
        g_reg = L_in @ L_in.T
        delta_reg = delta[:, perm] if perm is not None else delta
        reg_d = 0.5 * float(_compute_weighted_row_err(delta_reg, g_reg, h).sum().item())
        if g_raw_orig is not None:
            data_d = 0.5 * float(_compute_weighted_row_err(delta, g_raw_orig, h).sum().item())
        else:
            data_d = reg_d
        empty_q = torch.empty((n_out, m), dtype=torch.int8, device=dev)
        empty_s = torch.empty((n_out, 0), dtype=spec.scale_dtype, device=dev)
        return OBQResult(w_hat, empty_q, empty_s, None, w_orig.clone(), reg_d, data_d, 0)

    if spec.use_fwht:
        fwht_transform, _fwht_transform_gram = _fwht_ops()
        w_space = fwht_transform(w_orig, seed=spec.fwht_seed, inverse=False, block_size=spec.fwht_block_size)
        g_reg_rot = _fwht_transform_gram(L_in @ L_in.T, seed=spec.fwht_seed, block_size=spec.fwht_block_size)
        L = _safe_cholesky(g_reg_rot, base_rel=1e-12 if dt == torch.float64 else 1e-6)
        g_raw = (
            _fwht_transform_gram(g_raw_orig, seed=spec.fwht_seed, block_size=spec.fwht_block_size)
            if g_raw_orig is not None
            else None
        )
    else:
        fwht_transform = None
        w_space = w_orig
        L = L_in
        g_raw = g_raw_orig

    w_work = w_space[:, perm].clone().contiguous() if perm is not None else w_space.clone().contiguous()

    eye = torch.eye(m, dtype=dt, device=dev)
    K = torch.linalg.solve_triangular(L, eye, upper=False)
    if dev.type == "cuda" and dt == torch.float32 and K.stride(1) != 1:
        K = K.contiguous()
    L_diag = torch.diagonal(L)

    n_groups = _num_groups(m, spec)
    blk = max(1, int(block_size))

    q_int = torch.empty((n_out, m), dtype=torch.int8, device=dev)
    w_hat = torch.empty((n_out, m), dtype=dt, device=dev)
    scales = torch.empty((n_out, n_groups), dtype=spec.scale_dtype, device=dev)
    zeros = None if spec.symmetric else torch.empty((n_out, n_groups), dtype=spec.zp_dtype, device=dev)
    group_ready = [False] * n_groups

    will_refit = bool(scale_refit_sweeps > 0 and spec.symmetric and spec.bits in (4, 8))
    obq_dist_reg = torch.zeros((), dtype=dt, device=dev)

    cuda_be = _cuda_scalar_backend() if (dev.type == "cuda" and dt == torch.float32 and blk <= 256) else None
    if cuda_be is not None and n_out > 0 and m > 0:
        L_diag_c = L_diag.contiguous()
        clip_t = _get_clip_ratios_tensor(_DEFAULT_CLIP_RATIOS, dev, dt) if spec.mse_scale_search else None
        E_buf = torch.empty((n_out, min(blk, m)), dtype=dt, device=dev)

        j1 = m
        while j1 > 0:
            j0 = max(0, j1 - blk)
            # Align block left boundary if an uninitialized group would cross j0 and end strictly inside (j0, j1)
            gi_left = j0 // g_size
            c0_left = gi_left * g_size
            c1_left = min(m, c0_left + g_size)
            if not group_ready[gi_left] and c0_left < j0 and c1_left < j1:
                j0 = c1_left

            # Precompute a group that starts left of j0 and ends at j1 (no in-block updates yet)
            gi_right = (j1 - 1) // g_size
            c0_right = gi_right * g_size
            c1_right = min(m, c0_right + g_size)
            if not group_ready[gi_right] and c0_right < j0 and c1_right == j1:
                s_g, z_g = _compute_group_params(w_work[:, c0_right:c1_right], spec, check_finite=False)
                scales[:, gi_right] = s_g
                if zeros is not None and z_g is not None:
                    zeros[:, gi_right] = z_g
                group_ready[gi_right] = True

            blk_len = j1 - j0
            E_blk = E_buf[:, :blk_len]
            cuda_be.obq_scalar_block_f32(
                w_work[:, j0:j1],
                K[j0:j1, j0:j1],
                L_diag_c[j0:j1],
                scales,
                zeros,
                q_int[:, j0:j1],
                w_hat[:, j0:j1],
                None,
                E_blk,
                m,
                j0,
                g_size,
                spec.qmin,
                spec.qmax,
                spec.q_pos,
                spec.symmetric,
                spec.scale_bits == 16,
                spec.zp_bits,
                spec.mse_scale_search,
                clip_t,
            )
            for gi_done in range(j0 // g_size, gi_right + 1):
                group_ready[gi_done] = True

            if not will_refit:
                if h is not None:
                    obq_dist_reg = obq_dist_reg + 0.5 * ((E_blk * E_blk) * h.unsqueeze(1)).sum()
                else:
                    obq_dist_reg = obq_dist_reg + 0.5 * (E_blk * E_blk).sum()

            if j0 > 0:
                w_work[:, :j0].addmm_(E_blk, K[j0:j1, :j0])
            j1 = j0

        w_comp = w_work
    else:
        w_comp = torch.empty((n_out, m), dtype=dt, device=dev)
        j1 = m
        while j1 > 0:
            j0 = max(0, j1 - blk)
            blk_len = j1 - j0
            W_blk = w_work[:, j0:j1].clone()
            K_blk = K[j0:j1, j0:j1]
            E_blk = torch.zeros((n_out, blk_len), dtype=dt, device=dev)

            for local_j in range(blk_len - 1, -1, -1):
                j = j0 + local_j
                gi = j // g_size
                if not group_ready[gi]:
                    c0 = gi * g_size
                    c1 = min(m, c0 + g_size)
                    # Build current compensated snapshot for this group
                    if c0 >= j0 and c1 <= j1:
                        wg_snap = W_blk[:, (c0 - j0):(c1 - j0)]
                    elif c1 <= j0:
                        wg_snap = w_work[:, c0:c1]
                    else:
                        # Group spans across block boundary: compensate left slice w_work[:, c0:j0]
                        # with already-accumulated updates inside current block before snapshot
                        parts = []
                        if c0 < j0:
                            left = w_work[:, c0:j0].clone()
                            if local_j + 1 < blk_len:
                                left = left + E_blk[:, local_j + 1:] @ K[j + 1:j1, c0:j0]
                            parts.append(left)
                        mid0 = max(c0, j0) - j0
                        mid1 = min(c1, j1) - j0
                        parts.append(W_blk[:, mid0:mid1])
                        if c1 > j1:
                            parts.append(w_work[:, j1:c1])
                        wg_snap = torch.cat(parts, dim=1)
                    s_g, z_g = _compute_group_params(wg_snap, spec, check_finite=False)
                    scales[:, gi] = s_g
                    if zeros is not None and z_g is not None:
                        zeros[:, gi] = z_g
                    group_ready[gi] = True

                s_col = scales[:, gi]
                z_col = zeros[:, gi] if zeros is not None else None
                w_col = W_blk[:, local_j]
                w_comp[:, j] = w_col
                q_col, wh_col = _quantize_col_with_params(w_col, s_col, z_col, spec)
                q_int[:, j] = q_col
                w_hat[:, j] = wh_col

                delta = wh_col - w_col
                ljj = L_diag[j]
                e_col = ljj * delta
                E_blk[:, local_j] = e_col

                if local_j > 0:
                    W_blk[:, :local_j] = W_blk[:, :local_j] + e_col.unsqueeze(1) * K_blk[local_j, :local_j].unsqueeze(0)

            if not will_refit:
                if h is not None:
                    obq_dist_reg = obq_dist_reg + 0.5 * ((E_blk * E_blk) * h.unsqueeze(1)).sum()
                else:
                    obq_dist_reg = obq_dist_reg + 0.5 * (E_blk * E_blk).sum()

            if j0 > 0:
                w_work[:, :j0].addmm_(E_blk, K[j0:j1, :j0])
            j1 = j0

    if not bool(torch.isfinite(scales).all().item()):
        raise FloatingPointError(
            f"Quantization scale overflowed or became non-finite for {spec.scale_dtype}"
        )

    # Unpermute back to original column coordinates
    if inv_perm is not None and perm is not None:
        w_hat_out = w_hat[:, inv_perm]
        q_int_out = q_int[:, inv_perm]
        w_comp_out = w_comp[:, inv_perm]
        scales_unp = _unpermute_group_tensor(scales, perm, g_size)
        scales_out = scales_unp if scales_unp is not None else scales
        if zeros is not None:
            zeros_unp = _unpermute_group_tensor(zeros, perm, g_size)
            zeros_out = zeros_unp if zeros_unp is not None else zeros
        else:
            zeros_out = None
        can_guard_orig = scales_unp is not None
    else:
        w_hat_out = w_hat
        q_int_out = q_int
        w_comp_out = w_comp
        scales_out = scales
        zeros_out = zeros
        can_guard_orig = True

    # Per-row monotonicity guard vs RTN
    fallback_rows = 0
    if g_raw is not None:
        g_eval = 0.5 * (g_raw + g_raw.T)
        if perm is not None and not can_guard_orig:
            g_eval_cmp = g_eval[perm][:, perm]
            w_cmp = w_space[:, perm]
            wh_cmp = w_hat
            q_cmp = q_int
            s_cmp = scales
        else:
            g_eval_cmp = g_eval
            w_cmp = w_space
            wh_cmp = w_hat_out
            q_cmp = q_int_out
            s_cmp = scales_out
    else:
        g_reg_perm = L @ L.T
        g_eval_cmp = 0.5 * (g_reg_perm + g_reg_perm.T)
        if perm is not None:
            w_cmp = w_space[:, perm]
            wh_cmp = w_hat
            q_cmp = q_int
            s_cmp = scales
        else:
            w_cmp = w_space
            wh_cmp = w_hat_out
            q_cmp = q_int_out
            s_cmp = scales_out

    did_refit = False
    w_g_shared = (w_cmp @ g_eval_cmp) if will_refit else None
    if will_refit:
        s_refit = _refit_quant_group_scales_hessian(
            w_cmp, q_cmp, s_cmp, None, spec, g_eval_cmp,
            n_sweeps=scale_refit_sweeps, w_g_precomp=w_g_shared, check_finite=False,
        )
        wh_refit = q_cmp.to(dt) * _expand_group_params(s_refit, m, g_size, dt)
        if g_raw is not None and (perm is None or can_guard_orig):
            scales_out = s_refit
            w_hat_out = wh_refit
            wh_cmp = wh_refit
        elif perm is not None and inv_perm is not None:
            scales = s_refit
            w_hat = wh_refit
            wh_cmp = wh_refit
            w_hat_out = w_hat[:, inv_perm]
            if can_guard_orig:
                s_unp = _unpermute_group_tensor(scales, perm, g_size)
                if s_unp is not None:
                    scales_out = s_unp
            else:
                scales_out = scales
        else:
            scales_out = s_refit
            w_hat_out = wh_refit
            wh_cmp = wh_refit
        did_refit = True

    rtn = _quantize_groupwise_rtn_plain(w_cmp, spec, check_finite=False)
    if will_refit:
        rtn_s_refit = _refit_quant_group_scales_hessian(
            w_cmp, rtn.q_int, rtn.scales, None, spec, g_eval_cmp,
            n_sweeps=scale_refit_sweeps, w_g_precomp=w_g_shared, check_finite=False,
        )
        rtn_wh_refit = rtn.q_int.to(dt) * _expand_group_params(rtn_s_refit, m, g_size, dt)
        rtn = OBQResult(rtn_wh_refit, rtn.q_int, rtn_s_refit, rtn.zeros, rtn.weight_comp, 0.0, 0.0, 0)

    obq_row_err = _compute_weighted_row_err(wh_cmp - w_cmp, g_eval_cmp)
    rtn_row_err = _compute_weighted_row_err(rtn.weight_hat - w_cmp, g_eval_cmp)
    bad = obq_row_err > (rtn_row_err + 1e-12)
    fallback_rows = int(bad.sum().item())

    if fallback_rows > 0:
        if perm is not None and inv_perm is not None:
            rtn_wh = rtn.weight_hat[:, inv_perm] if (g_raw is None or not can_guard_orig) else rtn.weight_hat
            rtn_q = rtn.q_int[:, inv_perm] if (g_raw is None or not can_guard_orig) else rtn.q_int
            rtn_wc = rtn.weight_comp[:, inv_perm] if (g_raw is None or not can_guard_orig) else rtn.weight_comp
            if can_guard_orig:
                rtn_s = _unpermute_group_tensor(rtn.scales, perm, g_size) if g_raw is None else rtn.scales
                rtn_z = (_unpermute_group_tensor(rtn.zeros, perm, g_size) if (rtn.zeros is not None and g_raw is None) else rtn.zeros)
            else:
                rtn_s = rtn.scales
                rtn_z = rtn.zeros
        else:
            rtn_wh, rtn_q, rtn_wc, rtn_s, rtn_z = rtn.weight_hat, rtn.q_int, rtn.weight_comp, rtn.scales, rtn.zeros

        w_hat_out = w_hat_out.clone()
        q_int_out = q_int_out.clone()
        w_comp_out = w_comp_out.clone()
        scales_out = scales_out.clone()
        w_hat_out[bad] = rtn_wh[bad]
        q_int_out[bad] = rtn_q[bad]
        w_comp_out[bad] = rtn_wc[bad]
        if rtn_s is not None:
            scales_out[bad] = rtn_s[bad]
        if zeros_out is not None and rtn_z is not None:
            zeros_out = zeros_out.clone()
            zeros_out[bad] = rtn_z[bad]

    if fallback_rows > 0 or did_refit:
        d_reg = (w_hat_out[:, perm] - w_space[:, perm]) if (perm is not None and inv_perm is not None) else (w_hat_out - w_space)
        row_reg = (d_reg @ L).square().sum(dim=1)
        if h is not None:
            row_reg = row_reg * h
        reg_dist_val = 0.5 * float(row_reg.sum().item())
    else:
        reg_dist_val = float(obq_dist_reg.item())

    if fwht_transform is not None:
        w_hat_final = fwht_transform(w_hat_out, seed=spec.fwht_seed, inverse=True, block_size=spec.fwht_block_size)
    else:
        w_hat_final = w_hat_out

    if g_raw_orig is not None:
        if fwht_transform is None and (perm is None or can_guard_orig):
            chosen_err = torch.where(bad, rtn_row_err, obq_row_err) if fallback_rows > 0 else obq_row_err
            if h is not None:
                chosen_err = chosen_err * h
            data_dist_val = 0.5 * float(chosen_err.sum().item())
        else:
            data_dist_val = 0.5 * float(_compute_weighted_row_err(w_hat_final - w_orig, g_raw_orig, h).sum().item())
    else:
        data_dist_val = reg_dist_val

    return OBQResult(
        weight_hat=w_hat_final,
        q_int=q_int_out,
        scales=scales_out,
        zeros=zeros_out,
        weight_comp=w_comp_out,
        reg_distortion=reg_dist_val,
        data_distortion=data_dist_val,
        fallback_rows=fallback_rows,
    )


def apply_factorized_gauge(
    weight_b: torch.Tensor,
    weight_a: torch.Tensor,
    cov_x: torch.Tensor,
    pullback_diag: Optional[torch.Tensor] = None,
    use_orthogonal: bool = True,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact gauge (B_tilde, A_tilde) = (B @ R, R^{-1} @ A) for factorized layers.

    Uses R = diag(d*) @ Q_DCT-sign where
        d_m* = [(gamma_m^2 + (tr(C_+)/d_in) * alpha_m^2) / (beta_m^2 + eps)]^{1/4}
    Guarantees B_tilde @ A_tilde == weight_b @ weight_a to < 1e-12 in FP64.
    """
    dev = weight_b.device
    dt = torch.float32 if dev.type == "mps" else (
        torch.float64 if (weight_b.dtype == torch.float64 or weight_a.dtype == torch.float64 or cov_x.dtype == torch.float64) else torch.float32
    )
    B = weight_b.detach().to(device=dev, dtype=dt)
    A = weight_a.detach().to(device=dev, dtype=dt)
    C = cov_x.detach().to(device=dev, dtype=dt)
    C = 0.5 * (C + C.T)

    r = B.shape[1]
    d_in = A.shape[1]
    if A.shape[0] != r:
        raise ValueError(f"Rank mismatch: B has r={r}, A has r={A.shape[0]}")

    if pullback_diag is not None:
        h = pullback_diag.detach().to(device=dev, dtype=dt).clamp_min(0.0)
        beta2 = (B.square() * h.unsqueeze(1)).sum(dim=0)
    else:
        beta2 = B.square().sum(dim=0)

    alpha2 = A.square().sum(dim=1)
    gamma2 = ((A @ C) * A).sum(dim=1).clamp_min(0.0)
    tr_scale = torch.diagonal(C).clamp_min(0.0).sum() / float(max(1, d_in))

    eps = 1e-12 * beta2.mean().clamp_min(1e-12)
    numer = (gamma2 + tr_scale * alpha2).clamp_min(eps)
    denom = (beta2 + eps)
    d_star = (numer / denom).pow(0.25).clamp(1e-4, 1e4)

    if use_orthogonal:
        Q = dct_sign_orthogonal(r, seed=seed, device=dev, dtype=dt)
        R = d_star.unsqueeze(1) * Q
        R_inv = Q.T * (1.0 / d_star).unsqueeze(0)
    else:
        R = torch.diag(d_star)
        R_inv = torch.diag(1.0 / d_star)

    B_tilde = B @ R
    A_tilde = R_inv @ A
    return B_tilde, A_tilde, R


def _permute_module_out_channels(mod: nn.Module, perm: torch.Tensor) -> None:
    with torch.no_grad():
        if hasattr(mod, "weight") and mod.weight is not None:
            mod.weight.data = mod.weight.data[perm].contiguous()
        if hasattr(mod, "bias") and mod.bias is not None:
            mod.bias.data = mod.bias.data[perm].contiguous()


def _permute_module_in_channels(mod: nn.Module, perm: torch.Tensor) -> None:
    with torch.no_grad():
        if hasattr(mod, "weight") and mod.weight is not None:
            mod.weight.data = mod.weight.data[:, perm].contiguous()


def _scale_module_out_channels(mod: nn.Module, scale: torch.Tensor) -> None:
    with torch.no_grad():
        if hasattr(mod, "weight") and mod.weight is not None:
            w = mod.weight.data
            view_shape = (scale.numel(),) + (1,) * (w.ndim - 1)
            mod.weight.data = (w * scale.to(device=w.device, dtype=w.dtype).view(view_shape)).contiguous()
        if hasattr(mod, "bias") and mod.bias is not None:
            b = mod.bias.data
            mod.bias.data = (b * scale.to(device=b.device, dtype=b.dtype)).contiguous()


def _scale_module_in_channels(mod: nn.Module, scale: torch.Tensor) -> None:
    with torch.no_grad():
        if hasattr(mod, "weight") and mod.weight is not None:
            w = mod.weight.data
            view_shape = (1, scale.numel()) + (1,) * (w.ndim - 2)
            mod.weight.data = (w * scale.to(device=w.device, dtype=w.dtype).view(view_shape)).contiguous()


def apply_neuron_gauge(
    site,
    cov_ss: torch.Tensor,
    pullback_diag: Optional[torch.Tensor] = None,
    activation: str = "other",
    allow_diag_scale: bool = True,
    clamp_range: Tuple[float, float] = (1.0 / 16.0, 16.0),
    model: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply exact gauge transformations to a NeuronSite in-place.

    1. ALWAYS physically permutes internal hidden channels ascending by diag(cov_ss)
       across up_module, gate_module, down_module, and coupled_ops (if present).
       For fused_gate_mode (e.g. GLU / chunk2), permutes up as cat([p, p + C]).
    2. Applies diagonal scaling D ONLY when `allow_diag_scale=True` AND
       `activation` is strictly homogeneous AND no coupled op is non-homogeneous:
         - SwiGLU / GEGLU / ReGLU: scales up by 1/D, down by D (gate untouched!)
         - ReLU / LeakyReLU: scales up by 1/D, down by D
         - SquaredReLU: scales up by 1/D, down by D^2
       For GELU / SiLU / Mish / Tanh / other, STRICTLY returns diag_d = None.
    """
    dev = cov_ss.device
    dt = torch.float32 if dev.type == "mps" else (torch.float64 if cov_ss.dtype == torch.float64 else torch.float32)
    g_diag = torch.diagonal(cov_ss.detach().to(device=dev, dtype=dt)).clamp_min(0.0)
    k = int(g_diag.numel())
    perm_asc = torch.argsort(g_diag, descending=False).to(device=site.up_module.weight.device)

    fused_mode = getattr(site, "fused_gate_mode", None)
    # 1. Always permute internal channels ascending
    if fused_mode is not None:
        up_perm = torch.cat([perm_asc, perm_asc + k])
        _permute_module_out_channels(site.up_module, up_perm)
    else:
        _permute_module_out_channels(site.up_module, perm_asc)
    if site.gate_module is not None:
        _permute_module_out_channels(site.gate_module, perm_asc)
    _permute_module_in_channels(site.down_module, perm_asc)

    def _resolve_coupled_entry(entry):
        op_kind = None
        param_name = None
        if isinstance(entry, tuple):
            op = entry[0]
        elif isinstance(entry, nn.Module):
            op = entry
        else:
            op_kind = getattr(entry, "kind", None)
            op = getattr(entry, "module", None)
            param_name = getattr(entry, "param_name", None)
            if op is None and model is not None and getattr(entry, "path", None):
                try:
                    sub = model
                    for part in str(entry.path).split("."):
                        if part:
                            sub = getattr(sub, part)
                    if isinstance(sub, nn.Module):
                        op = sub
                except Exception:
                    op = None
        return op, op_kind, param_name

    coupled_ops = getattr(site, "coupled_ops", None) or ()
    has_non_homogeneous_coupled = False
    _HOMO_COUPLED_KINDS = frozenset({"dwconv1d", "dwconv2d", "prelu"})
    _NORM_TYPES = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.GroupNorm,
        nn.LayerNorm,
    )
    for entry in coupled_ops:
        op, op_kind, param_name = _resolve_coupled_entry(entry)
        if op_kind in ("bn", "in", "gn_diag", "channel_param", "other"):
            has_non_homogeneous_coupled = True
        elif isinstance(op, _NORM_TYPES):
            has_non_homogeneous_coupled = True
        elif op is None:
            if op_kind not in _HOMO_COUPLED_KINDS:
                has_non_homogeneous_coupled = True
        elif isinstance(op, nn.Module):
            if op_kind is None and not isinstance(op, (nn.PReLU, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                has_non_homogeneous_coupled = True
            if getattr(op, "bias", None) is not None:
                has_non_homogeneous_coupled = True
            if isinstance(op, nn.PReLU):
                pass
            elif isinstance(op, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                if op.groups != k:
                    has_non_homogeneous_coupled = True

        if not isinstance(op, nn.Module):
            continue
        with torch.no_grad():
            touched = set()
            if param_name is not None:
                t = getattr(op, param_name, None)
                if isinstance(t, torch.Tensor) and t.ndim == 1 and t.numel() == k:
                    t.data = t.data[perm_asc.to(t.device)].contiguous()
                    touched.add(param_name)
                elif isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[0] == k:
                    t.data = t.data[perm_asc.to(t.device)].contiguous()
                    touched.add(param_name)
            for attr in ("weight", "bias", "running_mean", "running_var"):
                if attr in touched:
                    continue
                t = getattr(op, attr, None)
                if isinstance(t, torch.Tensor) and t.ndim == 1 and t.numel() == k:
                    t.data = t.data[perm_asc.to(t.device)].contiguous()
                elif isinstance(t, torch.Tensor) and t.ndim >= 2 and t.shape[0] == k:
                    # e.g. depthwise conv weight (C, 1, K...)
                    t.data = t.data[perm_asc.to(t.device)].contiguous()

    # 2. Honest non-homogeneity guard for diagonal scaling
    act = str(activation).lower().strip()
    is_gated = act in _HOMOGENEOUS_GATED_ACTS
    is_1h = act in _HOMOGENEOUS_1H_ACTS
    is_2h = act in _HOMOGENEOUS_2H_ACTS
    if (
        not allow_diag_scale
        or not (is_gated or is_1h or is_2h)
        or has_non_homogeneous_coupled
        or fused_mode is not None
    ):
        return perm_asc, None
    if is_gated and site.gate_module is None:
        # Must have separate gate module so gate stays untouched
        return perm_asc, None

    # Compute diagonal scale in permuted order
    w_down = site.down_module.weight.detach().to(device=dev, dtype=dt)
    if pullback_diag is not None:
        h = pullback_diag.detach().to(device=dev, dtype=dt).clamp_min(0.0)
        if h.ndim != 1 or h.shape[0] != w_down.shape[0]:
            raise ValueError(
                f"pullback_diag must be 1D with shape ({w_down.shape[0]},), got {tuple(h.shape)}"
            )
        if w_down.ndim > 2:
            view_shape = (w_down.shape[0], 1) + (1,) * (w_down.ndim - 2)
            reduce_dims = (0,) + tuple(range(2, w_down.ndim))
            beta = (w_down.square() * h.view(view_shape)).sum(dim=reduce_dims).sqrt()
        else:
            beta = (w_down.square() * h.unsqueeze(1)).sum(dim=0).sqrt()
    else:
        if w_down.ndim > 2:
            reduce_dims = (0,) + tuple(range(2, w_down.ndim))
            beta = w_down.square().sum(dim=reduce_dims).sqrt()
        else:
            beta = w_down.square().sum(dim=0).sqrt()

    gamma = g_diag[perm_asc.to(dev)].sqrt()
    eps = 1e-12 * max(float(beta.mean().item()), float(gamma.mean().item()), 1e-12)
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    if is_2h:
        diag_d = ((gamma + eps) / (beta + eps)).pow(1.0 / 3.0).clamp(lo, hi)
    else:
        diag_d = ((gamma + eps) / (beta + eps)).sqrt().clamp(lo, hi)

    inv_d = 1.0 / diag_d
    # Apply to up_module (1/d) and down_module (d or d^2); NEVER touch gate_module!
    _scale_module_out_channels(site.up_module, inv_d)
    _scale_module_in_channels(site.down_module, diag_d.square() if is_2h else diag_d)
    return perm_asc, diag_d


def _resolve_prenorm_consumer(mod: nn.Module) -> nn.Module:
    """Resolve the actual input-consuming Linear/1x1 Conv1d for a consumer module."""
    if hasattr(mod, "proj_a") and isinstance(mod.proj_a, nn.Module):
        return mod.proj_a
    if hasattr(mod, "conv_a") and isinstance(mod.conv_a, nn.Module):
        return mod.conv_a
    return mod


def _is_pointwise_conv1d(mod: nn.Module) -> bool:
    return (
        isinstance(mod, nn.Conv1d)
        and mod.groups == 1
        and (mod.kernel_size == (1,) or mod.kernel_size == 1)
    )


def _consumer_weight_2d(mod: nn.Module, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    w = mod.weight.detach().to(device=device, dtype=dtype)
    if w.ndim == 3 and w.shape[-1] == 1:
        w = w.squeeze(-1)
    return w


def _quantize_for_prenorm_score(ws: torch.Tensor, spec: Any) -> torch.Tensor:
    from kiri.solvers import _eval_e8_rtn_fast_vec, _eval_scalar_rtn_fast_vec
    ws_f = ws.float()
    if isinstance(spec, QuantSpec):
        if spec.bits >= 16:
            return ws
        if getattr(spec, "use_fwht", False):
            from kiri.seed_vq import fwht_transform
            bs = int(getattr(spec, "fwht_block_size", 0))
            seed = int(getattr(spec, "fwht_seed", 0))
            ws_rot = fwht_transform(ws_f, seed=seed, inverse=False, block_size=bs)
            wh_rot = _eval_scalar_rtn_fast_vec(ws_rot, spec.bits, spec.group_size, spec.symmetric)
            return fwht_transform(wh_rot, seed=seed, inverse=True, block_size=bs).to(dtype=ws.dtype)
        return _eval_scalar_rtn_fast_vec(ws_f, spec.bits, spec.group_size, spec.symmetric).to(dtype=ws.dtype)
    if getattr(spec, "is_e8", False):
        if getattr(spec, "use_fwht", False):
            from kiri.seed_vq import fwht_transform
            bs = int(getattr(spec, "fwht_block_size", 0))
            seed = int(getattr(spec, "fwht_seed", 0))
            ws_rot = fwht_transform(ws_f, seed=seed, inverse=False, block_size=bs)
            wh_rot = _eval_e8_rtn_fast_vec(ws_rot, int(spec.e8_k), int(spec.group_size))
            return fwht_transform(wh_rot, seed=seed, inverse=True, block_size=bs).to(dtype=ws.dtype)
        return _eval_e8_rtn_fast_vec(ws_f, int(spec.e8_k), int(spec.group_size)).to(dtype=ws.dtype)
    from dataclasses import replace as _replace
    from kiri.seed_vq import _quantize_seed_vq_rtn_internal, fwht_transform
    fast_spec = _replace(spec, refine_240=False)
    if getattr(spec, "use_fwht", False):
        bs = int(getattr(spec, "fwht_block_size", 0))
        seed = int(getattr(spec, "fwht_seed", 0))
        ws_rot = fwht_transform(ws_f, seed=seed, inverse=False, block_size=bs)
        wh_rot, _, _ = _quantize_seed_vq_rtn_internal(ws_rot, fast_spec)
        return fwht_transform(wh_rot, seed=seed, inverse=True, block_size=bs).to(dtype=ws.dtype)
    wh, _, _ = _quantize_seed_vq_rtn_internal(ws_f, fast_spec)
    return wh.to(dtype=ws.dtype)


def _resolve_submodule_path(root: nn.Module, path: str) -> Optional[nn.Module]:
    cur: Any = root
    for part in str(path).split("."):
        if not part:
            continue
        if part.isdigit() and isinstance(cur, (nn.Sequential, nn.ModuleList)):
            cur = cur[int(part)]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return None
    return cur if isinstance(cur, nn.Module) else None


def fold_prenorm_scale(
    norm_module: nn.Module,
    consumer_linears: Sequence[nn.Module],
    cov_x: torch.Tensor,
    pullback_diags: Optional[Sequence[Optional[torch.Tensor]]],
    spec: Any,
    verified_no_residual_after_norm: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Fold per-channel scale s_j from Pre-Norm (LayerNorm/RMSNorm) into consumer linears/1x1 Conv1ds.

    Safety contract: raises ValueError unless `verified_no_residual_after_norm=True`.
    Handles `nn.Linear`, 1x1 `nn.Conv1d`, `FactorizedLinear` (via `proj_a`), and
    `FactorizedConv1d` (via `conv_a`). Accepts `QuantSpec` or `SeedVQSpec`.
    Uses closed-form Cauchy-Schwarz channel scales with 1D alpha grid {0.0, 0.25, 0.5, 0.75, 1.0}.
    """
    if not verified_no_residual_after_norm:
        raise ValueError(
            "fold_prenorm_scale refuses to fold without verified_no_residual_after_norm=True "
            "(folding across a residual branch after norm corrupts the network)."
        )
    if not consumer_linears:
        raise ValueError("consumer_linears must be non-empty")
    if not hasattr(norm_module, "weight") or norm_module.weight is None:
        raise ValueError("norm_module must have an affine weight parameter to fold scale")

    # Resolve factorized wrappers and deduplicate consumers sharing weight storage
    dedup_consumers: List[Tuple[nn.Module, Optional[torch.Tensor]]] = []
    seen_ptrs = set()
    for idx, lin in enumerate(consumer_linears):
        actual = _resolve_prenorm_consumer(lin)
        ptr = actual.weight.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        pb = pullback_diags[idx] if (pullback_diags is not None and idx < len(pullback_diags)) else None
        dedup_consumers.append((actual, pb))

    dev = norm_module.weight.device
    dt = torch.float32 if dev.type in ("cuda", "mps") else torch.float64
    d = int(norm_module.weight.numel())
    g_diag = torch.diagonal(cov_x.detach().to(device=dev, dtype=dt)).clamp_min(1e-12)
    act_rms = g_diag.sqrt()

    w_col_sq = torch.zeros(d, dtype=dt, device=dev)
    for lin, pb in dedup_consumers:
        w = _consumer_weight_2d(lin, dtype=dt, device=dev)
        if pb is not None:
            h = pb.detach().to(device=dev, dtype=dt).clamp_min(0.0).unsqueeze(1)
            w_col_sq = w_col_sq + (w.square() * h).sum(dim=0)
        else:
            w_col_sq = w_col_sq + w.square().sum(dim=0)
    # AWQ Weight-Only safe channel scaling (never divides by tiny w_rms or underflows FP16 norm)
    act_norm = (act_rms / act_rms.mean().clamp_min(1e-12)).clamp(0.25, 4.0)

    best_alpha = 0.0
    best_s = torch.ones(d, dtype=dt, device=dev)
    best_err = float("inf")
    for alpha in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75):
        s = act_norm.pow(alpha).clamp(0.25, 4.0)
        err = 0.0
        for lin, pb in dedup_consumers:
            w = _consumer_weight_2d(lin, dtype=dt, device=dev)
            ws = w * s.unsqueeze(0)
            w_hat = _quantize_for_prenorm_score(ws, spec)
            # Measure error in original input-metric space (delta / s)
            diff = (w_hat - ws) / s.unsqueeze(0)
            row_e = (diff.square() * g_diag.unsqueeze(0)).sum(dim=1)
            if pb is not None:
                row_e = row_e * pb.detach().to(device=dev, dtype=dt).clamp_min(0.0)
            err += float(row_e.sum().item())
        if err < best_err:
            best_err = err
            best_alpha = alpha
            best_s = s

    # Apply fold: norm /= s, consumers *= s (once per unique weight storage)
    with torch.no_grad():
        s_nw = best_s.to(device=norm_module.weight.device, dtype=norm_module.weight.dtype)
        norm_module.weight.data = (norm_module.weight.data / s_nw).contiguous()
        if hasattr(norm_module, "bias") and norm_module.bias is not None:
            s_nb = best_s.to(device=norm_module.bias.device, dtype=norm_module.bias.dtype)
            norm_module.bias.data = (norm_module.bias.data / s_nb).contiguous()
        for lin, _ in dedup_consumers:
            s_l = best_s.to(device=lin.weight.device, dtype=lin.weight.dtype)
            if lin.weight.ndim == 3:
                lin.weight.data = (lin.weight.data * s_l.view(1, d, 1)).contiguous()
            else:
                lin.weight.data = (lin.weight.data * s_l.unsqueeze(0)).contiguous()

    return best_s, best_alpha


def apply_prenorm_smooth_folding(
    model: nn.Module,
    prenorm_groups: Iterable[Tuple[Any, Sequence[Tuple[str, Any, str]]]],
    sub_stats: Dict[str, Dict[str, torch.Tensor]],
    site_spec_fn=None,
    default_spec: Any = None,
) -> Dict[str, Any]:
    """Fold Pre-Norm scales across verified groups and rescale each referenced Gram ONCE.

    Args:
        model: Root model.
        prenorm_groups: Iterable of `(norm_mod, consumer_entries)` where each entry is
            `(site_name, mod_or_path, gram_key)` (`gram_key` is `"cov_in"` or `"cov_ss"`).
        sub_stats: Dict mapping `site_name -> {gram_key: Tensor, ...}` (mutated in-place
            to match the folded consumer coordinates).
        site_spec_fn: Optional callable `site_name -> QuantSpec | SeedVQSpec | None`.
        default_spec: Optional fallback spec (`QuantSpec(bits=4, group_size=128)` if None).
    """
    fallback_spec = default_spec if default_spec is not None else QuantSpec(bits=4, group_size=128)
    folded_groups = 0
    alphas: List[float] = []

    for norm_ref, consumer_entries in prenorm_groups:
        norm_mod = _resolve_submodule_path(model, norm_ref) if isinstance(norm_ref, str) else norm_ref
        if norm_mod is None or not hasattr(norm_mod, "weight") or norm_mod.weight is None:
            continue
        if not consumer_entries:
            continue
        d = int(norm_mod.weight.numel())

        resolved: List[Tuple[str, nn.Module, str]] = []
        valid = True
        for site_name, mod_or_path, gram_key in consumer_entries:
            mod = _resolve_submodule_path(model, mod_or_path) if isinstance(mod_or_path, str) else mod_or_path
            if mod is None:
                valid = False
                break
            actual = _resolve_prenorm_consumer(mod)
            if not (isinstance(actual, nn.Linear) or _is_pointwise_conv1d(actual)):
                valid = False
                break
            if not hasattr(actual, "weight") or actual.weight is None or actual.weight.shape[1] != d:
                valid = False
                break
            s_dict = sub_stats.get(site_name)
            if s_dict is None or gram_key not in s_dict:
                valid = False
                break
            g = s_dict[gram_key]
            if g.ndim != 2 or g.shape != (d, d):
                valid = False
                break
            resolved.append((site_name, actual, gram_key))

        if not valid or not resolved:
            continue

        first_site, _, first_gkey = resolved[0]
        cov_d = sub_stats[first_site][first_gkey]
        spec = None
        if callable(site_spec_fn):
            spec = site_spec_fn(first_site)
        if spec is None:
            spec = fallback_spec

        mods: List[nn.Module] = []
        pbs: List[Optional[torch.Tensor]] = []
        for site_name, actual, gram_key in resolved:
            mods.append(actual)
            pb_key = "pb_up" if gram_key == "cov_in" else "pb"
            pb = sub_stats[site_name].get(pb_key)
            if pb is not None and pb.ndim == 1 and pb.shape[0] == actual.weight.shape[0]:
                pbs.append(pb)
            else:
                pbs.append(None)

        s, alpha = fold_prenorm_scale(
            norm_mod,
            mods,
            cov_d,
            pbs,
            spec,
            verified_no_residual_after_norm=True,
        )

        # Rescale each referenced Gram entry ONCE (deduplicated by (site_name, gram_key))
        seen_grams = set()
        for site_name, _, gram_key in resolved:
            gid = (site_name, gram_key)
            if gid in seen_grams:
                continue
            seen_grams.add(gid)
            g_old = sub_stats[site_name][gram_key]
            g_dt = torch.float32 if g_old.device.type == "mps" else torch.float64
            inv_s_dev = (1.0 / s.detach().to(device=g_old.device, dtype=g_dt))
            g_new = inv_s_dev[:, None] * g_old.to(g_dt) * inv_s_dev[None, :]
            g_new = 0.5 * (g_new + g_new.T)
            sub_stats[site_name][gram_key] = g_new.to(torch.float32).contiguous()

        folded_groups += 1
        alphas.append(float(alpha))

    return {"folded_groups": folded_groups, "alphas": alphas}


def _lsq_fake_quant(
    w: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    spec: QuantSpec,
    n_in: int,
) -> torch.Tensor:
    """Exact piecewise LSQ STE fake quantization (zero-jump when initialized cleanly)."""
    g = _effective_group_size(n_in, spec)
    min_s = _min_scale(spec)
    s_exp = _expand_group_params(scales.clamp_min(min_s), n_in, g, w.dtype)
    qmin, qmax = float(spec.qmin), float(spec.qmax)
    if spec.symmetric or zeros is None:
        u = w / s_exp
        u_c = u.clamp(qmin, qmax)
        q = u_c + (torch.round(u_c) - u_c).detach()
        return q * s_exp
    z_exp = _expand_group_params(zeros, n_in, g, w.dtype)
    u = w / s_exp + z_exp
    u_c = u.clamp(qmin, qmax)
    q = u_c + (torch.round(u_c) - u_c).detach()
    return (q - z_exp) * s_exp


def _build_zero_jump_init_weight(
    w_comp: Optional[torch.Tensor],
    w_deq: torch.Tensor,
    q_int: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    spec: QuantSpec,
) -> torch.Tensor:
    """Build FP32 shadow weight from w_comp while guaranteeing exact step-0 zero jump."""
    if w_comp is None:
        return w_deq.clone()
    init_w = w_comp.to(device=w_deq.device, dtype=torch.float32).clone()
    g = _effective_group_size(w_deq.shape[1], spec)
    min_s = _min_scale(spec)
    s_exp = _expand_group_params(scales.to(device=w_deq.device, dtype=torch.float32).clamp_min(min_s), w_deq.shape[1], g, torch.float32)
    if spec.symmetric or zeros is None:
        q_check = torch.round((init_w / s_exp).clamp(float(spec.qmin), float(spec.qmax))).to(torch.int8)
    else:
        z_exp = _expand_group_params(zeros.to(device=w_deq.device, dtype=torch.float32), w_deq.shape[1], g, torch.float32)
        q_check = torch.round((init_w / s_exp + z_exp).clamp(float(spec.qmin), float(spec.qmax))).to(torch.int8)
    mismatch = q_check != q_int.to(device=w_deq.device)
    if bool(mismatch.any().item()):
        init_w = torch.where(mismatch, w_deq, init_w)
    return init_w



# ---------------------------------------------------------------------------
# Attach Optimizer-Only Constructors & LSQ QAT-STE Hooks onto `kiri_runtime` Layers
# (Preserves exact class identity: `kiri.quant.QuantizedLinear is kiri_runtime.QuantizedLinear`)
# ---------------------------------------------------------------------------


def _qmod_enter_qat_mode(
    self: _QuantizedModuleBase,
    learn_scales: bool = True,
    init_from_comp: bool = True,
    learn_weights: bool = True,
) -> None:
    if getattr(self, "_qat_active", False):
        return
    if self.spec.bits == 16:
        if not learn_weights:
            self._qat_weight = None
            self._qat_scales = None
            self._qat_zeros = None
            self._qat_active = False
            return
        w_init = self.weight_fp16.to(torch.float32).clone()
        self._qat_weight = nn.Parameter(w_init)
        self._qat_scales = None
        self._qat_zeros = None
        self._qat_active = True
        return

    dev = self.scales.device
    zeros_buf = getattr(self, "zeros", None) if not self.spec.symmetric else None
    if learn_weights:
        w_deq = self._dequantize_2d_raw(dtype=torch.float32)
        q_int = self._unpack_qweight()
        comp_w = getattr(self, "_comp_weight", None)
        init_w = _build_zero_jump_init_weight(
            comp_w if init_from_comp else None,
            w_deq,
            q_int,
            self.scales,
            zeros_buf,
            self.spec,
        )
        self._qat_weight = nn.Parameter(init_w.to(device=dev, dtype=torch.float32))
    else:
        self._qat_weight = None

    sc_fp32 = self.scales.to(device=dev, dtype=torch.float32).clone()
    if learn_scales:
        sc_param = nn.Parameter(sc_fp32)
        g_eff = _effective_group_size(self._n_in, self.spec)
        lsq_grad_scale = 1.0 / math.sqrt(float(max(1, g_eff * self.spec.q_pos)))
        self._qat_hook_handle = sc_param.register_hook(lambda grad: grad * lsq_grad_scale)
        self._qat_scales = sc_param
    else:
        self._qat_scales = sc_fp32
    self._qat_zeros = zeros_buf.to(device=dev, dtype=torch.float32).clone() if zeros_buf is not None else None
    self._qat_active = True


def _qmod_compute_packed_qat_buffers(self: _QuantizedModuleBase) -> dict[str, torch.Tensor]:
    """Compute exact physical packed buffers corresponding to current QAT parameters."""
    if self.spec.bits == 16:
        return {
            "weight_fp16": self._qat_weight.detach().to(
                device=self.weight_fp16.device, dtype=torch.float16
            ).contiguous()
        }
    min_s = _min_scale(self.spec)
    sc = _cast_scale(self._qat_scales.detach().clamp_min(min_s), self.spec)
    if self._qat_weight is None:
        return {"scales": sc.to(self.scales.device).contiguous()}
    w = self._qat_weight.detach().to(torch.float32)
    zp = _cast_zero(self._qat_zeros.detach(), self.spec) if self._qat_zeros is not None else None
    g = _effective_group_size(self._n_in, self.spec)
    s_exp = _expand_group_params(sc, self._n_in, g, torch.float32).clamp_min(min_s)
    if self.spec.symmetric or zp is None:
        q_new = torch.round(w / s_exp).clamp(self.spec.qmin, self.spec.qmax).to(torch.int8)
    else:
        z_exp = _expand_group_params(zp, self._n_in, g, torch.float32)
        q_new = torch.round(w / s_exp + z_exp).clamp(self.spec.qmin, self.spec.qmax).to(torch.int8)
    out: dict[str, torch.Tensor] = {}
    if self.spec.bits == 8:
        out["qweight"] = q_new.to(self.qweight.device).contiguous()
    else:
        out["qweight_packed"] = pack_int4(q_new, symmetric=self.spec.symmetric).to(
            self.qweight_packed.device
        ).contiguous()
    out["scales"] = sc.to(self.scales.device).contiguous()
    if zp is not None and hasattr(self, "zeros"):
        out["zeros"] = zp.to(self.zeros.device).contiguous()
    return out


def _qmod_exit_qat_mode(self: _QuantizedModuleBase) -> None:
    if not getattr(self, "_qat_active", False):
        return
    with torch.no_grad():
        packed = self._compute_packed_qat_buffers()
        for name, buf in packed.items():
            getattr(self, name).copy_(buf)

    hook = getattr(self, "_qat_hook_handle", None)
    if hook is not None:
        hook.remove()
        self._qat_hook_handle = None
    if hasattr(self, "_qat_weight") and isinstance(self._qat_weight, nn.Parameter):
        del self._qat_weight
    if hasattr(self, "_qat_scales") and isinstance(self._qat_scales, nn.Parameter):
        del self._qat_scales
    self._qat_weight = None
    self._qat_scales = None
    self._qat_zeros = None
    self._comp_weight = None
    self._qat_active = False


def _qmod_effective_weight_2d(self: _QuantizedModuleBase, dtype: torch.dtype) -> torch.Tensor:
    if getattr(self, "_qat_active", False):
        if self.spec.bits == 16:
            return self._qat_weight.to(dtype)
        if self._qat_weight is None:
            q_int = self._unpack_qweight().to(torch.float32).detach()
            min_s = _min_scale(self.spec)
            g = _effective_group_size(self._n_in, self.spec)
            s_exp = _expand_group_params(self._qat_scales.clamp_min(min_s), self._n_in, g, torch.float32)
            if self.spec.symmetric or self._qat_zeros is None:
                w_fq = q_int * s_exp
            else:
                z_exp = _expand_group_params(self._qat_zeros.detach(), self._n_in, g, torch.float32)
                w_fq = (q_int - z_exp) * s_exp
        else:
            w_fq = _lsq_fake_quant(self._qat_weight, self._qat_scales, self._qat_zeros, self.spec, self._n_in)
        if self.spec.use_fwht:
            fwht_transform, _ = _fwht_ops()
            w_fq = fwht_transform(
                w_fq, seed=self.spec.fwht_seed, inverse=True, block_size=self.spec.fwht_block_size
            )
        return w_fq.to(dtype)
    return self._dequantize_2d(dtype=dtype)


def _qlin_from_obq_result(
    cls: type[QuantizedLinear],
    res: OBQResult,
    spec: QuantSpec,
    bias: Optional[torch.Tensor] = None,
) -> QuantizedLinear:
    n_out, n_in = res.weight_hat.shape
    mod = cls(
        in_features=n_in,
        out_features=n_out,
        spec=spec,
        q_int=res.q_int if spec.bits < 16 else None,
        scales=res.scales if spec.bits < 16 else None,
        zeros=res.zeros if spec.bits < 16 else None,
        weight_fp16=res.weight_hat if spec.bits == 16 else None,
        bias=bias,
    )
    mod._comp_weight = res.weight_comp.detach().cpu().clone() if res.weight_comp is not None else None
    return mod


def _qconv_from_obq_result(
    cls: type[QuantizedConv1d],
    res: OBQResult,
    spec: QuantSpec,
    *,
    in_channels: int,
    kernel_size: int = 1,
    stride: int | Tuple[int, ...] = 1,
    padding: int | Tuple[int, ...] | str = 0,
    dilation: int | Tuple[int, ...] = 1,
    groups: int = 1,
    bias: Optional[torch.Tensor] = None,
    use_fused_kernels: bool = True,
) -> QuantizedConv1d:
    n_out = res.weight_hat.shape[0]
    mod = cls(
        in_channels=in_channels,
        out_channels=n_out,
        kernel_size=kernel_size,
        spec=spec,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        q_int=res.q_int if spec.bits < 16 else None,
        scales=res.scales if spec.bits < 16 else None,
        zeros=res.zeros if spec.bits < 16 else None,
        weight_fp16=res.weight_hat if spec.bits == 16 else None,
        bias=bias,
        use_fused_kernels=use_fused_kernels,
    )
    mod._comp_weight = res.weight_comp.detach().cpu().clone() if res.weight_comp is not None else None
    return mod


def _attach_quant_optimizer_hooks() -> None:
    if getattr(_QuantizedModuleBase, "_kiri_qat_patched", False):
        return

    _QuantizedModuleBase._qat_active = False
    _QuantizedModuleBase._comp_weight = None
    _QuantizedModuleBase._qat_zeros = None
    _QuantizedModuleBase._qat_hook_handle = None
    _QuantizedModuleBase.enter_qat_mode = _qmod_enter_qat_mode
    _QuantizedModuleBase._compute_packed_qat_buffers = _qmod_compute_packed_qat_buffers
    _QuantizedModuleBase.exit_qat_mode = _qmod_exit_qat_mode
    _QuantizedModuleBase._effective_weight_2d = _qmod_effective_weight_2d

    _orig_qlin_init = QuantizedLinear.__init__
    _orig_qlin_forward = QuantizedLinear.forward

    def _qlin_init_with_comp(self: QuantizedLinear, *args: Any, comp_weight: Optional[torch.Tensor] = None, **kwargs: Any) -> None:
        _orig_qlin_init(self, *args, **kwargs)
        self._comp_weight = comp_weight.detach().cpu().clone() if comp_weight is not None else None
        self._qat_active = False
        self._qat_weight = None
        self._qat_scales = None
        self._qat_zeros = None
        self._qat_hook_handle = None

    def _qlin_forward_qat_aware(self: QuantizedLinear, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_qat_active", False):
            w = self._effective_weight_2d(dtype=x.dtype)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)
        return _orig_qlin_forward(self, x)

    QuantizedLinear.__init__ = _qlin_init_with_comp  # type: ignore[method-assign]
    QuantizedLinear.forward = _qlin_forward_qat_aware  # type: ignore[method-assign]
    QuantizedLinear.from_obq_result = classmethod(_qlin_from_obq_result)  # type: ignore[attr-defined]

    _orig_qconv_init = QuantizedConv1d.__init__
    _orig_qconv_forward = QuantizedConv1d.forward

    def _qconv_init_with_comp(self: QuantizedConv1d, *args: Any, comp_weight: Optional[torch.Tensor] = None, **kwargs: Any) -> None:
        _orig_qconv_init(self, *args, **kwargs)
        self._comp_weight = comp_weight.detach().cpu().clone() if comp_weight is not None else None
        self._qat_active = False
        self._qat_weight = None
        self._qat_scales = None
        self._qat_zeros = None
        self._qat_hook_handle = None

    def _qconv_forward_qat_aware(self: QuantizedConv1d, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_qat_active", False):
            w2d = self._effective_weight_2d(dtype=x.dtype)
            w = w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.conv1d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
        return _orig_qconv_forward(self, x)

    QuantizedConv1d.__init__ = _qconv_init_with_comp  # type: ignore[method-assign]
    QuantizedConv1d.forward = _qconv_forward_qat_aware  # type: ignore[method-assign]
    QuantizedConv1d.from_obq_result = classmethod(_qconv_from_obq_result)  # type: ignore[attr-defined]

    _QuantizedModuleBase._kiri_qat_patched = True


_attach_quant_optimizer_hooks()


def quantize_linear_module(
    mod: nn.Linear,
    spec: QuantSpec,
    gram: Optional[torch.Tensor] = None,
    pullback_diag: Optional[torch.Tensor] = None,
    damping_alpha: float = 1e-2,
) -> QuantizedLinear:
    """Quantize an nn.Linear module via Reverse-Order Cholesky-OBQ (if gram given) or RTN."""
    w = mod.weight.detach()
    if spec.bits == 16 or gram is None:
        res = quantize_groupwise_rtn(w, spec)
    else:
        dt = torch.float32 if w.device.type == "mps" else (
            torch.float64 if (w.dtype == torch.float64 or gram.dtype == torch.float64) else torch.float32
        )
        g = gram.detach().to(device=w.device, dtype=dt)
        g = 0.5 * (g + g.T)
        d = g.shape[0]
        tr_g = float(torch.diagonal(g).clamp_min(0.0).sum().item())
        lam = max(float(damping_alpha), 0.0) * max(tr_g / float(max(1, d)), 1e-12)
        eye = torch.eye(d, dtype=dt, device=w.device)
        L = _safe_cholesky(g + lam * eye, base_rel=1e-6)
        res = reverse_cholesky_obq(
            w.to(dt),
            L,
            spec,
            pullback_diag=pullback_diag,
            gram_raw=g,
        )
    return QuantizedLinear.from_obq_result(res, spec, bias=mod.bias)


