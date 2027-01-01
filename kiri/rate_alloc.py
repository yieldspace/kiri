"""Sensitivity-driven mixed-rate budget allocation for KIRI-Trellis & mixed-quant layers.

Combines:
  - Exact physical byte accounting (`linear_mode_bytes`) matching `TrellisVQLinear`,
    `QuantizedLinear`, and `SeedVQLinear` buffers byte-for-byte
  - Exact Gauss-Newton / empirical output Fisher diagonal (`collect_output_fisher`)
  - Analytical (calibrated FWHT/act_order OBQ proxy) or empirical rate-distortion curves
  - Global Pareto / convex-hull Lagrangian + swap-repair optimization via
    `kiri.allocator.allocate_hardware_budget`
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import fnmatch
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from kiri.allocator import SiteOptionCurve, allocate_hardware_budget
from kiri.quant import (
    QuantSpec,
    quantize_groupwise_rtn,
    reverse_cholesky_obq,
)
from kiri.seed_vq import (
    SeedVQSpec,
    _fwht_transform_gram,
    encode_seed_vq_block_obq,
    fwht_transform,
    seed_vq_bytes,
)
from kiri.solvers import _safe_cholesky
from kiri.trellis_vq import (
    TrellisVQSpec,
    _build_col_act_order_perm,
    encode_trellis_vq_obq,
    make_trellis_spec,
    trellis_vq_bytes,
)

__all__ = [
    "TrellisAllocationReport",
    "linear_mode_bytes",
    "collect_output_fisher",
    "allocate_trellis_rates",
]

# Empirically calibrated relative MSE factors E[||W_hat - W||_F^2] / ||W||_F^2
# on Gaussian/FWHT weights (Col-Trellis L=12, V=2, ih4, group_size=64, uint8_row).
_ANALYTICAL_REL_MSE: Dict[str, float] = {
    "1bit": 0.2592,
    "1.5bit": 0.1350,
    "2bit": 0.0709,
    "2.5bit": 0.0376,
    "3bit": 0.0204,
    "e8-1bit": 0.365,
    "e8-1.5bit": 0.205,
    "e8-2bit": 0.115,
    "e8-2.5bit": 0.065,
    "e8-3bit": 0.038,
    "4bit": 0.00904,
    "8bit": 3.5e-5,
    "fp16": 1.0e-7,
    "keep": 0.0,
    "fp32": 0.0,
}

_TRELLIS_MODES = frozenset({"1bit", "1.5bit", "2bit", "2.5bit", "3bit"})
_E8_MODES = frozenset({"e8-1bit", "e8-1.5bit", "e8-2bit", "e8-2.5bit", "e8-3bit"})

_E8_INTERNAL_MODE: Dict[str, str] = {
    "e8-1bit": "e8_1p0",
    "e8-1.5bit": "e8_1p5",
    "e8-2bit": "e8_2p0",
    "e8-2.5bit": "e8_2p5",
    "e8-3bit": "e8_3p0",
}

_E8_BPB: Dict[str, int] = {
    "e8-1bit": 8,
    "e8-1.5bit": 12,
    "e8-2bit": 16,
    "e8-2.5bit": 20,
    "e8-3bit": 24,
}

_INT_MODES = frozenset({"4bit", "8bit"})


def _normalize_mode(mode: str) -> str:
    m = str(mode).strip().lower()
    if m in _ANALYTICAL_REL_MSE:
        return m
    raise ValueError(
        f"Unsupported quantization mode {mode!r}; expected one of {sorted(_ANALYTICAL_REL_MSE.keys())}"
    )


def _analytical_rel_mse(mode: str) -> float:
    canon = _normalize_mode(mode)
    return float(_ANALYTICAL_REL_MSE[canon])


def _resolve_fwht_block_size(in_features: int, fwht_block_size: int) -> Tuple[bool, int]:
    fbs = int(fwht_block_size)
    while fbs >= 8 and (int(in_features) % fbs != 0):
        fbs //= 2
    use_fwht = (fbs >= 8) and (int(in_features) % fbs == 0)
    return use_fwht, (fbs if use_fwht else 0)


def _make_trellis_spec_for_layer(
    mode: str,
    in_features: int,
    *,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    sparse_outlier_frac: float = 0.0,
) -> TrellisVQSpec:
    canon = _normalize_mode(mode)
    use_fwht, fbs = _resolve_fwht_block_size(in_features, fwht_block_size)
    return make_trellis_spec(
        canon,
        L=int(trellis_L),
        codebook_mode=str(trellis_codebook),
        group_size=int(group_size),
        scale_quant=str(scale_quant),
        use_fwht=use_fwht,
        fwht_block_size=fbs,
        tile_n=int(trellis_tile_n),
        act_order=True,
        sparse_outlier_frac=float(sparse_outlier_frac),
    )


def _make_e8_spec_for_layer(
    mode: str,
    in_features: int,
    *,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    salt_str: str = "",
) -> SeedVQSpec:
    canon = _normalize_mode(mode)
    use_fwht, fbs = _resolve_fwht_block_size(in_features, fwht_block_size)
    salt = (abs(hash(salt_str)) % 1_000_000) if salt_str else 0
    return SeedVQSpec(
        mode=_E8_INTERNAL_MODE[canon],
        bits_per_block=_E8_BPB[canon],
        group_size=int(group_size),
        use_fwht=use_fwht,
        fwht_block_size=fbs,
        fwht_seed=salt,
        layer_salt=salt,
        scale_quant=str(scale_quant),
        ecvq_lambda=float(ecvq_lambda),
    )


def linear_mode_bytes(
    out_features: int,
    in_features: int,
    mode: str,
    *,
    has_bias: bool = False,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    sparse_outlier_frac: float = 0.0,
) -> int:
    """Exact physical buffer byte size for a quantized linear layer."""
    out_f = int(out_features)
    in_f = int(in_features)
    canon = _normalize_mode(mode)
    bias_bytes = (out_f * 4) if has_bias else 0

    if canon in _TRELLIS_MODES:
        spec = _make_trellis_spec_for_layer(
            canon,
            in_f,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            trellis_L=trellis_L,
            trellis_codebook=trellis_codebook,
            trellis_tile_n=trellis_tile_n,
            sparse_outlier_frac=sparse_outlier_frac,
        )
        sparse_nnz = 0
        if float(sparse_outlier_frac) > 0.0:
            sparse_nnz = min(out_f * in_f, max(1, int(round(float(sparse_outlier_frac) * out_f * in_f))))
        return int(trellis_vq_bytes(out_f, in_f, spec, sparse_nnz=sparse_nnz, has_bias=has_bias))

    if canon in _INT_MODES:
        bits = 8 if canon in ("8bit", "w8") else 4
        gs = 128 if canon == "w4_g128" else int(group_size)
        gs = gs if (in_f % gs == 0 and in_f >= gs) else in_f
        n_groups = (in_f + gs - 1) // gs
        packed_bytes = out_f * ((in_f + 1) // 2) if bits == 4 else out_f * in_f
        scale_bytes = out_f * n_groups * 2  # fp16 scales
        return int(packed_bytes + scale_bytes + bias_bytes)

    if canon in _E8_MODES:
        spec_e8 = _make_e8_spec_for_layer(
            canon,
            in_f,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
        )
        return int(seed_vq_bytes(out_f, in_f, spec_e8) + bias_bytes)

    if canon == "fp16":
        return int(out_f * in_f * 2 + bias_bytes)

    # keep / fp32
    return int(out_f * in_f * 4 + bias_bytes)


def _extract_weighted_tensors(item: Any) -> List[Tuple[torch.Tensor, float]]:
    if isinstance(item, torch.Tensor):
        return [(item, 1.0)]
    if isinstance(item, (tuple, list)):
        out: List[Tuple[torch.Tensor, float]] = []
        for el in item:
            if isinstance(el, torch.Tensor):
                out.append((el, 1.0))
            elif (
                isinstance(el, (tuple, list))
                and len(el) == 2
                and isinstance(el[0], torch.Tensor)
                and isinstance(el[1], (int, float))
            ):
                out.append((el[0], float(el[1])))
        return out
    return []


def collect_output_fisher(
    model: nn.Module,
    batch_outputs_fn: Callable[[nn.Module], Iterable[Any]],
    *,
    target_paths: Optional[Sequence[str]] = None,
    mode: str = "kl_gn",
    num_probes: int = 4,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Estimate per-layer diagonal output Fisher `E[(d loss / d y_o)^2]` for `nn.Linear` layers.

    Supported modes:
      - `"kl_gn"`: Exact Gauss-Newton / Fisher diagonal of output softmax KL via
        Hutchinson Rademacher probes (zero label requirement, ideal for distillation).
      - `"mse_gn"`: Exact Gauss-Newton diagonal of MSE output loss via Rademacher probes.
      - `"loss"`: Empirical squared gradient of yielded scalar loss tensors.
    """
    eff_mode = str(mode).strip().lower()
    if eff_mode not in ("kl_gn", "mse_gn", "loss"):
        raise ValueError(f"Unsupported fisher mode {mode!r}; choose from ('kl_gn', 'mse_gn', 'loss')")
    n_probes = int(num_probes)
    if eff_mode in ("kl_gn", "mse_gn") and n_probes <= 0:
        raise ValueError(f"num_probes must be positive, got {num_probes}")

    was_training = model.training
    saved_req_grad: List[Tuple[nn.Parameter, bool]] = [(p, bool(p.requires_grad)) for p in model.parameters()]
    saved_grads: List[Tuple[nn.Parameter, Optional[torch.Tensor]]] = [(p, p.grad) for p in model.parameters()]
    hooks = []
    captured: List[Tuple[str, torch.Tensor]] = []
    fisher_sum: Dict[str, torch.Tensor] = {}
    n_batches = 0

    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        wanted = set(target_paths) if target_paths is not None else None
        for path, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and path and (wanted is None or path in wanted):
                mod.weight.requires_grad_(True)

                def _make_hook(p_name: str):
                    def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        if isinstance(out, torch.Tensor):
                            captured.append((p_name, out))

                    return _hook

                hooks.append(mod.register_forward_hook(_make_hook(path)))

        cpu_gen = torch.Generator(device="cpu")
        cpu_gen.manual_seed(int(seed))
        eff_probes = n_probes if eff_mode in ("kl_gn", "mse_gn") else 1

        with torch.enable_grad():
            for item in batch_outputs_fn(model):
                active = [(pn, y) for pn, y in captured if y.requires_grad]
                captured.clear()
                if not active:
                    continue
                ys = [y for _, y in active]

                if eff_mode == "loss":
                    if not isinstance(item, torch.Tensor):
                        raise ValueError("mode='loss' expects batch_outputs_fn to yield scalar loss tensors")
                    grads = torch.autograd.grad(item.float(), ys, allow_unused=True)
                    for (pn, y), gy in zip(active, grads):
                        if gy is None:
                            continue
                        g2 = gy.detach().float().reshape(-1, y.shape[-1]).square().sum(dim=0).to(
                            device="cpu", dtype=torch.float64
                        )
                        if pn not in fisher_sum:
                            fisher_sum[pn] = g2
                        else:
                            fisher_sum[pn].add_(g2)
                else:
                    pairs = _extract_weighted_tensors(item)
                    if not pairs:
                        continue
                    for p_idx in range(n_probes):
                        s_acc: Optional[torch.Tensor] = None
                        for z, w in pairs:
                            zf = z.float()
                            v_cpu = torch.empty(zf.shape, dtype=torch.float32, device="cpu").bernoulli_(0.5, generator=cpu_gen)
                            v = v_cpu.mul_(2.0).sub_(1.0).to(device=zf.device, dtype=torch.float32)
                            if eff_mode == "kl_gn":
                                p_dist = torch.softmax(zf.detach(), dim=-1)
                                n_dist = max(1, int(zf.numel()) // max(1, int(zf.shape[-1])))
                                sp = p_dist.sqrt() * v
                                u = (sp - p_dist * sp.sum(dim=-1, keepdim=True)) * math.sqrt(
                                    max(0.0, float(w)) / float(n_dist)
                                )
                            else:  # mse_gn
                                u = v * math.sqrt(max(0.0, float(w)) / max(1.0, float(zf.numel())))
                            term = (zf * u.detach()).sum()
                            s_acc = term if s_acc is None else (s_acc + term)
                        if s_acc is None:
                            continue
                        grads = torch.autograd.grad(
                            s_acc,
                            ys,
                            retain_graph=(p_idx < n_probes - 1),
                            allow_unused=True,
                        )
                        for (pn, y), gy in zip(active, grads):
                            if gy is None:
                                continue
                            g2 = gy.detach().float().reshape(-1, y.shape[-1]).square().sum(dim=0).to(
                                device="cpu", dtype=torch.float64
                            )
                            if pn not in fisher_sum:
                                fisher_sum[pn] = g2
                            else:
                                fisher_sum[pn].add_(g2)

                del ys, active
                n_batches += 1
    finally:
        captured.clear()
        for h in hooks:
            h.remove()
        for p, orig_req in saved_req_grad:
            p.requires_grad_(orig_req)
        for p, orig_grad in saved_grads:
            p.grad = orig_grad
        if was_training:
            model.train()

    denom = float(max(1, n_batches * eff_probes))
    return {pn: (t / denom).contiguous() for pn, t in fisher_sum.items()}


@dataclass
class TrellisAllocationReport:
    """Summary of a sensitivity-driven mixed-rate budget allocation."""

    rules: Dict[str, str]
    bytes_by_layer: Dict[str, int]
    dist_by_layer: Dict[str, float]
    sensitivity_by_layer: Dict[str, float]
    rate_histogram: Dict[str, int]
    total_bytes: int
    budget_bytes: int
    total_params: int
    avg_bpw: float
    predicted_total_distortion: float
    uniform_baseline_distortion: Optional[float]
    predicted_distortion_ratio: Optional[float]
    lagrange_mu: float
    duality_gap: float
    feasible: bool


@torch.no_grad()
def allocate_trellis_rates(
    model: nn.Module,
    *,
    budget_bytes: Optional[int] = None,
    budget_bpw: Optional[float] = None,
    budget_like_mode: Optional[str] = None,
    candidates: Sequence[str] = ("1bit", "1.5bit", "2bit", "2.5bit"),
    grams: Optional[Mapping[str, torch.Tensor]] = None,
    output_fisher: Optional[Mapping[str, torch.Tensor]] = None,
    target_paths: Optional[Sequence[str]] = None,
    fixed_rules: Optional[Mapping[str, str]] = None,
    distortion_mode: str = "analytical",
    damp_rel: float = 0.01,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    min_in_features: int = 16,
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    sparse_outlier_frac: float = 0.0,
    strict_budget: bool = True,
    enable_swap_repair: bool = True,
) -> TrellisAllocationReport:
    """Allocate per-layer bitrates under an exact byte budget via Lagrangian RD optimization."""
    n_budget_args = sum(x is not None for x in (budget_bytes, budget_bpw, budget_like_mode))
    if n_budget_args != 1:
        raise ValueError("Specify exactly one of budget_bytes, budget_bpw, or budget_like_mode")

    eff_dist_mode = str(distortion_mode).strip().lower()
    if eff_dist_mode not in ("analytical", "empirical"):
        raise ValueError(f"Unsupported distortion_mode {distortion_mode!r}; choose 'analytical' or 'empirical'")

    cand_list = [_normalize_mode(c) for c in candidates]
    if not cand_list:
        raise ValueError("candidates must be non-empty")

    # Select target nn.Linear modules
    targets: List[Tuple[str, nn.Linear]] = []
    if target_paths is not None:
        wanted = set(target_paths)
        for path, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and path in wanted:
                targets.append((path, mod))
    else:
        fixed_pats = list(fixed_rules.keys()) if fixed_rules else []
        for path, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or not path:
                continue
            if int(mod.in_features) < int(min_in_features):
                continue
            if any(fnmatch.fnmatchcase(path, pat) for pat in fixed_pats):
                continue
            targets.append((path, mod))

    if not targets:
        raise ValueError("No eligible nn.Linear layers found for rate allocation")

    total_params = sum(int(m.in_features) * int(m.out_features) for _, m in targets)
    byte_kw = dict(
        group_size=group_size,
        fwht_block_size=fwht_block_size,
        scale_quant=scale_quant,
        trellis_L=trellis_L,
        trellis_codebook=trellis_codebook,
        trellis_tile_n=trellis_tile_n,
        sparse_outlier_frac=sparse_outlier_frac,
    )

    if budget_bytes is not None:
        eff_budget_bytes = int(budget_bytes)
    elif budget_bpw is not None:
        eff_budget_bytes = int(round(float(budget_bpw) * float(total_params) / 8.0))
    else:
        assert budget_like_mode is not None
        ref_mode = _normalize_mode(budget_like_mode)
        eff_budget_bytes = sum(
            linear_mode_bytes(
                int(m.out_features),
                int(m.in_features),
                ref_mode,
                has_bias=(m.bias is not None),
                **byte_kw,
            )
            for _, m in targets
        )

    baseline_idx: Optional[int] = None
    if budget_like_mode is not None:
        ref_mode = _normalize_mode(budget_like_mode)
        if ref_mode in cand_list:
            baseline_idx = cand_list.index(ref_mode)

    curves: List[SiteOptionCurve] = []
    sensitivity_by_layer: Dict[str, float] = {}
    uniform_baseline_dist: Optional[float] = 0.0 if baseline_idx is not None else None

    for path, mod in targets:
        in_f = int(mod.in_features)
        out_f = int(mod.out_features)
        has_bias = mod.bias is not None
        cand_bytes = [
            linear_mode_bytes(out_f, in_f, c, has_bias=has_bias, **byte_kw)
            for c in cand_list
        ]

        w_cpu = mod.weight.detach().to(device="cpu", dtype=torch.float64)
        cov_raw = grams.get(path) if grams is not None else None
        cov_d: Optional[torch.Tensor] = None
        if cov_raw is not None and cov_raw.shape == (in_f, in_f) and bool(torch.isfinite(cov_raw).all().item()):
            cov_d = cov_raw.detach().to(device="cpu", dtype=torch.float64)

        fisher_raw = output_fisher.get(path) if output_fisher is not None else None
        s_vec: Optional[torch.Tensor] = None
        if (
            fisher_raw is not None
            and fisher_raw.shape == (out_f,)
            and bool(torch.isfinite(fisher_raw).all().item())
        ):
            s_vec = fisher_raw.detach().to(device="cpu", dtype=torch.float64).clamp_min(0.0)

        if eff_dist_mode == "analytical":
            if cov_d is not None:
                use_fwht, fbs = _resolve_fwht_block_size(in_f, fwht_block_size)
                if use_fwht:
                    w_space = fwht_transform(w_cpu, seed=0, inverse=False, block_size=fbs)
                    g_space = _fwht_transform_gram(cov_d, seed=0, block_size=fbs)
                else:
                    w_space = w_cpu
                    g_space = 0.5 * (cov_d + cov_d.T)

                g_diag = torch.diagonal(g_space).clamp_min(0.0)
                perm = _build_col_act_order_perm(g_diag, in_f, int(group_size))
                perm_t = torch.tensor(perm, dtype=torch.long)
                g_perm = g_space.index_select(0, perm_t).index_select(1, perm_t)
                L_perm = _safe_cholesky(g_perm, base_rel=float(damp_rel))
                l2_col = torch.empty(in_f, dtype=torch.float64)
                l2_col[perm_t] = torch.diagonal(L_perm).square()

                row_energy = torch.zeros(out_f, dtype=torch.float64)
                gs = int(group_size)
                for c0 in range(0, in_f, gs):
                    c1 = min(in_f, c0 + gs)
                    d_g = float(l2_col[c0:c1].mean().item())
                    e_og = w_space[:, c0:c1].square().sum(dim=1)
                    row_energy.add_(e_og, alpha=d_g)

                if s_vec is not None:
                    alpha_i = 0.5 * float((s_vec * row_energy).sum().item())
                else:
                    y_energy = float(((w_cpu @ cov_d) * w_cpu).sum().item())
                    alpha_i = float(row_energy.sum().item()) / max(y_energy, 1e-18)
            else:
                if s_vec is not None:
                    alpha_i = 0.5 * float((s_vec * w_cpu.square().sum(dim=1)).sum().item())
                else:
                    alpha_i = 1.0

            if not math.isfinite(alpha_i) or alpha_i < 1e-18:
                alpha_i = 1e-18
            cand_dists = [alpha_i * _analytical_rel_mse(c) for c in cand_list]
            sensitivity_by_layer[path] = alpha_i / float(max(1, in_f * out_f))
        else:
            # Empirical mode: actually quantize each candidate and evaluate Hessian/Fisher distortion
            L_raw = _safe_cholesky(0.5 * (cov_d + cov_d.T), base_rel=float(damp_rel)) if cov_d is not None else None
            y_energy = (
                float(((w_cpu @ cov_d) * w_cpu).sum().item())
                if cov_d is not None
                else float(w_cpu.square().sum().item())
            )
            w_f32 = mod.weight.detach().to(device="cpu", dtype=torch.float32)
            cand_dists = []
            for c in cand_list:
                if c in ("keep", "fp32"):
                    w_hat = w_cpu
                elif c == "fp16":
                    w_hat = w_cpu.to(torch.float16).to(torch.float64)
                elif c in _TRELLIS_MODES:
                    sp_t = _make_trellis_spec_for_layer(c, in_f, **byte_kw)
                    res_t = encode_trellis_vq_obq(
                        w_f32, sp_t, L_gram=L_raw, gram_raw=cov_d, scale_refit_sweeps=1, rtn_guard=False
                    )
                    w_hat = res_t.weight_hat.to(device="cpu", dtype=torch.float64)
                elif c in _INT_MODES:
                    bits = 8 if c in ("8bit", "w8") else 4
                    gs_q = 128 if c == "w4_g128" else int(group_size)
                    gs_q = gs_q if (in_f % gs_q == 0 and in_f >= gs_q) else in_f
                    sp_q = QuantSpec(bits=bits, group_size=gs_q, symmetric=True, scale_bits=16, mse_scale_search=True)
                    if L_raw is not None:
                        res_q = reverse_cholesky_obq(
                            w_f32,
                            L_raw.to(torch.float32),
                            sp_q,
                            gram_raw=cov_d.to(torch.float32) if cov_d is not None else None,
                            scale_refit_sweeps=1,
                        )
                    else:
                        res_q = quantize_groupwise_rtn(w_f32, sp_q)
                    w_hat = res_q.weight_hat.to(device="cpu", dtype=torch.float64)
                else:
                    sp_e8 = _make_e8_spec_for_layer(
                        c,
                        in_f,
                        group_size=group_size,
                        fwht_block_size=fwht_block_size,
                        scale_quant=scale_quant,
                        salt_str=path,
                    )
                    res_e8 = encode_seed_vq_block_obq(
                        w_f32,
                        sp_e8,
                        L_gram=L_raw.to(torch.float32) if L_raw is not None else None,
                        gram_raw=cov_d.to(torch.float32) if cov_d is not None else None,
                        scale_refit_sweeps=1,
                    )
                    w_hat = res_e8.weight_hat.to(device="cpu", dtype=torch.float64)

                diff = w_hat - w_cpu
                if L_raw is not None:
                    row_err = (diff @ L_raw).square().sum(dim=1)
                else:
                    row_err = diff.square().sum(dim=1)
                if s_vec is not None:
                    d_val = 0.5 * float((s_vec * row_err).sum().item())
                else:
                    d_val = float(row_err.sum().item()) / max(y_energy, 1e-18)
                if not math.isfinite(d_val) or d_val < 0.0:
                    d_val = 0.0
                cand_dists.append(d_val)
            sensitivity_by_layer[path] = (max(cand_dists) if cand_dists else 0.0) / float(max(1, in_f * out_f))

        if baseline_idx is not None and uniform_baseline_dist is not None:
            uniform_baseline_dist += float(cand_dists[baseline_idx])

        curves.append(
            SiteOptionCurve(
                name=path,
                choices=list(range(len(cand_list))),
                params=[float(b) for b in cand_bytes],
                distortions=cand_dists,
                weight=1.0,
                cost_unit="bytes",
            )
        )

    alloc = allocate_hardware_budget(
        curves,
        budget_cost=float(eff_budget_bytes),
        cost_metric="bytes",
        strict_budget=strict_budget,
        enable_swap_repair=enable_swap_repair,
    )

    rules: Dict[str, str] = {}
    bytes_by_layer: Dict[str, int] = {}
    hist: Counter[str] = Counter()
    for path, c_idx in alloc.choices.items():
        mode_name = cand_list[int(c_idx)]
        rules[path] = mode_name
        bytes_by_layer[path] = int(round(alloc.params_by_site[path]))
        hist[mode_name] += 1

    total_bytes = int(sum(bytes_by_layer.values()))
    avg_bpw = (8.0 * float(total_bytes) / float(total_params)) if total_params > 0 else 0.0
    pred_ratio: Optional[float] = None
    if uniform_baseline_dist is not None and uniform_baseline_dist > 0.0:
        pred_ratio = float(alloc.predicted_total_distortion) / float(uniform_baseline_dist)

    return TrellisAllocationReport(
        rules=rules,
        bytes_by_layer=bytes_by_layer,
        dist_by_layer=dict(alloc.dist_by_site),
        sensitivity_by_layer=sensitivity_by_layer,
        rate_histogram=dict(sorted(hist.items())),
        total_bytes=total_bytes,
        budget_bytes=eff_budget_bytes,
        total_params=total_params,
        avg_bpw=avg_bpw,
        predicted_total_distortion=float(alloc.predicted_total_distortion),
        uniform_baseline_distortion=uniform_baseline_dist,
        predicted_distortion_ratio=pred_ratio,
        lagrange_mu=float(alloc.lagrange_mu),
        duality_gap=float(alloc.duality_gap),
        feasible=bool(alloc.feasible),
    )
