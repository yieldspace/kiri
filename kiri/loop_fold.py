"""KIRI Inter-Layer Loop Folding: Automatic Isomorphic Detection, Exact Gauge Alignment,
Fisher-Guided Hybrid RD Allocation, and Lockstep Asymmetric OBQ.

Turns unrolled repeated blocks in a pretrained PyTorch model into compact shared-weight
loops (`SharedLoopBlock`, aligned `QuantizedLowRankLinear`, aligned `CrossResidualLinear`)
jointly optimized alongside independent `TrellisVQLinear` quantization under a single
rate-distortion budget:

  1. `detect_isomorphic_blocks(model)`:
     Walks any `nn.Module` to discover `nn.ModuleList` / `nn.Sequential` containers,
     period-1 consecutive isomorphic runs, period-P repeating macro-loops (e.g.
     `[local, local, global] x N`), and sub-block consecutive runs (e.g. `.mlp`).

  2. `align_block_gauge(base_block, tgt_block)` (data-free, mathematically lossless):
     - Gated MLPs (`w_act`/`w_gate`/`Wo`, `gate_proj`/`up_proj`/`down_proj`, `w1`/`w3`/`w2`):
       Exact neuron permutation `P_pi` + signed continuous diagonal gauge on the linear
       gate/output pair (`w_gate *= s*c`, `Wo /= s*c`).
     - Standard 2-linear FFNs (`fc1`/`fc2`, `linear1`/`linear2`):
       Exact neuron permutation `P_pi`.
     - Multi-Head Attention (fused `Wqkv`/`Wo` or separate `q_proj`/`k_proj`/`v_proj`/`o_proj`):
       Exact head permutation `P_H` + per-head Orthogonal Procrustes `R_h in O(Dh)` on
       `(V_h, Wo_h)` (invariant to RoPE on Q/K).

  3. `collect_block_output_fisher` & `allocate_hybrid_loop_rates`:
     Estimates Gauss-Newton block-output Fisher diagonal on calibration data (zero labels)
     and solves global Pareto/Lagrangian rate-distortion allocation via
     `kiri.allocator.allocate_hardware_budget`.
     - `full_rank_only=True`: preserves 100% full-rank capacity across every block
       (`loop_exact`, `loop_lrq_r*`, `loop_1bit_cr`, `trellis_*`), maximizing sequential
       asymmetric OBQ error absorption at ~1.15–1.25 bpw budgets.
     - `full_rank_only=False`: also allows `pure_lrq_r*` for sub-1-bit (<1.0 bpw) size
       and latency reduction when combined with high-Fisher early-layer protection.

  4. `quantize_blocks_hybrid_asymmetric` & `fold_blocks_hybrid`:
     Lockstep `(X_teacher, X_student)` Sequential Asymmetric Error-Absorbing OBQ across
     `blocks[0..L-1]` where every mode (`loop_exact`, `loop_lrq_r*`, `loop_1bit_cr`,
     `pure_lrq_r*`, `trellis_*`) absorbs accumulated upstream & intra-block error.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.allocator import QuantStructChoice, SiteOptionCurve, allocate_hardware_budget
from kiri.solvers import _safe_cholesky, dw_causal_svd
from kiri.trellis_vq import (
    TrellisVQLinear,
    compute_asymmetric_target,
    encode_trellis_vq_obq,
    make_trellis_spec,
    trellis_vq_bytes,
)

__all__ = [
    "IsomorphicPair",
    "IsomorphicContainerReport",
    "LoopFoldReport",
    "SharedLoopBlock",
    "SharedLoopSubBlock",
    "DiagonalAdaptedLoopLinear",
    "QuantizedLowRankLinear",
    "compute_module_signature",
    "detect_isomorphic_blocks",
    "align_gated_mlp_weights",
    "align_attention_weights",
    "align_block_gauge",
    "block_mode_bytes",
    "block_physical_bytes",
    "collect_block_output_fisher",
    "compute_joint_centroid_target",
    "select_similarity_anchors",
    "allocate_hybrid_loop_rates",
    "quantize_blocks_hybrid_asymmetric",
    "fold_blocks_hybrid",
]


# =========================================================================
# 1. Model-Agnostic Automatic Isomorphic Block & Period Detection
# =========================================================================

_STRUCTURAL_ATTRS = (
    "in_features",
    "out_features",
    "in_channels",
    "out_channels",
    "kernel_size",
    "stride",
    "padding",
    "dilation",
    "groups",
    "num_heads",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "is_global",
    "half_window",
    "theta",
    "normalized_shape",
    "eps",
)


def _attr_key(val: Any) -> Any:
    if isinstance(val, (int, float, bool, str, type(None))):
        return val
    if isinstance(val, (tuple, list)):
        return tuple(_attr_key(v) for v in val)
    return str(val)


def compute_module_signature(mod: nn.Module) -> Tuple[Any, ...]:
    """Compute a canonical structural signature for `mod` (ignoring weight values)."""
    items: List[Tuple[Any, ...]] = []
    for rel, sub in mod.named_modules():
        attrs = []
        for a in _STRUCTURAL_ATTRS:
            if hasattr(sub, a):
                attrs.append((a, _attr_key(getattr(sub, a))))
        params = tuple(
            (pname, tuple(p.shape))
            for pname, p in sub.named_parameters(recurse=False)
        )
        items.append((rel, type(sub).__name__, tuple(attrs), params))
    return tuple(items)


def _short_sig_label(mod: nn.Module) -> str:
    parts = [type(mod).__name__]
    n_lin = sum(1 for m in mod.modules() if isinstance(m, nn.Linear))
    n_params = sum(p.numel() for p in mod.parameters())
    parts.append(f"{n_lin}Lin/{n_params / 1e6:.2f}M")
    if hasattr(mod, "attn") and hasattr(mod.attn, "is_global"):
        parts.append("global" if mod.attn.is_global else "local")
    if hasattr(mod, "attn_norm") and isinstance(mod.attn_norm, nn.Identity):
        parts.append("no_attn_norm")
    return "(" + ", ".join(parts) + ")"


@dataclass(frozen=True)
class IsomorphicPair:
    """One automatically detected isomorphic `(base_idx -> target_idx)` loop candidate."""

    container: str
    subpath: Optional[str]
    base_idx: int
    target_idx: int
    period: int
    label: str
    param_count: int


@dataclass
class IsomorphicContainerReport:
    """Structural repetition summary for one `nn.ModuleList` / `nn.Sequential` container."""

    container: str
    length: int
    sig_ids: List[int]
    sig_labels: Dict[int, str]
    consecutive_runs: List[Tuple[int, int, int]]
    periodic_motifs: List[Dict[str, Any]]
    subblock_runs: Dict[str, List[Tuple[int, int, int]]]


@dataclass
class LoopFoldReport:
    """Allocation and execution summary returned by `allocate_hybrid_loop_rates` / `fold_blocks_hybrid`."""

    container: str
    block_indices: List[int]
    loop_anchors: Dict[int, int]
    mode_by_layer: Dict[int, str]
    mode_histogram: Dict[str, int]
    total_bytes: int
    budget_bytes: int
    avg_bpw: float
    subblock_anchors: Dict[int, Tuple[str, int]] = field(default_factory=dict)
    secondary_anchors: Dict[int, int] = field(default_factory=dict)
    alignment_gains: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    block_distortions: Dict[int, Dict[str, float]] = field(default_factory=dict)
    fisher_block_weights: Dict[int, float] = field(default_factory=dict)
    joint_centroid_bases: List[int] = field(default_factory=list)
    executed_counts: Optional[Dict[str, int]] = None


def _find_consecutive_runs(seq: Sequence[int]) -> List[Tuple[int, int, int]]:
    if not seq:
        return []
    runs: List[Tuple[int, int, int]] = []
    start = 0
    for i in range(1, len(seq)):
        if seq[i] != seq[start]:
            if i - start >= 2:
                runs.append((start, i - 1, seq[start]))
            start = i
    if len(seq) - start >= 2:
        runs.append((start, len(seq) - 1, seq[start]))
    return runs


def _find_periodic_motifs(seq: Sequence[int], max_period: int = 8) -> List[Dict[str, Any]]:
    n = len(seq)
    motifs: List[Dict[str, Any]] = []
    for p in range(2, min(max_period, n // 2) + 1):
        best: Optional[Tuple[int, int, Tuple[int, ...]]] = None
        i = 0
        while i + 2 * p <= n:
            pat = tuple(seq[i : i + p])
            if len(set(pat)) == 1:
                i += 1
                continue
            reps = 1
            while i + (reps + 1) * p <= n and tuple(seq[i + reps * p : i + (reps + 1) * p]) == pat:
                reps += 1
            if reps >= 2:
                if best is None or reps * p > best[1]:
                    best = (i, reps * p, pat)
                i += reps * p
            else:
                i += 1
        if best is not None:
            start, length, pat = best
            motifs.append(
                {
                    "period": p,
                    "start": start,
                    "end": start + length - 1,
                    "repeats": length // p,
                    "pattern": list(pat),
                }
            )
    filtered: List[Dict[str, Any]] = []
    for m in motifs:
        if any(
            m["period"] % prev["period"] == 0
            and prev["start"] <= m["start"]
            and prev["end"] >= m["end"]
            for prev in filtered
        ):
            continue
        filtered.append(m)
    return filtered


def detect_isomorphic_blocks(
    model: nn.Module,
    *,
    max_period: int = 8,
) -> Tuple[List[IsomorphicContainerReport], List[IsomorphicPair]]:
    """Walk `model` and automatically detect repeated isomorphic block & sub-block sequences."""
    reports: List[IsomorphicContainerReport] = []
    pairs: List[IsomorphicPair] = []

    for name, mod in model.named_modules():
        if not isinstance(mod, (nn.ModuleList, nn.Sequential)) or len(mod) < 2:
            continue

        sig_to_id: Dict[Tuple[Any, ...], int] = {}
        sig_labels: Dict[int, str] = {}
        sig_ids: List[int] = []

        for child in mod:
            sig = compute_module_signature(child)
            if sig not in sig_to_id:
                sid = len(sig_to_id)
                sig_to_id[sig] = sid
                sig_labels[sid] = _short_sig_label(child)
            sig_ids.append(sig_to_id[sig])

        runs = _find_consecutive_runs(sig_ids)
        motifs = _find_periodic_motifs(sig_ids, max_period=max_period)

        for s, e, _ in runs:
            for idx in range(s, e):
                pcount = sum(p.numel() for p in mod[idx + 1].parameters())
                pairs.append(
                    IsomorphicPair(
                        container=name,
                        subpath=None,
                        base_idx=idx,
                        target_idx=idx + 1,
                        period=1,
                        label=f"{name}[{idx}->{idx + 1}]",
                        param_count=pcount,
                    )
                )

        common_children = set(dict(mod[0].named_children()).keys())
        for child in list(mod)[1:]:
            common_children &= set(dict(child.named_children()).keys())

        subblock_runs: Dict[str, List[Tuple[int, int, int]]] = {}
        for cname in sorted(common_children):
            sample_sub = getattr(mod[0], cname)
            has_heavy = any(isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)) for m in sample_sub.modules())
            if not has_heavy:
                continue
            sub_map: Dict[Tuple[Any, ...], int] = {}
            sub_ids: List[int] = []
            for child in mod:
                ssig = compute_module_signature(getattr(child, cname))
                if ssig not in sub_map:
                    sub_map[ssig] = len(sub_map)
                sub_ids.append(sub_map[ssig])
            sruns = _find_consecutive_runs(sub_ids)
            if sruns:
                subblock_runs[cname] = sruns

        reports.append(
            IsomorphicContainerReport(
                container=name,
                length=len(mod),
                sig_ids=sig_ids,
                sig_labels=sig_labels,
                consecutive_runs=runs,
                periodic_motifs=motifs,
                subblock_runs=subblock_runs,
            )
        )

    return reports, pairs


# =========================================================================
# 2. Data-Free Exact Lossless Gauge Alignment
# =========================================================================


def _solve_max_assignment(score: torch.Tensor) -> torch.Tensor:
    """Solve `argmax_pi sum_i score[i, pi[i]]`.

    Uses C++23 `libkiri_optimizer` (`kiri_opt_hungarian_max_assign_f64`) for small/medium
    matrices and SciPy's C++ Crouse LAPJV for large `n >= 1024` matrices when available,
    falling back to C++23 and then pure-PyTorch greedy.
    """
    n = int(score.shape[0])
    if n >= 1024:
        try:
            from scipy.optimize import linear_sum_assignment

            _, col_ind = linear_sum_assignment((-score.detach().cpu().double().numpy()))
            return torch.as_tensor(col_ind, dtype=torch.long)
        except ImportError:
            pass
    try:
        from kiri.optimizer.native_engine import hungarian_max_assign_native

        native_perm = hungarian_max_assign_native(score.detach().cpu().double().numpy())
        if native_perm is not None:
            return torch.as_tensor(native_perm, dtype=torch.long)
    except Exception:
        pass
    try:
        from scipy.optimize import linear_sum_assignment

        _, col_ind = linear_sum_assignment((-score.detach().cpu().double().numpy()))
        return torch.as_tensor(col_ind, dtype=torch.long)
    except ImportError:
        # Pure-PyTorch greedy fallback (preserves exact bijective permutation)
        s = score.detach().cpu().float().clone()
        perm = torch.empty(n, dtype=torch.long)
        used = torch.zeros(n, dtype=torch.bool)
        for i in range(n):
            row = s[i].masked_fill(used, float("-inf"))
            j = int(row.argmax().item())
            perm[i] = j
            used[j] = True
        return perm


def _linear_weight_cosine(mod_a: nn.Module, mod_b: nn.Module) -> float:
    la = {n: m for n, m in mod_a.named_modules() if isinstance(m, nn.Linear)}
    lb = {n: m for n, m in mod_b.named_modules() if isinstance(m, nn.Linear)}
    sims: List[float] = []
    for k in sorted(set(la.keys()) & set(lb.keys())):
        wa = la[k].weight.detach().float().reshape(-1)
        wb = lb[k].weight.detach().float().reshape(-1)
        if wa.shape == wb.shape and wa.numel() > 0:
            sims.append(float(F.cosine_similarity(wa[None, :], wb[None, :]).item()))
    return sum(sims) / max(1, len(sims)) if sims else 0.0


# Canonical (act_proj, linear_gate_proj, down_proj) attribute triplets for gated MLPs
_GATED_MLP_TRIPLETS: Tuple[Tuple[str, str, str], ...] = (
    ("w_act", "w_gate", "Wo"),           # ModernBERT GeGLU
    ("gate_proj", "up_proj", "down_proj"),  # LLaMA / Qwen / Mistral / Gemma SwiGLU
    ("w1", "w3", "w2"),                  # Classic SwiGLU
)

# Canonical (up_proj, down_proj) pairs for standard 2-linear FFNs
_PLAIN_MLP_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("fc1", "fc2"),
    ("linear1", "linear2"),
    ("wi", "wo"),
    ("c_fc", "c_proj"),
)


def align_gated_mlp_weights(
    base_mlp: nn.Module,
    tgt_mlp: nn.Module,
    *,
    scale_clamp: Tuple[float, float] = (0.1, 10.0),
    gram_in: Optional[torch.Tensor] = None,
) -> Tuple[nn.Module, bool]:
    """Exact lossless gauge alignment for gated MLPs (GeGLU/SwiGLU) or 2-linear FFNs.

    When `gram_in` (`[D_in, D_in]` input Gram matrix `E[x^T x]`) is supplied, neuron matching
    maximizes **activation-space** (Hessian-weighted) cosine similarity `(W_b L)(W_t L)^T`
    while applying the exact same lossless permutation and continuous diagonal gauge to the
    raw weights. When `gram_in` is omitted, runs purely data-free weight-space alignment.

    Returns `(aligned_copy, did_align)`.
    """
    # 1. Try gated MLP triplets: Wo(act(w_act(x)) * w_gate(x))
    for act_name, gate_name, out_name in _GATED_MLP_TRIPLETS:
        if all(
            isinstance(getattr(base_mlp, a, None), nn.Linear)
            and isinstance(getattr(tgt_mlp, a, None), nn.Linear)
            for a in (act_name, gate_name, out_name)
        ):
            ba, bg, bo = getattr(base_mlp, act_name), getattr(base_mlp, gate_name), getattr(base_mlp, out_name)
            ta, tg, to = getattr(tgt_mlp, act_name), getattr(tgt_mlp, gate_name), getattr(tgt_mlp, out_name)
            if not (
                ba.weight.shape == ta.weight.shape
                and bg.weight.shape == tg.weight.shape
                and bo.weight.shape == to.weight.shape
                and ba.weight.shape[0] == bg.weight.shape[0] == bo.weight.shape[1]
            ):
                continue

            # Only allow signed/continuous scaling on linear gate when gate has no bias
            can_scale_gate = (tg.bias is None)
            use_gram = (
                gram_in is not None
                and gram_in.ndim == 2
                and int(gram_in.shape[0]) == int(ba.weight.shape[1])
                and int(gram_in.shape[1]) == int(ba.weight.shape[1])
            )

            # Fast path: on CPU without Gram weighting, use C++23 BLAS/Accelerate + Hungarian;
            # on CUDA or with activation Gram weighting, compute similarity matmuls directly in PyTorch.
            native_res = None
            if ba.weight.device.type == "cpu" and not use_gram:
                try:
                    from kiri.optimizer.native_engine import align_gated_mlp_native

                    native_res = align_gated_mlp_native(
                        ba.weight.detach().cpu().float().numpy(),
                        bg.weight.detach().cpu().float().numpy(),
                        bo.weight.detach().cpu().float().numpy(),
                        ta.weight.detach().cpu().float().numpy(),
                        tg.weight.detach().cpu().float().numpy(),
                        to.weight.detach().cpu().float().numpy(),
                        allow_signed_scale=can_scale_gate,
                        scale_min=float(scale_clamp[0]),
                        scale_max=float(scale_clamp[1]),
                    )
                except Exception:
                    native_res = None

            if native_res is not None:
                perm_np, gg_np, go_np, _, _ = native_res
                perm = torch.as_tensor(perm_np, dtype=torch.long)
                g_gate = torch.as_tensor(gg_np, dtype=torch.float32)
                g_out = torch.as_tensor(go_np, dtype=torch.float32)
            else:
                wa_b_raw = ba.weight.detach().float()
                wa_t_raw = ta.weight.detach().float()
                wg_b_raw = bg.weight.detach().float()
                wg_t_raw = tg.weight.detach().float()
                if use_gram:
                    assert gram_in is not None
                    g_f = gram_in.detach().to(device=wa_b_raw.device, dtype=torch.float32)
                    g_f = 0.5 * (g_f + g_f.T)
                    L_in = _safe_cholesky(g_f, base_rel=1e-4)
                    wa_b_eff = wa_b_raw @ L_in
                    wa_t_eff = wa_t_raw @ L_in
                    wg_b_eff = wg_b_raw @ L_in
                    wg_t_eff = wg_t_raw @ L_in
                else:
                    wa_b_eff, wa_t_eff = wa_b_raw, wa_t_raw
                    wg_b_eff, wg_t_eff = wg_b_raw, wg_t_raw

                wa_b = F.normalize(wa_b_eff, dim=1)
                wa_t = F.normalize(wa_t_eff, dim=1)
                wg_b = F.normalize(wg_b_eff, dim=1)
                wg_t = F.normalize(wg_t_eff, dim=1)
                wo_b = F.normalize(bo.weight.detach().float(), dim=0)
                wo_t = F.normalize(to.weight.detach().float(), dim=0)

                s_act = wa_b @ wa_t.T  # (D, D)
                s_gw = wg_b @ wg_t.T + wo_b.T @ wo_t  # (D, D), sign-flippable jointly
                score = s_act + (s_gw.abs() if can_scale_gate else s_gw)
                perm = _solve_max_assignment(score)

                if can_scale_gate:
                    row_idx = torch.arange(perm.numel(), dtype=torch.long)
                    s_gw_cpu = s_gw.detach().cpu()
                    signs = torch.where(s_gw_cpu[row_idx, perm] >= 0.0, 1.0, -1.0)
                    wg_b_norm = wg_b_eff.detach().cpu().norm(dim=1)
                    wg_t_norm = wg_t_eff.detach().cpu()[perm].norm(dim=1)
                    wo_b_norm = bo.weight.detach().cpu().float().norm(dim=0)
                    wo_t_norm = to.weight.detach().cpu().float()[:, perm].norm(dim=0)
                    ratio = torch.sqrt(
                        (wg_b_norm * wo_t_norm).clamp_min(1e-12)
                        / (wg_t_norm * wo_b_norm).clamp_min(1e-12)
                    ).clamp(scale_clamp[0], scale_clamp[1])
                    g_gate = signs * ratio
                    g_out = signs / ratio
                else:
                    g_gate = torch.ones(perm.numel(), dtype=torch.float32)
                    g_out = torch.ones(perm.numel(), dtype=torch.float32)

            out = copy.deepcopy(tgt_mlp).eval()
            oa, og, oo = getattr(out, act_name), getattr(out, gate_name), getattr(out, out_name)

            with torch.no_grad():
                p_a = perm.to(oa.weight.device)
                oa.weight.copy_(oa.weight.data[p_a].contiguous())
                if oa.bias is not None:
                    oa.bias.copy_(oa.bias.data[p_a].contiguous())

                p_g = perm.to(og.weight.device)
                gg = g_gate.to(device=og.weight.device, dtype=og.weight.dtype)
                og.weight.copy_((og.weight.data[p_g] * gg[:, None]).contiguous())
                if og.bias is not None:
                    og.bias.copy_((og.bias.data[p_g] * gg).contiguous())

                p_o = perm.to(oo.weight.device)
                go = g_out.to(device=oo.weight.device, dtype=oo.weight.dtype)
                oo.weight.copy_((oo.weight.data[:, p_o] * go[None, :]).contiguous())

            return out, True

    # 2. Try standard 2-linear FFNs: fc2(act(fc1(x))) — exact unsigned neuron permutation
    for up_name, down_name in _PLAIN_MLP_PAIRS:
        if all(
            isinstance(getattr(base_mlp, a, None), nn.Linear)
            and isinstance(getattr(tgt_mlp, a, None), nn.Linear)
            for a in (up_name, down_name)
        ):
            bu, bd = getattr(base_mlp, up_name), getattr(base_mlp, down_name)
            tu, td = getattr(tgt_mlp, up_name), getattr(tgt_mlp, down_name)
            if bu.weight.shape != tu.weight.shape or bd.weight.shape != td.weight.shape:
                continue
            if bu.weight.shape[0] != bd.weight.shape[1]:
                continue
            wu_b = F.normalize(bu.weight.detach().float(), dim=1)
            wu_t = F.normalize(tu.weight.detach().float(), dim=1)
            wd_b = F.normalize(bd.weight.detach().float(), dim=0)
            wd_t = F.normalize(td.weight.detach().float(), dim=0)
            perm = _solve_max_assignment(wu_b @ wu_t.T + wd_b.T @ wd_t)

            out = copy.deepcopy(tgt_mlp).eval()
            ou, od = getattr(out, up_name), getattr(out, down_name)
            with torch.no_grad():
                p_u = perm.to(ou.weight.device)
                ou.weight.copy_(ou.weight.data[p_u].contiguous())
                if ou.bias is not None:
                    ou.bias.copy_(ou.bias.data[p_u].contiguous())
                od.weight.copy_(od.weight.data[:, perm.to(od.weight.device)].contiguous())
            return out, True

    return copy.deepcopy(tgt_mlp).eval(), False


def _infer_gqa_head_dims(attn: nn.Module, q_dim: int, kv_dim: int) -> Optional[Tuple[int, int, int]]:
    """Infer `(num_q_heads, num_kv_heads, head_dim)` for MHA or GQA attention modules."""
    if q_dim <= 0 or kv_dim <= 0 or q_dim % kv_dim != 0:
        return None
    nq = getattr(attn, "num_heads", getattr(attn, "num_attention_heads", None))
    nkv = getattr(attn, "num_key_value_heads", getattr(attn, "num_kv_heads", None))
    dh = getattr(attn, "head_dim", None)

    if dh is None and nq is not None and int(nq) > 0 and q_dim % int(nq) == 0:
        dh = q_dim // int(nq)
    if nq is None and dh is not None and int(dh) > 0 and q_dim % int(dh) == 0:
        nq = q_dim // int(dh)
    if nkv is None and dh is not None and int(dh) > 0 and kv_dim % int(dh) == 0:
        nkv = kv_dim // int(dh)
    if nkv is None and nq is not None:
        g_ratio = q_dim // kv_dim
        if int(nq) % g_ratio == 0:
            nkv = int(nq) // g_ratio
    if nq is None or nkv is None or dh is None:
        return None
    nq_i, nkv_i, dh_i = int(nq), int(nkv), int(dh)
    if nq_i <= 0 or nkv_i <= 0 or dh_i <= 0:
        return None
    if nq_i * dh_i != q_dim or nkv_i * dh_i != kv_dim or nq_i % nkv_i != 0:
        return None
    return nq_i, nkv_i, dh_i


def _align_gqa_qkv_wo_heads(
    qb: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    wob: torch.Tensor,
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    wot: torch.Tensor,
    *,
    b_vt: Optional[torch.Tensor] = None,
    allow_procrustes: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Exact lossless GQA / MHA gauge alignment:
      1. KV-group permutation `pi_kv in S_{H_kv}` (jointly permuting K, V, and G-head Q/O groups)
      2. Within-group Q-head permutation `pi_g in S_G` for each KV group `g`
      3. Shared KV-group Orthogonal Procrustes `R_g in O(Dh)` on `(V_g, b_{V,g}, {Wo_{g,m}}_{m=0..G-1})`

    Shapes:
      qb, qt:   `[H_q, Dh, D_in]`
      kb, kt:   `[H_kv, Dh, D_in]`
      vb, vt:   `[H_kv, Dh, D_in]`
      wob, wot: `[H_q, D_out, Dh]`
      b_vt:     optional `[H_kv, Dh]`

    Returns `(qt_p, kt_p, vt_p, wot_p, b_vt_p, kv_idx, q_idx)`.
    """
    nq, dh = int(qb.shape[0]), int(qb.shape[1])
    nkv = int(kb.shape[0])
    g_sz = nq // nkv

    qb_g = qb.reshape(nkv, g_sz, dh, -1)
    qt_g = qt.reshape(nkv, g_sz, dh, -1)
    wob_g = wob.reshape(nkv, g_sz, -1, dh)
    wot_g = wot.reshape(nkv, g_sz, -1, dh)

    # Precompute inner G x G optimal Q-head matching for every (base_kv i, tgt_kv j) pair
    kv_score = torch.zeros((nkv, nkv), dtype=torch.float64)
    inner_perms: Dict[Tuple[int, int], torch.Tensor] = {}

    for i in range(nkv):
        for j in range(nkv):
            sk = float(F.cosine_similarity(kb[i].reshape(1, -1), kt[j].reshape(1, -1)).item())
            if g_sz == 1:
                sq = float(F.cosine_similarity(qb_g[i, 0].reshape(1, -1), qt_g[j, 0].reshape(1, -1)).item())
                if allow_procrustes:
                    nv = max(float(vb[i].norm() * vt[j].norm()), 1e-12)
                    no = max(float(wob_g[i, 0].norm() * wot_g[j, 0].norm()), 1e-12)
                    A = (vb[i] @ vt[j].T) / nv + (wob_g[i, 0].T @ wot_g[j, 0]) / no
                    sv = torch.linalg.svdvals(A)
                    kv_score[i, j] = sq + sk + float(sv.sum().item()) / float(dh)
                else:
                    sv_c = float(F.cosine_similarity(vb[i].reshape(1, -1), vt[j].reshape(1, -1)).item())
                    so_c = float(F.cosine_similarity(wob_g[i, 0].reshape(1, -1), wot_g[j, 0].reshape(1, -1)).item())
                    kv_score[i, j] = sq + sk + sv_c + so_c
                inner_perms[(i, j)] = torch.zeros(1, dtype=torch.long)
            else:
                q_mat = torch.zeros((g_sz, g_sz), dtype=torch.float64)
                for m in range(g_sz):
                    for n in range(g_sz):
                        sq_mn = float(F.cosine_similarity(qb_g[i, m].reshape(1, -1), qt_g[j, n].reshape(1, -1)).item())
                        if allow_procrustes:
                            no_mn = max(float(wob_g[i, m].norm() * wot_g[j, n].norm()), 1e-12)
                            sv_mn = torch.linalg.svdvals((wob_g[i, m].T @ wot_g[j, n]) / no_mn)
                            so_mn = float(sv_mn.sum().item()) / float(dh)
                        else:
                            so_mn = float(F.cosine_similarity(wob_g[i, m].reshape(1, -1), wot_g[j, n].reshape(1, -1)).item())
                        q_mat[m, n] = sq_mn + so_mn
                p_in = _solve_max_assignment(q_mat)
                inner_perms[(i, j)] = p_in
                q_sum = sum(float(q_mat[m, int(p_in[m].item())].item()) for m in range(g_sz)) / float(g_sz)
                if allow_procrustes:
                    nv = max(float(vb[i].norm() * vt[j].norm()), 1e-12)
                    A = (vb[i] @ vt[j].T) / nv
                    for m in range(g_sz):
                        n_idx = int(p_in[m].item())
                        no_mn = max(float(wob_g[i, m].norm() * wot_g[j, n_idx].norm()), 1e-12)
                        A = A + (wob_g[i, m].T @ wot_g[j, n_idx]) / (no_mn * float(g_sz))
                    sv = torch.linalg.svdvals(A)
                    kv_score[i, j] = sk + q_sum + float(sv.sum().item()) / float(dh)
                else:
                    sv_c = float(F.cosine_similarity(vb[i].reshape(1, -1), vt[j].reshape(1, -1)).item())
                    kv_score[i, j] = sk + sv_c + q_sum

    kv_idx = _solve_max_assignment(kv_score).to(qt.device)
    kt_p = kt[kv_idx].clone()
    vt_p = vt[kv_idx].clone()
    b_vt_p = b_vt[kv_idx].clone() if b_vt is not None else None

    q_idx_list: List[int] = []
    qt_out = torch.empty_like(qt_g)
    wot_out = torch.empty_like(wot_g)
    for i in range(nkv):
        j = int(kv_idx[i].item())
        p_in = inner_perms[(i, j)].to(qt.device)
        qt_out[i] = qt_g[j, p_in]
        wot_out[i] = wot_g[j, p_in]
        for m in range(g_sz):
            q_idx_list.append(j * g_sz + int(p_in[m].item()))
        if allow_procrustes:
            nv = max(float(vb[i].norm() * vt_p[i].norm()), 1e-12)
            A = (vb[i] @ vt_p[i].T) / nv
            for m in range(g_sz):
                no_m = max(float(wob_g[i, m].norm() * wot_out[i, m].norm()), 1e-12)
                A = A + (wob_g[i, m].T @ wot_out[i, m]) / (no_m * float(g_sz))
            U, _, Vh = torch.linalg.svd(A.double(), full_matrices=False)
            R = (U @ Vh).float()
            vt_p[i] = R @ vt_p[i]
            if b_vt_p is not None:
                b_vt_p[i] = R @ b_vt_p[i]
            for m in range(g_sz):
                wot_out[i, m] = wot_out[i, m] @ R.T

    q_idx = torch.tensor(q_idx_list, dtype=torch.long, device=qt.device)
    return (
        qt_out.reshape(nq, dh, -1).contiguous(),
        kt_p.contiguous(),
        vt_p.contiguous(),
        wot_out.reshape(nq, -1, dh).contiguous(),
        b_vt_p,
        kv_idx,
        q_idx,
    )


def align_attention_weights(
    base_attn: nn.Module,
    tgt_attn: nn.Module,
) -> Tuple[nn.Module, bool]:
    """Data-free exact lossless attention head permutation + per-KV-group V/Wo Procrustes alignment.

    Supports both fused-QKV (`Wqkv`, `Wo`) and separate (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
    MHA and GQA attention layers (including Qwen3/Llama-style QK-Norm and V-biases).
    Returns `(aligned_copy, did_align)`.
    """
    # 1. Fused QKV (`Wqkv` + `Wo`, ModernBERT style)
    if (
        isinstance(getattr(base_attn, "Wqkv", None), nn.Linear)
        and isinstance(getattr(base_attn, "Wo", None), nn.Linear)
        and isinstance(getattr(tgt_attn, "Wqkv", None), nn.Linear)
        and isinstance(getattr(tgt_attn, "Wo", None), nn.Linear)
        and base_attn.Wqkv.weight.shape == tgt_attn.Wqkv.weight.shape
        and base_attn.Wo.weight.shape == tgt_attn.Wo.weight.shape
    ):
        d_in = int(tgt_attn.Wo.weight.shape[1])
        hd = _infer_gqa_head_dims(tgt_attn, d_in, d_in)
        if hd is not None and int(tgt_attn.Wqkv.weight.shape[0]) == 3 * d_in:
            nh, _, dh = hd
            wb_qkv = base_attn.Wqkv.weight.detach().float().reshape(3, nh, dh, -1)
            wt_qkv = tgt_attn.Wqkv.weight.detach().float().reshape(3, nh, dh, -1)
            wob = base_attn.Wo.weight.detach().float().reshape(-1, nh, dh).permute(1, 0, 2)
            wot = tgt_attn.Wo.weight.detach().float().reshape(-1, nh, dh).permute(1, 0, 2)
            b_vt = (
                tgt_attn.Wqkv.bias.detach().float().reshape(3, nh, dh)[2]
                if tgt_attn.Wqkv.bias is not None
                else None
            )

            qt_p, kt_p, vt_p, wot_p, b_vt_p, kv_idx, q_idx = _align_gqa_qkv_wo_heads(
                wb_qkv[0], wb_qkv[1], wb_qkv[2], wob,
                wt_qkv[0], wt_qkv[1], wt_qkv[2], wot,
                b_vt=b_vt,
                allow_procrustes=True,
            )
            out = copy.deepcopy(tgt_attn).eval()
            with torch.no_grad():
                merged = torch.stack([qt_p, kt_p, vt_p], dim=0).reshape(3 * nh * dh, -1).contiguous()
                out.Wqkv.weight.copy_(merged.to(device=out.Wqkv.weight.device, dtype=out.Wqkv.weight.dtype))
                if out.Wqkv.bias is not None:
                    b_raw = out.Wqkv.bias.detach().float().reshape(3, nh, dh)
                    b_q = b_raw[0, q_idx]
                    b_k = b_raw[1, kv_idx]
                    b_v = b_vt_p if b_vt_p is not None else b_raw[2, kv_idx]
                    b_merged = torch.stack([b_q, b_k, b_v], dim=0).reshape(3 * nh * dh).contiguous()
                    out.Wqkv.bias.copy_(b_merged.to(device=out.Wqkv.bias.device, dtype=out.Wqkv.bias.dtype))
                wo_new = wot_p.permute(1, 0, 2).reshape(-1, nh * dh).contiguous()
                out.Wo.weight.copy_(wo_new.to(device=out.Wo.weight.device, dtype=out.Wo.weight.dtype))
            return out, True

    # 2. Separate projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) — supports both MHA and GQA!
    if all(
        isinstance(getattr(base_attn, a, None), nn.Linear)
        and isinstance(getattr(tgt_attn, a, None), nn.Linear)
        for a in ("q_proj", "k_proj", "v_proj", "o_proj")
    ):
        bq, bk, bv, bo = base_attn.q_proj, base_attn.k_proj, base_attn.v_proj, base_attn.o_proj
        tq, tk, tv, to = tgt_attn.q_proj, tgt_attn.k_proj, tgt_attn.v_proj, tgt_attn.o_proj
        if (
            bq.weight.shape == tq.weight.shape
            and bk.weight.shape == tk.weight.shape
            and bv.weight.shape == tv.weight.shape
            and bk.weight.shape == bv.weight.shape
            and bo.weight.shape == to.weight.shape
            and bq.weight.shape[0] == bo.weight.shape[1]
        ):
            q_dim = int(tq.weight.shape[0])
            kv_dim = int(tk.weight.shape[0])
            hd = _infer_gqa_head_dims(tgt_attn, q_dim, kv_dim)
            if hd is not None:
                nq, nkv, dh = hd
                qb = bq.weight.detach().float().reshape(nq, dh, -1)
                kb = bk.weight.detach().float().reshape(nkv, dh, -1)
                vb = bv.weight.detach().float().reshape(nkv, dh, -1)
                wob = bo.weight.detach().float().reshape(-1, nq, dh).permute(1, 0, 2)
                qt = tq.weight.detach().float().reshape(nq, dh, -1)
                kt = tk.weight.detach().float().reshape(nkv, dh, -1)
                vt = tv.weight.detach().float().reshape(nkv, dh, -1)
                wot = to.weight.detach().float().reshape(-1, nq, dh).permute(1, 0, 2)
                b_vt = tv.bias.detach().float().reshape(nkv, dh) if tv.bias is not None else None

                qt_p, kt_p, vt_p, wot_p, b_vt_p, kv_idx, q_idx = _align_gqa_qkv_wo_heads(
                    qb, kb, vb, wob, qt, kt, vt, wot, b_vt=b_vt, allow_procrustes=True
                )
                out = copy.deepcopy(tgt_attn).eval()
                with torch.no_grad():
                    out.q_proj.weight.copy_(qt_p.reshape(nq * dh, -1).to(out.q_proj.weight.dtype))
                    out.k_proj.weight.copy_(kt_p.reshape(nkv * dh, -1).to(out.k_proj.weight.dtype))
                    out.v_proj.weight.copy_(vt_p.reshape(nkv * dh, -1).to(out.v_proj.weight.dtype))
                    out.o_proj.weight.copy_(
                        wot_p.permute(1, 0, 2).reshape(-1, nq * dh).contiguous().to(out.o_proj.weight.dtype)
                    )
                    if out.q_proj.bias is not None:
                        out.q_proj.bias.copy_(out.q_proj.bias.data.reshape(nq, dh)[q_idx].reshape(nq * dh).contiguous())
                    if out.k_proj.bias is not None:
                        out.k_proj.bias.copy_(out.k_proj.bias.data.reshape(nkv, dh)[kv_idx].reshape(nkv * dh).contiguous())
                    if out.v_proj.bias is not None and b_vt_p is not None:
                        out.v_proj.bias.copy_(b_vt_p.reshape(nkv * dh).to(out.v_proj.bias.dtype).contiguous())
                    # Permute per-head 2D QK-Norm weights if present (1D shared head_dim norms are already invariant!)
                    for norm_attr, idx_perm in (("q_norm", q_idx), ("k_norm", kv_idx)):
                        nm = getattr(out, norm_attr, None)
                        w_nm = getattr(nm, "weight", None)
                        if isinstance(w_nm, torch.Tensor) and w_nm.ndim == 2 and w_nm.shape[0] == idx_perm.numel():
                            w_nm.copy_(w_nm.data[idx_perm].contiguous())
                return out, True

    return copy.deepcopy(tgt_attn).eval(), False


def align_block_gauge(
    base_block: nn.Module,
    tgt_block: nn.Module,
    *,
    grams: Optional[Mapping[str, torch.Tensor]] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Apply exact lossless gauge alignment to all supported MLP & Attention submodules
    inside `tgt_block` relative to `base_block`.

    When `grams` (`{rel_linear_path: Gram}`) is supplied, MLP neuron matching uses Hessian-
    weighted activation-space cosine similarity while remaining 100% lossless.
    Returns `(aligned_block, info_dict)` where `info_dict` contains `w_cos_before`,
    `w_cos_after`, and `aligned_submodules`.
    """
    w_cos_before = _linear_weight_cosine(base_block, tgt_block)
    aligned = copy.deepcopy(tgt_block).eval()
    aligned_subs: List[str] = []

    def _lookup_mlp_gram(prefix: str) -> Optional[torch.Tensor]:
        if not grams:
            return None
        for act_n, gate_n, _ in _GATED_MLP_TRIPLETS:
            for nm in (act_n, gate_n):
                key = f"{prefix}.{nm}" if prefix else nm
                if key in grams:
                    return grams[key]
        return None

    # Check top-level block itself first
    cand_a, ok_a = align_attention_weights(base_block, aligned)
    if ok_a:
        aligned = cand_a
        aligned_subs.append("<root:attn>")
    else:
        cand_m, ok_m = align_gated_mlp_weights(base_block, aligned, gram_in=_lookup_mlp_gram(""))
        if ok_m:
            aligned = cand_m
            aligned_subs.append("<root:mlp>")

    # Align direct and nested matching children (e.g. `.attn`, `.self_attn`, `.mlp`, `.ffn`)
    base_mods = dict(base_block.named_modules())
    for rel, sub in list(aligned.named_modules()):
        if not rel or rel not in base_mods:
            continue
        b_sub = base_mods[rel]
        new_sub, ok_attn = align_attention_weights(b_sub, sub)
        if ok_attn:
            _set_submodule(aligned, rel, new_sub)
            aligned_subs.append(f"{rel}:attn")
            continue
        new_sub, ok_mlp = align_gated_mlp_weights(b_sub, sub, gram_in=_lookup_mlp_gram(rel))
        if ok_mlp:
            _set_submodule(aligned, rel, new_sub)
            aligned_subs.append(f"{rel}:mlp")

    w_cos_after = _linear_weight_cosine(base_block, aligned)
    return aligned, {
        "w_cos_before": round(w_cos_before, 4),
        "w_cos_after": round(w_cos_after, 4),
        "aligned_submodules": aligned_subs,
    }


def _set_submodule(root: nn.Module, path: str, value: nn.Module) -> None:
    parts = path.split(".")
    parent: Any = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = value
    else:
        setattr(parent, last, value)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur: Any = root
    for p in path.split("."):
        if not p:
            continue
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    return cur


# =========================================================================
# 3. Production Modules (SharedLoopBlock & QuantizedLowRankLinear)
# =========================================================================


def _as_beta_param(val: Union[float, torch.Tensor]) -> nn.Parameter:
    if isinstance(val, torch.Tensor):
        return nn.Parameter(val.detach().float().clone().contiguous())
    return nn.Parameter(torch.tensor(float(val), dtype=torch.float32))


def _fit_channel_beta(
    preds: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    *,
    vector_beta: bool = True,
    ridge_frac: float = 0.02,
) -> Union[float, torch.Tensor]:
    """Closed-form scalar or Empirical-Bayes ridge-shrunk per-channel residual gate `beta`."""
    num_s = 0.0
    den_s = 0.0
    num_v: Optional[torch.Tensor] = None
    den_v: Optional[torch.Tensor] = None
    for p_t, t_t in zip(preds, targets):
        pf = p_t.detach().float()
        tf = t_t.detach().float()
        if pf.shape != tf.shape or pf.numel() == 0:
            continue
        num_s += float((pf * tf).sum().item())
        den_s += float((pf * pf).sum().item())
        if vector_beta and pf.ndim >= 1:
            d = int(pf.shape[-1])
            p2 = pf.reshape(-1, d)
            t2 = tf.reshape(-1, d)
            nv = (p2 * t2).sum(dim=0).double().cpu()
            dv = (p2 * p2).sum(dim=0).double().cpu()
            num_v = nv if num_v is None else (num_v + nv)
            den_v = dv if den_v is None else (den_v + dv)

    beta_s = max(0.0, min(2.0, num_s / max(den_s, 1e-12)))
    if not vector_beta or num_v is None or den_v is None:
        return beta_s
    lam = max(float(ridge_frac) * float(den_v.mean().item()), 1e-12)
    beta_vec = ((num_v + lam * beta_s) / (den_v + lam)).clamp(-0.5, 2.5).float()
    return beta_vec


class SharedLoopBlock(nn.Module):
    """Zero-weight-cost inter-layer loop reuse with target's own norms & learnable residual gates.

    Supports both scalar and per-channel vector `beta_attn`/`beta_mlp`/`beta` gates (2B scalar
    or `2 * d_model` bytes FP16 per branch) and stores `base_block` as a non-registered
    `_shared_base` reference so base weights are never double-counted.
    """

    def __init__(
        self,
        base_block: nn.Module,
        target_block: Optional[nn.Module] = None,
        *,
        beta_attn: Union[float, torch.Tensor] = 1.0,
        beta_mlp: Union[float, torch.Tensor] = 1.0,
        own_norms: bool = True,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_base", base_block)
        src = target_block if target_block is not None else base_block

        # Detect standard 2-branch Pre-LN Transformer block:
        #   - ModernBERT style: (attn_norm, attn, mlp_norm, mlp)
        #   - LLaMA / Qwen3 style: (input_layernorm, self_attn, post_attention_layernorm, mlp)
        self._attn_attr: Optional[str] = None
        self._mlp_attr: Optional[str] = None
        if own_norms and hasattr(base_block, "attn") and hasattr(base_block, "mlp") and hasattr(src, "attn_norm") and hasattr(src, "mlp_norm"):
            self._two_branch = True
            self._attn_attr = "attn"
            self._mlp_attr = "mlp"
            self.attn_norm = copy.deepcopy(src.attn_norm)
            self.mlp_norm = copy.deepcopy(src.mlp_norm)
            self.beta_attn = _as_beta_param(beta_attn)
            self.beta_mlp = _as_beta_param(beta_mlp)
        elif own_norms and hasattr(base_block, "self_attn") and hasattr(base_block, "mlp") and hasattr(src, "input_layernorm") and hasattr(src, "post_attention_layernorm"):
            self._two_branch = True
            self._attn_attr = "self_attn"
            self._mlp_attr = "mlp"
            self.attn_norm = copy.deepcopy(src.input_layernorm)
            self.mlp_norm = copy.deepcopy(src.post_attention_layernorm)
            self.beta_attn = _as_beta_param(beta_attn)
            self.beta_mlp = _as_beta_param(beta_mlp)
        else:
            self._two_branch = False
            self.beta = _as_beta_param(beta_attn)

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_shared_base")

    @property
    def attn(self) -> nn.Module:
        return getattr(self.base, self._attn_attr or "attn")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        base = self.base
        if self._two_branch and self._attn_attr is not None and self._mlp_attr is not None:
            x = args[0]
            attn_mod = getattr(base, self._attn_attr)
            mlp_mod = getattr(base, self._mlp_attr)
            a_raw = attn_mod(self.attn_norm(x), *args[1:], **kwargs)
            if isinstance(a_raw, tuple):
                a_out, extra = a_raw[0], a_raw[1:]
            else:
                a_out, extra = a_raw, None
            x = x + self.beta_attn.to(device=x.device, dtype=x.dtype) * a_out
            m_out = mlp_mod(self.mlp_norm(x))
            x = x + self.beta_mlp.to(device=x.device, dtype=x.dtype) * m_out
            return (x, *extra) if extra is not None else x
        x = args[0]
        y = base(*args, **kwargs)
        if isinstance(y, tuple) and len(y) > 0 and isinstance(y[0], torch.Tensor) and y[0].shape == x.shape:
            y0 = x + self.beta.to(device=x.device, dtype=x.dtype) * (y[0] - x)
            return (y0, *y[1:])
        if isinstance(y, torch.Tensor) and isinstance(x, torch.Tensor) and y.shape == x.shape:
            return x + self.beta.to(device=x.device, dtype=x.dtype) * (y - x)
        return y

    def physical_bytes(self) -> int:
        if self._two_branch:
            b = (int(self.beta_attn.numel()) + int(self.beta_mlp.numel())) * 2
            for p in list(self.attn_norm.parameters()) + list(self.mlp_norm.parameters()):
                b += int(p.numel()) * 2
            return b
        return int(self.beta.numel()) * 2


class SharedLoopSubBlock(nn.Module):
    """Zero-weight-cost sub-block loop reuse (e.g. `.mlp` shared across adjacent layers).

    Supports both scalar and per-channel vector `beta` gain (`2B` scalar or `2 * d_out` FP16 bytes)
    while referencing the shared base without double-counting parameters.
    """

    def __init__(self, base_sub: nn.Module, *, beta: Union[float, torch.Tensor] = 1.0) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_base", base_sub)
        self.beta = _as_beta_param(beta)

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_shared_base")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.base(*args, **kwargs)
        if isinstance(out, torch.Tensor):
            return out * self.beta.to(device=out.device, dtype=out.dtype)
        return out

    def physical_bytes(self) -> int:
        return int(self.beta.numel()) * 2


def _collect_base_linears(base_mod: nn.Module) -> Dict[str, nn.Module]:
    """Collect linear-like submodules under `base_mod`, transparently resolving `SharedLoopSubBlock`."""
    out: Dict[str, nn.Module] = {}

    def _walk(mod: nn.Module, prefix: str) -> None:
        if isinstance(mod, SharedLoopSubBlock):
            _walk(mod.base, prefix)
            return
        if isinstance(mod, SharedLoopBlock):
            _walk(mod.base, prefix)
            return
        if prefix and (isinstance(mod, nn.Linear) or hasattr(mod, "dequantize_weight")):
            out[prefix] = mod
            return
        for cname, child in mod.named_children():
            cpath = f"{prefix}.{cname}" if prefix else cname
            _walk(child, cpath)

    _walk(base_mod, "")
    return out


def _dequantize_linear_weight(mod: nn.Module, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if hasattr(mod, "dequantize_weight"):
        return mod.dequantize_weight(dtype=dtype).detach()
    if isinstance(mod, nn.Linear):
        return mod.weight.detach().to(dtype=dtype)
    raise TypeError(f"Cannot extract weight matrix from module of type {type(mod).__name__}")


def _pack_int4_rowwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack symmetric signed INT4 (`[-7, 7]` stored as `q + 8` in low/high nibbles) into `uint8`."""
    wf = w.detach().float()
    rows, cols = int(wf.shape[0]), int(wf.shape[1])
    amax = wf.abs().amax(dim=1).clamp_min(1e-12)
    scale = amax / 7.0
    q = torch.clamp(torch.round(wf / scale[:, None]), -7, 7).to(torch.int16) + 8  # [1, 15]
    if cols & 1:
        q = F.pad(q, (0, 1), value=8)
    lo = q[:, 0::2] & 0x0F
    hi = (q[:, 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch.uint8).contiguous()
    return packed, scale


def _unpack_int4_rowwise(packed: torch.Tensor, cols: int, dtype: torch.dtype) -> torch.Tensor:
    """Unpack nibble-packed `uint8 [rows, (cols+1)//2]` back to signed `[-7, 7]` tensor `[rows, cols]`."""
    p = packed.to(torch.int16)
    lo = (p & 0x0F) - 8
    hi = ((p >> 4) & 0x0F) - 8
    unpacked = torch.stack((lo, hi), dim=2).reshape(int(packed.shape[0]), -1)[:, :cols]
    return unpacked.to(dtype)


def _call_base_linear_nobias(base: nn.Module, x: torch.Tensor) -> torch.Tensor:
    y = base(x)
    b = getattr(base, "bias", None)
    if b is not None:
        y = y - b.to(device=y.device, dtype=y.dtype)
    return y


class DiagonalAdaptedLoopLinear(nn.Module):
    """Ultra-compact double-sided diagonal (IA3-style) shared-base loop linear (~0.005–0.01 bpw).

    Computes `y = base(x * s_in) * s_out + sum_k extra_bases[k](x) * extra_alphas[k] + bias`,
    equivalent to `W_eff = diag(s_out) @ W_base @ diag(s_in) + sum_k diag(alpha_k) @ W_extra_k`.
    All shared base modules are stored as non-registered attributes (0 duplicate weight bytes),
    and `s_in`, `s_out`, `extra_alphas`, `bias` remain trainable during `kiri.polish_model`.
    """

    def __init__(
        self,
        base: nn.Module,
        s_in: torch.Tensor,
        s_out: torch.Tensor,
        *,
        extra_bases: Optional[Sequence[nn.Module]] = None,
        extra_alphas: Optional[Sequence[torch.Tensor]] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_shared_base", base)
        self.s_in = nn.Parameter(s_in.detach().float().reshape(-1).contiguous())
        self.s_out = nn.Parameter(s_out.detach().float().reshape(-1).contiguous())
        self.in_features = int(self.s_in.numel())
        self.out_features = int(self.s_out.numel())

        eb_tuple = tuple(extra_bases) if extra_bases else ()
        object.__setattr__(self, "_shared_extra_bases", eb_tuple)
        if eb_tuple:
            if extra_alphas is not None and len(extra_alphas) == len(eb_tuple):
                ea = torch.stack([a.detach().float().reshape(self.out_features) for a in extra_alphas], dim=0)
            else:
                ea = torch.zeros((len(eb_tuple), self.out_features), dtype=torch.float32)
            self.extra_alphas = nn.Parameter(ea.contiguous())
        else:
            self.register_parameter("extra_alphas", None)

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float().clone())
        else:
            self.register_parameter("bias", None)

    @property
    def base(self) -> nn.Module:
        return object.__getattribute__(self, "_shared_base")

    @property
    def extra_bases(self) -> Tuple[nn.Module, ...]:
        return object.__getattribute__(self, "_shared_extra_bases")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        y = _call_base_linear_nobias(self.base, x * self.s_in.to(device=x.device, dtype=dt)) * self.s_out.to(device=x.device, dtype=dt)
        eb = self.extra_bases
        if eb and self.extra_alphas is not None:
            for k, b_extra in enumerate(eb):
                y = y + _call_base_linear_nobias(b_extra, x) * self.extra_alphas[k].to(device=x.device, dtype=dt)
        if self.bias is not None:
            y = y + self.bias.to(device=x.device, dtype=dt)
        return y

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = dtype or torch.float32
        wb = _dequantize_linear_weight(self.base, dtype=dt)
        dev = wb.device
        w = wb * self.s_out.to(device=dev, dtype=dt)[:, None] * self.s_in.to(device=dev, dtype=dt)[None, :]
        eb = self.extra_bases
        if eb and self.extra_alphas is not None:
            for k, b_extra in enumerate(eb):
                w = w + _dequantize_linear_weight(b_extra, dtype=dt).to(device=dev) * self.extra_alphas[k].to(device=dev, dtype=dt)[:, None]
        return w

    def physical_bytes(self) -> int:
        b = (int(self.s_in.numel()) + int(self.s_out.numel())) * 2
        if self.extra_alphas is not None:
            b += int(self.extra_alphas.numel()) * 2
        if self.bias is not None:
            b += int(self.bias.numel()) * 2
        return b


class QuantizedLowRankLinear(nn.Module):
    """Frozen INT8 or packed-INT4 low-rank linear (`U_q @ V_q`) with optional single or
    multi-base shared-weight anchors (`alpha * base(x) + sum_k extra_alphas[k] * extra_bases[k](x)`).

    - `u_codes`, `v_codes` are stored as frozen `int8` (`bits=8`) or nibble-packed `uint8` (`bits=4`) buffers.
    - `u_scale`, `v_scale`, optional `alpha`, optional `extra_alphas`, and optional `bias` are
      compact trainable parameters compatible with `kiri.polish_model`.
    - Shared bases are stored as non-registered attributes (0 incremental storage bytes).
    """

    def __init__(
        self,
        u_codes: torch.Tensor,
        u_scale: torch.Tensor,
        v_codes: torch.Tensor,
        v_scale: torch.Tensor,
        *,
        bits: int = 8,
        rank: Optional[int] = None,
        in_features: Optional[int] = None,
        base: Optional[nn.Module] = None,
        alpha: Optional[torch.Tensor] = None,
        extra_bases: Optional[Sequence[nn.Module]] = None,
        extra_alphas: Optional[Sequence[torch.Tensor]] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"QuantizedLowRankLinear supports bits=4 or bits=8, got {bits}")
        self.bits = int(bits)
        code_dt = torch.uint8 if self.bits == 4 else torch.int8
        self.register_buffer("u_codes", u_codes.to(code_dt).contiguous())
        self.register_buffer("v_codes", v_codes.to(code_dt).contiguous())
        self.u_scale = nn.Parameter(u_scale.detach().float().contiguous())
        self.v_scale = nn.Parameter(v_scale.detach().float().contiguous())
        self.out_features = int(u_codes.shape[0])
        self.rank = int(rank) if rank is not None else int(v_codes.shape[0])
        self.in_features = int(in_features) if in_features is not None else (
            int(v_codes.shape[1]) * 2 if self.bits == 4 else int(v_codes.shape[1])
        )

        if base is not None:
            object.__setattr__(self, "_shared_base", base)
            a_vec = alpha if alpha is not None else torch.ones(self.out_features, dtype=torch.float32)
            self.alpha = nn.Parameter(a_vec.detach().float().reshape(self.out_features).contiguous())
        else:
            object.__setattr__(self, "_shared_base", None)
            self.register_parameter("alpha", None)

        eb_tuple = tuple(extra_bases) if extra_bases else ()
        object.__setattr__(self, "_shared_extra_bases", eb_tuple)
        if eb_tuple:
            if extra_alphas is not None and len(extra_alphas) == len(eb_tuple):
                ea = torch.stack([a.detach().float().reshape(self.out_features) for a in extra_alphas], dim=0)
            else:
                ea = torch.zeros((len(eb_tuple), self.out_features), dtype=torch.float32)
            self.extra_alphas = nn.Parameter(ea.contiguous())
        else:
            self.register_parameter("extra_alphas", None)

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float().clone())
        else:
            self.register_parameter("bias", None)

        self._polish_active: bool = False
        self._qat_u: Optional[nn.Parameter] = None
        self._qat_v: Optional[nn.Parameter] = None

    @property
    def base(self) -> Optional[nn.Module]:
        return object.__getattribute__(self, "_shared_base")

    @property
    def extra_bases(self) -> Tuple[nn.Module, ...]:
        return object.__getattribute__(self, "_shared_extra_bases")

    def _dequant_uv(self, dt: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.bits == 4:
            u_raw = _unpack_int4_rowwise(self.u_codes, self.rank, dt)
            v_raw = _unpack_int4_rowwise(self.v_codes, self.in_features, dt)
        else:
            u_raw = self.u_codes.to(dt)
            v_raw = self.v_codes.to(dt)
        return u_raw * self.u_scale.to(dt)[:, None], v_raw * self.v_scale.to(dt)[:, None]

    def enter_coeff_polish_mode(self) -> None:
        """Enable zero-jump per-row symmetric INT4/INT8 QAT-STE on low-rank factors `(U, V)`."""
        if self._polish_active:
            return
        u_init, v_init = self._dequant_uv(torch.float32)
        self._qat_u = nn.Parameter(u_init.detach().contiguous())
        self._qat_v = nn.Parameter(v_init.detach().contiguous())
        self._polish_active = True

    def exit_coeff_polish_mode(self) -> None:
        """Repack polished `(U, V)` factors back into physical INT4/INT8 buffers and scales."""
        if not self._polish_active:
            return
        with torch.no_grad():
            if self._qat_u is not None:
                if self.bits == 4:
                    u_q, u_s = _pack_int4_rowwise(self._qat_u)
                else:
                    u_q, u_s = _quantize_int8_rowwise(self._qat_u)
                self.u_codes.copy_(u_q.to(device=self.u_codes.device))
                self.u_scale.copy_(u_s.to(device=self.u_scale.device, dtype=self.u_scale.dtype))
            if self._qat_v is not None:
                if self.bits == 4:
                    v_q, v_s = _pack_int4_rowwise(self._qat_v)
                else:
                    v_q, v_s = _quantize_int8_rowwise(self._qat_v)
                self.v_codes.copy_(v_q.to(device=self.v_codes.device))
                self.v_scale.copy_(v_s.to(device=self.v_scale.device, dtype=self.v_scale.dtype))
        self._qat_u = None
        self._qat_v = None
        self._polish_active = False

    @staticmethod
    def _ste_row_quant(w: torch.Tensor, bits: int) -> torch.Tensor:
        qmax = 7.0 if bits == 4 else 127.0
        s = (w.detach().abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
        q = torch.round(w / s).clamp(-qmax, qmax)
        return w + (q * s - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        if self._polish_active and self._qat_u is not None and self._qat_v is not None:
            v_w = self._ste_row_quant(self._qat_v, self.bits).to(dt)
            u_w = self._ste_row_quant(self._qat_u, self.bits).to(dt)
        else:
            u_w, v_w = self._dequant_uv(dt)
        h = F.linear(x, v_w)
        y = F.linear(h, u_w, self.bias.to(dt) if self.bias is not None else None)
        base = self.base
        if base is not None and self.alpha is not None:
            y = y + _call_base_linear_nobias(base, x) * self.alpha.to(dt)
        eb = self.extra_bases
        if eb and self.extra_alphas is not None:
            for k, b_extra in enumerate(eb):
                y = y + _call_base_linear_nobias(b_extra, x) * self.extra_alphas[k].to(dt)
        return y

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = dtype or torch.float32
        u_w, v_w = self._dequant_uv(dt)
        w = u_w @ v_w
        base = self.base
        if base is not None and self.alpha is not None:
            w = w + _dequantize_linear_weight(base, dtype=dt).to(device=w.device) * self.alpha.to(device=w.device, dtype=dt)[:, None]
        eb = self.extra_bases
        if eb and self.extra_alphas is not None:
            for k, b_extra in enumerate(eb):
                w = w + _dequantize_linear_weight(b_extra, dtype=dt).to(device=w.device) * self.extra_alphas[k].to(device=w.device, dtype=dt)[:, None]
        return w

    def physical_bytes(self) -> int:
        b = int(self.u_codes.numel()) + int(self.v_codes.numel())
        b += (int(self.u_scale.numel()) + int(self.v_scale.numel())) * 2
        if self.alpha is not None:
            b += int(self.alpha.numel()) * 2
        if self.extra_alphas is not None:
            b += int(self.extra_alphas.numel()) * 2
        if self.bias is not None:
            b += int(self.bias.numel()) * 2
        return b


# =========================================================================
# 4. Linear Reconstruction & Byte Accounting Helpers
# =========================================================================


def _fit_optimal_row_alpha(
    w_tgt: torch.Tensor,
    w_base: torch.Tensor,
    gram: Optional[torch.Tensor],
) -> torch.Tensor:
    wt = w_tgt.detach().double()
    wb = w_base.detach().double()
    if gram is not None:
        g = gram.detach().double()
        wbg = wb @ g
        num = (wt * wbg).sum(dim=1)
        den = (wb * wbg).sum(dim=1)
    else:
        num = (wt * wb).sum(dim=1)
        den = (wb * wb).sum(dim=1)
    alpha = torch.where(den > 1e-12, num / (den + 1e-12), torch.zeros_like(num))
    return alpha.float()


def _fit_optimal_multi_base_alphas(
    w_tgt: torch.Tensor,
    w_bases: Sequence[torch.Tensor],
    gram: Optional[torch.Tensor],
    *,
    ridge_rel: float = 1e-3,
) -> List[torch.Tensor]:
    """Closed-form per-row optimal linear combination `sum_k alpha_k[r] * w_bases[k][r]` under `gram`."""
    n_b = len(w_bases)
    if n_b == 0:
        return []
    if n_b == 1:
        return [_fit_optimal_row_alpha(w_tgt, w_bases[0], gram)]
    wt = w_tgt.detach().double()
    dev = wt.device
    out_f = int(wt.shape[0])
    wbs = [wb.detach().to(device=dev, dtype=torch.float64) for wb in w_bases]
    if gram is not None:
        g = gram.detach().to(device=dev, dtype=torch.float64)
        wbg = [wb @ g for wb in wbs]
    else:
        wbg = wbs

    # Build batched [out_f, n_b, n_b] SPD Gram matrix & [out_f, n_b] RHS
    A = torch.zeros((out_f, n_b, n_b), dtype=torch.float64, device=dev)
    rhs = torch.zeros((out_f, n_b), dtype=torch.float64, device=dev)
    for i in range(n_b):
        rhs[:, i] = (wt * wbg[i]).sum(dim=1)
        for j in range(i, n_b):
            val = (wbs[i] * wbg[j]).sum(dim=1)
            A[:, i, j] = val
            if i != j:
                A[:, j, i] = val

    diag_mean = torch.diagonal(A, dim1=-2, dim2=-1).clamp_min(0.0).mean(dim=-1).clamp_min(1e-12)
    eye = torch.eye(n_b, dtype=torch.float64, device=dev).unsqueeze(0)
    A_reg = A + (ridge_rel * diag_mean)[:, None, None] * eye
    sol = torch.linalg.solve(A_reg, rhs.unsqueeze(-1)).squeeze(-1).clamp(-4.0, 4.0)
    return [sol[:, i].float() for i in range(n_b)]


def _fit_diagonal_adapter(
    w_tgt: torch.Tensor,
    base_mod: nn.Module,
    w_base: torch.Tensor,
    gram: Optional[torch.Tensor],
    *,
    extra_base_mods: Optional[Sequence[nn.Module]] = None,
    extra_base_weights: Optional[Sequence[torch.Tensor]] = None,
    bias: Optional[torch.Tensor] = None,
    n_iters: int = 3,
    ridge_rel: float = 1e-2,
) -> DiagonalAdaptedLoopLinear:
    """Closed-form Hessian-weighted Alternating Least Squares for `diag(s_out) @ W_base @ diag(s_in)`."""
    dev = w_tgt.device
    solve_dt = torch.float64 if dev.type != "mps" else torch.float32
    wt = w_tgt.detach().to(device=dev, dtype=solve_dt)
    wb = w_base.detach().to(device=dev, dtype=solve_dt)
    out_f, in_f = int(wt.shape[0]), int(wt.shape[1])

    eb_mods = list(extra_base_mods or ())
    eb_ws = [w.detach().to(device=dev, dtype=solve_dt) for w in (extra_base_weights or ())]
    if gram is not None:
        g = gram.detach().to(device=dev, dtype=solve_dt)
        g = 0.5 * (g + g.T)
    else:
        g = torch.eye(in_f, dtype=solve_dt, device=dev)

    extra_alphas: Optional[List[torch.Tensor]] = None
    wt_rem = wt
    if eb_mods and len(eb_ws) == len(eb_mods):
        all_a = _fit_optimal_multi_base_alphas(wt, [wb, *eb_ws], g, ridge_rel=1e-3)
        s_out = all_a[0].to(device=dev, dtype=solve_dt)
        extra_alphas = all_a[1:]
        for ea, ebw in zip(extra_alphas, eb_ws):
            wt_rem = wt_rem - ebw * ea.to(device=dev, dtype=solve_dt)[:, None]
    else:
        s_out = _fit_optimal_row_alpha(wt, wb, g).to(device=dev, dtype=solve_dt)

    s_in = torch.ones(in_f, dtype=solve_dt, device=dev)
    wt_g = wt_rem @ g
    eye_k = torch.eye(in_f, dtype=solve_dt, device=dev)
    ones_k = torch.ones(in_f, dtype=solve_dt, device=dev)

    for _ in range(max(1, int(n_iters))):
        # 1. Exact column-scale solve: ((M^T M) * G + lam I) s_in = diag(M^T (W_t G)) + lam * 1
        m_mat = wb * s_out[:, None]
        mtm = m_mat.T @ m_mat
        A_in = mtm * g
        rhs_in = (m_mat * wt_g).sum(dim=0)
        mean_a = max(float(torch.diagonal(A_in).clamp_min(0.0).mean().item()), 1e-12)
        lam_in = max(ridge_rel * mean_a, 1e-8)
        s_in = torch.linalg.solve(A_in + lam_in * eye_k, rhs_in + lam_in * ones_k).clamp(-3.0, 3.0)

        # 2. Exact row-scale solve given s_in
        wb_s = wb * s_in[None, :]
        wbs_g = wb_s @ g
        num = (wt_rem * wbs_g).sum(dim=1)
        den = (wb_s * wbs_g).sum(dim=1)
        mean_d = max(float(den.clamp_min(0.0).mean().item()), 1e-12)
        lam_out = max(ridge_rel * 0.1 * mean_d, 1e-10)
        s_out = (num / (den + lam_out)).clamp(-4.0, 4.0)

    return DiagonalAdaptedLoopLinear(
        base_mod,
        s_in.float(),
        s_out.float(),
        extra_bases=eb_mods or None,
        extra_alphas=extra_alphas,
        bias=bias,
    ).to(dev)


def _quantize_int8_rowwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    wf = w.detach().float()
    amax = wf.abs().amax(dim=1).clamp_min(1e-12)
    scale = amax / 127.0
    codes = torch.clamp(torch.round(wf / scale[:, None]), -127, 127).to(torch.int8)
    return codes, scale


def _fit_lrq_multi_ranks(
    w_tgt: torch.Tensor,
    ranks: Sequence[int],
    gram: Optional[torch.Tensor],
    *,
    bits_list: Sequence[int] = (8,),
    base_mod: Optional[nn.Module] = None,
    base_weight: Optional[torch.Tensor] = None,
    extra_base_mods: Optional[Sequence[nn.Module]] = None,
    extra_base_weights: Optional[Sequence[torch.Tensor]] = None,
    bias: Optional[torch.Tensor] = None,
) -> Dict[Any, QuantizedLowRankLinear]:
    """Compute ONE shared DW-C-SVD up to `max(ranks)` and quantize all requested `(rank, bits)`.

    When `bits_list == (8,)` (default), returns `{rank: QuantizedLowRankLinear}` for backwards
    compatibility. When multiple bit-widths or `4` are requested via `bits_list`, returns
    `{(rank, bits): QuantizedLowRankLinear}` if `len(bits_list) > 1` else `{rank: ...}`.
    """
    out_f, in_f = int(w_tgt.shape[0]), int(w_tgt.shape[1])
    dev = w_tgt.device
    w_dev = w_tgt.detach().float()
    g_dev = gram.detach().to(device=dev) if gram is not None else None
    eb_mods = list(extra_base_mods or ())
    eb_ws = [w.detach().to(device=dev, dtype=torch.float32) for w in (extra_base_weights or ())]
    extra_alphas: Optional[List[torch.Tensor]] = None

    if base_mod is not None and base_weight is not None:
        wb_dev = base_weight.detach().to(device=dev, dtype=torch.float32)
        if eb_mods and len(eb_ws) == len(eb_mods):
            alphas_all = _fit_optimal_multi_base_alphas(w_dev, [wb_dev, *eb_ws], g_dev)
            alpha = alphas_all[0]
            extra_alphas = alphas_all[1:]
            residual = w_dev - wb_dev * alpha[:, None]
            for ea, ebw in zip(extra_alphas, eb_ws):
                residual = residual - ebw * ea[:, None]
        else:
            alpha = _fit_optimal_row_alpha(w_dev, wb_dev, g_dev)
            residual = w_dev - wb_dev * alpha[:, None]
    else:
        alpha = None
        residual = w_dev

    max_r = min(max(int(r) for r in ranks), out_f, in_f)
    svd_dt = torch.float32 if dev.type in ("cuda", "mps") else torch.float64
    if g_dev is not None:
        svd_res = dw_causal_svd(residual.to(svd_dt), g_dev.to(svd_dt), max_r)
        u_full = svd_res.weight_b.float()
        v_full = svd_res.weight_a.float()
    else:
        U, S, Vh = torch.linalg.svd(residual.to(svd_dt), full_matrices=False)
        s_sq = torch.sqrt(S[:max_r].clamp_min(0.0))
        u_full = (U[:, :max_r] * s_sq[None, :]).float()
        v_full = (s_sq[:, None] * Vh[:max_r, :]).float()

    multi_bits = len(bits_list) > 1
    out: Dict[Any, QuantizedLowRankLinear] = {}
    for r in ranks:
        re = min(int(r), max_r)
        for b_val in bits_list:
            b_i = int(b_val)
            if b_i == 4:
                u_q, u_s = _pack_int4_rowwise(u_full[:, :re])
                v_q, v_s = _pack_int4_rowwise(v_full[:re, :])
            else:
                u_q, u_s = _quantize_int8_rowwise(u_full[:, :re])
                v_q, v_s = _quantize_int8_rowwise(v_full[:re, :])
            mod = QuantizedLowRankLinear(
                u_q, u_s, v_q, v_s,
                bits=b_i, rank=re, in_features=in_f,
                base=base_mod, alpha=alpha,
                extra_bases=eb_mods or None,
                extra_alphas=extra_alphas,
                bias=bias,
            ).to(dev)
            key = (int(r), b_i) if multi_bits else int(r)
            out[key] = mod
    return out


def _fit_trellis_fused_siblings(
    orig_lins: Sequence[nn.Linear],
    w_stars: Sequence[torch.Tensor],
    L_hat: Optional[torch.Tensor],
    g_hat: Optional[torch.Tensor],
    bits_mode: str,
    *,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    scale_refit_sweeps: int = 2,
) -> List[TrellisVQLinear]:
    """Batch-encode multiple sibling linears sharing `(L_hat, g_hat)` in ONE fused GPU/CPU
    Col-Trellis OBQ call (100% bit-exact with separate encoding when all `out_features % tile_n == 0`)."""
    dev = orig_lins[0].weight.device
    spec = make_trellis_spec(
        bits_mode,
        group_size=group_size,
        scale_quant=scale_quant,
        L=trellis_L,
        codebook_mode=trellis_codebook,
        tile_n=trellis_tile_n,
    )
    can_fuse = (
        len(orig_lins) >= 2
        and float(getattr(spec, "sparse_outlier_frac", 0.0)) <= 0.0
        and all(int(m.out_features) % spec.tile_n == 0 for m in orig_lins)
        and len({int(m.in_features) for m in orig_lins}) == 1
    )
    if not can_fuse:
        return [
            _fit_trellis_from_wstar(
                m, ws, L_hat, g_hat, bits_mode,
                group_size=group_size, scale_quant=scale_quant,
                trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                trellis_tile_n=trellis_tile_n, scale_refit_sweeps=scale_refit_sweeps,
            )
            for m, ws in zip(orig_lins, w_stars)
        ]

    K = int(orig_lins[0].in_features)
    w_cat = torch.cat(
        [ws.to(device=dev, dtype=orig_lins[0].weight.dtype) for ws in w_stars], dim=0
    ).contiguous()
    res = encode_trellis_vq_obq(
        w_cat,
        spec,
        L_gram=L_hat.to(device=dev, dtype=torch.float64) if L_hat is not None else None,
        gram_raw=g_hat.to(device=dev, dtype=torch.float64) if g_hat is not None else None,
        scale_refit_sweeps=scale_refit_sweeps,
        rtn_guard=False,
        compute_weight_hat=False,
    )

    tile_steps = (spec.tile_n + 1) // 2
    tb_full = ((spec.L - spec.k_bits) + tile_steps * spec.k_bits + 7) // 8
    pad4 = torch.zeros(4, dtype=torch.uint8, device=res.codes_packed.device)

    out_mods: List[TrellisVQLinear] = []
    row_off = 0
    byte_off = 0
    for m in orig_lins:
        n_i = int(m.out_features)
        n_tiles_i = n_i // spec.tile_n
        byte_len_i = n_tiles_i * K * tb_full
        codes_i = torch.cat([res.codes_packed[byte_off : byte_off + byte_len_i], pad4], dim=0).contiguous()
        scales_i = res.scales[row_off : row_off + n_i].contiguous()
        sr_i = res.scale_row[row_off : row_off + n_i].contiguous() if res.scale_row is not None else None
        out_mods.append(
            TrellisVQLinear(
                in_features=K,
                out_features=n_i,
                spec=spec,
                codes_packed=codes_i,
                scales=scales_i,
                scale_row=sr_i,
                bias=m.bias.data if m.bias is not None else None,
            ).to(m.weight.device)
        )
        row_off += n_i
        byte_off += byte_len_i
    return out_mods


def _fit_trellis_from_wstar(
    orig_lin: nn.Linear,
    w_star: torch.Tensor,
    L_hat: Optional[torch.Tensor],
    g_hat: Optional[torch.Tensor],
    bits_mode: str,
    *,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    scale_refit_sweeps: int = 2,
) -> TrellisVQLinear:
    dev = orig_lin.weight.device
    spec = make_trellis_spec(
        bits_mode,
        group_size=group_size,
        scale_quant=scale_quant,
        L=trellis_L,
        codebook_mode=trellis_codebook,
        tile_n=trellis_tile_n,
    )
    t_mod, _ = TrellisVQLinear.from_linear(
        orig_lin,
        spec,
        weight_override=w_star.to(device=dev, dtype=orig_lin.weight.dtype),
        L_gram=L_hat.to(device=dev, dtype=torch.float64) if L_hat is not None else None,
        gram_raw=g_hat.to(device=dev, dtype=torch.float64) if g_hat is not None else None,
        scale_refit_sweeps=scale_refit_sweeps,
        rtn_guard=False,
        compute_weight_hat=False,
    )
    return t_mod.to(dev)


def _make_cross_residual_linear(base_mod: nn.Module, delta_mod: nn.Module, alpha: torch.Tensor) -> nn.Module:
    try:
        import kiri_runtime

        cls = getattr(kiri_runtime, "CrossResidualLinear", None)
        if cls is not None:
            return cls(base_mod, delta_mod, alpha)
    except Exception:
        pass

    # Pure-PyTorch fallback with identical non-registered `_shared_base` semantics
    class _FallbackCrossResidualLinear(nn.Module):
        def __init__(self, base: nn.Module, delta: nn.Module, a: torch.Tensor) -> None:
            super().__init__()
            object.__setattr__(self, "_shared_base", base)
            self.delta = delta
            self.alpha = nn.Parameter(a.detach().float().reshape(-1).contiguous())

        @property
        def base(self) -> nn.Module:
            return object.__getattribute__(self, "_shared_base")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b_out = self.base(x)
            return b_out * self.alpha.to(device=b_out.device, dtype=b_out.dtype) + self.delta(x)

        def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
            dt = dtype or torch.float32
            dev = self.alpha.device
            return (
                _dequantize_linear_weight(self.base, dtype=dt).to(device=dev) * self.alpha.to(device=dev, dtype=dt)[:, None]
                + _dequantize_linear_weight(self.delta, dtype=dt).to(device=dev)
            )

    return _FallbackCrossResidualLinear(base_mod, delta_mod, alpha)


def _fit_cross_residual_trellis_wstar(
    orig_lin: nn.Linear,
    w_star: torch.Tensor,
    base_mod: nn.Module,
    L_hat: Optional[torch.Tensor],
    g_hat: Optional[torch.Tensor],
    *,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    scale_refit_sweeps: int = 2,
) -> nn.Module:
    dev = orig_lin.weight.device
    w_t = w_star.detach().to(device=dev, dtype=torch.float32)
    w_b = _dequantize_linear_weight(base_mod, dtype=torch.float32).to(device=dev)
    g_dev = g_hat.detach().to(device=dev) if g_hat is not None else None
    alpha = _fit_optimal_row_alpha(w_t, w_b, g_dev)
    residual = w_t - w_b * alpha[:, None]
    delta_mod = _fit_trellis_from_wstar(
        orig_lin,
        residual,
        L_hat,
        g_hat,
        "1bit",
        group_size=group_size,
        scale_quant=scale_quant,
        trellis_L=trellis_L,
        trellis_codebook=trellis_codebook,
        trellis_tile_n=trellis_tile_n,
        scale_refit_sweeps=scale_refit_sweeps,
    )
    return _make_cross_residual_linear(base_mod, delta_mod, alpha).to(dev)


def _linear_lrq_bytes(
    out_f: int,
    in_f: int,
    rank: int,
    *,
    bits: int = 8,
    has_base: bool,
    n_extra_bases: int = 0,
    has_bias: bool = False,
) -> int:
    r = min(rank, out_f, in_f)
    if bits == 4:
        b = out_f * ((r + 1) // 2) + r * ((in_f + 1) // 2) + (out_f + r) * 2
    else:
        b = (out_f * r + r * in_f) * 1 + (out_f + r) * 2
    if has_base:
        b += out_f * 2
    if n_extra_bases > 0:
        b += n_extra_bases * out_f * 2
    if has_bias:
        b += out_f * 2
    return b


def _linear_ia3_bytes(out_f: int, in_f: int, *, n_extra_bases: int = 0, has_bias: bool = False) -> int:
    b = (in_f + out_f) * 2
    if n_extra_bases > 0:
        b += n_extra_bases * out_f * 2
    if has_bias:
        b += out_f * 2
    return b


def _parse_lrq_mode(mode: str) -> Optional[Tuple[str, int, int]]:
    """Parse `(scope, bits, rank)` from e.g. `loop_lrq4_r32`, `sub_loop_lrq_r16`, `pure_lrq4_r64`."""
    for prefix, scope in (
        ("sub_loop_lrq4_r", "sub_loop"),
        ("sub_loop_lrq_r", "sub_loop"),
        ("loop_lrq4_r", "loop"),
        ("loop_lrq_r", "loop"),
        ("pure_lrq4_r", "pure"),
        ("pure_lrq_r", "pure"),
    ):
        if mode.startswith(prefix):
            bits = 4 if "lrq4_r" in prefix else 8
            return scope, bits, int(mode[len(prefix) :])
    return None


def _infer_block_hidden_dim(block: nn.Module) -> int:
    for m in block.modules():
        if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
            w = getattr(m, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 1 and w.numel() > 0:
                return int(w.numel())
    for m in block.modules():
        if isinstance(m, nn.Linear):
            return int(m.in_features)
    return 1


def block_mode_bytes(
    block: nn.Module,
    mode: str,
    *,
    sub_name: Optional[str] = None,
    vector_beta: bool = True,
    n_extra_bases: int = 0,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    min_in_features: int = 16,
) -> int:
    """Exact incremental physical storage bytes for `block` under hybrid loop/LRQ/IA3/Trellis `mode`."""
    norm_b = sum(
        int(p.numel()) * 2
        for m in block.modules()
        if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm))
        for p in m.parameters()
    )
    d_hid = _infer_block_hidden_dim(block) if vector_beta else 1
    if mode == "loop_exact":
        has_two = (
            (hasattr(block, "attn") and hasattr(block, "mlp") and hasattr(block, "attn_norm") and hasattr(block, "mlp_norm"))
            or (hasattr(block, "self_attn") and hasattr(block, "mlp") and hasattr(block, "input_layernorm") and hasattr(block, "post_attention_layernorm"))
        )
        return norm_b + (4 * d_hid if has_two else 2 * d_hid)
    if mode == "keep":
        return sum(int(p.numel()) * int(p.element_size()) for p in block.parameters())

    is_sub = mode.startswith("sub_loop_")
    sub_prefix = f"{sub_name}." if sub_name else None
    b = norm_b + (2 * d_hid if mode == "sub_loop_exact" else 0)
    sp_1bit = make_trellis_spec(
        "1bit",
        group_size=group_size,
        scale_quant=scale_quant,
        L=trellis_L,
        codebook_mode=trellis_codebook,
        tile_n=trellis_tile_n,
    )
    parsed_lrq = _parse_lrq_mode(mode)

    for rel, lin in block.named_modules():
        if not isinstance(lin, nn.Linear):
            continue
        out_f, in_f = int(lin.out_features), int(lin.in_features)
        if in_f < min_in_features:
            b += int(lin.weight.numel()) * 2 + (out_f * 2 if lin.bias is not None else 0)
            continue
        has_bias = lin.bias is not None

        if is_sub:
            in_sub = sub_name is not None and (rel == sub_name or (sub_prefix is not None and rel.startswith(sub_prefix)))
            if not in_sub:
                b += trellis_vq_bytes(out_f, in_f, sp_1bit) + (out_f * 2 if has_bias else 0)
                continue
            if mode == "sub_loop_exact":
                continue
            if mode == "sub_loop_ia3":
                b += _linear_ia3_bytes(out_f, in_f, n_extra_bases=0, has_bias=has_bias)
                continue
            if parsed_lrq is not None and parsed_lrq[0] == "sub_loop":
                _, bits, rank = parsed_lrq
                b += _linear_lrq_bytes(out_f, in_f, rank, bits=bits, has_base=True, n_extra_bases=0, has_bias=has_bias)
                continue
            if mode == "sub_loop_1bit_cr":
                b += out_f * 2 + trellis_vq_bytes(out_f, in_f, sp_1bit) + (out_f * 2 if has_bias else 0)
                continue
            raise ValueError(f"Unsupported sub-block loop mode: {mode!r}")

        if mode == "loop_ia3":
            b += _linear_ia3_bytes(out_f, in_f, n_extra_bases=n_extra_bases, has_bias=has_bias)
        elif parsed_lrq is not None and parsed_lrq[0] == "pure":
            _, bits, rank = parsed_lrq
            b += _linear_lrq_bytes(out_f, in_f, rank, bits=bits, has_base=False, has_bias=has_bias)
        elif parsed_lrq is not None and parsed_lrq[0] == "loop":
            _, bits, rank = parsed_lrq
            b += _linear_lrq_bytes(out_f, in_f, rank, bits=bits, has_base=True, n_extra_bases=n_extra_bases, has_bias=has_bias)
        elif mode == "loop_1bit_cr":
            b += out_f * 2 + trellis_vq_bytes(out_f, in_f, sp_1bit) + (out_f * 2 if has_bias else 0)
        elif mode.startswith("trellis_"):
            bm = mode.split("trellis_")[1]
            sp = make_trellis_spec(
                bm,
                group_size=group_size,
                scale_quant=scale_quant,
                L=trellis_L,
                codebook_mode=trellis_codebook,
                tile_n=trellis_tile_n,
            )
            b += trellis_vq_bytes(out_f, in_f, sp) + (out_f * 2 if has_bias else 0)
        else:
            raise ValueError(f"Unsupported hybrid loop mode: {mode!r}")
    return b


def block_physical_bytes(block: nn.Module) -> int:
    """Measure deduplicated physical bytes stored directly in `block` (excluding `_shared_base`)."""
    if isinstance(block, SharedLoopBlock):
        return block.physical_bytes()
    total = 0
    for m in block.modules():
        if isinstance(m, SharedLoopSubBlock):
            total += m.physical_bytes()
        elif isinstance(m, (DiagonalAdaptedLoopLinear, QuantizedLowRankLinear)):
            total += m.physical_bytes()
        elif isinstance(m, TrellisVQLinear):
            total += m.physical_bytes()
        elif m.__class__.__name__ in ("CrossResidualLinear", "_FallbackCrossResidualLinear"):
            if hasattr(m, "alpha") and isinstance(m.alpha, nn.Parameter):
                total += int(m.alpha.numel()) * 2
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)):
            total += sum(int(p.numel()) * 2 for p in m.parameters())
        elif isinstance(m, nn.Linear):
            total += int(m.weight.numel()) * int(m.weight.element_size())
            if m.bias is not None:
                total += int(m.bias.numel()) * int(m.bias.element_size())
    return total


# =========================================================================
# 5. Model-Agnostic Gauss-Newton Block-Output Fisher & Hybrid RD Allocator
# =========================================================================


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _extract_primary(obj: Any) -> Optional[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for x in obj:
            if isinstance(x, torch.Tensor):
                return x
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                return v
    return None


def _replace_primary(args: tuple, kwargs: dict, new_t: torch.Tensor) -> Tuple[tuple, dict]:
    for i, a in enumerate(args):
        if isinstance(a, torch.Tensor):
            return args[:i] + (new_t,) + args[i + 1 :], kwargs
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            nk = dict(kwargs)
            nk[k] = new_t
            return args, nk
    return args, kwargs


def _extract_logits_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for x in out:
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                return x
    if isinstance(out, dict):
        for k in ("logits", "output", "out"):
            if k in out and isinstance(out[k], torch.Tensor):
                return out[k]
        for v in out.values():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                return v
    raise TypeError(f"fisher_fn must yield a floating Tensor or container with logits; got {type(out).__name__}")


def collect_block_output_fisher(
    model: nn.Module,
    blocks_attr: str,
    fisher_fn: Callable[[nn.Module], Iterable[Any]],
    *,
    block_indices: Optional[Sequence[int]] = None,
    mode: str = "kl_gn",
    num_probes: int = 4,
    seed: int = 0,
) -> Dict[int, List[torch.Tensor]]:
    """Estimate per-block output Gauss-Newton Fisher diagonal via Hutchinson Rademacher probes.

    Works on any PyTorch model with zero ground-truth labels:
      - `mode="kl_gn"`: exact softmax KL Fisher `H = diag(p) - p p^T` on model output logits.
      - `mode="mse_gn"`: L2 / identity output Gauss-Newton Fisher (for continuous / audio / regression outputs).
      - `mode="loss"`: direct scalar loss squared gradient when `fisher_fn` yields scalar loss tensors.

    Returns `{block_idx: [fisher_tensor_batch_0, ...]}` matching the batches yielded by `fisher_fn`.
    """
    blocks = _get_submodule(model, blocks_attr)
    indices = list(block_indices) if block_indices is not None else list(range(len(blocks)))
    fisher: Dict[int, List[torch.Tensor]] = {i: [] for i in indices}

    was_training = model.training
    model.eval()
    saved_req = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    # Enable grad on first captured block input so autograd graph reaches all target blocks
    first_idx = min(indices)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    captured: Dict[int, torch.Tensor] = {}
    hooks = []

    def _pre_enable(_mod: nn.Module, args: tuple, kwargs: dict):
        t = _extract_primary(args)
        if t is not None and t.is_floating_point() and not t.requires_grad:
            t_req = t.detach().requires_grad_(True)
            return _replace_primary(args, kwargs, t_req)
        return args, kwargs

    hooks.append(blocks[first_idx].register_forward_pre_hook(_pre_enable, with_kwargs=True))

    for i in indices:

        def _mk(bi: int):
            def _h(_m: nn.Module, _inp: Any, out: Any):
                pt = _extract_primary(out)
                if pt is not None and pt.is_floating_point() and pt.requires_grad:
                    pt.retain_grad()
                    captured[bi] = pt

            return _h

        hooks.append(blocks[i].register_forward_hook(_mk(i)))

    n_batches = 0
    try:
        with torch.enable_grad():
            for raw_out in fisher_fn(model):
                n_batches += 1
                logits = _extract_logits_tensor(raw_out).float()
                acc: Dict[int, torch.Tensor] = {
                    i: torch.zeros_like(captured[i].detach(), dtype=torch.float32)
                    for i in indices
                    if i in captured
                }

                if mode == "loss":
                    for t in captured.values():
                        t.grad = None
                    logits.sum().backward()
                    for i, a in acc.items():
                        g = captured[i].grad
                        if g is not None:
                            a.add_(g.detach().float() ** 2)
                else:
                    n_p = max(1, int(num_probes))
                    for p_i in range(n_p):
                        for t in captured.values():
                            t.grad = None
                        z = torch.randint(
                            0, 2, logits.shape, generator=gen, dtype=torch.float32
                        ).to(device=logits.device)
                        z = z * 2.0 - 1.0
                        if mode == "kl_gn":
                            probs = F.softmax(logits.detach(), dim=-1)
                            # Sampled Fisher factor: v = sqrt(p) * z - p * sum(sqrt(p) * z)
                            sq_p = probs.clamp_min(0.0).sqrt()
                            w_z = sq_p * z
                            proj_vec = w_z - probs * w_z.sum(dim=-1, keepdim=True)
                            scalar = (logits * proj_vec).sum()
                        elif mode == "mse_gn":
                            scalar = (logits * z).sum() / math.sqrt(max(1, logits.numel()))
                        else:
                            raise ValueError(f"Unknown fisher mode: {mode!r}")

                        scalar.backward(retain_graph=(p_i + 1 < n_p))
                        inv_p = 1.0 / float(n_p)
                        for i, a in acc.items():
                            g = captured[i].grad
                            if g is not None:
                                a.add_(inv_p * (g.detach().float() ** 2))

                for i in indices:
                    if i in acc:
                        fisher[i].append(acc[i].cpu())
                captured.clear()
    finally:
        for h in hooks:
            h.remove()
        for p, rq in zip(model.parameters(), saved_req):
            p.requires_grad_(rq)
        if was_training:
            model.train()

    if n_batches > 1:
        scale = 1.0 / float(n_batches)
        for i in indices:
            fisher[i] = [f * scale for f in fisher[i]]
    return fisher


@torch.no_grad()
def _capture_block_io(
    model: nn.Module,
    blocks_attr: str,
    run_calib_fn: Callable[[nn.Module], Any],
    block_indices: Sequence[int],
) -> Dict[int, List[Tuple[tuple, dict, torch.Tensor]]]:
    blocks = _get_submodule(model, blocks_attr)
    io_data: Dict[int, List[Tuple[tuple, dict, torch.Tensor]]] = {i: [] for i in block_indices}
    hooks = []
    for i in block_indices:

        def _mk(bi: int):
            def _h(_m: nn.Module, args: tuple, kwargs: dict, out: Any):
                pt = _extract_primary(out)
                if pt is not None:
                    io_data[bi].append((_clone_tree(args), _clone_tree(kwargs), pt.detach().clone()))

            return _h

        hooks.append(blocks[i].register_forward_hook(_mk(i), with_kwargs=True))

    was_training = model.training
    model.eval()
    try:
        run_calib_fn(model)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()
    return io_data


@torch.no_grad()
def _collect_block_grams_and_chol(
    block: nn.Module,
    io_items: Sequence[Tuple[tuple, dict, torch.Tensor]],
    *,
    damp_rel: float = 0.01,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    acc: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    alias_to_leader: Dict[str, str] = {}
    ptr_to_leader: Dict[int, str] = {}
    batch0_alive: List[torch.Tensor] = []
    batch_idx_box = [0]
    hooks = []
    for rel, sub in block.named_modules():
        if isinstance(sub, nn.Linear):

            def _mk(k: str):
                def _h(_m: nn.Module, inp: tuple, _out: Any):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    if k in alias_to_leader:
                        return
                    t0 = inp[0].detach()
                    if batch_idx_box[0] == 0:
                        ptr = t0.data_ptr()
                        if ptr in ptr_to_leader:
                            alias_to_leader[k] = ptr_to_leader[ptr]
                            return
                        ptr_to_leader[ptr] = k
                        batch0_alive.append(t0)
                    g_dt = torch.float32 if t0.device.type in ("cuda", "mps") else torch.float64
                    x = t0.to(dtype=g_dt).reshape(-1, t0.shape[-1])
                    g = (x.T @ x).to(dtype=torch.float64 if t0.device.type != "mps" else torch.float32)
                    acc[k] = acc[k] + g if k in acc else g
                    counts[k] = counts.get(k, 0) + int(x.shape[0])

                return _h

            hooks.append(sub.register_forward_hook(_mk(rel)))

    try:
        for b_idx, (args, kwargs, _) in enumerate(io_items):
            batch_idx_box[0] = b_idx
            block(*args, **kwargs)
            if b_idx == 0:
                batch0_alive.clear()
    finally:
        batch0_alive.clear()
        for h in hooks:
            h.remove()

    grams: Dict[str, torch.Tensor] = {}
    chols: Dict[str, torch.Tensor] = {}
    for k, g in acc.items():
        gn = g / max(1, counts[k])
        gn = 0.5 * (gn + gn.T)
        mean_d = max(float(torch.diagonal(gn).clamp_min(0.0).mean().item()), 1e-12)
        g_reg = gn + max(damp_rel * mean_d, 1e-10) * torch.eye(gn.shape[0], dtype=gn.dtype, device=gn.device)
        grams[k] = g_reg.float()
        chols[k] = _safe_cholesky(g_reg, base_rel=1e-10)
    for k, leader in alias_to_leader.items():
        if leader in grams:
            grams[k] = grams[leader]
            chols[k] = chols[leader]
    return grams, chols


@torch.no_grad()
def _block_distortion(
    cand_block: nn.Module,
    io_items: Sequence[Tuple[tuple, dict, torch.Tensor]],
    fisher_list: Optional[Sequence[torch.Tensor]],
) -> float:
    tot = 0.0
    ref_sq = 0.0
    for idx, (args, kwargs, y_ref) in enumerate(io_items):
        out = cand_block(*args, **kwargs)
        y_hat = _extract_primary(out)
        if y_hat is None:
            continue
        dev = y_hat.device
        y_r = y_ref.detach().to(device=dev, dtype=torch.float32)
        diff = y_hat.detach().float() - y_r
        if fisher_list is not None and idx < len(fisher_list):
            f_t = fisher_list[idx].to(device=dev, dtype=torch.float32)
            tot += 0.5 * float((f_t * (diff * diff)).sum().item())
        else:
            tot += float((diff * diff).sum().item())
            ref_sq += float((y_r * y_r).sum().item())
    if fisher_list is None:
        return max(tot / max(ref_sq, 1e-12), 1e-12)
    return max(tot, 1e-12)


_TRELLIS_REL_MSE = {
    "1bit": 0.2592,
    "1.5bit": 0.1350,
    "2bit": 0.0709,
    "2.5bit": 0.0376,
    "3bit": 0.0204,
}


def select_similarity_anchors(
    blocks: nn.Module,
    reports: Sequence[IsomorphicContainerReport],
    container: str,
    target_set: set[int],
    *,
    max_cluster_size: int = 2,
    max_distance: int = 4,
    min_cosine: float = -1.0,
    align_gauge: bool = True,
) -> Dict[int, int]:
    """Select non-chaining `{target_idx: base_idx}` loop anchors across both adjacent AND
    non-adjacent isomorphic layers (e.g. global-to-global in `[global, local, local] x N`),
    ranked by post-alignment weight cosine similarity.

    Enforces:
      - Causal direction: `base_idx < target_idx` and `target_idx - base_idx <= max_distance`
      - Non-chaining: no base is also a follower
      - Cluster cap: each base serves at most `max_cluster_size - 1` followers
    """
    rep = next((r for r in reports if r.container == container), None)
    if rep is None:
        return {}
    k_max = max(2, int(max_cluster_size))
    d_max = max(1, int(max_distance))

    # Group layer indices by structural signature
    by_sig: Dict[int, List[int]] = {}
    for idx, sid in enumerate(rep.sig_ids):
        by_sig.setdefault(sid, []).append(idx)

    scored_edges: List[Tuple[float, int, int]] = []
    for _sid, layer_idxs in by_sig.items():
        if len(layer_idxs) < 2:
            continue
        for pos_b, b_idx in enumerate(layer_idxs):
            for t_idx in layer_idxs[pos_b + 1 :]:
                dist = t_idx - b_idx
                if dist <= 0 or dist > d_max:
                    continue
                if t_idx not in target_set:
                    continue
                if align_gauge:
                    _, info = align_block_gauge(blocks[b_idx], blocks[t_idx])
                    cos = float(info["w_cos_after"])
                else:
                    cos = _linear_weight_cosine(blocks[b_idx], blocks[t_idx])
                if cos >= min_cosine:
                    scored_edges.append((cos, b_idx, t_idx))

    # Greedily select highest-similarity edges while preserving non-chaining and cluster cap
    scored_edges.sort(key=lambda item: (-item[0], item[2] - item[1], item[1], item[2]))
    anchors: Dict[int, int] = {}
    follower_count: Dict[int, int] = {}
    bases_used: set[int] = set()

    for _cos, b_idx, t_idx in scored_edges:
        if t_idx in anchors or t_idx in bases_used:
            continue
        if b_idx in anchors:
            continue
        if follower_count.get(b_idx, 0) >= (k_max - 1):
            continue
        anchors[t_idx] = b_idx
        bases_used.add(b_idx)
        follower_count[b_idx] = follower_count.get(b_idx, 0) + 1
    return anchors


def _select_non_chaining_anchors(
    pairs: Sequence[IsomorphicPair],
    container: str,
    target_set: set[int],
    *,
    reports: Optional[Sequence[IsomorphicContainerReport]] = None,
    max_cluster_size: int = 2,
) -> Dict[int, int]:
    """Build `{target_idx: base_idx}` with no chain collisions (`base_idx` is never also a target).

    When `max_cluster_size > 2`, consecutive isomorphic runs are partitioned into clusters of
    up to `max_cluster_size` blocks `[base, base+1, ..., base+K-1]` so one shared base serves
    up to `K-1` followers without chaining.
    """
    k_max = max(2, int(max_cluster_size))
    anchors: Dict[int, int] = {}

    if k_max > 2 and reports is not None:
        rep = next((r for r in reports if r.container == container), None)
        if rep is not None:
            for start, end, _ in rep.consecutive_runs:
                pos = start
                while pos <= end:
                    if pos not in target_set:
                        pos += 1
                        continue
                    c_end = min(end, pos + k_max - 1)
                    any_assigned = False
                    for t in range(pos + 1, c_end + 1):
                        if t in target_set and pos not in anchors:
                            anchors[t] = pos
                            any_assigned = True
                    pos = (c_end + 1) if any_assigned else (pos + 1)

    for pr in pairs:
        if pr.container == container and pr.subpath is None and pr.target_idx in target_set:
            if pr.base_idx not in target_set:
                continue
            if pr.target_idx in anchors:
                continue
            if pr.base_idx not in anchors and pr.target_idx not in anchors.values():
                anchors[pr.target_idx] = pr.base_idx
    return anchors


def _select_subblock_anchors(
    reports: Sequence[IsomorphicContainerReport],
    blocks: nn.Module,
    container: str,
    target_set: set[int],
    full_anchors: Mapping[int, int],
    *,
    preferred_subblocks: Sequence[str] = ("mlp", "ffn", "feed_forward"),
    max_cluster_size: int = 2,
) -> Dict[int, Tuple[str, int]]:
    """Build `{target_idx: (subblock_name, base_idx)}` for non-chaining sub-block loops (e.g. `.mlp`).

    Supports K-layer clusters (`max_cluster_size >= 2`) so a single base sub-block can serve
    up to `max_cluster_size - 1` consecutive follower layers.
    """
    rep = next((r for r in reports if r.container == container), None)
    if rep is None or not rep.subblock_runs:
        return {}

    chosen_sub: Optional[str] = None
    for pref in preferred_subblocks:
        if pref in rep.subblock_runs:
            chosen_sub = pref
            break
    if chosen_sub is None:
        chosen_sub = max(
            rep.subblock_runs.keys(),
            key=lambda s: sum(p.numel() for p in getattr(blocks[0], s).parameters()),
        )

    k_max = max(2, int(max_cluster_size))
    sub_anchors: Dict[int, Tuple[str, int]] = {}
    for start, end, _ in rep.subblock_runs[chosen_sub]:
        if k_max == 2:
            for idx in range(start + 1, end + 1):
                if idx not in target_set or idx in full_anchors:
                    continue
                if (idx - 1) not in sub_anchors and (idx - 1) not in full_anchors:
                    sub_anchors[idx] = (chosen_sub, idx - 1)
        else:
            pos = start
            while pos <= end:
                if pos in full_anchors or pos in sub_anchors:
                    pos += 1
                    continue
                c_end = min(end, pos + k_max - 1)
                assigned = 0
                for t in range(pos + 1, c_end + 1):
                    if t in target_set and t not in full_anchors and t not in sub_anchors:
                        sub_anchors[t] = (chosen_sub, pos)
                        assigned += 1
                pos = (c_end + 1) if assigned > 0 else (pos + 1)
    return sub_anchors


def _select_secondary_anchors(
    reports: Sequence[IsomorphicContainerReport],
    container: str,
    loop_anchors: Mapping[int, int],
    target_set: set[int],
) -> Dict[int, int]:
    """Select one causal secondary base `b2 < t_idx` (`b2 != b1`, same structural signature)
    for 2-anchor multi-base loops (`alpha_0 * W_b1 + alpha_1 * W_b2 + delta`).

    Only picks non-follower earlier blocks (`b2 not in loop_anchors`) so no chains are formed.
    """
    rep = next((r for r in reports if r.container == container), None)
    if rep is None:
        return {}
    sig_ids = rep.sig_ids
    secondary: Dict[int, int] = {}
    for t_idx, b1 in loop_anchors.items():
        if t_idx >= len(sig_ids):
            continue
        t_sig = sig_ids[t_idx]
        # Prefer the nearest earlier non-follower block with identical structural signature
        cand_b2: Optional[int] = None
        for b2 in range(t_idx - 1, -1, -1):
            if b2 == b1 or b2 in loop_anchors:
                continue
            if sig_ids[b2] != t_sig:
                continue
            # Prefer a base inside `target_set` first, otherwise accept any earlier isomorphic block
            if b2 in target_set:
                cand_b2 = b2
                break
            if cand_b2 is None:
                cand_b2 = b2
        if cand_b2 is not None:
            secondary[t_idx] = cand_b2
    return secondary


def compute_joint_centroid_target(
    w_base_star: torch.Tensor,
    g_base: torch.Tensor,
    follower_terms: Sequence[Tuple[torch.Tensor, torch.Tensor, float]],
    *,
    damp_rel: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form Hessian-weighted Joint-Centroid target and Joint-OBQ Cholesky factor.

    Given base layer `(W_base*, H_base)` and gauge-aligned followers `[(W_t, H_t, alpha_t)]`,
    minimizes the weighted cluster output distortion + ridge anchor toward `W_base*`:

        min_W  || (W - W_base*) X_base ||_F^2
             + sum_t alpha_t || (W - W_t) X_t ||_F^2
             + lambda || W - W_base* ||_F^2

    Exact closed-form solution:
        H_joint = H_base + sum_t alpha_t H_t
        W*      = (W_base* H_base + sum_t alpha_t W_t H_t + lambda W_base*) (H_joint + lambda I)^{-1}

    When `follower_terms` is empty, `W* == W_base*` identically (zero-degradation invariant).
    Returns `(w_centroid_f64, g_joint_f64, L_joint_f64)`.
    """
    w_b = w_base_star.detach().to(dtype=torch.float64)
    work_dev = w_b.device
    g_b = g_base.detach().to(device=work_dev, dtype=torch.float64)
    g_b = 0.5 * (g_b + g_b.T)
    K = int(g_b.shape[0])

    g_joint = g_b.clone()
    rhs = w_b @ g_b
    active = 0
    for w_t, g_t, alpha in follower_terms:
        a = float(alpha)
        if a <= 0.0:
            continue
        wt_d = w_t.detach().to(device=work_dev, dtype=torch.float64)
        gt_d = g_t.detach().to(device=work_dev, dtype=torch.float64)
        if wt_d.shape != w_b.shape or gt_d.shape != g_b.shape:
            continue
        gt_d = 0.5 * (gt_d + gt_d.T)
        g_joint = g_joint + a * gt_d
        rhs = rhs + a * (wt_d @ gt_d)
        active += 1

    g_joint = 0.5 * (g_joint + g_joint.T)
    mean_d = max(float(torch.diagonal(g_joint).clamp_min(0.0).mean().item()), 1e-12)
    lam = max(float(damp_rel) * mean_d, 1e-10)
    g_reg = g_joint + lam * torch.eye(K, dtype=torch.float64, device=work_dev)
    L_joint = _safe_cholesky(g_reg, base_rel=1e-10)
    if active == 0:
        return w_b, g_joint, L_joint
    rhs_reg = rhs + lam * w_b
    w_centroid = torch.linalg.solve(g_reg, rhs_reg.T).T
    return w_centroid, g_joint, L_joint


def _follower_centroid_weight(
    mode: str,
    base_fisher: float,
    follower_fisher: float,
) -> float:
    """Compute mode-aware Fisher-scaled weight `alpha_t` for a loop follower in Joint-Centroid OBQ.

    Only exact-reuse followers (`loop_exact`, `sub_loop_exact`) pull the shared base weight toward
    the cluster centroid; residual followers (`loop_lrq_r*`, `loop_1bit_cr`) already learn per-row
    `alpha` + residual corrections and must not corrupt the full-rank base weight when layers are
    only weakly correlated.
    """
    if mode in ("loop_exact", "sub_loop_exact"):
        base_m = 1.0
    else:
        return 0.0
    if base_fisher > 0.0 and follower_fisher > 0.0:
        ratio = max(0.25, min(1.5, float(follower_fisher) / float(base_fisher)))
        return base_m * ratio
    return base_m


def allocate_hybrid_loop_rates(
    model: nn.Module,
    blocks_attr: str,
    run_calib_fn: Callable[[nn.Module], Any],
    *,
    budget_bytes: Optional[int] = None,
    budget_bpw: Optional[float] = None,
    budget_like_mode: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
    fisher_fn: Optional[Callable[[nn.Module], Iterable[Any]]] = None,
    fisher_mode: str = "kl_gn",
    fisher_probes: int = 4,
    full_rank_only: bool = True,
    allow_subblock_loops: bool = True,
    max_cluster_size: int = 2,
    allow_non_adjacent: bool = False,
    max_anchor_distance: int = 4,
    multi_base: bool = True,
    data_driven_align: bool = True,
    quantized_base_rd: bool = True,
    vector_beta: bool = True,
    candidates: Optional[Sequence[str]] = None,
    align_gauge: bool = True,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    damp_rel: float = 0.01,
    min_in_features: int = 16,
) -> LoopFoldReport:
    """Solve global Pareto/Lagrangian RD allocation across full-block loop, sub-block (.mlp) loop,
    IA3 diagonal adapter, INT4/INT8 LRQ, 2-anchor multi-base, and Col-Trellis modes."""
    n_spec = sum(x is not None for x in (budget_bytes, budget_bpw, budget_like_mode))
    if n_spec != 1:
        raise ValueError("Specify exactly one of `budget_bytes`, `budget_bpw`, or `budget_like_mode`.")

    blocks = _get_submodule(model, blocks_attr)
    indices = list(block_indices) if block_indices is not None else list(range(len(blocks)))
    idx_set = set(indices)

    reports, pairs = detect_isomorphic_blocks(model)
    if allow_non_adjacent:
        loop_anchors = select_similarity_anchors(
            blocks,
            reports,
            blocks_attr,
            idx_set,
            max_cluster_size=max_cluster_size,
            max_distance=max_anchor_distance,
            align_gauge=align_gauge,
        )
    else:
        loop_anchors = _select_non_chaining_anchors(
            pairs, blocks_attr, idx_set, reports=reports, max_cluster_size=max_cluster_size
        )
    secondary_anchors = (
        _select_secondary_anchors(reports, blocks_attr, loop_anchors, idx_set)
        if multi_base
        else {}
    )
    subblock_anchors = (
        _select_subblock_anchors(
            reports, blocks, blocks_attr, idx_set, loop_anchors, max_cluster_size=max_cluster_size
        )
        if allow_subblock_loops
        else {}
    )

    if candidates is not None:
        cand_set = tuple(candidates)
    elif full_rank_only:
        cand_set = (
            "loop_exact",
            "loop_ia3",
            "loop_lrq4_r16",
            "loop_lrq4_r32",
            "loop_lrq4_r64",
            "loop_lrq_r16",
            "loop_lrq_r32",
            "loop_lrq_r64",
            "loop_1bit_cr",
            "sub_loop_exact",
            "sub_loop_ia3",
            "sub_loop_lrq4_r16",
            "sub_loop_lrq4_r32",
            "sub_loop_lrq_r16",
            "sub_loop_lrq_r32",
            "sub_loop_1bit_cr",
            "trellis_1bit",
            "trellis_1.5bit",
            "trellis_2bit",
            "trellis_2.5bit",
        )
    else:
        cand_set = (
            "loop_exact",
            "loop_ia3",
            "loop_lrq4_r16",
            "loop_lrq4_r32",
            "loop_lrq4_r64",
            "loop_lrq_r16",
            "loop_lrq_r32",
            "loop_lrq_r64",
            "loop_1bit_cr",
            "sub_loop_exact",
            "sub_loop_ia3",
            "sub_loop_lrq4_r16",
            "sub_loop_lrq4_r32",
            "sub_loop_lrq_r16",
            "sub_loop_lrq_r32",
            "sub_loop_1bit_cr",
            "pure_lrq4_r16",
            "pure_lrq4_r32",
            "pure_lrq4_r64",
            "pure_lrq_r16",
            "pure_lrq_r32",
            "pure_lrq_r64",
            "trellis_1bit",
            "trellis_1.5bit",
            "trellis_2bit",
            "trellis_2.5bit",
        )

    io_map = _capture_block_io(model, blocks_attr, run_calib_fn, indices)
    fisher_map = (
        collect_block_output_fisher(
            model, blocks_attr, fisher_fn, block_indices=indices, mode=fisher_mode, num_probes=fisher_probes
        )
        if fisher_fn is not None
        else None
    )

    total_params = sum(p.numel() for i in indices for p in blocks[i].parameters())
    if budget_bytes is not None:
        target_budget = int(budget_bytes)
    elif budget_bpw is not None:
        target_budget = int(round(float(budget_bpw) * total_params / 8.0))
    else:
        like_m = str(budget_like_mode)
        if not like_m.startswith("trellis_"):
            like_m = f"trellis_{like_m}"
        target_budget = sum(
            block_mode_bytes(
                blocks[i],
                like_m,
                group_size=group_size,
                scale_quant=scale_quant,
                trellis_L=trellis_L,
                trellis_codebook=trellis_codebook,
                trellis_tile_n=trellis_tile_n,
                min_in_features=min_in_features,
            )
            for i in indices
        )

    def _collect_scope_lrq(scope_name: str) -> Tuple[List[int], List[int], List[Tuple[str, int, int]]]:
        items: List[Tuple[str, int, int]] = []
        ranks_set: set[int] = set()
        bits_set: set[int] = set()
        for m in cand_set:
            p = _parse_lrq_mode(m)
            if p is not None and p[0] == scope_name:
                _, bits, rank = p
                items.append((m, rank, bits))
                ranks_set.add(rank)
                bits_set.add(bits)
        return sorted(ranks_set), sorted(bits_set), items

    pure_ranks, pure_bits, pure_items = _collect_scope_lrq("pure")
    loop_ranks, loop_bits, loop_items = _collect_scope_lrq("loop")
    sub_loop_ranks, sub_loop_bits, sub_loop_items = _collect_scope_lrq("sub_loop")
    trellis_modes = [m for m in cand_set if m.startswith("trellis_")]

    curves: List[SiteOptionCurve] = []
    align_gains: Dict[int, Tuple[float, float]] = {}
    block_dists: Dict[int, Dict[str, float]] = {}
    tr1_cache: Dict[int, nn.Module] = {}

    for i in indices:
        blk = blocks[i]
        io_i = io_map[i]
        f_i = fisher_map[i] if fisher_map is not None else None
        grams_i, chols_i = _collect_block_grams_and_chol(blk, io_i, damp_rel=damp_rel)

        entries: List[Tuple[str, int, float]] = []

        # 1. Pure low-rank modes (single shared SVD pass across all INT4/INT8 ranks!)
        if pure_items:
            layers_by_rb = {(r, b): copy.deepcopy(blk).eval() for _, r, b in pure_items}
            multi_b = len(pure_bits) > 1
            for rel, sub in list(blk.named_modules()):
                if not isinstance(sub, nn.Linear) or int(sub.in_features) < min_in_features:
                    continue
                mods_rb = _fit_lrq_multi_ranks(
                    sub.weight, pure_ranks, grams_i.get(rel), bits_list=pure_bits, bias=sub.bias
                )
                for _, r, b in pure_items:
                    rep = mods_rb[(r, b)] if multi_b else mods_rb[r]
                    _set_submodule(layers_by_rb[(r, b)], rel, rep)
            for m_name, r, b in pure_items:
                d_val = _block_distortion(layers_by_rb[(r, b)], io_i, f_i)
                cb = block_mode_bytes(
                    blk, m_name, group_size=group_size, scale_quant=scale_quant,
                    trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                    trellis_tile_n=trellis_tile_n, min_in_features=min_in_features,
                )
                entries.append((m_name, cb, d_val))

        # 2. Col-Trellis modes (empirical 1bit + analytical calibrated 1.5/2/2.5/3bit)
        tr1_blk: Optional[nn.Module] = None
        if trellis_modes or (i in subblock_anchors) or quantized_base_rd:
            tr1_blk = copy.deepcopy(blk).eval()
            tr_groups: Dict[int, List[Tuple[str, nn.Linear]]] = {}
            tr_ungrouped: List[Tuple[str, nn.Linear]] = []
            for rel, sub in list(blk.named_modules()):
                if not isinstance(sub, nn.Linear) or int(sub.in_features) < min_in_features:
                    continue
                ch = chols_i.get(rel)
                if ch is not None:
                    tr_groups.setdefault(id(ch), []).append((rel, sub))
                else:
                    tr_ungrouped.append((rel, sub))
            for items in tr_groups.values():
                rels_g = [r for r, _ in items]
                mods_g = [m for _, m in items]
                q_mods = _fit_trellis_fused_siblings(
                    mods_g, [m.weight for m in mods_g], chols_i.get(rels_g[0]), grams_i.get(rels_g[0]), "1bit",
                    group_size=group_size, scale_quant=scale_quant,
                    trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                    trellis_tile_n=trellis_tile_n, scale_refit_sweeps=1,
                )
                for r, q_lin in zip(rels_g, q_mods):
                    _set_submodule(tr1_blk, r, q_lin)
            for rel, sub in tr_ungrouped:
                q_lin = _fit_trellis_from_wstar(
                    sub, sub.weight, None, grams_i.get(rel), "1bit",
                    group_size=group_size, scale_quant=scale_quant,
                    trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                    trellis_tile_n=trellis_tile_n, scale_refit_sweeps=1,
                )
                _set_submodule(tr1_blk, rel, q_lin)
            if quantized_base_rd:
                tr1_cache[i] = tr1_blk
            if trellis_modes:
                d_tr1 = _block_distortion(tr1_blk, io_i, f_i)
                for tm in trellis_modes:
                    bm = tm.split("trellis_")[1]
                    ratio = _TRELLIS_REL_MSE.get(bm, 1.0) / _TRELLIS_REL_MSE["1bit"]
                    cb = block_mode_bytes(
                        blk, tm, group_size=group_size, scale_quant=scale_quant,
                        trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                        trellis_tile_n=trellis_tile_n, min_in_features=min_in_features,
                    )
                    entries.append((tm, cb, max(d_tr1 * ratio, 1e-12)))

        # 3. Full-block inter-layer loop modes (evaluated against quantized base when quantized_base_rd=True!)
        if i in loop_anchors:
            b_idx = loop_anchors[i]
            raw_base_blk = blocks[b_idx]
            eval_base_blk = tr1_cache.get(b_idx, raw_base_blk) if quantized_base_rd else raw_base_blk
            b2_idx = secondary_anchors.get(i)
            extra_base_blk = (
                (tr1_cache.get(b2_idx, blocks[b2_idx]) if quantized_base_rd else blocks[b2_idx])
                if b2_idx is not None
                else None
            )
            n_extra = 1 if extra_base_blk is not None else 0

            if align_gauge:
                al_blk, al_info = align_block_gauge(
                    raw_base_blk, blk, grams=(grams_i if data_driven_align else None)
                )
                align_gains[i] = (float(al_info["w_cos_before"]), float(al_info["w_cos_after"]))
                al_grams, al_chols = _collect_block_grams_and_chol(al_blk, io_i, damp_rel=damp_rel)
            else:
                al_blk = blk
                al_grams, al_chols = grams_i, chols_i

            base_lins = _collect_base_linears(eval_base_blk)
            extra_lins = _collect_base_linears(extra_base_blk) if extra_base_blk is not None else {}

            if "loop_exact" in cand_set:
                sh_blk = SharedLoopBlock(eval_base_blk, blk, beta_attn=1.0, beta_mlp=1.0, own_norms=True)
                d_val = _block_distortion(sh_blk, io_i, f_i)
                cb = block_mode_bytes(blk, "loop_exact", vector_beta=vector_beta, min_in_features=min_in_features)
                entries.append(("loop_exact", cb, d_val))

            if "loop_ia3" in cand_set:
                ia3_blk = copy.deepcopy(al_blk).eval()
                for rel, sub in list(al_blk.named_modules()):
                    if not isinstance(sub, nn.Linear) or int(sub.in_features) < min_in_features:
                        continue
                    b_mod = base_lins[rel]
                    b_w = _dequantize_linear_weight(b_mod)
                    eb_m = [extra_lins[rel]] if rel in extra_lins else None
                    eb_w = [_dequantize_linear_weight(extra_lins[rel])] if rel in extra_lins else None
                    ia3_mod = _fit_diagonal_adapter(
                        sub.weight, b_mod, b_w, al_grams.get(rel),
                        extra_base_mods=eb_m, extra_base_weights=eb_w, bias=sub.bias, n_iters=2,
                    )
                    _set_submodule(ia3_blk, rel, ia3_mod)
                d_val = _block_distortion(ia3_blk, io_i, f_i)
                cb = block_mode_bytes(
                    blk, "loop_ia3", n_extra_bases=n_extra, min_in_features=min_in_features
                )
                entries.append(("loop_ia3", cb, d_val))

            if loop_items:
                l_by_rb = {(r, b): copy.deepcopy(al_blk).eval() for _, r, b in loop_items}
                multi_b = len(loop_bits) > 1
                for rel, sub in list(al_blk.named_modules()):
                    if not isinstance(sub, nn.Linear) or int(sub.in_features) < min_in_features:
                        continue
                    b_mod = base_lins[rel]
                    b_w = _dequantize_linear_weight(b_mod)
                    eb_m = [extra_lins[rel]] if rel in extra_lins else None
                    eb_w = [_dequantize_linear_weight(extra_lins[rel])] if rel in extra_lins else None
                    mods_rb = _fit_lrq_multi_ranks(
                        sub.weight, loop_ranks, al_grams.get(rel),
                        bits_list=loop_bits, base_mod=b_mod, base_weight=b_w,
                        extra_base_mods=eb_m, extra_base_weights=eb_w, bias=sub.bias,
                    )
                    for _, r, b in loop_items:
                        rep = mods_rb[(r, b)] if multi_b else mods_rb[r]
                        _set_submodule(l_by_rb[(r, b)], rel, rep)
                for m_name, r, b in loop_items:
                    d_val = _block_distortion(l_by_rb[(r, b)], io_i, f_i)
                    cb = block_mode_bytes(
                        blk, m_name, n_extra_bases=n_extra, group_size=group_size, scale_quant=scale_quant,
                        trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                        trellis_tile_n=trellis_tile_n, min_in_features=min_in_features,
                    )
                    entries.append((m_name, cb, d_val))

            if "loop_1bit_cr" in cand_set:
                cr_blk = copy.deepcopy(al_blk).eval()
                for rel, sub in list(al_blk.named_modules()):
                    if not isinstance(sub, nn.Linear) or int(sub.in_features) < min_in_features:
                        continue
                    b_mod = base_lins[rel]
                    cr_mod = _fit_cross_residual_trellis_wstar(
                        sub, sub.weight, b_mod, al_chols.get(rel), al_grams.get(rel),
                        group_size=group_size, scale_quant=scale_quant,
                        trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                        trellis_tile_n=trellis_tile_n, scale_refit_sweeps=1,
                    )
                    _set_submodule(cr_blk, rel, cr_mod)
                d_val = _block_distortion(cr_blk, io_i, f_i)
                cb = block_mode_bytes(
                    blk, "loop_1bit_cr", group_size=group_size, scale_quant=scale_quant,
                    trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                    trellis_tile_n=trellis_tile_n, min_in_features=min_in_features,
                )
                entries.append(("loop_1bit_cr", cb, d_val))

        # 4. Sub-block inter-layer loop modes (e.g. `.mlp` looped while `.attn` stays full-rank 1bit)
        if i in subblock_anchors and tr1_blk is not None:
            sub_name, b_idx = subblock_anchors[i]
            raw_base_sub = _get_submodule(blocks[b_idx], sub_name)
            eval_base_sub = _get_submodule(
                tr1_cache.get(b_idx, blocks[b_idx]) if quantized_base_rd else blocks[b_idx], sub_name
            )
            tgt_sub = _get_submodule(blk, sub_name)

            if align_gauge:
                sub_grams = (
                    {
                        k[len(sub_name) + 1 :]: v
                        for k, v in grams_i.items()
                        if k.startswith(sub_name + ".")
                    }
                    if data_driven_align
                    else None
                )
                al_sub, al_info = align_block_gauge(raw_base_sub, tgt_sub, grams=sub_grams)
                align_gains[i] = (float(al_info["w_cos_before"]), float(al_info["w_cos_after"]))
                al_blk_sub = copy.deepcopy(blk).eval()
                _set_submodule(al_blk_sub, sub_name, al_sub)
                al_grams, al_chols = _collect_block_grams_and_chol(al_blk_sub, io_i, damp_rel=damp_rel)
            else:
                al_sub = tgt_sub
                al_grams, al_chols = grams_i, chols_i

            base_sub_lins = _collect_base_linears(eval_base_sub)

            if "sub_loop_exact" in cand_set:
                cand_blk = copy.deepcopy(tr1_blk).eval()
                _set_submodule(cand_blk, sub_name, SharedLoopSubBlock(eval_base_sub, beta=1.0))
                d_val = _block_distortion(cand_blk, io_i, f_i)
                cb = block_mode_bytes(
                    blk, "sub_loop_exact", sub_name=sub_name, vector_beta=vector_beta, group_size=group_size,
                    scale_quant=scale_quant, trellis_L=trellis_L,
                    trellis_codebook=trellis_codebook, trellis_tile_n=trellis_tile_n,
                    min_in_features=min_in_features,
                )
                entries.append(("sub_loop_exact", cb, d_val))

            if "sub_loop_ia3" in cand_set:
                cand_blk = copy.deepcopy(tr1_blk).eval()
                _set_submodule(cand_blk, sub_name, copy.deepcopy(al_sub).eval())
                for rel, sub_lin in list(al_sub.named_modules()):
                    if not isinstance(sub_lin, nn.Linear) or int(sub_lin.in_features) < min_in_features:
                        continue
                    full_rel = f"{sub_name}.{rel}" if rel else sub_name
                    b_mod = base_sub_lins[rel]
                    b_w = _dequantize_linear_weight(b_mod)
                    ia3_mod = _fit_diagonal_adapter(
                        sub_lin.weight, b_mod, b_w, al_grams.get(full_rel), bias=sub_lin.bias, n_iters=2
                    )
                    _set_submodule(cand_blk, full_rel, ia3_mod)
                d_val = _block_distortion(cand_blk, io_i, f_i)
                cb = block_mode_bytes(
                    blk, "sub_loop_ia3", sub_name=sub_name, group_size=group_size,
                    scale_quant=scale_quant, trellis_L=trellis_L,
                    trellis_codebook=trellis_codebook, trellis_tile_n=trellis_tile_n,
                    min_in_features=min_in_features,
                )
                entries.append(("sub_loop_ia3", cb, d_val))

            if sub_loop_items:
                s_by_rb = {(r, b): copy.deepcopy(tr1_blk).eval() for _, r, b in sub_loop_items}
                multi_b = len(sub_loop_bits) > 1
                for _, r, b in sub_loop_items:
                    _set_submodule(s_by_rb[(r, b)], sub_name, copy.deepcopy(al_sub).eval())
                for rel, sub_lin in list(al_sub.named_modules()):
                    if not isinstance(sub_lin, nn.Linear) or int(sub_lin.in_features) < min_in_features:
                        continue
                    full_rel = f"{sub_name}.{rel}" if rel else sub_name
                    b_mod = base_sub_lins[rel]
                    b_w = _dequantize_linear_weight(b_mod)
                    mods_rb = _fit_lrq_multi_ranks(
                        sub_lin.weight, sub_loop_ranks, al_grams.get(full_rel),
                        bits_list=sub_loop_bits, base_mod=b_mod, base_weight=b_w, bias=sub_lin.bias,
                    )
                    for _, r, b in sub_loop_items:
                        rep = mods_rb[(r, b)] if multi_b else mods_rb[r]
                        _set_submodule(s_by_rb[(r, b)], full_rel, rep)
                for m_name, r, b in sub_loop_items:
                    d_val = _block_distortion(s_by_rb[(r, b)], io_i, f_i)
                    cb = block_mode_bytes(
                        blk, m_name, sub_name=sub_name, group_size=group_size,
                        scale_quant=scale_quant, trellis_L=trellis_L,
                        trellis_codebook=trellis_codebook, trellis_tile_n=trellis_tile_n,
                        min_in_features=min_in_features,
                    )
                    entries.append((m_name, cb, d_val))

            if "sub_loop_1bit_cr" in cand_set:
                cand_blk = copy.deepcopy(tr1_blk).eval()
                _set_submodule(cand_blk, sub_name, copy.deepcopy(al_sub).eval())
                for rel, sub_lin in list(al_sub.named_modules()):
                    if not isinstance(sub_lin, nn.Linear) or int(sub_lin.in_features) < min_in_features:
                        continue
                    full_rel = f"{sub_name}.{rel}" if rel else sub_name
                    b_mod = base_sub_lins[rel]
                    cr_mod = _fit_cross_residual_trellis_wstar(
                        sub_lin, sub_lin.weight, b_mod, al_chols.get(full_rel), al_grams.get(full_rel),
                        group_size=group_size, scale_quant=scale_quant,
                        trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                        trellis_tile_n=trellis_tile_n, scale_refit_sweeps=1,
                    )
                    _set_submodule(cand_blk, full_rel, cr_mod)
                d_val = _block_distortion(cand_blk, io_i, f_i)
                cb = block_mode_bytes(
                    blk, "sub_loop_1bit_cr", sub_name=sub_name, group_size=group_size,
                    scale_quant=scale_quant, trellis_L=trellis_L,
                    trellis_codebook=trellis_codebook, trellis_tile_n=trellis_tile_n,
                    min_in_features=min_in_features,
                )
                entries.append(("sub_loop_1bit_cr", cb, d_val))

        block_dists[i] = {m: round(d, 6) for m, _, d in entries}
        curves.append(
            SiteOptionCurve(
                name=f"block.{i}",
                choices=[QuantStructChoice(structure=0, mode_key=m) for m, _, _ in entries],
                params=[float(cb) for _, cb, _ in entries],
                distortions=[float(d) for _, _, d in entries],
                cost_unit="bytes",
            )
        )

    alloc = allocate_hardware_budget(curves, budget_cost=float(target_budget), cost_metric="bytes")
    mode_by_layer = {int(site.split(".")[1]): str(choice.mode_key) for site, choice in alloc.choices.items()}
    total_b = int(round(alloc.total_cost))
    avg_bpw = 8.0 * total_b / max(1, total_params)

    fisher_block_weights: Dict[int, float] = {}
    if fisher_map is not None:
        for i in indices:
            f_list = fisher_map.get(i)
            if f_list:
                fisher_block_weights[i] = float(sum(float(ft.mean().item()) for ft in f_list) / len(f_list))

    return LoopFoldReport(
        container=blocks_attr,
        block_indices=indices,
        loop_anchors=loop_anchors,
        subblock_anchors=subblock_anchors,
        secondary_anchors=secondary_anchors,
        mode_by_layer=mode_by_layer,
        mode_histogram=dict(Counter(mode_by_layer.values())),
        total_bytes=total_b,
        budget_bytes=target_budget,
        avg_bpw=round(avg_bpw, 4),
        alignment_gains=align_gains,
        block_distortions=block_dists,
        fisher_block_weights=fisher_block_weights,
    )


# =========================================================================
# 6. Unified Lockstep Sequential Asymmetric OBQ Engine
# =========================================================================


@torch.no_grad()
def quantize_blocks_hybrid_asymmetric(
    model: nn.Module,
    blocks_attr: str,
    run_calib_fn: Callable[[nn.Module], Any],
    mode_by_layer: Mapping[int, str],
    loop_anchors: Mapping[int, int],
    *,
    subblock_anchors: Optional[Mapping[int, Tuple[str, int]]] = None,
    secondary_anchors: Optional[Mapping[int, int]] = None,
    teacher_blocks: Optional[Sequence[nn.Module]] = None,
    align_gauge: bool = True,
    data_driven_align: bool = True,
    vector_beta: bool = True,
    joint_centroid: bool = True,
    fisher_weights: Optional[Mapping[int, float]] = None,
    centroid_max_follower_weight: float = 1.5,
    damp_rel: float = 0.01,
    intra_block: bool = True,
    max_rows_per_step: int = 8192,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    scale_refit_sweeps: int = 2,
    min_in_features: int = 16,
) -> Dict[str, int]:
    """Sequential lockstep `(X_teacher, X_student)` error-absorbing OBQ supporting heterogeneous
    per-block modes: `loop_exact`, `loop_ia3`, `loop_lrq4_r*`, `loop_lrq_r*`, `loop_1bit_cr`,
    `sub_loop_exact`, `sub_loop_ia3`, `sub_loop_lrq4_r*`, `sub_loop_lrq_r*`,
    `sub_loop_1bit_cr`, `pure_lrq4_r*`, `pure_lrq_r*`, `trellis_*`, `keep`.
    """
    blocks = _get_submodule(model, blocks_attr)
    n_blocks = len(blocks)
    sub_anchors = dict(subblock_anchors or {})
    sec_anchors = dict(secondary_anchors or {})

    # Snapshot unquantized base blocks needed for data-free gauge alignment if not supplied
    if teacher_blocks is None:
        needed_bases = set(loop_anchors.values()) | {b for _, b in sub_anchors.values()}
        base_snapshots: Dict[int, nn.Module] = {
            bi: copy.deepcopy(blocks[bi]).eval() for bi in needed_bases if 0 <= bi < n_blocks
        }
    else:
        base_snapshots = {bi: teacher_blocks[bi] for bi in range(len(teacher_blocks))}

    # Capture per-block teacher input templates in one forward pass
    block_templates: List[List[Tuple[tuple, dict]]] = [[] for _ in range(n_blocks)]
    pre_hooks = []
    for i, blk in enumerate(blocks):

        def _make_pre(bi: int):
            def _pre(_mod: nn.Module, args: tuple, kwargs: dict):
                block_templates[bi].append((_clone_tree(args), _clone_tree(kwargs)))

            return _pre

        pre_hooks.append(blk.register_forward_pre_hook(_make_pre(i), with_kwargs=True))

    was_training = model.training
    model.eval()
    try:
        run_calib_fn(model)
    finally:
        for h in pre_hooks:
            h.remove()

    n_batches = len(block_templates[0])
    if n_batches == 0:
        raise RuntimeError(f"quantize_blocks_hybrid_asymmetric: no calibration batches reached '{blocks_attr}.0'")

    student_h: List[Optional[torch.Tensor]] = [
        _extract_primary(a) if _extract_primary(a) is not None else _extract_primary(kw)
        for a, kw in block_templates[0]
    ]

    def _subsample_2d(t: torch.Tensor) -> torch.Tensor:
        t_det = t.detach()
        dt_sub = torch.float32 if t_det.device.type in ("cuda", "mps") else torch.float64
        x = t_det.reshape(-1, t_det.shape[-1]).to(dtype=dt_sub)
        if max_rows_per_step > 0 and x.shape[0] > max_rows_per_step:
            step = max(1, x.shape[0] // max_rows_per_step)
            x = x[::step]
        return x

    counts: Counter[str] = Counter()

    # Pre-index active loop followers per base block for Joint-Centroid OBQ
    full_followers_by_base: Dict[int, List[Tuple[int, str]]] = {}
    sub_followers_by_base: Dict[int, List[Tuple[int, str, str]]] = {}
    if joint_centroid:
        for t_idx, b_idx in loop_anchors.items():
            tm = mode_by_layer.get(t_idx, "")
            if tm.startswith("loop_") and t_idx > b_idx:
                full_followers_by_base.setdefault(b_idx, []).append((t_idx, tm))
        for t_idx, (sname, b_idx) in sub_anchors.items():
            tm = mode_by_layer.get(t_idx, "")
            if tm.startswith("sub_loop_") and t_idx > b_idx:
                sub_followers_by_base.setdefault(b_idx, []).append((t_idx, sname, tm))

    def _collect_follower_centroid_data(
        base_idx: int,
    ) -> Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float]]]:
        """Collect `(w_aligned, H_follower, alpha)` per linear relative path for `base_idx`."""
        full_fl = full_followers_by_base.get(base_idx, [])
        sub_fl = sub_followers_by_base.get(base_idx, [])
        if not full_fl and not sub_fl:
            return {}
        b_snap = base_snapshots.get(base_idx)
        if b_snap is None:
            return {}
        b_f = float(fisher_weights.get(base_idx, 1.0)) if fisher_weights else 1.0
        per_lin: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float]]] = {}

        def _capture_grams(
            mod_eval: nn.Module,
            tmpl_list: List[Tuple[tuple, dict]],
            prefix_filter: Optional[str],
        ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
            lin_targets: Dict[str, nn.Linear] = {}
            for r_path, m in mod_eval.named_modules():
                if not isinstance(m, nn.Linear) or int(m.in_features) < min_in_features:
                    continue
                if prefix_filter is not None and not (r_path == prefix_filter or r_path.startswith(prefix_filter + ".")):
                    continue
                lin_targets[r_path] = m
            if not lin_targets:
                return {}
            x_acc: Dict[str, List[torch.Tensor]] = {p: [] for p in lin_targets}
            hooks = []
            for p, m in lin_targets.items():
                def _mk(pp: str):
                    def _hk(_m: nn.Module, inp: tuple, _out: Any):
                        if inp and isinstance(inp[0], torch.Tensor):
                            x_acc[pp].append(_subsample_2d(inp[0]))
                    return _hk
                hooks.append(m.register_forward_hook(_mk(p)))
            try:
                for a_t, kw_t in tmpl_list:
                    mod_eval(*a_t, **kw_t)
            finally:
                for h in hooks:
                    h.remove()
            out_map: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            for p, m in lin_targets.items():
                if not x_acc[p]:
                    continue
                xs_t = torch.cat(x_acc[p], dim=0)
                if xs_t.shape[0] <= 0:
                    continue
                g_t = ((xs_t.T @ xs_t) / float(xs_t.shape[0])).to(dtype=torch.float64 if xs_t.device.type != "mps" else torch.float32)
                out_map[p] = (m.weight.detach().to(device=xs_t.device, dtype=g_t.dtype), g_t)
            return out_map

        if full_fl:
            raw_ws = [
                _follower_centroid_weight(tm, b_f, float(fisher_weights.get(t_idx, 1.0)) if fisher_weights else 1.0)
                for t_idx, tm in full_fl
            ]
            sum_w = sum(raw_ws)
            cap = float(centroid_max_follower_weight)
            scale = (cap / sum_w) if (cap > 0.0 and sum_w > cap) else 1.0
            for (t_idx, _tm), rw in zip(full_fl, raw_ws):
                a = rw * scale
                if a <= 0.0 or t_idx >= n_blocks or not block_templates[t_idx]:
                    continue
                t_blk = blocks[t_idx]
                eval_blk = align_block_gauge(b_snap, t_blk)[0] if align_gauge else t_blk
                g_map = _capture_grams(eval_blk, block_templates[t_idx], None)
                for rel_p, (wt_d, gt_d) in g_map.items():
                    per_lin.setdefault(rel_p, []).append((wt_d, gt_d, a))

        if sub_fl:
            by_sub: Dict[str, List[Tuple[int, str]]] = {}
            for t_idx, sname, tm in sub_fl:
                by_sub.setdefault(sname, []).append((t_idx, tm))
            for sname, fl_items in by_sub.items():
                raw_ws = [
                    _follower_centroid_weight(tm, b_f, float(fisher_weights.get(t_idx, 1.0)) if fisher_weights else 1.0)
                    for t_idx, tm in fl_items
                ]
                sum_w = sum(raw_ws)
                cap = float(centroid_max_follower_weight)
                scale = (cap / sum_w) if (cap > 0.0 and sum_w > cap) else 1.0
                b_sub_snap = _get_submodule(b_snap, sname)
                for (t_idx, _tm), rw in zip(fl_items, raw_ws):
                    a = rw * scale
                    if a <= 0.0 or t_idx >= n_blocks or not block_templates[t_idx]:
                        continue
                    t_blk = blocks[t_idx]
                    if align_gauge:
                        eval_blk = copy.deepcopy(t_blk).eval()
                        al_sub, _ = align_block_gauge(b_sub_snap, _get_submodule(t_blk, sname))
                        _set_submodule(eval_blk, sname, al_sub)
                    else:
                        eval_blk = t_blk
                    g_map = _capture_grams(eval_blk, block_templates[t_idx], sname)
                    for rel_p, (wt_d, gt_d) in g_map.items():
                        per_lin.setdefault(rel_p, []).append((wt_d, gt_d, a))

        return per_lin

    for bi in range(n_blocks):
        blk = blocks[bi]
        mode = mode_by_layer.get(bi)

        if mode is None or mode == "keep":
            next_h: List[Optional[torch.Tensor]] = []
            for b_idx in range(n_batches):
                args, kwargs = block_templates[bi][b_idx]
                if student_h[b_idx] is not None:
                    args, kwargs = _replace_primary(args, kwargs, student_h[b_idx])
                out = blk(*args, **kwargs)
                pt = _extract_primary(out)
                next_h.append(pt.detach().clone() if pt is not None else None)
            student_h = next_h
            block_templates[bi].clear()
            continue

        counts[mode] += 1

        # 1. Exact Loop (`loop_exact`) with closed-form asymmetric residual gate fitting
        if mode == "loop_exact":
            b_anchor_idx = loop_anchors[bi]
            actual_base = blocks[b_anchor_idx]
            two_branch_spec: Optional[Tuple[str, str, str, str]] = None
            if hasattr(actual_base, "attn") and hasattr(actual_base, "mlp") and hasattr(blk, "attn_norm") and hasattr(blk, "mlp_norm"):
                two_branch_spec = ("attn_norm", "attn", "mlp_norm", "mlp")
            elif hasattr(actual_base, "self_attn") and hasattr(actual_base, "mlp") and hasattr(blk, "input_layernorm") and hasattr(blk, "post_attention_layernorm"):
                two_branch_spec = ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")

            if two_branch_spec is not None:
                an_n, a_n, mn_n, m_n = two_branch_spec
                attn_s_list: List[torch.Tensor] = []
                tgt_a_list: List[torch.Tensor] = []
                x_s_list: List[torch.Tensor] = []
                y_ft_list: List[torch.Tensor] = []
                for b_idx in range(n_batches):
                    t_args, t_kwargs = block_templates[bi][b_idx]
                    x_t = t_args[0]
                    a_t_raw = getattr(blk, a_n)(getattr(blk, an_n)(x_t), *t_args[1:], **t_kwargs)
                    a_t = a_t_raw[0] if isinstance(a_t_raw, tuple) else a_t_raw
                    y_at = x_t + a_t
                    y_ft = y_at + getattr(blk, m_n)(getattr(blk, mn_n)(y_at))
                    y_ft_list.append(y_ft.float())

                    x_s = student_h[b_idx]
                    assert x_s is not None
                    x_s_list.append(x_s)
                    a_s_raw = getattr(actual_base, a_n)(getattr(blk, an_n)(x_s), *t_args[1:], **t_kwargs)
                    a_s = (a_s_raw[0] if isinstance(a_s_raw, tuple) else a_s_raw).float()
                    attn_s_list.append(a_s)
                    tgt_a_list.append(y_at.float() - x_s.float())

                beta_a = _fit_channel_beta(attn_s_list, tgt_a_list, vector_beta=vector_beta)
                beta_a_dev = beta_a if isinstance(beta_a, float) else beta_a.to(device=x_s_list[0].device, dtype=torch.float32)
                mlp_s_list: List[torch.Tensor] = []
                tgt_m_list: List[torch.Tensor] = []
                for b_idx in range(n_batches):
                    x_s = x_s_list[b_idx]
                    x_mid = (x_s.float() + beta_a_dev * attn_s_list[b_idx]).to(dtype=x_s.dtype)
                    m_s = getattr(actual_base, m_n)(getattr(blk, mn_n)(x_mid)).float()
                    mlp_s_list.append(m_s)
                    tgt_m_list.append(y_ft_list[b_idx] - x_mid.float())
                beta_m = _fit_channel_beta(mlp_s_list, tgt_m_list, vector_beta=vector_beta)
                shared_blk = SharedLoopBlock(actual_base, blk, beta_attn=beta_a, beta_mlp=beta_m, own_norms=True)
            else:
                ds_list: List[torch.Tensor] = []
                dt_list: List[torch.Tensor] = []
                for b_idx in range(n_batches):
                    t_args, t_kwargs = block_templates[bi][b_idx]
                    y_t = _extract_primary(blk(*t_args, **t_kwargs))
                    x_s = student_h[b_idx]
                    if y_t is None or x_s is None:
                        continue
                    s_args, s_kwargs = _replace_primary(t_args, t_kwargs, x_s)
                    y_s = _extract_primary(actual_base(*s_args, **s_kwargs))
                    if y_s is None:
                        continue
                    ds_list.append((y_s - x_s).float())
                    dt_list.append((y_t - x_s).float())
                beta_g = _fit_channel_beta(ds_list, dt_list, vector_beta=vector_beta)
                shared_blk = SharedLoopBlock(actual_base, blk, beta_attn=beta_g, own_norms=False)

            dev_blk = next(blk.parameters()).device if any(True for _ in blk.parameters()) else torch.device("cpu")
            blocks[bi] = shared_blk.to(dev_blk)
            next_h = []
            for b_idx in range(n_batches):
                args, kwargs = block_templates[bi][b_idx]
                if student_h[b_idx] is not None:
                    args, kwargs = _replace_primary(args, kwargs, student_h[b_idx])
                out = shared_blk(*args, **kwargs)
                pt = _extract_primary(out)
                next_h.append(pt.detach().clone() if pt is not None else None)
            student_h = next_h
            block_templates[bi].clear()
            continue

        # 2. Linear-level modes (full-block or sub-block): optionally align loop target losslessly
        is_loop_mode = mode.startswith("loop_")
        is_sub_mode = mode.startswith("sub_loop_")
        sub_name: Optional[str] = None
        sub_prefix: Optional[str] = None
        base_lins: Dict[str, nn.Module] = {}
        extra_base_lins: Dict[str, nn.Module] = {}
        sub_base_mod: Optional[nn.Module] = None

        def _quick_block_grams(target_mod: nn.Module, tmpl_list: Sequence[Tuple[tuple, dict]]) -> Dict[str, torch.Tensor]:
            io_stub = [(a, kw, torch.empty(0)) for a, kw in tmpl_list]
            g_m, _ = _collect_block_grams_and_chol(target_mod, io_stub, damp_rel=damp_rel)
            return g_m

        if is_loop_mode:
            b_anchor_idx = loop_anchors[bi]
            if align_gauge and b_anchor_idx in base_snapshots:
                align_g = _quick_block_grams(blk, block_templates[bi]) if data_driven_align else None
                aligned_blk, _ = align_block_gauge(base_snapshots[b_anchor_idx], blk, grams=align_g)
                blocks[bi] = aligned_blk
                blk = aligned_blk
            actual_base = blocks[b_anchor_idx]
            base_lins = _collect_base_linears(actual_base)
            b2_idx = sec_anchors.get(bi)
            if b2_idx is not None and 0 <= b2_idx < bi:
                extra_base_lins = _collect_base_linears(blocks[b2_idx])
        elif is_sub_mode:
            sub_name, b_anchor_idx = sub_anchors[bi]
            sub_prefix = f"{sub_name}."
            actual_base_sub = _get_submodule(blocks[b_anchor_idx], sub_name)
            sub_base_mod = actual_base_sub
            if mode != "sub_loop_exact":
                if align_gauge and b_anchor_idx in base_snapshots:
                    t_base_sub = _get_submodule(base_snapshots[b_anchor_idx], sub_name)
                    sub_g = None
                    if data_driven_align:
                        full_g = _quick_block_grams(blk, block_templates[bi])
                        sub_g = {
                            k[len(sub_name) + 1 :]: v
                            for k, v in full_g.items()
                            if k.startswith(sub_name + ".")
                        }
                    aligned_sub, _ = align_block_gauge(t_base_sub, _get_submodule(blk, sub_name), grams=sub_g)
                    _set_submodule(blk, sub_name, aligned_sub)
                    if bi in base_snapshots:
                        snap_copy = copy.deepcopy(base_snapshots[bi]).eval()
                        _set_submodule(snap_copy, sub_name, copy.deepcopy(aligned_sub).eval())
                        base_snapshots[bi] = snap_copy
                raw_sub_lins = _collect_base_linears(actual_base_sub)
                base_lins = {
                    (f"{sub_name}.{k}" if k else sub_name): v for k, v in raw_sub_lins.items()
                }

        lin_map: Dict[str, nn.Linear] = {}
        for sub, m in list(blk.named_modules()):
            if not isinstance(m, nn.Linear) or int(m.in_features) < min_in_features:
                continue
            if mode == "sub_loop_exact" and sub_name is not None:
                if sub == sub_name or (sub_prefix is not None and sub.startswith(sub_prefix)):
                    continue
            lin_map[sub] = m

        # If `sub_loop_exact`, also capture teacher outputs of `blk.<sub_name>` for closed-form gate fitting
        sub_y_teacher: List[torch.Tensor] = []
        sub_t_hook = None
        if mode == "sub_loop_exact" and sub_name is not None:
            tgt_sub_mod = _get_submodule(blk, sub_name)

            def _sub_th(_m: nn.Module, _inp: tuple, out: Any):
                pt = _extract_primary(out)
                if pt is not None:
                    sub_y_teacher.append(pt.detach().clone())

            sub_t_hook = tgt_sub_mod.register_forward_hook(_sub_th)

        # Capture teacher inputs X_t & intra-block firing groups
        x_teacher: Dict[str, List[torch.Tensor]] = {sub: [] for sub in lin_map}
        firing_groups: List[List[str]] = []
        seen_order: Dict[int, List[str]] = {}
        # Hold references to batch-0 input tensors so the allocator cannot recycle data_ptr()
        # across sequential sub-stages (e.g. attn.Wo vs mlp.w_act).
        batch0_alive: List[torch.Tensor] = []
        t_hooks = []
        for sub, m in lin_map.items():

            def _make_th(s: str):
                def _th(_m: nn.Module, inp: tuple, _out: Any):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x_teacher[s].append(_subsample_2d(inp[0]))
                    if len(x_teacher[s]) == 1 and intra_block:
                        ptr = inp[0].data_ptr()
                        if ptr not in seen_order:
                            batch0_alive.append(inp[0].detach())
                            grp: List[str] = []
                            seen_order[ptr] = grp
                            firing_groups.append(grp)
                        seen_order[ptr].append(s)

                return _th

            t_hooks.append(m.register_forward_hook(_make_th(sub)))
        try:
            for b_idx in range(n_batches):
                args, kwargs = block_templates[bi][b_idx]
                blk(*args, **kwargs)
                if b_idx == 0:
                    batch0_alive.clear()
        finally:
            batch0_alive.clear()
            for h in t_hooks:
                h.remove()
            if sub_t_hook is not None:
                sub_t_hook.remove()

        if not intra_block or not firing_groups:
            firing_groups = [list(lin_map.keys())]

        centroid_by_lin: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, float]]] = (
            _collect_follower_centroid_data(bi)
            if (joint_centroid and not is_loop_mode)
            else {}
        )

        # Lockstep (X_t, X_s) asymmetric quantization per firing group
        for grp_subs in firing_groups:
            active_subs = [s for s in grp_subs if x_teacher.get(s)]
            if not active_subs:
                continue
            x_student: Dict[str, List[torch.Tensor]] = {s: [] for s in active_subs}
            s_hooks = []
            for s in active_subs:
                mod_s = _get_submodule(blk, s) if s else blk

                def _make_sh(sn: str):
                    def _sh(_m: nn.Module, inp: tuple, _out: Any):
                        if inp and isinstance(inp[0], torch.Tensor):
                            x_student[sn].append(_subsample_2d(inp[0]))

                    return _sh

                s_hooks.append(mod_s.register_forward_hook(_make_sh(s)))
            try:
                for b_idx in range(n_batches):
                    args, kwargs = block_templates[bi][b_idx]
                    if student_h[b_idx] is not None:
                        args, kwargs = _replace_primary(args, kwargs, student_h[b_idx])
                    blk(*args, **kwargs)
            finally:
                for h in s_hooks:
                    h.remove()

            # Compute shared Gram, cross-Gram, asymmetric delta_t, and Cholesky ONCE per firing group
            # when all siblings in `active_subs` share identical input dimensions (e.g. Q/K/V or Gate/Up).
            shared_gram_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            pending_trellis: Dict[str, List[Tuple[str, nn.Linear, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

            for s in active_subs:
                mod_s = lin_map[s]
                in_f = int(mod_s.in_features)
                if in_f in shared_gram_cache and intra_block:
                    g_hat, g_hat_reg, L_hat, delta_t = shared_gram_cache[in_f]
                    work_dev = g_hat.device
                    solve_dt = g_hat.dtype
                    w_d = mod_s.weight.detach().to(device=work_dev, dtype=solve_dt)
                    w_star = (w_d + w_d @ delta_t.T).to(dtype=solve_dt)
                else:
                    xt = torch.cat(x_teacher[s], dim=0)
                    xs = torch.cat(x_student[s], dim=0)
                    work_dev = xs.device
                    solve_dt = torch.float64 if work_dev.type != "mps" else torch.float32
                    n_tok = float(max(1, xs.shape[0]))
                    g_hat = ((xs.T @ xs) / n_tok).to(dtype=solve_dt)
                    g_hat = 0.5 * (g_hat + g_hat.T)
                    mean_d = max(float(torch.diagonal(g_hat).clamp_min(0.0).mean().item()), 1e-12)
                    lam = max(damp_rel * mean_d, 1e-10)
                    g_hat_reg = g_hat + lam * torch.eye(g_hat.shape[0], dtype=solve_dt, device=work_dev)
                    c_mat = ((xt.T @ xs) / n_tok).to(dtype=solve_dt)
                    delta_t = torch.linalg.solve(g_hat_reg, (c_mat - g_hat).T)
                    L_hat = _safe_cholesky(g_hat_reg, base_rel=1e-10)
                    w_d = mod_s.weight.detach().to(device=work_dev, dtype=solve_dt)
                    w_star = (w_d + w_d @ delta_t.T).to(dtype=solve_dt)
                    if intra_block:
                        shared_gram_cache[in_f] = (g_hat, g_hat_reg, L_hat, delta_t)

                fl_terms = centroid_by_lin.get(s)
                has_centroid = bool(fl_terms)
                if fl_terms:
                    w_star, g_hat, L_hat = compute_joint_centroid_target(
                        w_star, g_hat, fl_terms, damp_rel=damp_rel
                    )
                    mean_d = max(float(torch.diagonal(g_hat).clamp_min(0.0).mean().item()), 1e-12)
                    g_hat_reg = g_hat + max(damp_rel * mean_d, 1e-10) * torch.eye(g_hat.shape[0], dtype=solve_dt, device=work_dev)

                in_sub = (
                    is_sub_mode
                    and sub_name is not None
                    and (s == sub_name or (sub_prefix is not None and s.startswith(sub_prefix)))
                )
                eff_mode = mode
                if is_sub_mode:
                    if not in_sub:
                        eff_mode = "trellis_1bit"
                    elif mode == "sub_loop_ia3":
                        eff_mode = "loop_ia3"
                    elif mode.startswith("sub_loop_lrq4_r"):
                        eff_mode = "loop_lrq4_r" + mode.split("_r")[1]
                    elif mode.startswith("sub_loop_lrq_r"):
                        eff_mode = "loop_lrq_r" + mode.split("_r")[1]
                    elif mode == "sub_loop_1bit_cr":
                        eff_mode = "loop_1bit_cr"

                parsed_eff = _parse_lrq_mode(eff_mode)
                if eff_mode.startswith("trellis_"):
                    bm = eff_mode.split("trellis_")[1]
                    if not has_centroid and intra_block:
                        pending_trellis.setdefault(f"{bm}:{in_f}", []).append((s, mod_s, w_star, L_hat, g_hat))
                        continue
                    q_mod = _fit_trellis_from_wstar(
                        mod_s, w_star, L_hat, g_hat, bm,
                        group_size=group_size, scale_quant=scale_quant,
                        trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                        trellis_tile_n=trellis_tile_n, scale_refit_sweeps=scale_refit_sweeps,
                    )
                elif eff_mode == "loop_ia3":
                    b_mod = base_lins[s]
                    b_w = _dequantize_linear_weight(b_mod)
                    eb_m = [extra_base_lins[s]] if s in extra_base_lins else None
                    eb_w = [_dequantize_linear_weight(extra_base_lins[s])] if s in extra_base_lins else None
                    q_mod = _fit_diagonal_adapter(
                        w_star.float(), b_mod, b_w, g_hat_reg.float(),
                        extra_base_mods=eb_m, extra_base_weights=eb_w, bias=mod_s.bias, n_iters=3,
                    )
                elif parsed_eff is not None and parsed_eff[0] == "pure":
                    _, bits_v, rank = parsed_eff
                    q_mod = _fit_lrq_multi_ranks(
                        w_star.float(), (rank,), g_hat_reg.float(), bits_list=(bits_v,), bias=mod_s.bias
                    )[rank]
                elif parsed_eff is not None and parsed_eff[0] == "loop":
                    _, bits_v, rank = parsed_eff
                    b_mod = base_lins[s]
                    b_w = _dequantize_linear_weight(b_mod)
                    eb_m = [extra_base_lins[s]] if s in extra_base_lins else None
                    eb_w = [_dequantize_linear_weight(extra_base_lins[s])] if s in extra_base_lins else None
                    q_mod = _fit_lrq_multi_ranks(
                        w_star.float(), (rank,), g_hat_reg.float(),
                        bits_list=(bits_v,), base_mod=b_mod, base_weight=b_w,
                        extra_base_mods=eb_m, extra_base_weights=eb_w, bias=mod_s.bias,
                    )[rank]
                elif eff_mode == "loop_1bit_cr":
                    b_mod = base_lins[s]
                    q_mod = _fit_cross_residual_trellis_wstar(
                        mod_s, w_star, b_mod, L_hat, g_hat,
                        group_size=group_size, scale_quant=scale_quant,
                        trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                        trellis_tile_n=trellis_tile_n, scale_refit_sweeps=scale_refit_sweeps,
                    )
                else:
                    raise ValueError(f"Unsupported hybrid loop mode: {mode!r}")

                _set_submodule(blk, s, q_mod.to(mod_s.weight.device))

            # Batch-encode fused Trellis sibling projections (e.g. Q+K+V, Gate+Up) in one GPU call!
            for key, items in pending_trellis.items():
                bm = key.split(":")[0]
                subs_f = [it[0] for it in items]
                mods_f = [it[1] for it in items]
                wstars_f = [it[2] for it in items]
                L_shared = items[0][3]
                g_shared = items[0][4]
                q_mods = _fit_trellis_fused_siblings(
                    mods_f, wstars_f, L_shared, g_shared, bm,
                    group_size=group_size, scale_quant=scale_quant,
                    trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                    trellis_tile_n=trellis_tile_n, scale_refit_sweeps=scale_refit_sweeps,
                )
                for s_f, q_m in zip(subs_f, q_mods):
                    _set_submodule(blk, s_f, q_m)

        # Finalize `sub_loop_exact`: fit closed-form asymmetric scalar gate `beta` on student sub-block input
        if mode == "sub_loop_exact" and sub_name is not None and sub_base_mod is not None:
            sub_x_student: List[Tuple[tuple, dict]] = []
            tgt_sub_mod = _get_submodule(blk, sub_name)

            def _sub_pre(_m: nn.Module, args: tuple, kwargs: dict):
                sub_x_student.append((_clone_tree(args), _clone_tree(kwargs)))

            pre_h = tgt_sub_mod.register_forward_pre_hook(_sub_pre, with_kwargs=True)
            try:
                for b_idx in range(n_batches):
                    args, kwargs = block_templates[bi][b_idx]
                    if student_h[b_idx] is not None:
                        args, kwargs = _replace_primary(args, kwargs, student_h[b_idx])
                    blk(*args, **kwargs)
            finally:
                pre_h.remove()

            ys_list: List[torch.Tensor] = []
            yt_list: List[torch.Tensor] = []
            for (sa, skw), y_t in zip(sub_x_student, sub_y_teacher):
                y_s = _extract_primary(sub_base_mod(*sa, **skw))
                if y_s is None:
                    continue
                ys_list.append(y_s.detach().float())
                yt_list.append(y_t.detach().float())
            beta_s = _fit_channel_beta(ys_list, yt_list, vector_beta=vector_beta)
            dev_blk = next(blk.parameters()).device if any(True for _ in blk.parameters()) else torch.device("cpu")
            _set_submodule(blk, sub_name, SharedLoopSubBlock(sub_base_mod, beta=beta_s).to(dev_blk))

        # Propagate student_h through quantized block
        next_h = []
        for b_idx in range(n_batches):
            args, kwargs = block_templates[bi][b_idx]
            if student_h[b_idx] is not None:
                args, kwargs = _replace_primary(args, kwargs, student_h[b_idx])
            out = blk(*args, **kwargs)
            pt = _extract_primary(out)
            next_h.append(pt.detach().clone() if pt is not None else None)
        student_h = next_h
        block_templates[bi].clear()

    if was_training:
        model.train()
    return dict(counts)


def fold_blocks_hybrid(
    model: nn.Module,
    blocks_attr: str,
    run_calib_fn: Callable[[nn.Module], Any],
    *,
    budget_bytes: Optional[int] = None,
    budget_bpw: Optional[float] = None,
    budget_like_mode: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
    fisher_fn: Optional[Callable[[nn.Module], Iterable[Any]]] = None,
    fisher_mode: str = "kl_gn",
    fisher_probes: int = 4,
    full_rank_only: bool = True,
    allow_subblock_loops: bool = True,
    max_cluster_size: int = 2,
    allow_non_adjacent: bool = False,
    max_anchor_distance: int = 4,
    multi_base: bool = True,
    data_driven_align: bool = True,
    quantized_base_rd: bool = True,
    vector_beta: bool = True,
    joint_centroid: bool = True,
    centroid_max_follower_weight: float = 1.5,
    candidates: Optional[Sequence[str]] = None,
    mode_by_layer: Optional[Mapping[int, str]] = None,
    loop_anchors: Optional[Mapping[int, int]] = None,
    subblock_anchors: Optional[Mapping[int, Tuple[str, int]]] = None,
    secondary_anchors: Optional[Mapping[int, int]] = None,
    align_gauge: bool = True,
    damp_rel: float = 0.01,
    intra_block: bool = True,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    scale_refit_sweeps: int = 2,
    min_in_features: int = 16,
) -> LoopFoldReport:
    """One-call inter-layer loop folding: auto-detect (full-block + sub-block) -> gauge align
    -> Fisher RD allocate -> lockstep sequential asymmetric OBQ. Returns a `LoopFoldReport`.
    """
    blocks = _get_submodule(model, blocks_attr)
    indices = list(block_indices) if block_indices is not None else list(range(len(blocks)))
    orig_total_params = sum(p.numel() for i in indices for p in blocks[i].parameters())

    if mode_by_layer is not None:
        reports, pairs = detect_isomorphic_blocks(model)
        if loop_anchors is None:
            if allow_non_adjacent:
                anchors = select_similarity_anchors(
                    blocks,
                    reports,
                    blocks_attr,
                    set(indices),
                    max_cluster_size=max_cluster_size,
                    max_distance=max_anchor_distance,
                    align_gauge=align_gauge,
                )
            else:
                anchors = _select_non_chaining_anchors(
                    pairs, blocks_attr, set(indices), reports=reports, max_cluster_size=max_cluster_size
                )
        else:
            anchors = {int(k): int(v) for k, v in loop_anchors.items()}
        sub_anc = (
            (
                _select_subblock_anchors(
                    reports, blocks, blocks_attr, set(indices), anchors, max_cluster_size=max_cluster_size
                )
                if allow_subblock_loops
                else {}
            )
            if subblock_anchors is None
            else {int(k): (str(v[0]), int(v[1])) for k, v in subblock_anchors.items()}
        )
        sec_anc = (
            (_select_secondary_anchors(reports, blocks_attr, anchors, set(indices)) if multi_base else {})
            if secondary_anchors is None
            else {int(k): int(v) for k, v in secondary_anchors.items()}
        )
        m_map = {int(k): str(v) for k, v in mode_by_layer.items()}
        total_params = sum(p.numel() for i in indices for p in blocks[i].parameters())
        est_bytes = sum(
            block_mode_bytes(
                blocks[i], m_map[i],
                sub_name=(sub_anc[i][0] if i in sub_anc else None),
                vector_beta=vector_beta,
                n_extra_bases=(1 if i in sec_anc else 0),
                group_size=group_size, scale_quant=scale_quant,
                trellis_L=trellis_L, trellis_codebook=trellis_codebook,
                trellis_tile_n=trellis_tile_n, min_in_features=min_in_features,
            )
            for i in indices
            if i in m_map
        )
        report = LoopFoldReport(
            container=blocks_attr,
            block_indices=indices,
            loop_anchors=anchors,
            subblock_anchors=sub_anc,
            secondary_anchors=sec_anc,
            mode_by_layer=m_map,
            mode_histogram=dict(Counter(m_map.values())),
            total_bytes=est_bytes,
            budget_bytes=est_bytes,
            avg_bpw=round(8.0 * est_bytes / max(1, total_params), 4),
        )
    else:
        report = allocate_hybrid_loop_rates(
            model,
            blocks_attr,
            run_calib_fn,
            budget_bytes=budget_bytes,
            budget_bpw=budget_bpw,
            budget_like_mode=budget_like_mode,
            block_indices=indices,
            fisher_fn=fisher_fn,
            fisher_mode=fisher_mode,
            fisher_probes=fisher_probes,
            full_rank_only=full_rank_only,
            allow_subblock_loops=allow_subblock_loops,
            max_cluster_size=max_cluster_size,
            allow_non_adjacent=allow_non_adjacent,
            max_anchor_distance=max_anchor_distance,
            multi_base=multi_base,
            data_driven_align=data_driven_align,
            quantized_base_rd=quantized_base_rd,
            vector_beta=vector_beta,
            candidates=candidates,
            align_gauge=align_gauge,
            group_size=group_size,
            scale_quant=scale_quant,
            trellis_L=trellis_L,
            trellis_codebook=trellis_codebook,
            trellis_tile_n=trellis_tile_n,
            damp_rel=damp_rel,
            min_in_features=min_in_features,
        )

    exec_counts = quantize_blocks_hybrid_asymmetric(
        model,
        blocks_attr,
        run_calib_fn,
        report.mode_by_layer,
        report.loop_anchors,
        subblock_anchors=report.subblock_anchors,
        secondary_anchors=report.secondary_anchors,
        align_gauge=align_gauge,
        data_driven_align=data_driven_align,
        vector_beta=vector_beta,
        joint_centroid=joint_centroid,
        fisher_weights=report.fisher_block_weights or None,
        centroid_max_follower_weight=centroid_max_follower_weight,
        damp_rel=damp_rel,
        intra_block=intra_block,
        group_size=group_size,
        scale_quant=scale_quant,
        trellis_L=trellis_L,
        trellis_codebook=trellis_codebook,
        trellis_tile_n=trellis_tile_n,
        scale_refit_sweeps=scale_refit_sweeps,
        min_in_features=min_in_features,
    )
    report.executed_counts = exec_counts
    if joint_centroid:
        jb = sorted(
            {b for t, b in report.loop_anchors.items() if report.mode_by_layer.get(t, "").startswith("loop_")}
            | {b for t, (_, b) in report.subblock_anchors.items() if report.mode_by_layer.get(t, "").startswith("sub_loop_")}
        )
        report.joint_centroid_bases = jb
    # Refresh exact physical bytes post-execution (using original pre-folding parameter count!)
    actual_bytes = sum(block_physical_bytes(blocks[i]) for i in indices)
    report.total_bytes = actual_bytes
    if orig_total_params > 0:
        report.avg_bpw = round(8.0 * actual_bytes / orig_total_params, 4)
    return report
