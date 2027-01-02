"""Zero-Distillation Intra-Layer Structural Folding & Gauge Smoothing (`kiri.intra_fold`).

Thin PyTorch orchestration layer delegating all heavy numerical kernels directly to the
standalone C++23 compute core (`engine/src/kiri_intra_fold.cpp` via `libkiri_optimizer` C ABI):

  1. `smooth_swiglu_gauge`: Exact lossless `up_proj <-> down_proj` channel scaling that absorbs
     SwiGLU massive activations before low-bit quantization (0 extra bytes, exact FP32 invariance).
  2. `fold_kv_heads`: Intra-layer GQA/MHA KV head merging (`num_kv_heads -> keep_kv_heads`)
     using C++23 Orthogonal Procrustes V/Wo alignment, exact bitmask-DP balanced clustering,
     energy-weighted K/V centroids, and C++23 FP64 Tikhonov-anchored `o_proj` ridge refit.
  3. `fold_mlp_neurons`: Intra-layer SwiGLU/GeGLU neuron folding & width compression (`d_ff -> keep`)
     computed end-to-end in C++23 (output-energy ranking, correlated dropped-neuron projection,
     and FP64 Tikhonov-anchored `down_proj` ridge refit).
  4. `factorize_joint_gated_mlp`: C++23 Gram-weighted joint `[W_gate; W_up]` SVD into a shared
     low-rank input bottleneck (`JointGatedMLP`) preserving exact SwiGLU/GeGLU gating nonlinearity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.optimizer.native_engine import (
    anchored_ridge_solve_native,
    factorize_joint_gated_mlp_native,
    factorize_linear_gram_svd_native,
    fold_kv_heads_native,
    fold_mlp_neurons_native,
    smooth_swiglu_gauge_native,
)


# ---------------------------------------------------------------------------
# Internal Helpers: Submodule Detection
# ---------------------------------------------------------------------------


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur: Any = root
    for part in path.split("."):
        if not part:
            continue
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = [p for p in path.split(".") if p]
    cur: Any = root
    for part in parts[:-1]:
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    last = parts[-1]
    if last.isdigit():
        cur[int(last)] = mod
    else:
        setattr(cur, last, mod)


def _find_gated_mlps(
    model: nn.Module,
    *,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
) -> List[Tuple[str, nn.Module, Tuple[str, str, str]]]:
    patterns = (
        ("gate_proj", "up_proj", "down_proj"),
        ("w_act", "w_gate", "Wo"),
        ("w1", "w3", "w2"),
    )
    allowed_prefixes: Optional[Tuple[str, ...]] = None
    if blocks_attr is not None:
        blocks = _get_submodule(model, blocks_attr)
        idxs = list(block_indices) if block_indices is not None else list(range(len(blocks)))
        allowed_prefixes = tuple(f"{blocks_attr}.{i}" for i in idxs)

    out: List[Tuple[str, nn.Module, Tuple[str, str, str]]] = []
    for name, mod in model.named_modules():
        if allowed_prefixes is not None and not any(
            name == p or name.startswith(p + ".") for p in allowed_prefixes
        ):
            continue
        for g_a, u_a, d_a in patterns:
            gm = getattr(mod, g_a, None)
            um = getattr(mod, u_a, None)
            dm = getattr(mod, d_a, None)
            if isinstance(gm, nn.Linear) and isinstance(um, nn.Linear) and isinstance(dm, nn.Linear):
                if gm.out_features == um.out_features == dm.in_features and gm.in_features == um.in_features:
                    out.append((name, mod, (g_a, u_a, d_a)))
                    break
    return out


def _find_gqa_attentions(
    model: nn.Module,
    *,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
) -> List[Tuple[str, nn.Module, Tuple[str, str, str, str]]]:
    patterns = (
        ("q_proj", "k_proj", "v_proj", "o_proj"),
        ("q", "k", "v", "o"),
    )
    allowed_prefixes: Optional[Tuple[str, ...]] = None
    if blocks_attr is not None:
        blocks = _get_submodule(model, blocks_attr)
        idxs = list(block_indices) if block_indices is not None else list(range(len(blocks)))
        allowed_prefixes = tuple(f"{blocks_attr}.{i}" for i in idxs)

    out: List[Tuple[str, nn.Module, Tuple[str, str, str, str]]] = []
    for name, mod in model.named_modules():
        if allowed_prefixes is not None and not any(
            name == p or name.startswith(p + ".") for p in allowed_prefixes
        ):
            continue
        for qa, ka, va, oa in patterns:
            qm = getattr(mod, qa, None)
            km = getattr(mod, ka, None)
            vm = getattr(mod, va, None)
            om = getattr(mod, oa, None)
            if all(isinstance(m, nn.Linear) for m in (qm, km, vm, om)):
                out.append((name, mod, (qa, ka, va, oa)))
                break
    return out


# ---------------------------------------------------------------------------
# 1. SwiGLU `up_proj <-> down_proj` Lossless Gauge Smoothing (C++23 Core)
# ---------------------------------------------------------------------------


@dataclass
class SmoothSwiGLUReport:
    num_layers: int = 0
    alpha: float = 0.5
    max_scale_applied: float = 1.0
    min_scale_applied: float = 1.0
    spike_ratio_before: float = 1.0
    spike_ratio_after: float = 1.0


@torch.no_grad()
def smooth_swiglu_gauge(
    model: nn.Module,
    calibrate: Callable[[nn.Module], Any],
    *,
    alpha: float = 0.5,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
    group_size: int = 64,
    clamp_range: Tuple[float, float] = (0.125, 8.0),
) -> SmoothSwiGLUReport:
    """Apply exact lossless `up_proj <-> down_proj` diagonal gauge smoothing via C++23 core."""
    mlps = _find_gated_mlps(model, blocks_attr=blocks_attr, block_indices=block_indices)
    if not mlps:
        return SmoothSwiGLUReport(alpha=float(alpha))

    sq_sum: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []
    for path, mod, (_g_a, _u_a, d_a) in mlps:
        dm = getattr(mod, d_a)

        def _mk(p: str):
            def _h(_m: nn.Module, inp: tuple, _out: Any) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                ss = (x * x).sum(dim=0)
                sq_sum[p] = sq_sum[p] + ss if p in sq_sum else ss
                counts[p] = counts.get(p, 0) + int(x.shape[0])

            return _h

        hooks.append(dm.register_forward_hook(_mk(path)))

    was_training = model.training
    model.eval()
    try:
        calibrate(model)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    max_s, min_s = 1.0, 1.0
    before_ratios: List[float] = []
    after_ratios: List[float] = []
    applied = 0

    for path, mod, (_g_a, u_a, d_a) in mlps:
        if path not in sq_sum or counts.get(path, 0) <= 0:
            continue
        um: nn.Linear = getattr(mod, u_a)
        dm: nn.Linear = getattr(mod, d_a)
        rms_np = torch.sqrt((sq_sum[path] / float(counts[path])).clamp_min(1e-12)).cpu().numpy()
        wd_np = dm.weight.detach().float().cpu().numpy()

        scales_np, sb, sa = smooth_swiglu_gauge_native(
            rms_np,
            wd_np,
            alpha=float(alpha),
            group_size=int(group_size),
            clamp_min=lo,
            clamp_max=hi,
        )
        before_ratios.append(sb)
        after_ratios.append(sa)

        s = torch.from_numpy(scales_np)
        s_u = s.to(device=um.weight.device, dtype=um.weight.dtype)
        s_d = s.to(device=dm.weight.device, dtype=dm.weight.dtype)
        um.weight.div_(s_u[:, None])
        if um.bias is not None:
            um.bias.div_(s_u)
        dm.weight.mul_(s_d[None, :])

        max_s = max(max_s, float(scales_np.max()))
        min_s = min(min_s, float(scales_np.min()))
        applied += 1

    return SmoothSwiGLUReport(
        num_layers=applied,
        alpha=float(alpha),
        max_scale_applied=round(max_s, 4),
        min_scale_applied=round(min_s, 4),
        spike_ratio_before=round(sum(before_ratios) / max(1, len(before_ratios)), 2),
        spike_ratio_after=round(sum(after_ratios) / max(1, len(after_ratios)), 2),
    )


# ---------------------------------------------------------------------------
# 2. Intra-Layer GQA / MHA KV Head Folding (C++23 Core)
# ---------------------------------------------------------------------------


@dataclass
class KVHeadFoldReport:
    num_layers_folded: int = 0
    orig_kv_heads: int = 0
    new_kv_heads: int = 0
    kv_cache_reduction_pct: float = 0.0
    mean_pair_similarity: float = 0.0
    per_layer_clusters: Dict[str, List[List[int]]] = field(default_factory=dict)


@torch.no_grad()
def fold_kv_heads(
    model: nn.Module,
    calibrate: Callable[[nn.Module], Any],
    *,
    keep_kv_heads: int,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
    k_weight: float = 0.5,
    v_weight: float = 0.5,
    align_v_procrustes: bool = True,
    refit_o_proj: bool = True,
    damp_rel: float = 1e-2,
    max_calib_tokens: int = 4096,
) -> KVHeadFoldReport:
    """Fold KV heads inside each GQA/MHA attention layer (`num_kv_heads -> keep_kv_heads`) via C++23."""
    attns = _find_gqa_attentions(model, blocks_attr=blocks_attr, block_indices=block_indices)
    if not attns:
        return KVHeadFoldReport(new_kv_heads=int(keep_kv_heads))

    layer_data: Dict[str, Dict[str, Any]] = {}
    hooks = []
    for path, mod, (qa, ka, va, oa) in attns:
        n_q = int(getattr(mod, "num_heads", 0) or getattr(mod, "num_attention_heads", 0))
        n_kv = int(getattr(mod, "num_kv_heads", 0) or getattr(mod, "num_key_value_heads", 0) or n_q)
        dh = int(getattr(mod, "head_dim", 0) or (getattr(mod, qa).out_features // max(1, n_q)))
        if n_kv <= keep_kv_heads or n_kv % keep_kv_heads != 0 or n_q % keep_kv_heads != 0:
            continue
        layer_data[path] = {
            "mod": mod,
            "attrs": (qa, ka, va, oa),
            "n_q": n_q,
            "n_kv": n_kv,
            "dh": dh,
            "calls": [],
            "k_list": [],
            "v_list": [],
            "n_tok": 0,
        }

        def _mk_attn_hook(p: str):
            def _h(_m: nn.Module, args: tuple, kwargs: dict, out: Any) -> None:
                d = layer_data[p]
                if not args or not isinstance(args[0], torch.Tensor):
                    return
                x0 = args[0].detach()
                y0 = out[0].detach() if isinstance(out, (tuple, list)) else out.detach()
                c_args = tuple(a.detach().clone() if isinstance(a, torch.Tensor) else a for a in args)
                c_kwargs = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                    for k, v in kwargs.items()
                }
                d["calls"].append((c_args, c_kwargs, y0.clone()))
                if d["n_tok"] < max_calib_tokens:
                    km: nn.Linear = getattr(_m, d["attrs"][1])
                    vm: nn.Linear = getattr(_m, d["attrs"][2])
                    kn = getattr(_m, "k_norm", None)
                    k_raw = km(x0).reshape(-1, d["n_kv"], d["dh"])
                    if kn is not None:
                        k_raw = kn(k_raw)
                    v_raw = vm(x0).reshape(-1, d["n_kv"], d["dh"])
                    take = min(int(k_raw.shape[0]), max_calib_tokens - d["n_tok"])
                    d["k_list"].append(k_raw[:take].float().cpu())
                    d["v_list"].append(v_raw[:take].float().cpu())
                    d["n_tok"] += take

            return _h

        hooks.append(mod.register_forward_hook(_mk_attn_hook(path), with_kwargs=True))

    was_training = model.training
    model.eval()
    try:
        calibrate(model)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    folded = 0
    orig_kv_ref = 0
    sims_all: List[float] = []
    clusters_out: Dict[str, List[List[int]]] = {}

    for path, d in layer_data.items():
        if not d["k_list"] or not d["calls"]:
            continue
        mod = d["mod"]
        qa, ka, va, oa = d["attrs"]
        qm: nn.Linear = getattr(mod, qa)
        km: nn.Linear = getattr(mod, ka)
        vm: nn.Linear = getattr(mod, va)
        om: nn.Linear = getattr(mod, oa)
        n_q, n_kv, dh = d["n_q"], d["n_kv"], d["dh"]
        orig_kv_ref = n_kv
        dev = km.weight.device
        w_dt = km.weight.dtype

        k_np = torch.cat(d["k_list"], dim=0).contiguous().numpy()
        v_np = torch.cat(d["v_list"], dim=0).contiguous().numpy()
        d["k_list"].clear()
        d["v_list"].clear()

        native_res = fold_kv_heads_native(
            k_np,
            v_np,
            qm.weight.detach().float().cpu().numpy(),
            qm.bias.detach().float().cpu().numpy() if qm.bias is not None else None,
            km.weight.detach().float().cpu().numpy(),
            km.bias.detach().float().cpu().numpy() if km.bias is not None else None,
            vm.weight.detach().float().cpu().numpy(),
            vm.bias.detach().float().cpu().numpy() if vm.bias is not None else None,
            om.weight.detach().float().cpu().numpy(),
            n_q=n_q,
            n_kv=n_kv,
            keep_kv=int(keep_kv_heads),
            dh=dh,
            k_weight=float(k_weight),
            v_weight=float(v_weight),
            align_v_procrustes=bool(align_v_procrustes),
        )
        clusters_out[path] = native_res["clusters"]
        sims_all.append(native_res["mean_pair_similarity"])

        # Write back permuted Q, merged K/V, and rotated/permuted O weights
        qm.weight.copy_(torch.from_numpy(native_res["w_q"]).to(device=dev, dtype=w_dt))
        if qm.bias is not None and native_res["b_q"] is not None:
            qm.bias.copy_(torch.from_numpy(native_res["b_q"]).to(device=dev, dtype=w_dt))

        new_k = nn.Linear(km.in_features, int(keep_kv_heads) * dh, bias=(km.bias is not None), device=dev, dtype=w_dt)
        new_v = nn.Linear(vm.in_features, int(keep_kv_heads) * dh, bias=(vm.bias is not None), device=dev, dtype=w_dt)
        new_k.weight.copy_(torch.from_numpy(native_res["w_k"]).to(device=dev, dtype=w_dt))
        new_v.weight.copy_(torch.from_numpy(native_res["w_v"]).to(device=dev, dtype=w_dt))
        if new_k.bias is not None and native_res["b_k"] is not None:
            new_k.bias.copy_(torch.from_numpy(native_res["b_k"]).to(device=dev, dtype=w_dt))
        if new_v.bias is not None and native_res["b_v"] is not None:
            new_v.bias.copy_(torch.from_numpy(native_res["b_v"]).to(device=dev, dtype=w_dt))
        setattr(mod, ka, new_k)
        setattr(mod, va, new_v)
        om.weight.copy_(torch.from_numpy(native_res["w_o"]).to(device=dev, dtype=w_dt))

        if hasattr(mod, "num_kv_heads"):
            mod.num_kv_heads = int(keep_kv_heads)
        if hasattr(mod, "num_key_value_heads"):
            mod.num_key_value_heads = int(keep_kv_heads)

        # Closed-form C++23 FP64 Tikhonov-anchored ridge refit of o_proj against teacher attention output
        if refit_o_proj:
            z_box: List[torch.Tensor] = []

            def _cap_o_in(_m: nn.Module, inp: tuple, _out: Any) -> None:
                if inp and isinstance(inp[0], torch.Tensor):
                    z_box.append(inp[0].detach())

            ho = om.register_forward_hook(_cap_o_in)
            acc_dt = torch.float32 if dev.type == "mps" else torch.float64
            xtx = torch.zeros((om.in_features, om.in_features), device=dev, dtype=acc_dt)
            ytx = torch.zeros((om.out_features, om.in_features), device=dev, dtype=acc_dt)
            try:
                for c_args, c_kwargs, y_ref in d["calls"]:
                    z_box.clear()
                    mod(*c_args, **c_kwargs)
                    if not z_box:
                        continue
                    z = z_box[0].reshape(-1, om.in_features).to(device=dev, dtype=acc_dt)
                    y = y_ref.reshape(-1, om.out_features).to(device=dev, dtype=acc_dt)
                    if om.bias is not None:
                        y = y - om.bias.detach().to(device=dev, dtype=acc_dt)[None, :]
                    xtx += z.T @ z
                    ytx += y.T @ z
            finally:
                ho.remove()
            w_refit_np = anchored_ridge_solve_native(
                xtx.double().cpu().numpy(),
                ytx.double().cpu().numpy(),
                om.weight.detach().double().cpu().numpy(),
                damp_rel=float(damp_rel),
            )
            om.weight.copy_(torch.from_numpy(w_refit_np).to(device=dev, dtype=w_dt))

        cfg = getattr(model, "config", None)
        if cfg is not None and hasattr(cfg, "num_key_value_heads") and block_indices is None:
            cfg.num_key_value_heads = int(keep_kv_heads)

        folded += 1

    red_pct = 100.0 * (1.0 - float(keep_kv_heads) / float(max(1, orig_kv_ref))) if orig_kv_ref > 0 else 0.0
    return KVHeadFoldReport(
        num_layers_folded=folded,
        orig_kv_heads=orig_kv_ref,
        new_kv_heads=int(keep_kv_heads),
        kv_cache_reduction_pct=round(red_pct, 2),
        mean_pair_similarity=round(sum(sims_all) / max(1, len(sims_all)), 4),
        per_layer_clusters=clusters_out,
    )


# ---------------------------------------------------------------------------
# 3. Intra-Layer SwiGLU Neuron Folding & Width Compression (C++23 Core)
# ---------------------------------------------------------------------------


@dataclass
class NeuronFoldReport:
    num_layers_folded: int = 0
    orig_width: int = 0
    new_width: int = 0
    width_reduction_pct: float = 0.0
    neurons_merged_avg: float = 0.0


@torch.no_grad()
def fold_mlp_neurons(
    model: nn.Module,
    calibrate: Callable[[nn.Module], Any],
    *,
    keep_ratio: float = 0.75,
    align_multiple: int = 64,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
    merge_similar: bool = True,
    merge_min_cosine: float = 0.25,
    refit_down_proj: bool = True,
    damp_rel: float = 1e-2,
    max_calib_tokens: int = 4096,
) -> NeuronFoldReport:
    """Fold & compress SwiGLU/GeGLU MLP width (`d_ff -> keep_width`) end-to-end in C++23."""
    mlps = _find_gated_mlps(model, blocks_attr=blocks_attr, block_indices=block_indices)
    if not mlps:
        return NeuronFoldReport()

    act_bufs: Dict[str, List[torch.Tensor]] = {p: [] for p, _, _ in mlps}
    tok_counts: Dict[str, int] = {p: 0 for p, _, _ in mlps}
    hooks = []
    for path, mod, (_ga, _ua, da) in mlps:
        dm = getattr(mod, da)

        def _mk(p: str):
            def _h(_m: nn.Module, inp: tuple, _out: Any) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return
                if tok_counts[p] >= max_calib_tokens:
                    return
                a = inp[0].detach().reshape(-1, inp[0].shape[-1])
                take = min(int(a.shape[0]), max_calib_tokens - tok_counts[p])
                act_bufs[p].append(a[:take].float().cpu())
                tok_counts[p] += take

            return _h

        hooks.append(dm.register_forward_hook(_mk(path)))

    was_training = model.training
    model.eval()
    try:
        calibrate(model)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    folded = 0
    orig_w = 0
    new_w = 0
    merged_counts: List[int] = []

    for path, mod, (ga, ua, da) in mlps:
        if not act_bufs[path]:
            continue
        gm: nn.Linear = getattr(mod, ga)
        um: nn.Linear = getattr(mod, ua)
        dm: nn.Linear = getattr(mod, da)
        d_ff = int(dm.in_features)
        d_model = int(dm.out_features)
        dev = dm.weight.device
        w_dt = dm.weight.dtype

        keep_k = max(align_multiple, int(round((d_ff * float(keep_ratio)) / align_multiple)) * align_multiple)
        keep_k = min(d_ff, keep_k)
        if keep_k >= d_ff:
            continue
        orig_w = d_ff
        new_w = keep_k

        act_np = torch.cat(act_bufs[path], dim=0).contiguous().numpy()
        act_bufs[path].clear()

        native_res = fold_mlp_neurons_native(
            act_np,
            gm.weight.detach().float().cpu().numpy(),
            gm.bias.detach().float().cpu().numpy() if gm.bias is not None else None,
            um.weight.detach().float().cpu().numpy(),
            um.bias.detach().float().cpu().numpy() if um.bias is not None else None,
            dm.weight.detach().float().cpu().numpy(),
            keep_k=keep_k,
            merge_similar=bool(merge_similar),
            merge_min_cosine=float(merge_min_cosine),
            refit_down_proj=bool(refit_down_proj),
            damp_rel=float(damp_rel),
        )
        merged_counts.append(int(native_res["merged_count"]))

        new_g = nn.Linear(gm.in_features, keep_k, bias=(gm.bias is not None), device=dev, dtype=w_dt)
        new_u = nn.Linear(um.in_features, keep_k, bias=(um.bias is not None), device=dev, dtype=w_dt)
        new_d = nn.Linear(keep_k, d_model, bias=(dm.bias is not None), device=dev, dtype=w_dt)
        new_g.weight.copy_(torch.from_numpy(native_res["w_gate"]).to(device=dev, dtype=w_dt))
        new_u.weight.copy_(torch.from_numpy(native_res["w_up"]).to(device=dev, dtype=w_dt))
        new_d.weight.copy_(torch.from_numpy(native_res["w_down"]).to(device=dev, dtype=w_dt))
        if new_g.bias is not None and native_res["b_gate"] is not None:
            new_g.bias.copy_(torch.from_numpy(native_res["b_gate"]).to(device=dev, dtype=w_dt))
        if new_u.bias is not None and native_res["b_up"] is not None:
            new_u.bias.copy_(torch.from_numpy(native_res["b_up"]).to(device=dev, dtype=w_dt))
        if dm.bias is not None and new_d.bias is not None:
            new_d.bias.copy_(dm.bias.detach())

        setattr(mod, ga, new_g)
        setattr(mod, ua, new_u)
        setattr(mod, da, new_d)
        folded += 1

    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "intermediate_size") and block_indices is None and new_w > 0:
        cfg.intermediate_size = int(new_w)

    red_pct = 100.0 * (1.0 - float(new_w) / float(max(1, orig_w))) if orig_w > 0 else 0.0
    return NeuronFoldReport(
        num_layers_folded=folded,
        orig_width=orig_w,
        new_width=new_w,
        width_reduction_pct=round(red_pct, 2),
        neurons_merged_avg=round(sum(merged_counts) / max(1, len(merged_counts)), 1),
    )


# ---------------------------------------------------------------------------
# 4. Joint Gate+Up Input Bottleneck Factorization (C++23 Gram-SVD Core)
# ---------------------------------------------------------------------------


class JointGatedMLP(nn.Module):
    """Graph-IR-native gated MLP with a shared Gram-weighted SVD input bottleneck `shared_in`.

    Computes:
        h = shared_in(x)                          # [..., r]
        y = down_proj(act(gate_proj(h)) * up_proj(h))

    Uses strictly standard `nn.Linear` children (`shared_in`, `gate_proj`, `up_proj`, `down_proj`),
    so all KIRI quantizers (`4bit`, `Col-Trellis`, `polish_model`) and `kiri-runtime` Graph IR
    exporters work out of the box with zero new opcodes.
    """

    def __init__(
        self,
        shared_in: nn.Linear,
        gate_proj: nn.Linear,
        up_proj: nn.Linear,
        down_proj: nn.Linear,
        *,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.shared_in = shared_in
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.activation = str(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.shared_in(x)
        g = self.gate_proj(h)
        u = self.up_proj(h)
        act = F.gelu(g) if self.activation == "gelu" else F.silu(g)
        return self.down_proj(act * u)


@dataclass
class JointMLPInputReport:
    num_layers_factorized: int = 0
    in_features: int = 0
    bottleneck_rank: int = 0
    param_reduction_pct: float = 0.0


@torch.no_grad()
def factorize_joint_gated_mlp(
    model: nn.Module,
    calibrate: Callable[[nn.Module], Any],
    *,
    rank: Optional[int] = None,
    rank_ratio: float = 0.65,
    align_multiple: int = 32,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
    activation: str = "silu",
    damp_rel: float = 1e-2,
) -> JointMLPInputReport:
    """Factorize `[W_gate; W_up]` jointly via C++23 Gram-weighted SVD into `JointGatedMLP`."""
    mlps = _find_gated_mlps(model, blocks_attr=blocks_attr, block_indices=block_indices)
    if not mlps:
        return JointMLPInputReport()

    grams: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []
    for path, mod, (ga, _ua, _da) in mlps:
        gm = getattr(mod, ga)

        def _mk(p: str):
            def _h(_m: nn.Module, inp: tuple, _out: Any) -> None:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                g = (x.T @ x).to(dtype=torch.float32 if x.device.type == "mps" else torch.float64)
                grams[p] = grams[p] + g if p in grams else g
                counts[p] = counts.get(p, 0) + int(x.shape[0])

            return _h

        hooks.append(gm.register_forward_hook(_mk(path)))

    was_training = model.training
    model.eval()
    try:
        calibrate(model)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    n_fact = 0
    in_f_ref = 0
    r_ref = 0
    orig_p_tot = 0
    new_p_tot = 0

    for path, mod, (ga, ua, da) in mlps:
        if path not in grams or counts.get(path, 0) <= 0:
            continue
        gm: nn.Linear = getattr(mod, ga)
        um: nn.Linear = getattr(mod, ua)
        dm: nn.Linear = getattr(mod, da)
        d_in = int(gm.in_features)
        d_ff = int(gm.out_features)
        dev = gm.weight.device
        w_dt = gm.weight.dtype

        if rank is not None:
            r = int(rank)
        else:
            r = max(align_multiple, int(round((d_in * float(rank_ratio)) / align_multiple)) * align_multiple)
        r = min(r, d_in - 1, 2 * d_ff)
        orig_gu = 2 * d_ff * d_in
        new_gu = r * d_in + 2 * d_ff * r
        if new_gu >= orig_gu or r <= 0:
            continue

        in_f_ref = d_in
        r_ref = r
        orig_p_tot += orig_gu
        new_p_tot += new_gu

        g_np = (grams[path] / float(counts[path])).double().cpu().numpy()
        v_np, ug_np, uu_np = factorize_joint_gated_mlp_native(
            gm.weight.detach().float().cpu().numpy(),
            um.weight.detach().float().cpu().numpy(),
            g_np,
            rank=r,
            damp_rel=float(damp_rel),
        )

        lin_in = nn.Linear(d_in, r, bias=False, device=dev, dtype=w_dt)
        lin_g = nn.Linear(r, d_ff, bias=(gm.bias is not None), device=dev, dtype=w_dt)
        lin_u = nn.Linear(r, d_ff, bias=(um.bias is not None), device=dev, dtype=w_dt)
        lin_in.weight.copy_(torch.from_numpy(v_np).to(device=dev, dtype=w_dt))
        lin_g.weight.copy_(torch.from_numpy(ug_np).to(device=dev, dtype=w_dt))
        lin_u.weight.copy_(torch.from_numpy(uu_np).to(device=dev, dtype=w_dt))
        if gm.bias is not None and lin_g.bias is not None:
            lin_g.bias.copy_(gm.bias.detach())
        if um.bias is not None and lin_u.bias is not None:
            lin_u.bias.copy_(um.bias.detach())

        eff_act = "gelu" if (ga == "w_act" and activation == "silu") else activation
        new_mlp = JointGatedMLP(lin_in, lin_g, lin_u, dm, activation=eff_act)
        _set_submodule(model, path, new_mlp)
        n_fact += 1

    red_pct = 100.0 * (1.0 - float(new_p_tot) / float(max(1, orig_p_tot))) if orig_p_tot > 0 else 0.0
    return JointMLPInputReport(
        num_layers_factorized=n_fact,
        in_features=in_f_ref,
        bottleneck_rank=r_ref,
        param_reduction_pct=round(red_pct, 2),
    )


# ---------------------------------------------------------------------------
# 5. Lossless RMSNorm Weight Absorption (Pre-Quantization)
# ---------------------------------------------------------------------------


@dataclass
class AbsorbRMSNormReport:
    num_norms_absorbed: int = 0
    num_linears_updated: int = 0


@torch.no_grad()
def absorb_rms_norms(
    model: nn.Module,
    *,
    blocks_attr: Optional[str] = None,
    block_indices: Optional[Sequence[int]] = None,
) -> AbsorbRMSNormReport:
    """Losslessly absorb Transformer block `RMSNorm.weight` into downstream Q/K/V and Gate/Up linears.

    Sets each absorbed `RMSNorm.weight` to `1.0` so FP32 outputs remain mathematically identical
    and C++23 `FuseNormLinearPass` strips the unit gamma weight at Graph IR export time.
    """
    allowed_prefixes: Optional[Tuple[str, ...]] = None
    if blocks_attr is not None:
        blocks = _get_submodule(model, blocks_attr)
        idxs = list(block_indices) if block_indices is not None else list(range(len(blocks)))
        allowed_prefixes = tuple(f"{blocks_attr}.{i}" for i in idxs)

    norms_done = 0
    linears_done = 0

    def _try_absorb(norm_mod: Any, target_linears: Sequence[Any]) -> bool:
        nonlocal norms_done, linears_done
        if norm_mod is None or not hasattr(norm_mod, "weight"):
            return False
        # Skip LayerNorm (which also has bias or subtracts mean)
        if getattr(norm_mod, "bias", None) is not None or isinstance(norm_mod, nn.LayerNorm):
            return False
        w = norm_mod.weight
        if not isinstance(w, torch.Tensor) or w.ndim != 1:
            return False
        lins = [m for m in target_linears if isinstance(m, nn.Linear) and m.in_features == w.numel()]
        if len(lins) != len(target_linears) or not lins:
            return False
        gamma = w.detach().float()
        for lin in lins:
            lin.weight.mul_(gamma.to(device=lin.weight.device, dtype=lin.weight.dtype)[None, :])
            linears_done += 1
        w.fill_(1.0)
        norms_done += 1
        return True

    for name, mod in model.named_modules():
        if allowed_prefixes is not None and not any(
            name == p or name.startswith(p + ".") for p in allowed_prefixes
        ):
            continue
        # Attention pre-norm -> q_proj, k_proj, v_proj
        attn = getattr(mod, "self_attn", None) or getattr(mod, "attn", None)
        in_norm = getattr(mod, "input_layernorm", None) or getattr(mod, "norm1", None) or getattr(mod, "attn_norm", None)
        if attn is not None and in_norm is not None:
            qkv = [getattr(attn, a, None) for a in ("q_proj", "k_proj", "v_proj")]
            if all(isinstance(m, nn.Linear) for m in qkv):
                _try_absorb(in_norm, qkv)
        # MLP pre-norm -> gate_proj, up_proj (or shared_in for JointGatedMLP)
        mlp = getattr(mod, "mlp", None) or getattr(mod, "ffn", None)
        post_norm = (
            getattr(mod, "post_attention_layernorm", None)
            or getattr(mod, "norm2", None)
            or getattr(mod, "ffn_norm", None)
        )
        if mlp is not None and post_norm is not None:
            if isinstance(mlp, JointGatedMLP):
                _try_absorb(post_norm, [mlp.shared_in])
            else:
                gu = [getattr(mlp, a, None) for a in ("gate_proj", "up_proj")]
                if all(isinstance(m, nn.Linear) for m in gu):
                    _try_absorb(post_norm, gu)

    return AbsorbRMSNormReport(num_norms_absorbed=norms_done, num_linears_updated=linears_done)


# ---------------------------------------------------------------------------
# 6. Large-Vocab `lm_head` Gram-Weighted SVD Bottleneck (C++23 Core)
# ---------------------------------------------------------------------------


class BottleneckLinear(nn.Module):
    """Graph-IR-native two-stage low-rank linear (`proj_in: D -> r`, `proj_out: r -> V`)."""

    def __init__(self, proj_in: nn.Linear, proj_out: nn.Linear) -> None:
        super().__init__()
        self.proj_in = proj_in
        self.proj_out = proj_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.proj_in(x))


@dataclass
class LMHeadFactorizeReport:
    vocab_size: int = 0
    in_features: int = 0
    bottleneck_rank: int = 0
    param_reduction_pct: float = 0.0


@torch.no_grad()
def factorize_lm_head(
    model: nn.Module,
    calibrate: Optional[Callable[[nn.Module], Any]] = None,
    *,
    rank: Optional[int] = None,
    rank_ratio: float = 0.5,
    align_multiple: int = 32,
    attr_name: str = "lm_head",
    damp_rel: float = 1e-2,
) -> LMHeadFactorizeReport:
    """Factorize a large-vocab `lm_head` via C++23 Gram-weighted SVD into `BottleneckLinear`.

    Note: Unties `lm_head` from `embed_tokens` when tied (so `embed_tokens` remains intact)
    and replaces `model.<attr_name>` with two standard `nn.Linear` layers (`proj_in`, `proj_out`).
    """
    head = getattr(model, attr_name, None)
    if not isinstance(head, nn.Linear):
        return LMHeadFactorizeReport()
    v_sz, d_in = int(head.out_features), int(head.in_features)
    if rank is not None:
        r = int(rank)
    else:
        r = max(align_multiple, int(round((d_in * float(rank_ratio)) / align_multiple)) * align_multiple)
    r = min(r, d_in - 1, v_sz - 1)
    orig_p = v_sz * d_in
    new_p = r * d_in + v_sz * r
    if r <= 0 or new_p >= orig_p:
        return LMHeadFactorizeReport(vocab_size=v_sz, in_features=d_in, bottleneck_rank=d_in)

    gram_np = None
    if calibrate is not None:
        g_acc: List[torch.Tensor] = []
        cnt = [0]

        def _h(_m: nn.Module, inp: tuple, _out: Any) -> None:
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            g = (x.T @ x).to(dtype=torch.float32 if x.device.type == "mps" else torch.float64)
            if not g_acc:
                g_acc.append(g)
            else:
                g_acc[0] += g
            cnt[0] += int(x.shape[0])

        hk = head.register_forward_hook(_h)
        was_training = model.training
        model.eval()
        try:
            calibrate(model)
        finally:
            hk.remove()
            if was_training:
                model.train()
        if g_acc and cnt[0] > 0:
            gram_np = (g_acc[0] / float(cnt[0])).double().cpu().numpy()

    dev = head.weight.device
    w_dt = head.weight.dtype
    v_np, u_np = factorize_linear_gram_svd_native(
        head.weight.detach().float().cpu().numpy(),
        gram_np,
        rank=r,
        damp_rel=float(damp_rel),
    )
    proj_in = nn.Linear(d_in, r, bias=False, device=dev, dtype=w_dt)
    proj_out = nn.Linear(r, v_sz, bias=(head.bias is not None), device=dev, dtype=w_dt)
    proj_in.weight.copy_(torch.from_numpy(v_np).to(device=dev, dtype=w_dt))
    proj_out.weight.copy_(torch.from_numpy(u_np).to(device=dev, dtype=w_dt))
    if head.bias is not None and proj_out.bias is not None:
        proj_out.bias.copy_(head.bias.detach())

    setattr(model, attr_name, BottleneckLinear(proj_in, proj_out))
    red_pct = 100.0 * (1.0 - float(new_p) / float(orig_p))
    return LMHeadFactorizeReport(
        vocab_size=v_sz,
        in_features=d_in,
        bottleneck_rank=r,
        param_reduction_pct=round(red_pct, 2),
    )


__all__ = [
    "SmoothSwiGLUReport",
    "KVHeadFoldReport",
    "NeuronFoldReport",
    "JointGatedMLP",
    "JointMLPInputReport",
    "AbsorbRMSNormReport",
    "BottleneckLinear",
    "LMHeadFactorizeReport",
    "smooth_swiglu_gauge",
    "fold_kv_heads",
    "fold_mlp_neurons",
    "factorize_joint_gated_mlp",
    "absorb_rms_norms",
    "factorize_lm_head",
]
