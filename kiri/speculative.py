"""Calibrated Self-Speculative Draft Calibration & Shortlist Helpers (`kiri.speculative`).

Thin PyTorch orchestration for maximizing self-speculative acceptance rate `alpha` and
minimizing draft latency ratio `c = t_draft / t_target`:
  1. `select_draft_layers`: Greedy Draft&Verify layer selection choosing the exact `keep_layers`
     indices that maximize next-token Top-1 agreement with the full target model.
  2. `build_frequency_shortlist`: Builds frequency-ranked `int32[shortlist_vocab]` token map
     combining calibration corpus frequencies with BPE base merges for Shortlist `lm_head`.
  3. `inject_shortlist_into_bundle`: Appends `shortlist_ids` (`I32`) to an existing bundle's
     `model.safetensors` so C++23 `graph-gen-draft<lm_head_vocab=V;shortlist_ids_key=...>`
     gathers the exact frequency-ranked rows with zero re-quantization.
  4. `polish_draft_final_norm`: Ultra-lightweight Frozen-Code KL polish of a draft's `final_norm`
     weights (~4 KB) to boost acceptance rate `alpha` when aggressively skipping layers.
"""

from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_blocks(model: nn.Module, blocks_attr: str) -> nn.ModuleList:
    cur: Any = model
    for part in blocks_attr.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


@torch.no_grad()
def select_draft_layers(
    model: nn.Module,
    calib_batches: Sequence[torch.Tensor],
    *,
    blocks_attr: str = "model.layers",
    keep_layers: int = 8,
    protect_ends: Tuple[int, int] = (1, 1),
) -> Dict[str, Any]:
    """Greedy Draft&Verify layer selection maximizing next-token Top-1 agreement `alpha`.

    Starts from all `L` layers and iteratively drops the single layer whose removal leaves the
    highest next-token Top-1 match rate against the full target model on `calib_batches`.
    """
    blocks = _get_blocks(model, blocks_attr)
    n_layers = len(blocks)
    if keep_layers >= n_layers or keep_layers <= 0:
        return {"keep_layers": list(range(n_layers)), "top1_agreement": 1.0}

    was_training = model.training
    model.eval()
    target_preds = []
    for b in calib_batches:
        lg = model(b)
        if isinstance(lg, tuple):
            lg = lg[0]
        target_preds.append(lg.argmax(dim=-1).detach())

    active = set(range(n_layers))
    locked = set(range(min(protect_ends[0], n_layers))) | set(
        range(max(0, n_layers - protect_ends[1]), n_layers)
    )

    class _SkipHook:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def __call__(self, _mod: nn.Module, args: tuple, out: Any) -> Any:
            if self.idx not in active:
                x0 = args[0]
                return (x0, *out[1:]) if isinstance(out, tuple) else x0
            return out

    hooks = [blocks[i].register_forward_hook(_SkipHook(i)) for i in range(n_layers)]
    try:
        def _measure_top1() -> float:
            hits, tot = 0, 0
            for b, tp in zip(calib_batches, target_preds):
                lg = model(b)
                if isinstance(lg, tuple):
                    lg = lg[0]
                pred = lg.argmax(dim=-1)
                hits += int((pred == tp).sum().item())
                tot += int(tp.numel())
            return hits / max(1, tot)

        last_top1 = 1.0
        while len(active) > keep_layers:
            cands = sorted(i for i in active if i not in locked)
            if not cands:
                break
            best_drop = cands[0]
            best_score = -1.0
            for cand in cands:
                active.remove(cand)
                sc = _measure_top1()
                active.add(cand)
                if sc > best_score:
                    best_score = sc
                    best_drop = cand
            active.remove(best_drop)
            last_top1 = best_score
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    kept = sorted(active)
    return {
        "keep_layers": kept,
        "keep_layers_csv": ",".join(str(i) for i in kept),
        "top1_agreement": round(last_top1, 4),
    }


def build_frequency_shortlist(
    token_sequences: Sequence[Sequence[int]],
    vocab_size: int,
    shortlist_vocab: int = 8192,
) -> np.ndarray:
    """Build a frequency-ranked `int32[shortlist_vocab]` token ID table.

    Places observed corpus tokens first (sorted by descending frequency), then fills the
    remaining slots with the lowest BPE token IDs `0, 1, 2, ...` (which in BPE tokenizers
    correspond to the highest-frequency base merges).
    """
    v_short = min(int(shortlist_vocab), int(vocab_size))
    counts: Counter[int] = Counter()
    for seq in token_sequences:
        if isinstance(seq, torch.Tensor):
            vals = seq.detach().cpu().reshape(-1).tolist()
        else:
            vals = [int(x) for x in seq]
        for tid in vals:
            if 0 <= tid < vocab_size:
                counts[tid] += 1

    chosen: List[int] = []
    seen = set()
    for tid, _ in counts.most_common():
        if len(chosen) >= v_short:
            break
        chosen.append(int(tid))
        seen.add(int(tid))
    for tid in range(vocab_size):
        if len(chosen) >= v_short:
            break
        if tid not in seen:
            chosen.append(tid)
            seen.add(tid)
    return np.asarray(chosen, dtype=np.int32)


def inject_shortlist_into_bundle(
    weights_path: str | Path,
    shortlist_ids: np.ndarray,
    *,
    key: str = "draft_shortlist_ids",
) -> str:
    """Add `int32[V_short]` shortlist table into an existing `model.safetensors` file."""
    from safetensors.numpy import load_file, save_file

    wp = Path(weights_path)
    tensors = load_file(str(wp))
    tensors[key] = np.ascontiguousarray(shortlist_ids, dtype=np.int32)
    save_file(tensors, str(wp))
    return key


def polish_draft_final_norm(
    model: nn.Module,
    keep_layers: Sequence[int],
    calib_batches: Sequence[torch.Tensor],
    *,
    blocks_attr: str = "model.layers",
    norm_attr: str = "model.norm",
    steps: int = 80,
    lr: float = 2e-3,
) -> Dict[str, Any]:
    """Train ONLY a standalone copy of `final_norm.weight` (~4 KB) to match full target logits via KL.

    Returns `{"norm_weight": Tensor, "top1_before": float, "top1_after": float, "kl_before": float, "kl_after": float}`.
    """
    blocks = _get_blocks(model, blocks_attr)
    norm_mod = _get_blocks(model, norm_attr)
    keep_set = set(int(i) for i in keep_layers)
    n_layers = len(blocks)
    dev = next(norm_mod.parameters()).device

    was_training = model.training
    model.eval()
    with torch.no_grad():
        target_logits = []
        for b in calib_batches:
            lg = model(b)
            target_logits.append((lg[0] if isinstance(lg, tuple) else lg).detach().float())

    # Capture hidden states entering final_norm when ONLY `keep_set` layers are active
    class _Skip:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def __call__(self, _m: nn.Module, args: tuple, out: Any) -> Any:
            if self.idx not in keep_set:
                return (args[0], *out[1:]) if isinstance(out, tuple) else args[0]
            return out

    draft_hiddens: List[torch.Tensor] = []

    def _cap_norm_in(_m: nn.Module, inp: tuple, _out: Any) -> None:
        draft_hiddens.append(inp[0].detach().float())

    hooks = [blocks[i].register_forward_hook(_Skip(i)) for i in range(n_layers)]
    hn = norm_mod.register_forward_hook(_cap_norm_in)
    try:
        with torch.no_grad():
            for b in calib_batches:
                model(b)
    finally:
        hn.remove()
        for h in hooks:
            h.remove()

    eps = float(getattr(norm_mod, "eps", 1e-6))
    w_param = nn.Parameter(norm_mod.weight.detach().float().clone().to(dev))
    lm_head = model.lm_head

    def _eval_draft() -> Tuple[float, float]:
        kls, hits, tot = [], 0, 0
        with torch.no_grad():
            for h, t_lg in zip(draft_hiddens, target_logits):
                hn_out = F.rms_norm(h.to(dev), (w_param.numel(),), w_param, eps)
                s_lg = lm_head(hn_out.to(next(lm_head.parameters()).dtype if list(lm_head.parameters()) else torch.float32)).float()
                pt = F.softmax(t_lg.to(dev), dim=-1)
                kl = (pt * (F.log_softmax(t_lg.to(dev), dim=-1) - F.log_softmax(s_lg, dim=-1))).sum(dim=-1).mean()
                kls.append(float(kl.item()))
                hits += int((s_lg.argmax(dim=-1) == t_lg.to(dev).argmax(dim=-1)).sum().item())
                tot += int(t_lg.shape[0] * t_lg.shape[1])
        return sum(kls) / max(1, len(kls)), hits / max(1, tot)

    kl_b, top1_b = _eval_draft()
    opt = torch.optim.Adam([w_param], lr=lr)
    best_w = w_param.detach().clone()
    best_kl = kl_b

    for step in range(steps):
        idx = step % len(draft_hiddens)
        h = draft_hiddens[idx].to(dev)
        t_lg = target_logits[idx].to(dev)
        opt.zero_grad()
        hn_out = F.rms_norm(h, (w_param.numel(),), w_param, eps)
        s_lg = lm_head(hn_out).float()
        pt = F.softmax(t_lg, dim=-1)
        loss = (pt * (F.log_softmax(t_lg, dim=-1) - F.log_softmax(s_lg, dim=-1))).sum(dim=-1).mean()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, steps // 4) == 0 or step + 1 == steps:
            cur_kl, _ = _eval_draft()
            if cur_kl < best_kl:
                best_kl = cur_kl
                best_w = w_param.detach().clone()

    w_param.data.copy_(best_w)
    kl_a, top1_a = _eval_draft()
    if was_training:
        model.train()

    return {
        "norm_weight": best_w.cpu(),
        "kl_before": round(kl_b, 4),
        "kl_after": round(kl_a, 4),
        "top1_before": round(top1_b, 4),
        "top1_after": round(top1_a, 4),
    }


__all__ = [
    "select_draft_layers",
    "build_frequency_shortlist",
    "inject_shortlist_into_bundle",
    "polish_draft_final_norm",
]
