"""KIRI QAT-STE & Distillation Loss Utilities (`kiri.polish`).

Provides:
  - `vocab_remapped_kl_loss` (FP32 masked KL with VocabRemapWrapper & multi-head dict support)
  - `masked_normalized_hidden_mse` (scale-normalized 1 - R^2 masked hidden MSE)
  - `enable_qat_ste` / `finalize_qat_ste` (LSQ STE toggle for QuantizedLinear/Conv1d/SeedVQ/Trellis/LRQ)
  - Re-exports the single canonical `polish_model` and `refine_trellis_codes` from `kiri.kit`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.quant import QuantizedConv1d, QuantizedLinear


def _extract_kept_ids(
    remap: Any = None,
    kept_vocab_ids: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> Optional[torch.Tensor]:
    if kept_vocab_ids is not None:
        return kept_vocab_ids.to(device=device, dtype=torch.long)
    if remap is not None and hasattr(remap, "new_to_orig"):
        return remap.new_to_orig.to(device=device, dtype=torch.long)
    return None


def _normalize_token_mask(
    mask: torch.Tensor,
    target_shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    m = mask.to(device=device, dtype=dtype)
    if m.ndim == len(target_shape) + 1 and m.shape[-1] == 1:
        m = m.squeeze(-1)
    if tuple(m.shape) != tuple(target_shape):
        raise ValueError(
            f"Token mask shape {tuple(mask.shape)} does not match expected shape {tuple(target_shape)}"
        )
    return m


def _single_vocab_kl(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    remap: Any = None,
    kept_vocab_ids: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    T = float(temperature)
    t_f = t_logits.float()
    s_f = s_logits.float()
    dev = s_f.device
    idx = _extract_kept_ids(remap=remap, kept_vocab_ids=kept_vocab_ids, device=dev)
    tok_shape = tuple(s_f.shape[:-1])
    norm_mask = _normalize_token_mask(mask, tok_shape, dev, torch.float32) if mask is not None else None

    if idx is not None and idx.numel() > 0:
        t_full_p = F.softmax(t_f / T, dim=-1)
        kept_mass = t_full_p.index_select(-1, idx).sum(dim=-1)
        dropped_per_tok = (1.0 - kept_mass).clamp_min(0.0)
        if norm_mask is not None:
            denom = norm_mask.sum().clamp_min(1.0)
            dropped_mass = float((dropped_per_tok * norm_mask).sum().item() / denom.item())
        else:
            dropped_mass = float(dropped_per_tok.mean().item())
        t_sub = t_f.index_select(-1, idx)
        if s_f.shape[-1] == t_f.shape[-1]:
            s_sub = s_f.index_select(-1, idx)
        elif s_f.shape[-1] == idx.numel():
            s_sub = s_f
        else:
            raise ValueError(
                f"Student logits vocab dim {s_f.shape[-1]} matches neither teacher {t_f.shape[-1]} "
                f"nor kept_vocab_ids {idx.numel()}"
            )
    else:
        if s_f.shape[-1] != t_f.shape[-1]:
            raise ValueError(
                f"Vocab size mismatch ({s_f.shape[-1]} vs {t_f.shape[-1]}) requires remap or kept_vocab_ids"
            )
        dropped_mass = 0.0
        t_sub = t_f
        s_sub = s_f

    s_lp = F.log_softmax(s_sub / T, dim=-1)
    t_p = F.softmax(t_sub / T, dim=-1)
    kl_tok = F.kl_div(s_lp, t_p, reduction="none").sum(dim=-1) * (T * T)

    if norm_mask is not None:
        m = norm_mask.to(dtype=kl_tok.dtype)
        denom = m.sum().clamp_min(1.0)
        loss = (kl_tok * m).sum() / denom
    else:
        loss = kl_tok.mean()
    return loss, dropped_mass


def vocab_remapped_kl_loss(
    student_logits: Union[torch.Tensor, Dict[str, torch.Tensor]],
    teacher_logits: Union[torch.Tensor, Dict[str, torch.Tensor]],
    mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    remap: Any = None,
    kept_vocab_ids: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Exact FP32 vocab-remapped masked KL loss (supports multi-head dicts).

    Returns `(loss, dropped_probability_mass)`.
    """
    if isinstance(student_logits, dict) and isinstance(teacher_logits, dict):
        if set(student_logits.keys()) != set(teacher_logits.keys()):
            raise ValueError(
                f"Logit head key mismatch: {sorted(student_logits.keys())} vs {sorted(teacher_logits.keys())}"
            )
        keys = list(student_logits.keys())
        if not keys:
            raise ValueError("No overlapping logit keys between student and teacher dicts")
        losses: List[torch.Tensor] = []
        drops: List[float] = []
        for k in keys:
            mk = mask.get(k) if isinstance(mask, dict) else mask
            rk = remap.get(k) if isinstance(remap, dict) else remap
            lk, dk = _single_vocab_kl(
                student_logits[k],
                teacher_logits[k],
                mask=mk,
                remap=rk,
                kept_vocab_ids=kept_vocab_ids,
                temperature=temperature,
            )
            losses.append(lk)
            drops.append(dk)
        return sum(losses) / float(len(losses)), float(sum(drops) / len(drops))

    return _single_vocab_kl(
        student_logits,  # type: ignore[arg-type]
        teacher_logits,  # type: ignore[arg-type]
        mask=mask if isinstance(mask, torch.Tensor) else None,
        remap=remap,
        kept_vocab_ids=kept_vocab_ids,
        temperature=temperature,
    )


def masked_normalized_hidden_mse(
    student_hiddens: Union[torch.Tensor, Sequence[torch.Tensor]],
    teacher_hiddens: Union[torch.Tensor, Sequence[torch.Tensor]],
    masks: Optional[Union[torch.Tensor, Sequence[Optional[torch.Tensor]]]] = None,
    weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """Scale-normalized masked hidden-state MSE (`1 - R^2` per tapped layer)."""
    if isinstance(student_hiddens, torch.Tensor):
        s_list: List[torch.Tensor] = [student_hiddens]
    else:
        s_list = list(student_hiddens)
    if isinstance(teacher_hiddens, torch.Tensor):
        t_list: List[torch.Tensor] = [teacher_hiddens]
    else:
        t_list = list(teacher_hiddens)

    if len(s_list) != len(t_list) or not s_list:
        raise ValueError(f"Hidden list length mismatch: {len(s_list)} vs {len(t_list)}")

    n = len(s_list)
    if masks is None:
        m_list: List[Optional[torch.Tensor]] = [None] * n
    elif isinstance(masks, torch.Tensor):
        m_list = [masks] * n
    else:
        m_list = list(masks)
        if len(m_list) != n:
            raise ValueError(f"Hidden masks length mismatch: {len(m_list)} vs {n}")

    w_list = [float(w) for w in weights] if weights is not None else [1.0] * n
    if len(w_list) != n:
        raise ValueError(f"Hidden weights length mismatch: {len(w_list)} vs {n}")
    w_sum = sum(w_list) if sum(w_list) > 0 else 1.0

    total: Optional[torch.Tensor] = None
    for s_h, t_h, m, w in zip(s_list, t_list, m_list, w_list):
        sf = s_h.float()
        tf = t_h.float()
        if m is not None:
            mb = m.to(device=sf.device, dtype=torch.bool)
            if mb.ndim == sf.ndim and mb.shape[-1] == 1:
                mb = mb.squeeze(-1)
            if mb.ndim == sf.ndim - 1:
                if tuple(mb.shape) != tuple(sf.shape[:-1]):
                    raise ValueError(
                        f"Hidden mask shape {tuple(m.shape)} does not match {tuple(sf.shape[:-1])}"
                    )
                sf_v = sf[mb]
                tf_v = tf[mb]
            else:
                if tuple(mb.shape) != tuple(sf.shape):
                    raise ValueError(
                        f"Hidden mask shape {tuple(m.shape)} does not match {tuple(sf.shape)}"
                    )
                sf_v = sf[mb].reshape(-1, sf.shape[-1]) if sf.ndim == 1 else sf[mb].reshape(-1, 1)
                tf_v = tf[mb].reshape(-1, sf.shape[-1]) if sf.ndim == 1 else tf[mb].reshape(-1, 1)
        else:
            sf_v = sf.reshape(-1, sf.shape[-1])
            tf_v = tf.reshape(-1, tf.shape[-1])

        if sf_v.numel() == 0:
            layer_loss = sf.sum() * 0.0
        else:
            err = (sf_v - tf_v).square().sum()
            centered = tf_v - tf_v.mean(dim=0, keepdim=True)
            var = centered.square().sum()
            if float(var.item()) <= 1e-12:
                var = tf_v.square().sum().clamp_min(1e-12)
            layer_loss = err / var
        term = layer_loss * (w / w_sum)
        total = term if total is None else (total + term)

    assert total is not None
    return total


def _resolve_blocks_attr(model: nn.Module, blocks_attr: str) -> nn.ModuleList:
    cur: Any = model
    for part in blocks_attr.split("."):
        cur = getattr(cur, part)
    return cur


def _extract_primary_tensor(out: Any) -> Optional[torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        for item in out:
            if isinstance(item, torch.Tensor):
                return item
    if isinstance(out, dict):
        for item in out.values():
            if isinstance(item, torch.Tensor):
                return item
    return None


def capture_block_hiddens(
    model: nn.Module,
    blocks_attr: str,
    forward_fn: Callable[[nn.Module], Any],
    *,
    block_indices: Optional[Sequence[int]] = None,
    num_taps: int = 6,
    detach_cpu: bool = False,
) -> Tuple[Any, List[torch.Tensor]]:
    """Run `forward_fn(model)` while tapping intermediate block outputs for hidden-state KD.

    When `detach_cpu=True` (teacher caching), tapped tensors are detached and moved to CPU.
    When `detach_cpu=False` (student training), tensors stay attached to the autograd graph.
    """
    blocks = _resolve_blocks_attr(model, blocks_attr)
    n_blocks = len(blocks)
    if block_indices is not None:
        taps = [int(i) for i in block_indices if 0 <= int(i) < n_blocks]
    elif n_blocks <= num_taps:
        taps = list(range(n_blocks))
    else:
        step = float(n_blocks - 1) / float(max(1, num_taps - 1))
        taps = sorted({min(n_blocks - 1, int(round(k * step))) for k in range(num_taps)})

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for idx in taps:
        def _mk(bi: int):
            def _h(_m: nn.Module, _inp: tuple, out: Any) -> None:
                t = _extract_primary_tensor(out)
                if t is not None:
                    captured[bi] = t.detach().cpu() if detach_cpu else t
            return _h
        hooks.append(blocks[idx].register_forward_hook(_mk(idx)))

    try:
        out = forward_fn(model)
    finally:
        for h in hooks:
            h.remove()

    hiddens = [captured[i] for i in taps if i in captured]
    return out, hiddens


def composite_kd_loss(
    student_logits: Union[torch.Tensor, Dict[str, torch.Tensor]],
    teacher_logits: Union[torch.Tensor, Dict[str, torch.Tensor]],
    student_hiddens: Optional[Sequence[torch.Tensor]] = None,
    teacher_hiddens: Optional[Sequence[torch.Tensor]] = None,
    *,
    mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    hidden_mask: Optional[Union[torch.Tensor, Sequence[Optional[torch.Tensor]]]] = None,
    hidden_weight: float = 0.5,
    temperature: float = 1.0,
    remap: Any = None,
    kept_vocab_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Composite Polish objective: FP32 logit KL + scale-normalized intermediate hidden-state MSE."""
    kl, _ = vocab_remapped_kl_loss(
        student_logits,
        teacher_logits,
        mask=mask,
        remap=remap,
        kept_vocab_ids=kept_vocab_ids,
        temperature=temperature,
    )
    if (
        hidden_weight > 0.0
        and student_hiddens is not None
        and teacher_hiddens is not None
        and len(student_hiddens) > 0
        and len(student_hiddens) == len(teacher_hiddens)
    ):
        t_aligned = [
            th.to(device=sh.device, dtype=torch.float32)
            for sh, th in zip(student_hiddens, teacher_hiddens)
        ]
        hmse = masked_normalized_hidden_mse(student_hiddens, t_aligned, masks=hidden_mask)
        return kl + float(hidden_weight) * hmse
    return kl


def _collect_lrq_child_ids(model: nn.Module) -> set[int]:
    """Collect object ids of `lrq_u` and `lrq_v` children across all LRQLinear/LRQConv1d modules."""
    ids: set[int] = set()
    for m in model.modules():
        if m.__class__.__name__ in ("LRQLinear", "LRQConv1d"):
            u = getattr(m, "lrq_u", None)
            v = getattr(m, "lrq_v", None)
            if u is not None:
                ids.add(id(u))
            if v is not None:
                ids.add(id(v))
    return ids


def enable_qat_ste(
    model: nn.Module,
    learn_scales: bool = True,
    init_from_comp: bool = True,
    learn_weights: bool = True,
    lrq_learn_weights: bool = True,
) -> int:
    """Enable zero-jump LSQ QAT-STE mode on QuantizedLinear/Conv1d and SeedVQ coeff polish."""
    import kiri.seed_vq  # noqa: F401 — ensure SeedVQLinear/Conv1d polish hooks are attached

    lrq_child_ids = _collect_lrq_child_ids(model)
    count = 0
    for m in model.modules():
        if isinstance(m, (QuantizedLinear, QuantizedConv1d)):
            lw = bool(learn_weights or lrq_learn_weights) if (id(m) in lrq_child_ids) else learn_weights
            m.enter_qat_mode(
                learn_scales=learn_scales,
                init_from_comp=init_from_comp,
                learn_weights=lw,
            )
            count += 1
        elif hasattr(m, "enter_coeff_polish_mode") and callable(m.enter_coeff_polish_mode):
            if m.__class__.__name__ == "QuantizedLowRankLinear" and not lrq_learn_weights:
                continue
            m.enter_coeff_polish_mode()
            count += 1
    return count


def finalize_qat_ste(model: nn.Module) -> int:
    """Re-pack and finalize QAT-STE weights and SeedVQ coeff polish back into physical buffers."""
    count = 0
    for m in model.modules():
        if isinstance(m, (QuantizedLinear, QuantizedConv1d)):
            m.exit_qat_mode()
            count += 1
        elif hasattr(m, "exit_coeff_polish_mode") and callable(m.exit_coeff_polish_mode):
            m.exit_coeff_polish_mode()
            count += 1
    return count


def _freeze_bn_dropout_embeddings(model: nn.Module) -> None:
    """Keep BN running stats, Dropout masks, Embeddings, and storage-aliased params strictly frozen."""
    frozen_ptrs = set()
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            m.eval()
        elif isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            m.eval()
        elif isinstance(m, nn.Embedding):
            for p in m.parameters(recurse=False):
                p.requires_grad_(False)
                frozen_ptrs.add((p.device, p.untyped_storage().data_ptr()))
    if frozen_ptrs:
        for p in model.parameters():
            if (p.device, p.untyped_storage().data_ptr()) in frozen_ptrs:
                p.requires_grad_(False)


def __getattr__(name: str) -> Any:
    if name in ("polish_model", "refine_trellis_codes"):
        from kiri import kit

        val = getattr(kit, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'kiri.polish' has no attribute {name!r}")


__all__ = [
    "vocab_remapped_kl_loss",
    "masked_normalized_hidden_mse",
    "capture_block_hiddens",
    "composite_kd_loss",
    "enable_qat_ste",
    "finalize_qat_ste",
    "polish_model",
    "refine_trellis_codes",
]
