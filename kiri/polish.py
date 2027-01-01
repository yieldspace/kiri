"""Carve-then-Polish v4.0 (clearly separated from Zero-SGD carving).

Provides:
  - `self_distill_polish` (legacy v3.0 API, kept 100% backward compatible)
  - `vocab_remapped_kl_loss` (FP32 masked KL with VocabRemapWrapper & multi-head dict support)
  - `masked_normalized_hidden_mse` (scale-normalized 1 - R^2 masked hidden MSE)
  - `enable_qat_ste` / `finalize_qat_ste` (LSQ STE toggle for QuantizedLinear/Conv1d)
  - `polish_carved_model` (strict BN/Dropout .eval(), Embeddings frozen, zero weight decay,
    proximal SCC anchor, grad clip 1.0, validation-guarded monotonic rollback)
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.quant import QuantizedConv1d, QuantizedLinear


def self_distill_polish(
    student: nn.Module,
    teacher: nn.Module,
    batches: Iterable[dict],
    forward_logits_fn: Callable[[nn.Module, dict], torch.Tensor],
    steps: int = 120,
    lr: float = 2e-5,
    temperature: float = 1.5,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
) -> List[float]:
    """Run short unlabeled KL self-distillation from teacher logits to carved student."""
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student.train()
    for p in student.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    batch_list = list(batches)
    if not batch_list:
        return []

    losses: List[float] = []
    for step in range(steps):
        batch = batch_list[step % len(batch_list)]
        with torch.no_grad():
            t_logits = forward_logits_fn(teacher, batch)
        s_logits = forward_logits_fn(student, batch)
        if s_logits.shape != t_logits.shape:
            min_v = min(s_logits.shape[-1], t_logits.shape[-1])
            s_logits = s_logits[..., :min_v]
            t_logits = t_logits[..., :min_v]
        s_lp = F.log_softmax(s_logits.float() / temperature, dim=-1)
        t_p = F.softmax(t_logits.float() / temperature, dim=-1)
        loss = F.kl_div(s_lp, t_p, reduction="batchmean") * (temperature * temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    student.eval()
    return losses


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


def _unpack_forward_output(out: Any) -> Tuple[Any, Optional[torch.Tensor]]:
    """Extract (logits, mask) from flexible forward_outputs_fn return value."""
    if isinstance(out, tuple) and len(out) == 2 and (out[1] is None or isinstance(out[1], (torch.Tensor, dict))):
        return out[0], out[1]
    if isinstance(out, dict) and "logits" in out:
        return out["logits"], out.get("mask")
    return out, None


def _snapshot_trainable_and_buffers(
    model: nn.Module,
    keys: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    sd = model.state_dict()
    if keys is not None:
        return {name: sd[name].detach().cpu().clone() for name in keys if name in sd}
    return {name: t.detach().cpu().clone() for name, t in sd.items()}


def _restore_snapshot(model: nn.Module, snap: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        cur_state = dict(model.named_parameters())
        cur_bufs = dict(model.named_buffers())
        for name, val in snap.items():
            if name in cur_state:
                cur_state[name].data.copy_(val.to(device=cur_state[name].device, dtype=cur_state[name].dtype))
            elif name in cur_bufs:
                cur_bufs[name].data.copy_(val.to(device=cur_bufs[name].device, dtype=cur_bufs[name].dtype))
    # Clear any non-registered derived caches (e.g., SeedVQ `_scales_fp16_cache` / `_cached_weight`)
    for mod in model.modules():
        if hasattr(mod, "_scales_fp16_cache"):
            mod._scales_fp16_cache = None
        if hasattr(mod, "_cached_weight"):
            mod._cached_weight = None


def polish_carved_model(
    student: nn.Module,
    teacher: nn.Module,
    train_batches: Iterable[Any],
    forward_outputs_fn: Callable[[nn.Module, Any], Any],
    *,
    val_batches: Optional[Iterable[Any]] = None,
    hidden_taps_fn: Optional[Callable[[nn.Module, Any], Sequence[torch.Tensor]]] = None,
    remap: Any = None,
    kept_vocab_ids: Optional[torch.Tensor] = None,
    kl_weight: float = 1.0,
    hidden_weight: float = 1.0,
    anchor_weight: float = 0.0,
    temperature: float = 1.0,
    max_steps: int = 150,
    lr: float = 2e-5,
    qat_ste: bool = False,
    qat_learn_weights: bool = True,
    lrq_learn_weights: bool = True,
    warmup_steps: int = 10,
    scale_lr_mult: float = 2.0,
    max_wall_seconds: Optional[float] = None,
    eval_every: int = 25,
    patience_evals: int = 3,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Carve-then-Polish v4.0 with strict hygiene and validation-guarded monotonic rollback."""
    if device is not None:
        student.to(device)
        teacher.to(device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    train_list = list(train_batches)
    val_list = list(val_batches) if val_batches is not None else train_list
    if not train_list:
        return {
            "step0_val_loss": 0.0,
            "final_val_loss": 0.0,
            "best_val_loss": 0.0,
            "steps_run": 0,
            "rolled_back": False,
            "history": [],
            "dropped_mass": 0.0,
            "elapsed_s": 0.0,
        }

    # Snapshot the REAL physical packed model BEFORE enabling QAT-STE
    pre_qat_snap = _snapshot_trainable_and_buffers(student)
    physical_keys = tuple(pre_qat_snap.keys())

    def _compute_batch_loss(batch: Any, is_eval: bool) -> Tuple[torch.Tensor, float]:
        with torch.no_grad():
            t_out = forward_outputs_fn(teacher, batch)
            t_logits, t_mask = _unpack_forward_output(t_out)
            t_hids = hidden_taps_fn(teacher, batch) if (hidden_taps_fn is not None and hidden_weight > 0.0) else None

        s_out = forward_outputs_fn(student, batch)
        s_logits, s_mask = _unpack_forward_output(s_out)
        mask = s_mask if s_mask is not None else t_mask

        loss_total: Optional[torch.Tensor] = None
        dropped = 0.0
        if kl_weight > 0.0:
            kl_l, dropped = vocab_remapped_kl_loss(
                s_logits,
                t_logits,
                mask=mask,
                remap=remap,
                kept_vocab_ids=kept_vocab_ids,
                temperature=temperature,
            )
            loss_total = kl_l * float(kl_weight)

        if hidden_taps_fn is not None and hidden_weight > 0.0 and t_hids is not None:
            s_hids = hidden_taps_fn(student, batch)
            h_masks: Any = None if isinstance(mask, dict) else mask
            if isinstance(s_hids, tuple) and len(s_hids) == 2 and isinstance(s_hids[0], (list, tuple)) and (
                s_hids[1] is None or isinstance(s_hids[1], (torch.Tensor, list, tuple))
            ):
                s_hids, h_masks = s_hids
            if isinstance(t_hids, tuple) and len(t_hids) == 2 and isinstance(t_hids[0], (list, tuple)) and (
                t_hids[1] is None or isinstance(t_hids[1], (torch.Tensor, list, tuple))
            ):
                t_hids, _ = t_hids
            h_l = masked_normalized_hidden_mse(s_hids, t_hids, masks=h_masks)
            term = h_l * float(hidden_weight)
            loss_total = term if loss_total is None else (loss_total + term)

        if loss_total is None:
            loss_total = torch.zeros((), device=next(student.parameters()).device, requires_grad=not is_eval)

        if not is_eval and anchor_weight > 0.0 and anchor_ref:
            anc = torch.zeros((), device=loss_total.device, dtype=torch.float32)
            for n, p in trainable_params:
                ref = anchor_ref[n]
                anc = anc + (p.float() - ref.float()).square().sum()
            loss_total = loss_total + anc * float(anchor_weight)

        return loss_total, dropped

    def _swap_qat_to_packed() -> List[Tuple[Any, str, Dict[str, torch.Tensor]]]:
        saved: List[Tuple[Any, str, Dict[str, torch.Tensor]]] = []
        try:
            for m in student.modules():
                if isinstance(m, (QuantizedLinear, QuantizedConv1d)) and m._qat_active:
                    packed_new = m._compute_packed_qat_buffers()
                    orig_bufs = {name: getattr(m, name).detach().clone() for name in packed_new}
                    saved.append((m, "_qat_active", orig_bufs))
                    with torch.no_grad():
                        for name, buf in packed_new.items():
                            getattr(m, name).copy_(buf)
                    m._qat_active = False
                elif getattr(m, "_polish_active", False) and getattr(m, "_polish_scales", None) is not None:
                    spec = getattr(m, "spec", None)
                    if getattr(spec, "scale_quant", "none") == "uint8_row":
                        from kiri.seed_vq import pack_row_uint8_scales

                        sc_row_new, sc_q_new = pack_row_uint8_scales(m._polish_scales.detach())
                        if not (torch.isfinite(sc_row_new).all() and torch.isfinite(sc_q_new).all()):
                            raise FloatingPointError("Non-finite SeedVQ uint8_row scale during candidate repack")
                        sc_row_new = sc_row_new.to(device=m.scale_row.device, dtype=m.scale_row.dtype)
                        sc_q_new = sc_q_new.to(device=m.scales.device, dtype=m.scales.dtype)
                        orig_bufs = {
                            "scale_row": m.scale_row.detach().clone(),
                            "scales": m.scales.detach().clone(),
                        }
                        saved.append((m, "_polish_active", orig_bufs))
                        with torch.no_grad():
                            m.scale_row.copy_(sc_row_new)
                            m.scales.copy_(sc_q_new)
                        if hasattr(m, "_scales_fp16_cache"):
                            m._scales_fp16_cache = None
                        m._polish_active = False
                    else:
                        sc_new = m._polish_scales.detach().to(device=m.scales.device, dtype=m.scales.dtype)
                        if m.scales.dtype == torch.float16:
                            min_pos = float(torch.finfo(torch.float16).tiny)
                            sc_new = torch.where(sc_new > 0, sc_new, torch.full_like(sc_new, min_pos))
                        else:
                            sc_new = sc_new.clamp_min(1e-30)
                        if not torch.isfinite(sc_new).all():
                            raise FloatingPointError("Non-finite SeedVQ scale during candidate repack")
                        orig_bufs = {"scales": m.scales.detach().clone()}
                        saved.append((m, "_polish_active", orig_bufs))
                        with torch.no_grad():
                            m.scales.copy_(sc_new)
                        if hasattr(m, "_scales_fp16_cache"):
                            m._scales_fp16_cache = None
                        m._polish_active = False
        except Exception:
            if saved:
                _restore_qat_from_packed(saved)
            raise
        return saved

    def _restore_qat_from_packed(saved: List[Tuple[Any, str, Dict[str, torch.Tensor]]]) -> None:
        with torch.no_grad():
            for m, flag, orig_bufs in saved:
                for name, buf in orig_bufs.items():
                    getattr(m, name).copy_(buf)
                if hasattr(m, "_scales_fp16_cache"):
                    m._scales_fp16_cache = None
                setattr(m, flag, True)

    def _eval_val(simulate_repack: bool = False) -> Tuple[float, float, Optional[Dict[str, torch.Tensor]]]:
        was_training = student.training
        student.eval()
        saved_qat: List[Tuple[Any, Dict[str, torch.Tensor]]] = []
        cand_snap: Optional[Dict[str, torch.Tensor]] = None
        try:
            if simulate_repack:
                try:
                    saved_qat = _swap_qat_to_packed()
                except FloatingPointError:
                    return float("inf"), 0.0, None
            tot_l = 0.0
            tot_d = 0.0
            with torch.no_grad():
                for b in val_list:
                    l_b, d_b = _compute_batch_loss(b, is_eval=True)
                    tot_l += float(l_b.item())
                    tot_d += d_b
            n = float(max(1, len(val_list)))
            val_l = tot_l / n
            val_d = tot_d / n
            if math.isfinite(val_l):
                cand_snap = _snapshot_trainable_and_buffers(student, keys=physical_keys)
            return val_l, val_d, cand_snap
        finally:
            if saved_qat:
                _restore_qat_from_packed(saved_qat)
            if was_training:
                student.train()
                _freeze_bn_dropout_embeddings(student)

    t0 = time.perf_counter()
    step0_val, step0_drop, _ = _eval_val(simulate_repack=False)
    last_drop = step0_drop
    best_val = step0_val
    best_step = 0
    best_snap = pre_qat_snap
    stale_evals = 0
    history: List[Dict[str, float]] = [{"step": 0, "val_loss": step0_val}]

    # Set train mode and enable base grads BEFORE enable_qat_ste so frozen QAT weights stay frozen!
    student.train()
    for p in student.parameters():
        p.requires_grad_(True)

    # Enable QAT-STE AFTER measuring step0_val on the physical packed model
    if qat_ste:
        enable_qat_ste(
            student,
            learn_scales=True,
            init_from_comp=bool(qat_learn_weights),
            learn_weights=qat_learn_weights,
            lrq_learn_weights=lrq_learn_weights,
        )

    # Strictly freeze BN, Dropout, and Embeddings (incl. aliases)
    _freeze_bn_dropout_embeddings(student)

    trainable_params = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    params_only = [p for _, p in trainable_params]
    anchor_ref: Dict[str, torch.Tensor] = {}
    if anchor_weight > 0.0:
        anchor_ref = {n: p.detach().clone() for n, p in trainable_params}

    fp16_pairs: List[Tuple[nn.Parameter, nn.Parameter]] = []
    opt_params: List[nn.Parameter] = []
    scale_opt_params: List[nn.Parameter] = []
    base_opt_params: List[nn.Parameter] = []
    for n, p in trainable_params:
        if p.dtype == torch.float16:
            master = p.detach().float().clone().requires_grad_(True)
            fp16_pairs.append((p, master))
            target_p = master
        else:
            target_p = p
        opt_params.append(target_p)
        if n.endswith("_polish_scales") or n.endswith(".scales") or n == "scales":
            scale_opt_params.append(target_p)
        else:
            base_opt_params.append(target_p)

    param_groups: List[Dict[str, Any]] = []
    if base_opt_params:
        param_groups.append({"params": base_opt_params, "lr": float(lr)})
    if scale_opt_params:
        param_groups.append({"params": scale_opt_params, "lr": float(lr) * float(scale_lr_mult)})

    opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.0) if param_groups else None
    if opt is not None:
        if int(warmup_steps) > 0:
            total_steps = max(1, int(max_steps))
            w_steps = max(0, min(int(warmup_steps), total_steps))

            def _lr_lambda(cur_step: int) -> float:
                if w_steps > 0 and cur_step < w_steps:
                    return float(cur_step + 1) / float(w_steps)
                denom = max(1, total_steps - w_steps)
                progress = min(1.0, max(0.0, float(cur_step - w_steps) / float(denom)))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return 0.1 + 0.9 * cosine

            sched: Any = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        else:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_steps), eta_min=lr * 0.1)
    else:
        sched = None

    steps_run = 0
    eval_period = max(1, int(eval_every))
    for step in range(1, max_steps + 1):
        if max_wall_seconds is not None and (time.perf_counter() - t0) >= max_wall_seconds:
            break
        batch = train_list[(step - 1) % len(train_list)]
        loss, drop = _compute_batch_loss(batch, is_eval=False)
        last_drop = drop
        if opt is not None and loss.requires_grad:
            opt.zero_grad(set_to_none=True)
            for p in params_only:
                p.grad = None
            loss.backward()
            for p, master in fp16_pairs:
                master.grad = p.grad.detach().float() if p.grad is not None else None
            all_finite = all(
                torch.isfinite(p.grad).all()
                for p in opt_params
                if p.grad is not None
            )
            if all_finite:
                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                opt.step()
                if fp16_pairs:
                    with torch.no_grad():
                        for p, master in fp16_pairs:
                            p.data.copy_(master.data.to(p.dtype))
                if sched is not None:
                    sched.step()
            else:
                opt.zero_grad(set_to_none=True)
                for p in params_only:
                    p.grad = None
        steps_run = step

        if (step % eval_period == 0) or (step == max_steps):
            val_loss, val_drop, cand_snap = _eval_val(simulate_repack=qat_ste)
            last_drop = val_drop
            history.append({"step": step, "train_loss": float(loss.item()), "val_loss": val_loss})
            if math.isfinite(val_loss) and cand_snap is not None and val_loss < best_val - 1e-12:
                best_val = val_loss
                best_step = step
                best_snap = cand_snap
                stale_evals = 0
            else:
                stale_evals += 1
                if stale_evals >= patience_evals:
                    break

    # Finalize QAT back to physical packed modules, then restore the winning physical packed snapshot
    if qat_ste:
        finalize_qat_ste(student)

    rolled_back = best_step < steps_run
    _restore_snapshot(student, best_snap)
    student.eval()

    # Final physical verification: guarantee returned model is re-evaluated after rollback
    final_val, final_drop, _ = _eval_val(simulate_repack=False)
    if not math.isfinite(final_val) or final_val > step0_val:
        _restore_snapshot(student, pre_qat_snap)
        student.eval()
        final_val, final_drop, _ = _eval_val(simulate_repack=False)
        best_val = final_val
        best_step = 0
        rolled_back = True

    elapsed = time.perf_counter() - t0
    return {
        "step0_val_loss": float(step0_val),
        "final_val_loss": float(final_val),
        "best_val_loss": float(best_val),
        "best_step": int(best_step),
        "steps_run": int(steps_run),
        "rolled_back": bool(rolled_back),
        "history": history,
        "dropped_mass": float(final_drop),
        "elapsed_s": float(elapsed),
    }
