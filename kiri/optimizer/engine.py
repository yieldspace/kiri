"""Slim C++23-Orchestrated KIRI Optimizer Engine (`kiri.optimizer.engine`).

Coordinates PyTorch frontend duties ONLY (calibration, PGO Hessian collection,
module quantization/QAT-STE polish, checkpoint saving, and Graph IR export)
while ALL scheduling, analysis caching, fixpoint iteration, guarded rollback,
structural carving, native quantization, fusion, and arena planning run through
the unified C++23 engine (`kiri/engine/` -> `libkiri_optimizer`).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import fnmatch
import gc
import inspect
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from kiri.optimizer.native_engine import KiriOptimizer
from kiri.optimizer.pgo_export import compile_torch_model, optimize_exported_bundle
from kiri.optimizer.profile import Polish, Profile, _is_protected, _match_rule_for_paths
from kiri.roofline import get_hardware_profile
from kiri.optimizer.stages import (
    CUSTOM_STAGE_REGISTRY,
    STAGE_REGISTRY,
    StageReport,
    format_stage_registry,
)
from kiri.polish import enable_qat_ste, finalize_qat_ste
from kiri.quant import (
    QuantSpec,
    QuantizedConv1d,
    QuantizedEmbedding,
    quantize_groupwise_rtn,
    quantize_linear_module,
    reverse_cholesky_obq,
)
from kiri.runtime import cast_unquantized_fp16, save as runtime_save
from kiri.seed_vq import SEED_VQ_PRESETS, SeedVQConv1d, SeedVQLinear, SeedVQSpec, quantize_linear_seed_vq
from kiri.sites import count_parameters, get_module_by_path, physical_size_bytes, set_module_by_path
from kiri.solvers import _safe_cholesky


def _model_device(m: nn.Module) -> torch.device:
    for p in m.parameters():
        return p.device
    for b in m.buffers():
        return b.device
    return torch.device("cpu")


def _default_forward(m: nn.Module, batch: Any) -> Any:
    if isinstance(batch, dict):
        return m(**batch)
    if isinstance(batch, (tuple, list)):
        return m(*batch)
    return m(batch)


def _default_distill_loss(s_out: Any, t_out: Any, _batch: Any = None, _model: Any = None) -> torch.Tensor:
    if isinstance(s_out, torch.Tensor) and isinstance(t_out, torch.Tensor):
        return torch.mean((s_out.float() - t_out.float()).pow(2))
    if isinstance(s_out, dict) and isinstance(t_out, dict):
        terms = [
            torch.mean((s_out[k].float() - t_out[k].float()).pow(2))
            for k in s_out
            if k in t_out and isinstance(s_out[k], torch.Tensor) and isinstance(t_out[k], torch.Tensor)
        ]
        if terms:
            return torch.stack(terms).mean()
    if isinstance(s_out, (tuple, list)) and isinstance(t_out, (tuple, list)):
        terms = [
            torch.mean((a.float() - b.float()).pow(2))
            for a, b in zip(s_out, t_out)
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
        ]
        if terms:
            return torch.stack(terms).mean()
    raise TypeError(f"Unsupported output types for default distill loss: {type(s_out)} / {type(t_out)}")


def _call_loss_flexible(loss_fn: Callable[..., torch.Tensor], s_out: Any, t_out: Any, batch: Any, model: nn.Module) -> torch.Tensor:
    sig = inspect.signature(loss_fn)
    params = list(sig.parameters.values())
    has_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    n = 4 if has_var else len(params)
    if n >= 4:
        return loss_fn(s_out, t_out, batch, model)
    if n == 3:
        return loss_fn(s_out, t_out, batch)
    return loss_fn(s_out, t_out)


def _collect_linear_grams(
    model: nn.Module,
    batches: Sequence[Any],
    forward_fn: Callable[[nn.Module, Any], Any],
    *,
    max_dim: int = 4096,
) -> Dict[str, torch.Tensor]:
    from kiri.kit import collect_grams

    def _run(m: nn.Module) -> None:
        was_training = m.training
        m.eval()
        try:
            for b in batches:
                forward_fn(m, b)
        finally:
            if was_training:
                m.train()

    return collect_grams(model, _run, max_rows_per_step=0, max_dim=max_dim)


def _resolve_quant_spec(mode: Any, in_dim: int, prof: Profile) -> Tuple[Optional[SeedVQSpec], Optional[QuantSpec]]:
    if isinstance(mode, SeedVQSpec):
        return mode, None
    if isinstance(mode, QuantSpec):
        return None, mode
    m = str(mode).lower().strip()
    q = prof.quant
    gs = 128 if (isinstance(q.group_size, str) and q.group_size.lower() == "auto") else int(q.group_size)
    fw = 128 if (isinstance(q.fwht_block_size, str) and q.fwht_block_size.lower() == "auto") else int(q.fwht_block_size)
    if gs > in_dim:
        gs = max(8, in_dim)
    if fw > in_dim or (fw > 0 and in_dim % fw != 0):
        fw = 0
        for cand in (128, 64, 32, 16):
            if in_dim >= cand and in_dim % cand == 0:
                fw = cand
                break
    if m in SEED_VQ_PRESETS:
        base = SEED_VQ_PRESETS[m]
        use_fwht = bool(q.use_fwht) and (fw > 0)
        eff_fw = fw if use_fwht else 0
        g_blk = max(1, gs // 8)
        eff_gs = g_blk * 8 if g_blk * 8 <= in_dim else in_dim
        spec = SeedVQSpec(
            mode=base.mode,
            block_dim=base.block_dim,
            bits_per_block=base.bits_per_block,
            group_size=eff_gs,
            scale_bits=base.scale_bits,
            scale_quant=str(q.scale_quant or "none"),
            ecvq_lambda=float(q.ecvq_lambda),
            use_fwht=use_fwht,
            fwht_block_size=eff_fw,
            fwht_seed=base.fwht_seed,
        )
        return spec, None
    if m in ("int8", "w8"):
        return None, QuantSpec(bits=8, group_size=gs, symmetric=True, use_fwht=False)
    if m in ("int4", "w4"):
        return None, QuantSpec(bits=4, group_size=gs, symmetric=True, use_fwht=False)
    return None, None


def _quantize_model_in_place(
    model: nn.Module,
    prof: Profile,
    grams: Dict[str, torch.Tensor],
    *,
    dev: torch.device,
) -> Dict[str, Any]:
    q = prof.quant
    n_seed = 0
    n_scalar = 0
    n_conv1d = 0
    targets = [
        (name, mod)
        for name, mod in list(model.named_modules())
        if name
        and (
            isinstance(mod, nn.Linear)
            or (isinstance(mod, nn.Conv1d) and tuple(mod.kernel_size) == (1,) and int(mod.groups) == 1)
        )
    ]
    for path, mod in targets:
        if _is_protected((path,), prof.protect):
            continue
        if prof.aux and any(fnmatch.fnmatch(path, pat) for pat in prof.aux):
            continue
        rule = _match_rule_for_paths((path,), prof.rules)
        mode = rule.mode if (rule is not None and rule.mode is not None) else q.ffn
        if mode is None or str(mode).lower() in ("fp16", "fp32", "none"):
            continue
        is_conv = isinstance(mod, nn.Conv1d)
        in_f = int(mod.in_channels) if is_conv else int(mod.in_features)
        out_f = int(mod.out_channels) if is_conv else int(mod.out_features)
        seed_spec, q_spec = _resolve_quant_spec(mode, in_f, prof)
        g_mat = grams.get(path)
        if g_mat is None:
            g_mat = torch.eye(in_f, device=dev, dtype=torch.float32)

        if is_conv:
            tmp_lin = nn.Linear(in_f, out_f, bias=(mod.bias is not None), device=mod.weight.device, dtype=mod.weight.dtype)
            with torch.no_grad():
                tmp_lin.weight.copy_(mod.weight.detach().squeeze(-1))
                if mod.bias is not None and tmp_lin.bias is not None:
                    tmp_lin.bias.copy_(mod.bias.detach())
            if seed_spec is not None:
                ql = quantize_linear_seed_vq(
                    tmp_lin, seed_spec, gram=g_mat, damping_alpha=float(q.damping_alpha),
                )
                qmod = SeedVQConv1d(
                    in_channels=in_f,
                    out_channels=out_f,
                    kernel_size=1,
                    spec=ql.spec,
                    stride=mod.stride,
                    padding=mod.padding,
                    dilation=mod.dilation,
                    groups=mod.groups,
                    codes=ql.codes,
                    scales=ql.scales,
                    scale_row=ql.scale_row,
                    bias=mod.bias,
                )
                set_module_by_path(model, path, qmod.to(dev))
                n_seed += 1
                n_conv1d += 1
            elif q_spec is not None:
                w = tmp_lin.weight.detach()
                if q_spec.bits == 16 or g_mat is None:
                    res = quantize_groupwise_rtn(w, q_spec)
                else:
                    dt = torch.float32 if w.device.type == "mps" else (
                        torch.float64 if (w.dtype == torch.float64 or g_mat.dtype == torch.float64) else torch.float32
                    )
                    g = g_mat.detach().to(device=w.device, dtype=dt)
                    g = 0.5 * (g + g.T)
                    d = g.shape[0]
                    tr_g = float(torch.diagonal(g).clamp_min(0.0).sum().item())
                    lam = max(float(q.damping_alpha), 0.0) * max(tr_g / float(max(1, d)), 1e-12)
                    eye = torch.eye(d, dtype=dt, device=w.device)
                    L = _safe_cholesky(g + lam * eye, base_rel=1e-6)
                    res = reverse_cholesky_obq(w.to(dt), L, q_spec)
                qmod = QuantizedConv1d.from_obq_result(
                    res,
                    q_spec,
                    in_channels=in_f,
                    kernel_size=1,
                    stride=mod.stride,
                    padding=mod.padding,
                    dilation=mod.dilation,
                    groups=mod.groups,
                    bias=mod.bias,
                )
                set_module_by_path(model, path, qmod.to(dev))
                n_scalar += 1
                n_conv1d += 1
        else:
            if seed_spec is not None:
                qmod = quantize_linear_seed_vq(
                    mod, seed_spec, gram=g_mat, damping_alpha=float(q.damping_alpha),
                )
                set_module_by_path(model, path, qmod.to(dev))
                n_seed += 1
            elif q_spec is not None:
                qmod = quantize_linear_module(
                    mod, q_spec, gram=g_mat, damping_alpha=float(q.damping_alpha),
                )
                set_module_by_path(model, path, qmod.to(dev))
                n_scalar += 1
    return {"seed_vq_layers": n_seed, "scalar_layers": n_scalar, "conv1d_layers": n_conv1d}


def _quantize_aux_in_place(
    model: nn.Module,
    prof: Profile,
    grams: Optional[Dict[str, torch.Tensor]] = None,
    *,
    dev: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if not prof.aux:
        return {"aux_modules": 0, "aux_embeddings": 0, "aux_linears": 0}
    n_emb = 0
    n_lin = 0
    for path, mod in list(model.named_modules()):
        if not path or _is_protected((path,), prof.protect):
            continue
        matched_mode = None
        for pat, mode in prof.aux.items():
            if fnmatch.fnmatch(path, pat):
                matched_mode = mode
                break
        if matched_mode is None:
            continue
        bits = 4 if "4" in str(matched_mode) else 8
        if isinstance(mod, nn.Embedding):
            qemb = QuantizedEmbedding.from_embedding(mod, bits=bits, group_size=128)
            set_module_by_path(model, path, qemb.to(dev) if dev is not None else qemb)
            n_emb += 1
        elif isinstance(mod, nn.Linear):
            in_f = int(mod.in_features)
            gs = 128 if (in_f >= 128 and in_f % 128 == 0) else max(8, in_f)
            if in_f < gs or in_f % gs != 0:
                continue
            q_spec = QuantSpec(bits=bits, group_size=gs, symmetric=True, use_fwht=False)
            g_mat = (grams or {}).get(path)
            qmod = quantize_linear_module(
                mod, q_spec, gram=g_mat, damping_alpha=float(prof.quant.damping_alpha),
            )
            set_module_by_path(model, path, qmod.to(dev) if dev is not None else qmod)
            n_lin += 1
    return {"aux_modules": n_emb + n_lin, "aux_embeddings": n_emb, "aux_linears": n_lin}


def polish_frozen_codes(
    model: nn.Module,
    teacher: nn.Module,
    batches: Sequence[Any],
    *,
    forward_fn: Callable[[nn.Module, Any], Any],
    loss_fn: Optional[Callable[..., torch.Tensor]] = None,
    polish: Polish,
    device: torch.device,
    cast_fp16: bool = True,
    exclude_fp16_prefixes: Sequence[str] = (),
    protect_patterns: Sequence[str] = (),
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Magnitude-normalized frozen-code QAT-STE distillation polish."""
    eff_loss = loss_fn or _default_distill_loss
    steps = max(0, int(polish.steps))
    if steps == 0 or not batches:
        return model, {"steps": 0, "skipped": True}

    all_b = list(batches)
    n_val = min(max(1, len(all_b) // 4), max(1, len(all_b) - 1)) if len(all_b) >= 2 else 1
    val_batches = all_b[:n_val]
    train_batches = all_b[n_val:] if len(all_b) > n_val else all_b

    # Precompute teacher outputs on device
    teacher.eval()
    t_val_outs = []
    t_tr_outs = []
    with torch.no_grad():
        for b in val_batches:
            t_val_outs.append(forward_fn(teacher, b))
        for b in train_batches:
            t_tr_outs.append(forward_fn(teacher, b))

    # Enable QAT-STE on frozen SeedVQ modules; cast QuantizedEmbedding scales to FP32 for safe math
    n_qat = int(enable_qat_ste(model, learn_scales=bool(polish.learn_scales), learn_weights=bool(polish.learn_weights)))
    qemb_orig_dtypes = []
    for mod in model.modules():
        if isinstance(mod, QuantizedEmbedding) and mod.scales.dtype != torch.float32:
            qemb_orig_dtypes.append((mod, mod.scales.dtype))
            mod.scales = mod.scales.to(torch.float32)

    trainable: List[torch.Tensor] = []
    seen = set()
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            p.requires_grad_(False)
            continue
        if protect_patterns and _is_protected((pname,), protect_patterns):
            p.requires_grad_(False)
            continue
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            trainable.append(p)

    # Also include SeedVQLinear & SeedVQConv1d _polish_scales if enabled
    for _name, mod in model.named_modules():
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d)) and polish.learn_scales:
            ps = getattr(mod, "_polish_scales", None)
            if isinstance(ps, nn.Parameter) and ps.requires_grad and ps.data_ptr() not in seen:
                seen.add(ps.data_ptr())
                trainable.append(ps)

    if not trainable:
        finalize_qat_ste(model)
        for mod, orig_dt in qemb_orig_dtypes:
            mod.scales = mod.scales.to(orig_dt)
        return model, {"steps": 0, "n_qat_modules": n_qat, "n_trainable_tensors": 0}

    base_lr = float(polish.lr)
    scale_ids = {
        id(getattr(mod, "_polish_scales", None))
        for mod in model.modules()
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d))
    }
    param_groups = []
    reg_params = [p for p in trainable if id(p) not in scale_ids]
    sc_params = [p for p in trainable if id(p) in scale_ids]
    if reg_params:
        param_groups.append({"params": reg_params, "lr": base_lr})
    if sc_params:
        with torch.no_grad():
            meds = [float(p.detach().abs().float().median().item()) for p in sc_params if p.numel() > 0]
            sc_med = float(sorted(meds)[len(meds) // 2]) if meds else 1.0
        sc_lr = base_lr * 2.0 * max(sc_med, 1e-4)
        param_groups.append({"params": sc_params, "lr": sc_lr})
    adam_eps = 1e-4 if any(p.dtype == torch.float16 for p in trainable) else 1e-8
    opt = torch.optim.AdamW(param_groups, lr=base_lr, eps=adam_eps, weight_decay=0.0)

    def _eval_val() -> float:
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for b, to in zip(val_batches, t_val_outs):
                so = forward_fn(model, b)
                tot += float(_call_loss_flexible(eff_loss, so, to, b, model).item())
        return tot / max(1, len(val_batches))

    init_val = _eval_val()
    best_val = init_val
    best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
    eval_every = max(1, int(polish.eval_every))
    skipped_nan = 0
    model.eval()

    for step in range(steps):
        idx = step % len(train_batches)
        b = train_batches[idx]
        to = t_tr_outs[idx]
        opt.zero_grad(set_to_none=True)
        so = forward_fn(model, b)
        loss = _call_loss_flexible(eff_loss, so, to, b, model)
        if not torch.isfinite(loss):
            skipped_nan += 1
            continue
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable):
            skipped_nan += 1
            opt.zero_grad(set_to_none=True)
            continue
        if float(polish.grad_clip) > 0:
            torch.nn.utils.clip_grad_norm_(trainable, float(polish.grad_clip))
        opt.step()

        if (step + 1) % eval_every == 0 or (step + 1) == steps:
            v = _eval_val()
            improved = torch.isfinite(torch.tensor(v)).item() and v <= best_val
            if improved:
                best_val = v
                best_state = {k: val.detach().clone().cpu() for k, val in model.state_dict().items()}
            if verbose:
                mark = " *" if improved else ""
                print(f"    [polish {step+1:4d}/{steps}] val_loss={v:.5f} (best={best_val:.5f}){mark}", flush=True)
            model.eval()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    finalize_qat_ste(model)
    for mod, orig_dt in qemb_orig_dtypes:
        mod.scales = mod.scales.to(orig_dt)
    model.eval()
    if cast_fp16:
        cast_unquantized_fp16(model, exclude_prefixes=exclude_fp16_prefixes)

    return model, {
        "steps": steps,
        "lr": base_lr,
        "skipped_nan": skipped_nan,
        "n_qat_modules": n_qat,
        "n_trainable_tensors": len(trainable),
        "n_train_batches": len(train_batches),
        "init_val_loss": round(init_val, 5),
        "best_val_loss": round(best_val, 5),
    }


def _measure_and_save_ckpt(
    model: nn.Module,
    ckpt_dir: Optional[Path],
    *,
    profile: Profile,
    exclude_fp16_prefixes: Sequence[str] = (),
) -> Dict[str, Any]:
    if profile.cast_unquantized_fp16:
        cast_unquantized_fp16(model, exclude_prefixes=exclude_fp16_prefixes)
    phys_bytes = physical_size_bytes(model)
    info: Dict[str, Any] = {
        "params": count_parameters(model),
        "physical_mb": round(phys_bytes / 1e6, 3),
    }
    if ckpt_dir is not None:
        runtime_save(model, ckpt_dir, profile=profile)
        sf_path = ckpt_dir / "model.safetensors"
        js_path = ckpt_dir / "kiri_structure.json"
        sf_bytes = sf_path.stat().st_size if sf_path.exists() else 0
        js_bytes = js_path.stat().st_size if js_path.exists() else 0
        info["ckpt_mb"] = round((sf_bytes + js_bytes) / 1e6, 3)
        info["lzma_mb"] = None
        info["ckpt_dir"] = str(ckpt_dir)
    return info


@dataclass
class ArtifactSummary:
    stage: str
    profile_name: str
    params: int
    physical_mb: float
    ckpt_mb: Optional[float] = None
    lzma_mb: Optional[float] = None
    ckpt_dir: Optional[str] = None
    elapsed_sec: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    polish_info: Optional[Dict[str, Any]] = None
    compiler_passes: Optional[Dict[str, Any]] = None
    pipeline_stages: List[Dict[str, Any]] = field(default_factory=list)
    profile: Dict[str, Any] = field(default_factory=dict)


def _fn_accepts_kwarg(fn: Callable[..., Any], kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kw:
            return True
    return False


def resolve_auto_target(runtime_device: str = "auto") -> str:
    """Resolve a C++23 optimizer target alias from `runtime_device` / available v2 backends."""
    dev = str(runtime_device or "auto").lower().strip()
    if dev in ("cuda", "metal", "cpu", "webgpu", "wasm"):
        return dev
    try:
        from kiri_runtime import NativeSession

        avail = set(NativeSession.available_backends())
        if "cuda" in avail:
            return "cuda"
        if "metal" in avail:
            return "metal"
    except Exception:
        pass
    return "cpu"


def finalize_v2_bundle(
    model: Any,
    bundle_dir: Union[str, Path],
    *,
    export_fn: Callable[..., Dict[str, Any]],
    verify_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    export_kwargs: Optional[Dict[str, Any]] = None,
    verify_kwargs: Optional[Dict[str, Any]] = None,
    graph_opt: Optional[str] = "O3",
    target: str = "auto",
    runtime_device: str = "auto",
    verify: bool = False,
    bench: bool = False,
    bench_kwargs: Optional[Dict[str, Any]] = None,
    pgo_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Unified v2 post-optimization pipeline: Export -> C++23 `kiri-opt` -> Verify -> Benchmark.

    Writes `<bundle_dir>/v2_report.json` and returns the structured report dictionary.
    """
    bundle_path = Path(bundle_dir)
    bundle_path.mkdir(parents=True, exist_ok=True)

    ek: Dict[str, Any] = {}
    for k, v in (export_kwargs or {}).items():
        if _fn_accepts_kwarg(export_fn, k):
            ek[k] = v

    if verbose:
        print(f"  [v2] Exporting Graph IR v2 bundle -> {bundle_path}", flush=True)
    exp_raw = export_fn(model, bundle_path, **ek) or {}
    export_summary: Dict[str, Any] = {
        "graph_path": str(exp_raw.get("graph_path", bundle_path / "kiri_graph.json")),
        "weights_path": str(exp_raw.get("weights_path", bundle_path / "model.safetensors")),
        "default_function": exp_raw.get("default_function"),
        "weight_bytes": int(exp_raw.get("weight_bytes", 0)),
        "total_arena_bytes": int(exp_raw.get("total_arena_bytes", 0)),
        "num_weights": int(exp_raw.get("num_weights", 0)),
    }

    graph_opt_report: Optional[Dict[str, Any]] = None
    g_opt = str(graph_opt).strip() if graph_opt is not None else ""
    if g_opt.lower() not in ("none", "off", "false", "0", ""):
        eff_target = resolve_auto_target(runtime_device) if str(target or "auto").lower() == "auto" else str(target)
        if verbose:
            print(f"  [v2] Running C++23 Graph IR opt ({g_opt}, target={eff_target})...", flush=True)
        opt_res = optimize_exported_bundle(
            bundle_path,
            out_dir=bundle_path,
            pgo_path=pgo_path,
            pipeline=g_opt,
            target=eff_target,
        )
        crep = opt_res.get("compiler_report", {})
        w_after = (bundle_path / "model.safetensors")
        graph_opt_report = {
            "pipeline": opt_res.get("pipeline", g_opt),
            "target": eff_target,
            "verified": bool(crep.get("verified", False)),
            "before": crep.get("before"),
            "after": crep.get("after"),
            "weight_bytes_after": int(w_after.stat().st_size) if w_after.is_file() else export_summary["weight_bytes"],
        }

    verify_report: Optional[Dict[str, Any]] = None
    if verify and verify_fn is not None:
        vk = dict(verify_kwargs or {})
        if _fn_accepts_kwarg(verify_fn, "device") and "device" not in vk:
            vk["device"] = runtime_device
        if verbose:
            print(f"  [v2] Verifying bundle via BundleSession (device={runtime_device})...", flush=True)
        verify_report = verify_fn(model, bundle_path, **vk)

    bench_report: Optional[Dict[str, Any]] = None
    if bench:
        from kiri.cli import benchmark_graph_bundle

        bk = dict(bench_kwargs or {})
        if verbose:
            print(f"  [v2] Benchmarking bundle via kiri-runtime v2 (device={runtime_device})...", flush=True)
        bench_report = benchmark_graph_bundle(bundle_path, device=runtime_device, **bk)

    report: Dict[str, Any] = {
        "bundle_dir": str(bundle_path),
        "export": export_summary,
        "graph_opt": graph_opt_report,
        "verify": verify_report,
        "bench": bench_report,
    }
    (bundle_path / "v2_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


@dataclass
class OptimizationResult:
    profile_name: str
    profile: Profile
    zero_sgd_model: nn.Module
    zero_sgd: ArtifactSummary
    polished_model: Optional[nn.Module] = None
    polished: Optional[ArtifactSummary] = None
    stage_reports: List[StageReport] = field(default_factory=list)
    bundle_report: Optional[Dict[str, Any]] = None

    @property
    def model(self) -> nn.Module:
        return self.polished_model if self.polished_model is not None else self.zero_sgd_model


class Optimizer:
    """Thin C++23-orchestrated KIRI optimizer for PyTorch models."""

    def __init__(
        self,
        *,
        model: Union[nn.Module, Callable[[torch.device], nn.Module], Callable[[], nn.Module]],
        calib: Union[Sequence[Any], Callable[..., Sequence[Any]]],
        name: str = "model",
        forward: Optional[Callable[[nn.Module, Any], Any]] = None,
        loss: Optional[Callable[..., torch.Tensor]] = None,
        polish_calib: Optional[Union[Sequence[Any], Callable[..., Sequence[Any]]]] = None,
        polish_loss: Optional[Callable[..., torch.Tensor]] = None,
        eval: Optional[Callable[..., Dict[str, Any]]] = None,
        sites: Optional[Callable[[nn.Module], Sequence[Any]]] = None,
        profiles: Optional[Mapping[str, Profile]] = None,
        default_profile: str = "release",
        protect_fp32_prefixes: Sequence[str] = (),
        official_refs: Optional[Dict[str, float]] = None,
        post_optimize: Optional[Callable[..., Optional[nn.Module]]] = None,
        export_bundle: Optional[Callable[..., Dict[str, Any]]] = None,
        verify_bundle: Optional[Callable[..., Dict[str, Any]]] = None,
        bundle_bench_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.name = str(name)
        self._model_src = model
        self._calib_src = calib
        self._polish_calib_src = polish_calib
        self.forward_fn = forward or _default_forward
        self.loss_fn = loss or _default_distill_loss
        self.polish_loss_fn = polish_loss or self.loss_fn
        self.eval_fn = eval
        self._sites_fn = sites
        self.profiles: Dict[str, Profile] = dict(profiles) if profiles else {"release": Profile.release()}
        self.default_profile = default_profile if default_profile in self.profiles else next(iter(self.profiles))
        self.protect_fp32_prefixes = tuple(protect_fp32_prefixes)
        self.official_refs = dict(official_refs) if official_refs else {}
        self.post_optimize = post_optimize
        self.export_bundle = export_bundle
        self.verify_bundle = verify_bundle
        self.bundle_bench_kwargs = dict(bundle_bench_kwargs) if bundle_bench_kwargs else {}
        self._custom_passes: List[Dict[str, Any]] = []

    def register_pass(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        phase: str = "custom",
        order: int = 50,
        is_lossy: bool = False,
        requires: Sequence[str] = (),
        invalidates: Sequence[str] = (),
        description: str = "",
    ) -> "Optimizer":
        self._custom_passes.append({
            "name": str(name), "fn": fn, "phase": phase, "order": int(order),
            "is_lossy": bool(is_lossy), "requires": tuple(requires),
            "invalidates": tuple(invalidates), "description": description,
        })
        return self

    def _build_teacher(self, device: torch.device) -> nn.Module:
        if isinstance(self._model_src, nn.Module):
            return self._model_src.to(device).eval()
        sig = inspect.signature(self._model_src)
        m = self._model_src(device) if len(sig.parameters) >= 1 else self._model_src()
        return m.to(device).eval()

    def _resolve_batches(self, src: Any, teacher: nn.Module, device: torch.device, max_count: int = 0) -> List[Any]:
        if callable(src):
            sig = inspect.signature(src)
            params = list(sig.parameters.values())
            n = len(params)
            first_is_dev = n >= 1 and params[0].name in ("dev", "device", "_dev", "_device")
            if n == 0:
                items = src()
            elif n == 1:
                items = src(device) if first_is_dev else src(teacher)
            elif n == 2:
                items = src(device, teacher) if first_is_dev else src(teacher, device)
            else:
                if max_count > 0:
                    items = src(device, teacher, max_count) if first_is_dev else src(teacher, device, max_count)
                else:
                    items = src(device, teacher) if first_is_dev else src(teacher, device)
        else:
            items = src
        out = list(items)
        if max_count > 0:
            out = out[:max_count]
        return out

    def _apply_post_optimize(self, model: nn.Module, prof: Profile, device: torch.device) -> nn.Module:
        if self.post_optimize is None:
            return model
        sig = inspect.signature(self.post_optimize)
        n = len(sig.parameters)
        if n >= 3:
            res = self.post_optimize(model, prof, device)
        elif n == 2:
            res = self.post_optimize(model, prof)
        elif n == 1:
            res = self.post_optimize(model)
        else:
            res = self.post_optimize()
        return res if isinstance(res, nn.Module) else model

    def _call_eval(self, model: nn.Module, device: torch.device, label: str, teacher: nn.Module) -> Dict[str, Any]:
        if self.eval_fn is None:
            return {}
        sig = inspect.signature(self.eval_fn)
        n = len(sig.parameters)
        if n >= 4:
            return dict(self.eval_fn(model, device, label, teacher) or {})
        if n == 3:
            return dict(self.eval_fn(model, device, label) or {})
        if n == 2:
            return dict(self.eval_fn(model, device) or {})
        return dict(self.eval_fn(model) or {})

    def get_profile(self, name: Optional[str] = None, overrides: Sequence[str] = ()) -> Tuple[str, Profile]:
        pname = name or self.default_profile
        if pname not in self.profiles:
            raise KeyError(f"Unknown profile {pname!r}. Available: {sorted(self.profiles)}")
        prof = self.profiles[pname]
        if overrides:
            prof = prof.apply_cli_overrides(overrides)
        return pname, prof

    def compile_graph(
        self,
        profile: Union[str, Profile, None] = None,
        *,
        out_dir: Union[str, Path],
        example_inputs: Any = None,
        overrides: Sequence[str] = (),
        device: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        """Compile directly through the LLVM/MLIR-style Graph IR + C++23 pipeline."""
        dev = torch.device(device) if device is not None else torch.device("cpu")
        pname, prof = (profile if isinstance(profile, Profile) else self.get_profile(profile, overrides=overrides)) if not isinstance(profile, Profile) else ("custom", profile)
        t_model = self._build_teacher(dev)
        c_batches = self._resolve_batches(self._calib_src, t_model, dev)
        ex = example_inputs if example_inputs is not None else c_batches[0]
        return compile_torch_model(
            t_model, ex, c_batches, out_dir,
            pipeline=prof.graph_passes or prof.graph_opt_level or "O3",
            const_fold=bool(prof.passes.const_fold),
            width_budget=prof.budget if prof.budget < 1.0 else None,
            quant_mode=prof.quant.ffn if prof.quant.enabled else None,
            quant_use_fwht=bool(prof.quant.use_fwht),
            lrq_rank=int(prof.quant.lrq_rank),
            lrq_bits=int(prof.quant.lrq_bits),
            rules=prof.rules,
            protect=prof.protect,
            target=prof.target or "apple_m4_cpu",
            batch_tokens=max(1, int(prof.target_batch_tokens)),
            forward_fn=self.forward_fn,
        )

    def optimize(
        self,
        profile: Union[str, Profile, None] = None,
        *,
        profile_name: Optional[str] = None,
        overrides: Sequence[str] = (),
        device: Optional[Union[str, torch.device]] = None,
        out_dir: Optional[Union[str, Path]] = None,
        teacher: Optional[nn.Module] = None,
        calib_batches: Optional[Sequence[Any]] = None,
        polish_batches: Optional[Sequence[Any]] = None,
        run_eval: bool = True,
        verbose: bool = True,
    ) -> OptimizationResult:
        """Execute optimization vertically through C++23 `KiriOptimizer`."""
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if isinstance(profile, Profile):
            pname = profile_name or "custom"
            prof = profile.apply_cli_overrides(overrides) if overrides else profile
        else:
            pname, prof = self.get_profile(profile, overrides=overrides)

        t_model = teacher if teacher is not None else self._build_teacher(dev)
        c_batches = list(calib_batches) if calib_batches is not None else self._resolve_batches(self._calib_src, t_model, dev)
        work = copy.deepcopy(t_model).to(dev).eval()
        fwd = self.forward_fn
        loss_fn = self.loss_fn
        t0 = time.perf_counter()

        def _snap(m: nn.Module) -> Tuple[int, float]:
            return count_parameters(m), physical_size_bytes(m) / 1e6

        st: Dict[str, Any] = {
            "work": work,
            "raw_sites": None,
            "pgo_linear_grams": None,
            "pass_records": [],
            "polish_info": None,
            "z_or_p_size": None,
            "save_dir": None,
            "snaps": {},
            "next_snap_id": 1,
        }

        def _measure_score(m: nn.Module) -> float:
            if not c_batches:
                return 0.0
            probe = c_batches[: min(2, len(c_batches))]
            m.eval()
            tot = 0.0
            with torch.no_grad():
                for b in probe:
                    tot += float(_call_loss_flexible(loss_fn, fwd(m, b), fwd(t_model, b), b, m).item())
            return tot / max(1, len(probe))

        def _record_sr(name: str, order: int, phase: str, status: str, ts0: float, pb: int, mbb: float, m_after: nn.Module, details: Optional[Dict[str, Any]] = None) -> StageReport:
            pa, mba = _snap(m_after)
            rep = StageReport(
                order=order, name=name, phase=phase, status=status,
                elapsed_sec=time.perf_counter() - ts0,
                params_before=pb, params_after=pa, mb_before=mbb, mb_after=mba,
                details=dict(details or {}),
            )
            st["pass_records"].append(rep)
            return rep

        ko = KiriOptimizer()
        try:
            ko.set_snapshot_handler(
                lambda: (st.__setitem__("next_snap_id", st["next_snap_id"] + 1) or st["snaps"].__setitem__(st["next_snap_id"] - 1, copy.deepcopy(st["work"]).cpu()) or (st["next_snap_id"] - 1, _measure_score(st["work"]))),
                lambda hid: st.__setitem__("work", st["snaps"][hid].to(dev)) if hid in st["snaps"] else None,
                lambda hid: st["snaps"].pop(hid, None),
                lambda _hid: _measure_score(st["work"]),
            )

            # Analyses lazily cached & invalidated by C++23
            ko.register_analysis("raw_sites", lambda _r: st.__setitem__("raw_sites", [n for n, m in st["work"].named_modules() if isinstance(m, nn.Linear) and n]))
            ko.register_analysis("pgo_neurons", lambda _r: None)
            ko.register_analysis("pgo_neurons_hh", lambda _r: None)
            ko.register_analysis("pgo_linear_grams", lambda _r: st.__setitem__("pgo_linear_grams", _collect_linear_grams(st["work"], c_batches, fwd) if c_batches else {}))
            ko.register_analysis("adapted_sites", lambda _r: None)

            def _noop_pass(name: str, order: int, phase: str, **kw: Any):
                def _fn(_opts):
                    ts0, (pb, mbb) = time.perf_counter(), _snap(st["work"])
                    _record_sr(name, order, phase, "skipped", ts0, pb, mbb, st["work"], {"note": "handled in C++23 Graph IR"})
                    return {"changed": False}
                ko.register_model_pass(name, _fn, phase=phase, order=order, **kw)

            for nm, od, ph, req, inv in (
                ("constant_folding", 1, "graph_cleanup", ("raw_sites",), ()),
                ("trajectory_cse",   2, "graph_cleanup", ("raw_sites",), ()),
                ("depth_pruning",    3, "structure",     (), ("*",)),
                ("subblock_pruning", 4, "structure",     (), ("*",)),
                ("affine_bypass",    5, "structure",     ("pgo_linear_grams",), ("raw_sites",)),
                ("shared_basis",     6, "structure",     ("pgo_linear_grams",), ("raw_sites",)),
                ("circuit_carving",  7, "structure",     ("raw_sites",), ()),
                ("licm_peephole",   11, "lowering",      (), ()),
            ):
                _noop_pass(nm, od, ph, requires=req, invalidates=inv)

            def _run_quant(_opts):
                ts0, (pb, mbb) = time.perf_counter(), _snap(st["work"])
                info = _quantize_model_in_place(st["work"], prof, st["pgo_linear_grams"] or {}, dev=dev)
                _record_sr("quantization", 8, "quantize", "executed", ts0, pb, mbb, st["work"], info)
                return {"changed": True}

            def _run_aux(_opts):
                ts0, (pb, mbb) = time.perf_counter(), _snap(st["work"])
                info = _quantize_aux_in_place(st["work"], prof, st["pgo_linear_grams"] or {}, dev=dev)
                _record_sr("aux_quantization", 9, "quantize", "executed", ts0, pb, mbb, st["work"], info)
                return {"changed": bool(info["aux_modules"])}

            def _run_polish(_opts):
                ts0, (pb, mbb) = time.perf_counter(), _snap(st["work"])
                p_src = self._polish_calib_src if self._polish_calib_src is not None else self._calib_src
                p_batches = list(polish_batches) if polish_batches is not None else self._resolve_batches(p_src, t_model, dev, max_count=int(prof.polish.calib_count))
                p_work, p_info = polish_frozen_codes(
                    st["work"].to(dev), t_model, p_batches,
                    forward_fn=fwd, loss_fn=self.polish_loss_fn,
                    polish=prof.polish, device=dev, cast_fp16=False,
                    exclude_fp16_prefixes=self.protect_fp32_prefixes,
                    protect_patterns=prof.protect, verbose=verbose,
                )
                st["work"] = p_work
                st["polish_info"] = p_info
                _record_sr("frozen_code_polish", 10, "refine", "executed", ts0, pb, mbb, st["work"], p_info)
                return {"changed": True}

            def _run_fp16(_opts):
                ts0, (pb, mbb) = time.perf_counter(), _snap(st["work"])
                st["z_or_p_size"] = _measure_and_save_ckpt(
                    st["work"], st["save_dir"], profile=prof, exclude_fp16_prefixes=self.protect_fp32_prefixes
                )
                _record_sr("fp16_pack", 12, "lowering", "executed", ts0, pb, mbb, st["work"])
                return {"changed": True}

            ko.register_model_pass("quantization", _run_quant, aliases=("quant",), phase="quantize", order=8, is_lossy=True, requires=("raw_sites", "pgo_linear_grams"))
            ko.register_model_pass("aux_quantization", _run_aux, aliases=("aux",), phase="quantize", order=9, is_lossy=True)
            ko.register_model_pass("frozen_code_polish", _run_polish, aliases=("polish",), phase="refine", order=10)
            ko.register_model_pass("fp16_pack", _run_fp16, aliases=("fp16",), phase="lowering", order=12)

            def _wrap_custom(c_name: str, c_fn: Callable[..., Any], c_phase: str, c_order: int):
                def _exec(_opts):
                    ts_c, (pb_c, mbb_c) = time.perf_counter(), _snap(st["work"])
                    sig = inspect.signature(c_fn)
                    if len(sig.parameters) >= 3:
                        out_m = c_fn(st["work"], prof, c_batches)
                    elif len(sig.parameters) == 2:
                        out_m = c_fn(st["work"], prof)
                    else:
                        out_m = c_fn(st["work"])
                    if isinstance(out_m, nn.Module):
                        st["work"] = out_m
                    _record_sr(f"custom:{c_name}", c_order, c_phase, "executed", ts_c, pb_c, mbb_c, st["work"])
                    return {"changed": True}
                return _exec

            for c_spec in CUSTOM_STAGE_REGISTRY.values():
                after_ord = STAGE_REGISTRY[c_spec.after].order if c_spec.after in STAGE_REGISTRY else 50
                ko.register_model_pass(
                    c_spec.name, _wrap_custom(c_spec.name, c_spec.fn, c_spec.phase, after_ord),
                    phase=c_spec.phase, order=after_ord, is_lossy=c_spec.is_lossy,
                    requires=c_spec.requires, invalidates=c_spec.invalidates, description=c_spec.description,
                )
            for cp in self._custom_passes:
                ko.register_model_pass(
                    cp["name"], _wrap_custom(cp["name"], cp["fn"], cp["phase"], cp["order"]),
                    phase=cp["phase"], order=cp["order"], is_lossy=cp["is_lossy"],
                    requires=cp["requires"], invalidates=cp["invalidates"], description=cp["description"],
                )

            known_targets = {t["name"] for t in ko.list_targets()}
            eff_target = "apple_m4_cpu"
            if prof.target:
                try:
                    cand_target = get_hardware_profile(prof.target).name
                except KeyError:
                    cand_target = prof.target.lower().strip()
                if cand_target in known_targets:
                    eff_target = cand_target
            eff_batch = max(1, int(prof.target_batch_tokens))
            base_out = Path(out_dir) if out_dir is not None else None
            if base_out is not None:
                base_out.mkdir(parents=True, exist_ok=True)
            zero_dir = (base_out / f"{pname}_zerosgd") if base_out is not None else None
            pol_dir = (base_out / f"{pname}_polished") if base_out is not None else None

            if prof.pipeline_dsl:
                st["save_dir"] = zero_dir
                v_out = ko.run_vertical(prof.pipeline_dsl, target=eff_target, batch_tokens=eff_batch, verify_each=True, reset_analyses=True)
                carved = st["work"]
                z_size = st["z_or_p_size"] if st["z_or_p_size"] is not None else _measure_and_save_ckpt(
                    carved, zero_dir, profile=prof, exclude_fp16_prefixes=self.protect_fp32_prefixes
                )
                reps = list(st["pass_records"])
                if reps:
                    reps[-1].details.setdefault("analysis_hits", v_out.report.get("analysis_hits", 0))
                    reps[-1].details.setdefault("analysis_misses", v_out.report.get("analysis_misses", 0))
                    for rep_sr, cpp_sr in zip(reps, v_out.report.get("steps", [])):
                        if cpp_sr.get("rolled_back"):
                            rep_sr.status = "rolled_back"
                            rep_sr.details["rolled_back"] = True
                z_metrics = self._call_eval(carved, dev, f"{pname}_zerosgd", t_model) if run_eval else {}
                z_sum = ArtifactSummary(
                    stage="zero_sgd", profile_name=pname, params=z_size["params"], physical_mb=z_size["physical_mb"],
                    ckpt_mb=z_size.get("ckpt_mb"), ckpt_dir=z_size.get("ckpt_dir"),
                    elapsed_sec=round(time.perf_counter() - t0, 1), metrics=z_metrics,
                    pipeline_stages=[r.to_dict() for r in reps], profile=prof.to_dict(),
                )
                z_mod = self._apply_post_optimize(carved, prof, dev)
                return OptimizationResult(profile_name=pname, profile=prof, zero_sgd_model=z_mod, zero_sgd=z_sum, stage_reports=reps)

            prefix_names = [
                n for n in (
                    "constant_folding", "trajectory_cse", "depth_pruning", "subblock_pruning",
                    "affine_bypass", "shared_basis", "circuit_carving", "quantization", "aux_quantization",
                ) if prof.stage_enabled(n)
            ]
            for cs_name in prof.custom_stages:
                key = str(cs_name).strip().lower().replace("-", "_")
                if key in CUSTOM_STAGE_REGISTRY:
                    prefix_names.append(key)
            for cp in self._custom_passes:
                if cp["name"] not in prefix_names:
                    prefix_names.append(cp["name"])

            if prefix_names:
                plan = ko.plan_pipeline(prefix_names)
                ko.run_vertical(",".join(e["name"] for e in plan), target=eff_target, batch_tokens=eff_batch, verify_each=True, reset_analyses=True)

            carved = st["work"]
            # Backfill skipped StageReports so canonical 12-stage telemetry is always complete
            executed_names = {r.name for r in st["pass_records"]}
            prefix_reports: List[StageReport] = list(st["pass_records"])
            all_prefix = (
                "constant_folding", "trajectory_cse", "depth_pruning", "subblock_pruning",
                "affine_bypass", "shared_basis", "circuit_carving", "quantization", "aux_quantization",
            )
            for pn in all_prefix:
                if pn not in executed_names:
                    sp = STAGE_REGISTRY[pn]
                    pc, mbc = _snap(carved)
                    prefix_reports.append(StageReport(
                        order=sp.order, name=sp.name, phase=sp.phase, status="skipped",
                        params_before=pc, params_after=pc, mb_before=mbc, mb_after=mbc,
                    ))
            prefix_reports.sort(key=lambda r: (r.order, r.name))
            pre_lowering = copy.deepcopy(carved) if prof.stage_enabled("frozen_code_polish") else None

            def _run_tail(tail_names: List[str], m_in: nn.Module, sdir: Optional[Path], label: str, ts_start: float):
                st["work"] = m_in
                st["pass_records"] = []
                st["z_or_p_size"] = None
                st["polish_info"] = None
                st["save_dir"] = sdir
                if tail_names:
                    ko.run_vertical(",".join(tail_names), target=eff_target, batch_tokens=eff_batch, verify_each=True)
                m_out = st["work"]
                sz = st["z_or_p_size"] if st["z_or_p_size"] is not None else _measure_and_save_ckpt(
                    m_out, sdir, profile=prof, exclude_fp16_prefixes=self.protect_fp32_prefixes
                )
                tmap = {r.name: r for r in st["pass_records"]}
                pc, mbc = _snap(m_out)
                reps = list(prefix_reports)
                for tn in ("frozen_code_polish", "licm_peephole", "fp16_pack"):
                    if tn in tmap:
                        reps.append(tmap[tn])
                    else:
                        sp = STAGE_REGISTRY[tn]
                        reps.append(StageReport(order=sp.order, name=sp.name, phase=sp.phase, status="skipped", params_before=pc, params_after=pc, mb_before=mbc, mb_after=mbc))
                met = self._call_eval(m_out, dev, f"{pname}_{label.replace('_', '')}", t_model) if run_eval else {}
                summ = ArtifactSummary(
                    stage=label, profile_name=pname, params=sz["params"], physical_mb=sz["physical_mb"],
                    ckpt_mb=sz.get("ckpt_mb"), ckpt_dir=sz.get("ckpt_dir"),
                    elapsed_sec=round(time.perf_counter() - ts_start, 1),
                    metrics=met, polish_info=st["polish_info"],
                    pipeline_stages=[r.to_dict() for r in reps], profile=prof.to_dict(),
                )
                return m_out, summ, reps

            z_tail = [n for n in ("licm_peephole", "fp16_pack") if prof.stage_enabled(n)]
            z_mod, z_sum, z_reps = _run_tail(z_tail, carved, zero_dir, "zero_sgd", t0)

            p_mod = p_sum = None
            final_reps = z_reps
            if prof.stage_enabled("frozen_code_polish") and pre_lowering is not None:
                p_tail = ["frozen_code_polish"] + [n for n in ("licm_peephole", "fp16_pack") if prof.stage_enabled(n)]
                p_mod, p_sum, final_reps = _run_tail(p_tail, pre_lowering.to(dev), pol_dir, "polished", time.perf_counter())

            if p_mod is not None:
                p_mod = self._apply_post_optimize(p_mod, prof, dev)
            else:
                z_mod = self._apply_post_optimize(z_mod, prof, dev)

            gc.collect()
            return OptimizationResult(
                profile_name=pname, profile=prof,
                zero_sgd_model=z_mod, zero_sgd=z_sum,
                polished_model=p_mod, polished=p_sum,
                stage_reports=final_reps,
            )
        finally:
            ko.close()


def run(opt: Optimizer, argv: Optional[Sequence[str]] = None) -> List[OptimizationResult]:
    """Unified CLI runner for user optimization scripts (`kiri run <script.py>`)."""
    ap = argparse.ArgumentParser(prog=f"kiri run {opt.name}", description=f"Optimize '{opt.name}' with KIRI")
    ap.add_argument("--profile", action="append", default=None, help="Profile name (repeatable)")
    ap.add_argument("--set", dest="overrides", action="append", default=[], help="Override key=value")
    ap.add_argument("--out", default=None, help="Output directory")
    ap.add_argument("--device", default=None, help="Target PyTorch device")
    ap.add_argument("--no-eval", action="store_true", help="Skip evaluation")
    ap.add_argument("--list-profiles", action="store_true", help="List profiles")
    ap.add_argument("--list-stages", action="store_true", help="List canonical stages")
    ap.add_argument("--show-profile", default=None, help="Show profile JSON")
    ap.add_argument("--show-pipeline", default=None, help="Show planned pipeline")
    ap.add_argument("--export-bundle", default=None, help="Export optimized model to Graph IR v2 bundle dir")
    ap.add_argument("--bundle-dtype", choices=("f32", "f16"), default="f32", help="Graph IR v2 activation dtype")
    ap.add_argument("--graph-opt", default="O3", help="C++23 Graph IR opt preset/DSL ('none' to skip)")
    ap.add_argument("--target", default="auto", help="C++23 target preset or alias (auto|cpu|metal|cuda|rtx_5090|apple_m4_metal|...)")
    ap.add_argument("--runtime-device", choices=("auto", "cpu", "cuda", "metal"), default="auto", help="kiri-runtime v2 backend for verify/bench")
    ap.add_argument("--verify-bundle", action="store_true", help="Verify exported v2 bundle via BundleSession")
    ap.add_argument("--bench-bundle", action="store_true", help="Benchmark exported v2 bundle via kiri-runtime v2")
    ap.add_argument("--report-json", default=None, help="Write combined Pareto/v2 JSON report to path")
    ap.add_argument("--quiet", action="store_true", help="Less logging")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.list_stages:
        print(format_stage_registry())
        from kiri.optimizer.stages import CANONICAL_PIPELINE_ORDER
        return {"stages": list(CANONICAL_PIPELINE_ORDER)}
    if args.list_profiles:
        for pn, pf in opt.profiles.items():
            mark = " (default)" if pn == opt.default_profile else ""
            print(f"  {pn:<16s}{mark} — {pf.description}")
        return {"profiles": list(opt.profiles.keys())}
    if args.show_profile:
        _, pf = opt.get_profile(args.show_profile, overrides=args.overrides)
        d = pf.to_dict()
        print(json.dumps(d, indent=2, ensure_ascii=False))
        return d
    if args.show_pipeline:
        _, pf = opt.get_profile(args.show_pipeline, overrides=args.overrides)
        print(pf.describe_pipeline())
        return {"profile": args.show_pipeline, "pipeline": list(pf.pipeline)}

    names = args.profile or [opt.default_profile]
    out_dir = Path(args.out) if args.out else Path("outputs") / opt.name
    bundle_root = Path(args.export_bundle) if args.export_bundle else None
    if bundle_root is not None and opt.export_bundle is None:
        raise RuntimeError(f"Optimizer '{opt.name}' does not define an `export_bundle` hook.")

    results: List[OptimizationResult] = []
    report_rows: List[Dict[str, Any]] = []
    for pn in names:
        res = opt.optimize(pn, overrides=args.overrides, device=args.device, out_dir=out_dir, run_eval=not args.no_eval, verbose=not args.quiet)
        if bundle_root is not None:
            bdir = (bundle_root / pn) if len(names) > 1 else bundle_root
            res.bundle_report = finalize_v2_bundle(
                res.model,
                bdir,
                export_fn=opt.export_bundle,
                verify_fn=opt.verify_bundle,
                export_kwargs={"activation_dtype": args.bundle_dtype},
                graph_opt=args.graph_opt,
                target=args.target,
                runtime_device=args.runtime_device,
                verify=args.verify_bundle,
                bench=args.bench_bundle,
                bench_kwargs=opt.bundle_bench_kwargs,
                verbose=not args.quiet,
            )
        final_sum = res.polished if res.polished is not None else res.zero_sgd
        report_rows.append({
            "profile": res.profile_name,
            "stage": final_sum.stage,
            "physical_mb": final_sum.physical_mb,
            "ckpt_mb": final_sum.ckpt_mb,
            "metrics": final_sum.metrics,
            "bundle_report": res.bundle_report,
        })
        results.append(res)

    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if bundle_root is not None or args.report_json:
        print(json.dumps(report_rows if len(report_rows) > 1 else report_rows[0], indent=2, ensure_ascii=False))
    return results
