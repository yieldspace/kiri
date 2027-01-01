"""LLVM/MLIR-Style Thin PyTorch Frontend for the C++23 KIRI Optimizer (`kiri.optimizer.pgo_export`).

PyTorch's role is strictly reduced to:
  1. Collecting calibration PGO statistics (input Hessian H = X^T X, mean/var/rms,
     optional output channel stats) via lightweight forward hooks — zero backprop.
  2. Exporting raw Graph IR (`kiri_graph.json` + `model.safetensors`) via `kiri_runtime`.
  3. Handing everything to C++23 `libkiri_optimizer` / `kiri-opt` to run ALL structural,
     constant-folding, quantization (W8/W4/E8 + OBQ + FWHT + auto RD), fusion, legalize,
     and static arena planning passes natively.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


def _save_safetensors(tensors: Dict[str, np.ndarray], path: Path) -> Path:
    from safetensors.numpy import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    save_file(contiguous, str(path))
    return path


def collect_graph_pgo(
    model: nn.Module,
    calib_batches: Sequence[Any],
    out_path: Optional[Union[str, Path]] = None,
    *,
    forward_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
    collect_gram: bool = True,
    collect_output_stats: bool = True,
    max_gram_dim: int = 4096,
    dtype: np.dtype = np.float32,
) -> Dict[str, np.ndarray]:
    """Collect per-`nn.Linear` PGO statistics into safetensors tensors for C++23 `kiri-opt --pgo`.

    Emits keys matching `engine/src/kiri_pgo.hpp`:
      `<name>.weight.__gram`     [K, K]  H = (1/N) X^T X
      `<name>.weight.__mean`     [K]
      `<name>.weight.__var`      [K]
      `<name>.weight.__rms`      [K]
      `<name>.weight.__out_mean` [N]
      `<name>.weight.__out_var`  [N]
      `<name>.weight.__out_rms`  [N]
      `<name>.weight.__count`    [1]
    """
    was_training = model.training
    model.eval()

    acc: Dict[str, Dict[str, Any]] = {}
    handles: List[Any] = []

    def _make_hook(mod_name: str):
        def _hook(_mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().to(torch.float64)
            if x.ndim < 2:
                return
            x2 = x.reshape(-1, x.shape[-1])
            n_tok = int(x2.shape[0])
            k_dim = int(x2.shape[1])
            if n_tok <= 0:
                return

            st = acc.get(mod_name)
            if st is None:
                st = {
                    "n": 0,
                    "sum": torch.zeros(k_dim, dtype=torch.float64, device=x2.device),
                    "sum_sq": torch.zeros(k_dim, dtype=torch.float64, device=x2.device),
                    "gram": (
                        torch.zeros((k_dim, k_dim), dtype=torch.float64, device=x2.device)
                        if (collect_gram and k_dim <= max_gram_dim)
                        else None
                    ),
                    "out_sum": None,
                    "out_sum_sq": None,
                    "in_absmax": 0.0,
                    "out_absmax": 0.0,
                }
                acc[mod_name] = st

            st["n"] += n_tok
            st["sum"].add_(x2.sum(dim=0))
            st["sum_sq"].add_((x2 * x2).sum(dim=0))
            cur_in_max = float(x2.abs().max().item()) if x2.numel() else 0.0
            if cur_in_max > st["in_absmax"]:
                st["in_absmax"] = cur_in_max
            if st["gram"] is not None:
                st["gram"].add_(x2.T @ x2)

            if collect_output_stats and isinstance(output, torch.Tensor) and output.ndim >= 2:
                y2 = output.detach().to(torch.float64).reshape(-1, output.shape[-1])
                if st["out_sum"] is None:
                    out_d = int(y2.shape[1])
                    st["out_sum"] = torch.zeros(out_d, dtype=torch.float64, device=y2.device)
                    st["out_sum_sq"] = torch.zeros(out_d, dtype=torch.float64, device=y2.device)
                st["out_sum"].add_(y2.sum(dim=0))
                st["out_sum_sq"].add_((y2 * y2).sum(dim=0))
                cur_out_max = float(y2.abs().max().item()) if y2.numel() else 0.0
                if cur_out_max > st["out_absmax"]:
                    st["out_absmax"] = cur_out_max

        return _hook

    def _make_conv1d_hook(mod_name: str, is_pointwise: bool):
        def _hook(_mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().to(torch.float64)
            if x.ndim != 3:
                return
            x2 = x.transpose(1, 2).reshape(-1, x.shape[1])
            n_tok = int(x2.shape[0])
            c_in = int(x2.shape[1])
            if n_tok <= 0:
                return
            st = acc.get(mod_name)
            if st is None:
                st = {
                    "n": 0,
                    "sum": torch.zeros(c_in, dtype=torch.float64, device=x2.device),
                    "sum_sq": torch.zeros(c_in, dtype=torch.float64, device=x2.device),
                    "gram": (
                        torch.zeros((c_in, c_in), dtype=torch.float64, device=x2.device)
                        if (is_pointwise and collect_gram and c_in <= max_gram_dim)
                        else None
                    ),
                    "out_sum": None,
                    "out_sum_sq": None,
                    "in_absmax": 0.0,
                    "out_absmax": 0.0,
                }
                acc[mod_name] = st
            st["n"] += n_tok
            st["sum"].add_(x2.sum(dim=0))
            st["sum_sq"].add_((x2 * x2).sum(dim=0))
            cur_in_max = float(x2.abs().max().item()) if x2.numel() else 0.0
            if cur_in_max > st["in_absmax"]:
                st["in_absmax"] = cur_in_max
            if st["gram"] is not None:
                st["gram"].add_(x2.T @ x2)
            if collect_output_stats and isinstance(output, torch.Tensor) and output.ndim == 3:
                y2 = output.detach().to(torch.float64).transpose(1, 2).reshape(-1, output.shape[1])
                if st["out_sum"] is None:
                    c_out = int(y2.shape[1])
                    st["out_sum"] = torch.zeros(c_out, dtype=torch.float64, device=y2.device)
                    st["out_sum_sq"] = torch.zeros(c_out, dtype=torch.float64, device=y2.device)
                st["out_sum"].add_(y2.sum(dim=0))
                st["out_sum_sq"].add_((y2 * y2).sum(dim=0))
                cur_out_max = float(y2.abs().max().item()) if y2.numel() else 0.0
                if cur_out_max > st["out_absmax"]:
                    st["out_absmax"] = cur_out_max
        return _hook

    emb_acc: Dict[str, Dict[str, Any]] = {}

    def _make_embed_hook(mod_name: str, num_emb: int):
        def _hook(_mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            st = emb_acc.get(mod_name)
            if st is None:
                st = {"counts": np.zeros(num_emb, dtype=np.float64), "out_absmax": 0.0}
                emb_acc[mod_name] = st
            ids = inputs[0].detach().to(torch.long).reshape(-1).cpu().numpy()
            valid = ids[(ids >= 0) & (ids < num_emb)]
            if valid.size > 0:
                st["counts"] += np.bincount(valid, minlength=num_emb)
            if isinstance(output, torch.Tensor) and output.numel() > 0:
                mx = float(output.detach().abs().max().item())
                if mx > st["out_absmax"]:
                    st["out_absmax"] = mx
        return _hook

    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        if isinstance(mod, nn.Linear):
            handles.append(mod.register_forward_hook(_make_hook(mod_name)))
        elif isinstance(mod, nn.Conv1d):
            is_pw = (mod.kernel_size == (1,) and mod.groups == 1 and mod.stride == (1,) and mod.padding == (0,))
            handles.append(mod.register_forward_hook(_make_conv1d_hook(mod_name, is_pw)))
        elif isinstance(mod, nn.Embedding):
            handles.append(mod.register_forward_hook(_make_embed_hook(mod_name, int(mod.num_embeddings))))

    try:
        with torch.no_grad():
            for batch in calib_batches:
                if forward_fn is not None:
                    forward_fn(model, batch)
                elif isinstance(batch, dict):
                    model(**batch)
                elif isinstance(batch, (tuple, list)):
                    model(*batch)
                else:
                    model(batch)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    tensors: Dict[str, np.ndarray] = {}
    out_dt = np.dtype(dtype)
    for mod_name, st in acc.items():
        n = int(st["n"])
        if n <= 0:
            continue
        inv_n = 1.0 / float(n)
        prefix = f"{mod_name}.weight"
        mean = (st["sum"] * inv_n).cpu().numpy()
        mean_sq = (st["sum_sq"] * inv_n).cpu().numpy()
        var = np.maximum(0.0, mean_sq - mean * mean)
        rms = np.sqrt(np.maximum(0.0, mean_sq))
        tensors[f"{prefix}.__mean"] = mean.astype(out_dt)
        tensors[f"{prefix}.__var"] = var.astype(out_dt)
        tensors[f"{prefix}.__rms"] = rms.astype(out_dt)
        tensors[f"{prefix}.__count"] = np.array([float(n)], dtype=np.float32)

        if st["gram"] is not None:
            gram = (st["gram"] * inv_n).cpu().numpy()
            tensors[f"{prefix}.__gram"] = gram.astype(out_dt)

        if st["out_sum"] is not None and st["out_sum_sq"] is not None:
            om = (st["out_sum"] * inv_n).cpu().numpy()
            oms = (st["out_sum_sq"] * inv_n).cpu().numpy()
            ov = np.maximum(0.0, oms - om * om)
            orms = np.sqrt(np.maximum(0.0, oms))
            tensors[f"{prefix}.__out_mean"] = om.astype(out_dt)
            tensors[f"{prefix}.__out_var"] = ov.astype(out_dt)
            tensors[f"{prefix}.__out_rms"] = orms.astype(out_dt)
        if st.get("in_absmax", 0.0) > 0.0:
            tensors[f"{prefix}.__absmax"] = np.array([float(st["in_absmax"])], dtype=np.float32)
        if st.get("out_absmax", 0.0) > 0.0:
            tensors[f"{prefix}.__out_absmax"] = np.array([float(st["out_absmax"])], dtype=np.float32)

    for mod_name, st in emb_acc.items():
        prefix = f"{mod_name}.weight"
        counts = st["counts"]
        tot = float(counts.sum())
        if tot > 0.0:
            tensors[f"{prefix}.__token_freq"] = (counts / tot).astype(np.float32)
        if st.get("out_absmax", 0.0) > 0.0:
            tensors[f"{prefix}.__out_absmax"] = np.array([float(st["out_absmax"])], dtype=np.float32)

    if out_path is not None:
        _save_safetensors(tensors, Path(out_path))
    return tensors


def _format_rules_spec(rules: Mapping[str, Any]) -> str:
    entries: List[str] = []
    for pat, val in rules.items():
        if isinstance(val, str):
            entries.append(f"{pat}:{val}")
        else:
            mode = getattr(val, "mode", None)
            if not mode:
                continue
            item = f"{pat}:{mode}"
            lrq = getattr(val, "lrq_rank", None)
            if lrq is not None and int(lrq) >= 0:
                item += f":lrq={int(lrq)}"
            entries.append(item)
    return "|".join(entries)


def profile_to_graph_dsl(prof: Any, *, has_pgo: bool = True) -> str:
    """Translate a `Profile` into the canonical C++23 Graph IR pipeline DSL."""
    if getattr(prof, "pipeline_dsl", None):
        return str(prof.pipeline_dsl)

    stages: List[str] = []
    passes_cfg = getattr(prof, "passes", None)
    if has_pgo and passes_cfg is not None and getattr(passes_cfg, "const_fold", False):
        vr = float(getattr(passes_cfg, "const_var_ratio", 0.01))
        stages.append(f"graph-const-fold<var_ratio={vr}>")

    budget = float(getattr(prof, "budget", 1.0))
    protect = list(getattr(prof, "protect", ()) or ())
    if 0.0 < budget < 1.0:
        wopts = [f"budget={budget:.6f}"]
        if protect:
            wopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-width-carve<{';'.join(wopts)}>")

    quant = getattr(prof, "quant", None)
    rules = getattr(prof, "rules", None) or {}
    if quant is not None and getattr(quant, "enabled", False):
        mode = str(getattr(quant, "ffn", "e8_2p0"))
        gs = getattr(quant, "group_size", 128)
        eff_gs = 128 if gs == "auto" else int(gs)
        qopts = [
            f"mode={mode}",
            f"group_size={eff_gs}",
            f"use_obq={1 if has_pgo else 0}",
            f"use_fwht={1 if getattr(quant, 'use_fwht', True) else 0}",
            f"lrq_rank={int(getattr(quant, 'lrq_rank', 0))}",
            f"lrq_bits={int(getattr(quant, 'lrq_bits', 8))}",
        ]
        if rules:
            rspec = _format_rules_spec(rules)
            if rspec:
                qopts.append(f"rules={rspec}")
        if protect:
            qopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-quantize<{';'.join(qopts)}>")

    opt_lv = getattr(prof, "graph_passes", None) or getattr(prof, "graph_opt_level", None) or "O3"
    stages.append(str(opt_lv))
    return ",".join(stages)


def optimize_exported_bundle(
    bundle_dir: Union[str, Path],
    *,
    out_dir: Optional[Union[str, Path]] = None,
    pgo_path: Optional[Union[str, Path]] = None,
    pipeline: str = "O3",
    const_fold: bool = True,
    width_budget: Optional[float] = None,
    width_align: int = 8,
    quant_mode: Optional[str] = None,
    quant_group_size: int = 128,
    quant_use_obq: bool = True,
    quant_use_fwht: bool = True,
    quant_min_elements: int = 256,
    quant_budget_bytes: Optional[int] = None,
    lrq_rank: int = 0,
    lrq_bits: int = 8,
    rules: Optional[Mapping[str, Any]] = None,
    protect: Sequence[str] = (),
    embed_quant_mode: Optional[str] = None,
    mixed_precision: bool = False,
    fp16_safe_max: float = 16384.0,
    conv1d_budget: Optional[float] = None,
    conv1d_lower_pointwise: bool = False,
    block_bypass_ratio: Optional[float] = None,
    block_bypass_keep_ratio: Optional[float] = None,
    target_json: Optional[Union[str, Path]] = None,
    target: str = "apple_m4_cpu",
    batch_tokens: int = 1,
    objective: str = "latency",
) -> Dict[str, Any]:
    """Run C++23 `KiriOptimizer` over an already-exported Graph IR v1/v2 bundle."""
    import json as _json
    from kiri.optimizer.native_engine import KiriOptimizer

    src = Path(bundle_dir)
    dst = Path(out_dir) if out_dir is not None else src
    graph_path = src / "kiri_graph.json"
    weights_path = src / "model.safetensors"

    stages: List[str] = []
    if conv1d_lower_pointwise or (conv1d_budget is not None and 0.0 < float(conv1d_budget) < 1.0):
        copts = [f"lower_pointwise={1 if conv1d_lower_pointwise else 0}"]
        if conv1d_budget is not None and 0.0 < float(conv1d_budget) < 1.0:
            copts.append(f"budget={float(conv1d_budget):.6f}")
        if protect:
            copts.append("protect=" + ",".join(protect))
        stages.append(f"graph-conv1d-opt<{';'.join(copts)}>")
    if (block_bypass_ratio is not None and float(block_bypass_ratio) > 0.0) or (
        block_bypass_keep_ratio is not None and 0.0 < float(block_bypass_keep_ratio) < 1.0
    ):
        bopts = []
        if block_bypass_ratio is not None and float(block_bypass_ratio) > 0.0:
            bopts.append(f"max_ratio={float(block_bypass_ratio):.6f}")
        if block_bypass_keep_ratio is not None and 0.0 < float(block_bypass_keep_ratio) < 1.0:
            bopts.append(f"keep_ratio={float(block_bypass_keep_ratio):.6f}")
        if protect:
            bopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-block-bypass<{';'.join(bopts)}>")
    if const_fold and pgo_path is not None and Path(pgo_path).is_file():
        stages.append("graph-const-fold")
    if width_budget is not None and 0.0 < float(width_budget) < 1.0:
        wopts = [f"budget={float(width_budget):.6f}", f"align={int(width_align)}"]
        if protect:
            wopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-width-carve<{';'.join(wopts)}>")
    if embed_quant_mode is not None and str(embed_quant_mode).lower() not in ("", "none", "fp16"):
        eopts = [
            f"mode={embed_quant_mode}",
            f"group_size={int(quant_group_size)}",
            f"use_obq={1 if quant_use_obq else 0}",
            f"use_fwht={1 if quant_use_fwht else 0}",
        ]
        if protect:
            eopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-quantize-embed<{';'.join(eopts)}>")
    if (quant_mode is not None and quant_mode.lower() not in ("", "none", "fp16")) or rules:
        qopts = [
            f"mode={quant_mode or 'e8_2p0'}",
            f"group_size={int(quant_group_size)}",
            f"use_obq={1 if quant_use_obq else 0}",
            f"use_fwht={1 if quant_use_fwht else 0}",
            f"min_elements={int(quant_min_elements)}",
            f"lrq_rank={int(lrq_rank)}",
            f"lrq_bits={int(lrq_bits)}",
        ]
        if quant_budget_bytes is not None and int(quant_budget_bytes) > 0:
            qopts.append(f"budget_bytes={int(quant_budget_bytes)}")
        if rules:
            rspec = _format_rules_spec(rules)
            if rspec:
                qopts.append(f"rules={rspec}")
        if protect:
            qopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-quantize<{';'.join(qopts)}>")
    if mixed_precision:
        mopts = ["keep_io_f32=1", f"fp16_safe_max={float(fp16_safe_max):.1f}"]
        if protect:
            mopts.append("protect=" + ",".join(protect))
        stages.append(f"graph-mixed-precision<{';'.join(mopts)}>")
    if pipeline:
        stages.append(pipeline)
    full_dsl = ",".join(stages) if stages else "O3"

    eff_target = target
    with KiriOptimizer() as opt:
        if target_json is not None and Path(target_json).is_file():
            tj = _json.loads(Path(target_json).read_text(encoding="utf-8"))
            eff_target = str(opt.register_target(tj))
        if pgo_path is not None and Path(pgo_path).is_file():
            opt.load_pgo_file(pgo_path)
        comp_rep = opt.optimize_files(
            graph_path,
            weights_path if weights_path.is_file() else None,
            dst,
            pipeline=full_dsl,
            target=eff_target,
            batch_tokens=batch_tokens,
            objective=objective,
            verify_each=True,
        )
    return {"pipeline": full_dsl, "compiler_report": comp_rep, "out_dir": str(dst)}


def compile_torch_model(
    model: nn.Module,
    example_inputs: Any,
    calib_batches: Sequence[Any],
    out_dir: Union[str, Path],
    *,
    pipeline: str = "O3",
    const_fold: bool = True,
    width_budget: Optional[float] = None,
    width_align: int = 8,
    quant_mode: Optional[str] = None,
    quant_group_size: int = 128,
    quant_use_obq: bool = True,
    quant_use_fwht: bool = True,
    quant_min_elements: int = 256,
    quant_budget_bytes: Optional[int] = None,
    lrq_rank: int = 0,
    lrq_bits: int = 8,
    rules: Optional[Mapping[str, Any]] = None,
    protect: Sequence[str] = (),
    embed_quant_mode: Optional[str] = None,
    mixed_precision: bool = False,
    fp16_safe_max: float = 16384.0,
    conv1d_budget: Optional[float] = None,
    conv1d_lower_pointwise: bool = False,
    block_bypass_ratio: Optional[float] = None,
    block_bypass_keep_ratio: Optional[float] = None,
    target_json: Optional[Union[str, Path]] = None,
    target: str = "apple_m4_cpu",
    batch_tokens: int = 1,
    objective: str = "latency",
    forward_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
    collect_gram: bool = True,
    **export_kwargs: Any,
) -> Dict[str, Any]:
    """One-call LLVM-style compilation: PyTorch -> PGO + raw Graph IR -> C++23 `KiriOptimizer`.

    Returns a dictionary containing `graph_path`, `weights_path`, `pgo_path`, `compiler_report`,
    and `pipeline`, ready for immediate zero-alloc execution in `kiri_runtime.NativeSession`.
    """
    from kiri_runtime import export_kiri_graph

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    pgo_path = out_p / "pgo.safetensors"

    pgo_tensors = collect_graph_pgo(
        model,
        calib_batches,
        pgo_path,
        forward_fn=forward_fn,
        collect_gram=collect_gram,
        collect_output_stats=True,
    )

    exp_info = export_kiri_graph(model, example_inputs, out_p, **export_kwargs)
    opt_res = optimize_exported_bundle(
        out_p,
        out_dir=out_p,
        pgo_path=pgo_path if pgo_tensors else None,
        pipeline=pipeline,
        const_fold=const_fold,
        width_budget=width_budget,
        width_align=width_align,
        quant_mode=quant_mode,
        quant_group_size=quant_group_size,
        quant_use_obq=quant_use_obq,
        quant_use_fwht=quant_use_fwht,
        quant_min_elements=quant_min_elements,
        quant_budget_bytes=quant_budget_bytes,
        lrq_rank=lrq_rank,
        lrq_bits=lrq_bits,
        rules=rules,
        protect=protect,
        embed_quant_mode=embed_quant_mode,
        mixed_precision=mixed_precision,
        fp16_safe_max=fp16_safe_max,
        conv1d_budget=conv1d_budget,
        conv1d_lower_pointwise=conv1d_lower_pointwise,
        block_bypass_ratio=block_bypass_ratio,
        block_bypass_keep_ratio=block_bypass_keep_ratio,
        target_json=target_json,
        target=target,
        batch_tokens=batch_tokens,
        objective=objective,
    )
    exp_info["pgo_path"] = str(pgo_path)
    exp_info["pipeline"] = opt_res["pipeline"]
    exp_info["compiler_report"] = opt_res["compiler_report"]
    return exp_info


__all__ = [
    "collect_graph_pgo",
    "compile_torch_model",
    "optimize_exported_bundle",
    "profile_to_graph_dsl",
]
