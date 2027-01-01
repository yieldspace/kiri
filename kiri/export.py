"""Real Physical Edge Exporters & Benchmarking for KIRI v4.0.

Supports:
  - ONNX export (explicit ``dynamo=False``, dynamic axes, ``onnx.checker``,
    optional INT8 dynamic / INT4 ORT quantization, ORT numerical check)
  - CoreML export (optional ``coremltools``, FP16 / INT8 / INT4 linear /
    INT4 palettize, mixed-precision ``op_name_configs``)
  - Edge benchmarking across ``pytorch_cpu``, ``pytorch_mps``, ``pytorch_cuda``,
    ``onnxruntime``, and ``coreml``
  - Split-graph helpers ``export_haas_edge`` and ``export_whisper_edge``
"""

from __future__ import annotations

import copy
import inspect
import os
import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ExportReport:
    format: str
    out_path: str
    size_bytes: int
    size_mb: float
    verified: bool
    max_abs_diff: Optional[float] = None
    cosine_sim: Optional[float] = None
    p50_ms: Optional[float] = None
    p95_ms: Optional[float] = None
    notes: List[str] = field(default_factory=list)


def _path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        total = int(path.stat().st_size)
        # Include companion ONNX external data file if present
        data_file = Path(str(path) + ".data")
        if data_file.exists():
            total += int(data_file.stat().st_size)
        return total
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            total += int((Path(root) / fn).stat().st_size)
    return total


def _normalize_inputs(example_inputs: Any) -> Tuple[Any, ...]:
    if isinstance(example_inputs, tuple):
        return example_inputs
    if isinstance(example_inputs, list):
        return tuple(example_inputs)
    return (example_inputs,)


def _flatten_outputs(out: Any) -> List[np.ndarray]:
    res: List[np.ndarray] = []
    if isinstance(out, torch.Tensor):
        t = out.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        res.append(t.numpy())
    elif isinstance(out, np.ndarray):
        res.append(out)
    elif isinstance(out, (tuple, list)):
        for item in out:
            res.extend(_flatten_outputs(item))
    elif isinstance(out, dict):
        for item in out.values():
            res.extend(_flatten_outputs(item))
    return res


def _compare_outputs(ref: List[np.ndarray], cand: List[np.ndarray]) -> Tuple[float, float]:
    """Compare outputs enforcing exact arity, exact shapes, isfinite, int equality, and zero-vector cos guard (E-4)."""
    if not ref or not cand or len(ref) != len(cand):
        raise ValueError(f"Output arity mismatch: ref={len(ref)}, cand={len(cand)}")
    max_diff = 0.0
    int_mismatch = False
    non_finite = False
    ref_cat: List[np.ndarray] = []
    cand_cat: List[np.ndarray] = []
    for r, c in zip(ref, cand):
        if r.shape != c.shape:
            raise ValueError(f"Output shape mismatch: ref={r.shape}, cand={c.shape}")
        if r.size == 0:
            continue
        if np.issubdtype(r.dtype, np.integer) or r.dtype == np.bool_:
            if not (np.issubdtype(c.dtype, np.integer) or c.dtype == np.bool_):
                int_mismatch = True
                max_diff = float("inf")
            elif not np.array_equal(r, c):
                int_mismatch = True
                diff = float(np.max(np.abs(r.astype(np.int64) - c.astype(np.int64))))
                if diff > max_diff:
                    max_diff = diff
            continue
        rf = r.astype(np.float64, copy=False).reshape(-1)
        cf = c.astype(np.float64, copy=False).reshape(-1)
        if not np.all(np.isfinite(rf)) or not np.all(np.isfinite(cf)):
            non_finite = True
            max_diff = float("inf")
            continue
        diff = float(np.max(np.abs(rf - cf)))
        if diff > max_diff:
            max_diff = diff
        ref_cat.append(rf)
        cand_cat.append(cf)
    if non_finite:
        return float("inf"), 0.0
    if int_mismatch:
        return max_diff, 0.0
    if not ref_cat:
        return max_diff, 1.0
    rv = np.concatenate(ref_cat)
    cv = np.concatenate(cand_cat)
    r_norm = float(np.linalg.norm(rv))
    c_norm = float(np.linalg.norm(cv))
    if r_norm < 1e-18 and c_norm < 1e-18:
        cos = 1.0
    elif r_norm < 1e-18 or c_norm < 1e-18:
        cos = 0.0
    else:
        cos = float(np.dot(rv, cv) / (r_norm * c_norm))
    return max_diff, cos


def _has_packed_int4(model: nn.Module) -> bool:
    """Detect packed INT4 quantized layers that require opset >= 18 for bitwise unpack ops (E-1)."""
    for mod in model.modules():
        if mod.__class__.__name__ in {"QuantizedLinear", "QuantizedConv1d"}:
            spec = getattr(mod, "spec", None)
            if (spec is not None and getattr(spec, "bits", None) == 4) or hasattr(mod, "qweight_packed"):
                return True
    return False


def _materialize_quantized_for_export(model: nn.Module) -> Tuple[nn.Module, int]:
    """Replace QuantizedLinear/QuantizedConv1d/SeedVQLinear with static FP32 nn.Linear/nn.Conv1d on an export clone (E-3)."""
    def _convert_leaf(mod: nn.Module) -> Optional[nn.Module]:
        cls_name = mod.__class__.__name__
        if cls_name in {"QuantizedLinear", "SeedVQLinear", "E8VQLinear", "LRQLinear"} and hasattr(mod, "dequantize_weight"):
            w = mod.dequantize_weight(dtype=torch.float32).detach()
            bias_src = getattr(mod, "bias", None)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(bias_src is not None), dtype=torch.float32)
            with torch.no_grad():
                lin.weight.copy_(w)
                if bias_src is not None and lin.bias is not None:
                    lin.bias.copy_(bias_src.detach().to(dtype=torch.float32))
            return lin
        if cls_name in {"QuantizedConv1d", "SeedVQConv1d", "LRQConv1d"} and hasattr(mod, "dequantize_weight"):
            w = mod.dequantize_weight(dtype=torch.float32).detach()
            bias_src = getattr(mod, "bias", None)
            base_mod = getattr(mod, "base", None)
            k_sz = int(getattr(mod, "kernel_size", 1))
            groups = int(getattr(mod, "groups", 1))
            padding_mode = str(getattr(mod, "padding_mode", getattr(base_mod, "padding_mode", "zeros")))
            conv = nn.Conv1d(
                int(mod.in_channels),
                int(mod.out_channels),
                kernel_size=k_sz,
                stride=mod.stride,
                padding=mod.padding,
                dilation=mod.dilation,
                groups=groups,
                padding_mode=padding_mode,
                bias=(bias_src is not None),
                dtype=torch.float32,
            )
            with torch.no_grad():
                conv.weight.copy_(w.reshape(int(mod.out_channels), int(mod.in_channels) // max(1, groups), k_sz))
                if bias_src is not None and conv.bias is not None:
                    conv.bias.copy_(bias_src.detach().to(dtype=torch.float32))
            return conv
        return None

    replaced = 0
    root_rep = _convert_leaf(model)
    if root_rep is not None:
        return root_rep, 1

    replacements: List[Tuple[nn.Module, str, nn.Module]] = []
    for mod in model.modules():
        for child_name, child in list(mod._modules.items()):
            if child is None:
                continue
            rep = _convert_leaf(child)
            if rep is not None:
                replacements.append((mod, child_name, rep))
    for parent, attr, rep in replacements:
        setattr(parent, attr, rep)
        replaced += 1
    return model, replaced


_QUANTIZED_ONNX_OPS = {
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "QLinearMatMul",
    "QLinearConv",
    "ConvInteger",
    "MatMulNBits",
    "MatMul4Bits",
}


def _count_quantized_onnx_ops(onnx_model: Any) -> int:
    return sum(1 for node in onnx_model.graph.node if node.op_type in _QUANTIZED_ONNX_OPS)


def _percentiles_ms(times_ms: Sequence[float]) -> Dict[str, float]:
    if not times_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0}
    arr = sorted(float(t) for t in times_ms)
    n = len(arr)
    p50 = float(statistics.median(arr))
    p95_idx = min(n - 1, max(0, int(np.ceil(0.95 * n)) - 1))
    return {
        "p50_ms": p50,
        "p95_ms": arr[p95_idx],
        "mean_ms": float(sum(arr) / n),
        "min_ms": arr[0],
    }


def _to_ort_feed(inputs_tuple: Tuple[Any, ...], input_names: Sequence[str]) -> Dict[str, np.ndarray]:
    feed: Dict[str, np.ndarray] = {}
    for name, val in zip(input_names, inputs_tuple):
        if isinstance(val, torch.Tensor):
            feed[name] = val.detach().cpu().numpy()
        elif isinstance(val, np.ndarray):
            feed[name] = val
        else:
            feed[name] = np.asarray(val)
    return feed


def _quantize_onnx_int4(
    fp_path: Path,
    out_path: Path,
    *,
    group_size: int = 128,
    is_symmetric: bool = True,
) -> str:
    """Quantize an FP32 ONNX graph to INT4 using MatMulNBitsQuantizer (or legacy MatMul4BitsQuantizer)."""
    try:
        from onnxruntime.quantization import matmul_nbits_quantizer as mnq
    except ImportError:
        mnq = None

    if mnq is not None and hasattr(mnq, "MatMulNBitsQuantizer"):
        cls = mnq.MatMulNBitsQuantizer
        init_params = inspect.signature(cls.__init__).parameters
        kwargs: Dict[str, Any] = {}
        algo_cfg = None

        if "algo_config" in init_params and hasattr(mnq, "DefaultWeightOnlyQuantConfig"):
            cfg_cls = mnq.DefaultWeightOnlyQuantConfig
            cfg_params = inspect.signature(cfg_cls.__init__).parameters
            cfg_kwargs: Dict[str, Any] = {}
            if "block_size" in cfg_params:
                cfg_kwargs["block_size"] = int(group_size)
            if "is_symmetric" in cfg_params:
                cfg_kwargs["is_symmetric"] = bool(is_symmetric)
            if "bits" in cfg_params:
                cfg_kwargs["bits"] = 4
            elif "nbits" in cfg_params:
                cfg_kwargs["nbits"] = 4
            algo_cfg = cfg_cls(**cfg_kwargs)
            kwargs["algo_config"] = algo_cfg

        if "bits" in init_params:
            kwargs["bits"] = 4
        elif "nbits" in init_params:
            kwargs["nbits"] = 4
        if "block_size" in init_params:
            kwargs["block_size"] = int(group_size)
        if "is_symmetric" in init_params:
            kwargs["is_symmetric"] = bool(is_symmetric)

        quant = cls(str(fp_path), **kwargs)
        quant.process()
        quant.model.save_model_to_file(str(out_path))
        cfg_tag = "DefaultWeightOnlyQuantConfig" if algo_cfg is not None else "direct"
        return (
            f"applied onnxruntime MatMulNBitsQuantizer "
            f"(bits=4, block_size={int(group_size)}, symmetric={bool(is_symmetric)}, config={cfg_tag})"
        )

    try:
        from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
    except ImportError as exc:
        raise ImportError(
            "ONNX INT4 quantization requires a recent `onnxruntime` with "
            "`MatMulNBitsQuantizer` or `MatMul4BitsQuantizer`. "
            "Install/upgrade with: pip install -U 'kiri-opt[edge]'"
        ) from exc

    quant = MatMul4BitsQuantizer(
        str(fp_path),
        block_size=int(group_size),
        is_symmetric=bool(is_symmetric),
    )
    quant.process()
    quant.model.save_model_to_file(str(out_path))
    return (
        f"applied legacy onnxruntime MatMul4BitsQuantizer "
        f"(block_size={int(group_size)}, symmetric={bool(is_symmetric)})"
    )


def export_onnx(
    model: nn.Module,
    example_inputs: Any,
    out_path: str | Path,
    *,
    input_names: Optional[List[str]] = None,
    output_names: Optional[List[str]] = None,
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    opset_version: int = 17,
    quantize: Optional[str] = None,
    group_size: int = 128,
    verify: bool = True,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> ExportReport:
    """Export a PyTorch module to ONNX (``dynamo=False``) with optional ORT quantization & verification."""
    try:
        import onnx
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires `onnx` (and `onnxruntime` for verification/quantization). "
            "Install with: pip install 'kiri-opt[edge]'"
        ) from exc

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    notes: List[str] = []

    inp_tuple = _normalize_inputs(example_inputs)
    cpu_inputs = tuple(
        x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in inp_tuple
    )

    # E-8: work on a CPU deepcopy so caller's module & training state are never mutated
    cpu_model = copy.deepcopy(model).cpu().eval()

    with torch.no_grad():
        ref_out = cpu_model(*cpu_inputs)
    ref_arrays = _flatten_outputs(ref_out)

    in_names = input_names or [f"input_{i}" for i in range(len(cpu_inputs))]
    out_names = output_names or [f"output_{i}" for i in range(max(1, len(ref_arrays)))]

    eff_opset = int(opset_version)
    qmode = quantize.lower().strip() if quantize is not None else None

    # E-3: materialize quantized layers into static FP32 nn.Linear/Conv1d on the export clone before ORT quantization
    if qmode is not None:
        cpu_model, n_mat = _materialize_quantized_for_export(cpu_model)
        if n_mat > 0:
            notes.append(f"materialized {n_mat} quantized module(s) to static FP32 on export clone for ORT quantization")

    # E-1: bump opset >= 18 automatically when packed INT4 bitwise ops remain in graph
    if _has_packed_int4(cpu_model) and eff_opset < 18:
        eff_opset = 18
        notes.append("auto-bumped opset_version to 18 for packed INT4 bitwise ops")

    export_kwargs: Dict[str, Any] = {
        "input_names": in_names,
        "output_names": out_names,
        "dynamic_axes": dynamic_axes,
        "opset_version": eff_opset,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    if qmode is None:
        with torch.no_grad():
            torch.onnx.export(cpu_model, cpu_inputs, str(out), **export_kwargs)
        onnx_model = onnx.load(str(out))
        onnx.checker.check_model(onnx_model)
        notes.append(f"onnx.checker passed (opset={eff_opset}, dynamo=False)")
        final_path = out
        fmt = "onnx"
    else:
        # E-7: isolate intermediate FP32 ONNX graph in a TemporaryDirectory
        with tempfile.TemporaryDirectory(prefix="kiri_onnx_") as tmpdir:
            fp_path = Path(tmpdir) / "model_fp32.onnx"
            with torch.no_grad():
                torch.onnx.export(cpu_model, cpu_inputs, str(fp_path), **export_kwargs)
            onnx_model = onnx.load(str(fp_path))
            onnx.checker.check_model(onnx_model)
            notes.append(f"onnx.checker passed (opset={eff_opset}, dynamo=False)")

            if qmode == "int8_dynamic":
                try:
                    from onnxruntime.quantization import QuantType, quantize_dynamic
                except ImportError as exc:
                    raise ImportError(
                        "ONNX INT8 dynamic quantization requires `onnxruntime`. "
                        "Install with: pip install 'kiri-opt[edge]'"
                    ) from exc
                quantize_dynamic(str(fp_path), str(out), weight_type=QuantType.QInt8)
                final_path = out
                fmt = "onnx_int8_dynamic"
                notes.append("applied onnxruntime INT8 dynamic quantization")
            elif qmode in ("int4", "int4_ort"):
                note = _quantize_onnx_int4(
                    fp_path,
                    out,
                    group_size=int(group_size),
                    is_symmetric=True,
                )
                final_path = out
                fmt = "onnx_int4_ort"
                notes.append(note)
            else:
                raise ValueError(
                    f"Unsupported ONNX quantize mode '{quantize}'. Expected None, 'int8_dynamic', 'int4', or 'int4_ort'."
                )

        # E-3: inspect final ONNX graph and fail loudly if 0 quantized integer ops were produced
        q_onnx_model = onnx.load(str(final_path))
        n_qops = _count_quantized_onnx_ops(q_onnx_model)
        notes.append(f"verified quantized ONNX op count={n_qops}")
        if n_qops <= 0:
            raise RuntimeError(
                f"ONNX quantization ({qmode}) produced 0 quantized integer ops in {final_path}; "
                "refusing to report false success."
            )

    size_bytes = _path_size_bytes(final_path)
    verified = False
    max_diff: Optional[float] = None
    cos_sim: Optional[float] = None
    p50_ms: Optional[float] = None
    p95_ms: Optional[float] = None

    if verify:
        try:
            import onnxruntime as ort
        except ImportError:
            notes.append("onnxruntime not installed; skipped numerical verification")
        else:
            sess = ort.InferenceSession(str(final_path), providers=["CPUExecutionProvider"])
            # E-5: build named input dict and pass only ORT-expected input names
            full_feed = _to_ort_feed(cpu_inputs, in_names)
            ort_in_names = [i.name for i in sess.get_inputs()]
            missing = [n for n in ort_in_names if n not in full_feed]
            if missing:
                raise KeyError(
                    f"ONNX graph expects input(s) {missing} not found in provided input_names {in_names}"
                )
            feed = {n: full_feed[n] for n in ort_in_names}
            ort_outs = sess.run(None, feed)
            cand_arrays = _flatten_outputs(ort_outs)
            max_diff, cos_sim = _compare_outputs(ref_arrays, cand_arrays)
            finite_ok = bool(np.isfinite(max_diff) and np.isfinite(cos_sim))
            max_ref = max(
                (
                    float(np.max(np.abs(a.astype(np.float64, copy=False))))
                    for a in ref_arrays
                    if a.size > 0 and not (np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_)
                ),
                default=0.0,
            )
            if quantize is None:
                verified = bool(finite_ok and cos_sim >= 0.0 and max_diff <= atol + rtol * max_ref)
                # Ensure exact integer outputs also pass (cos_sim == 0.0 indicates int mismatch if non-empty)
                if any(np.issubdtype(a.dtype, np.integer) or a.dtype == np.bool_ for a in ref_arrays if a.size > 0):
                    verified = bool(verified and cos_sim > 0.0)
            else:
                # Quantized exports must be finite, match int outputs exactly, and meet cosine threshold
                verified = bool(finite_ok and cos_sim >= 0.90)
                notes.append(f"quantized numerical check (max_abs_diff={max_diff:.4e}, cos={cos_sim:.5f})")

            # Quick latency probe
            for _ in range(3):
                sess.run(None, feed)
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                sess.run(None, feed)
                times.append((time.perf_counter() - t0) * 1000.0)
            stats = _percentiles_ms(times)
            p50_ms = stats["p50_ms"]
            p95_ms = stats["p95_ms"]

    return ExportReport(
        format=fmt,
        out_path=str(final_path),
        size_bytes=size_bytes,
        size_mb=size_bytes / (1024.0 * 1024.0),
        verified=verified,
        max_abs_diff=max_diff,
        cosine_sim=cos_sim,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        notes=notes,
    )


def export_coreml(
    model: nn.Module,
    example_inputs: Any,
    out_path: str | Path,
    *,
    input_names: Optional[List[str]] = None,
    output_names: Optional[List[str]] = None,
    dynamic_ranges: Optional[Dict[str, Tuple[int, int]]] = None,
    precision: str = "fp16",
    group_size: int = 128,
    site_bits: Optional[Dict[str, int]] = None,
    compute_units: str = "ALL",
    verify: bool = True,
) -> ExportReport:
    """Export a PyTorch module to CoreML ``.mlpackage`` (optional ``coremltools`` dependency)."""
    try:
        import coremltools as ct
    except ImportError as exc:
        raise ImportError(
            "CoreML export requires `coremltools`. Install with: pip install 'kiri-opt[apple]'"
        ) from exc

    out = Path(out_path)
    if out.suffix != ".mlpackage":
        out = out.with_suffix(".mlpackage")
    out.parent.mkdir(parents=True, exist_ok=True)
    notes: List[str] = []

    inp_tuple = _normalize_inputs(example_inputs)
    cpu_inputs = tuple(
        x.detach().cpu() if isinstance(x, torch.Tensor) else x for x in inp_tuple
    )
    cpu_model = copy.deepcopy(model).cpu().eval()

    with torch.no_grad():
        ref_out = cpu_model(*cpu_inputs)
        traced = torch.jit.trace(cpu_model, cpu_inputs)
    ref_arrays = _flatten_outputs(ref_out)

    in_names = input_names or [f"input_{i}" for i in range(len(cpu_inputs))]
    ct_inputs = []
    for name, x in zip(in_names, cpu_inputs):
        shape = tuple(int(s) for s in x.shape)
        if dynamic_ranges and name in dynamic_ranges:
            lo, hi = dynamic_ranges[name]
            dim_spec = [
                ct.RangeDim(lower_bound=lo, upper_bound=hi) if i == 1 else s
                for i, s in enumerate(shape)
            ]
            ct_inputs.append(ct.TensorType(name=name, shape=dim_spec))
        else:
            ct_inputs.append(ct.TensorType(name=name, shape=shape))

    ct_outputs = (
        [ct.TensorType(name=n) for n in output_names] if output_names else None
    )
    cu_enum = getattr(ct.ComputeUnit, compute_units.upper(), ct.ComputeUnit.ALL)
    prec_low = precision.lower().strip()
    comp_prec = ct.precision.FLOAT32 if prec_low == "fp32" else ct.precision.FLOAT16

    mlmodel = ct.convert(
        traced,
        inputs=ct_inputs,
        outputs=ct_outputs,
        compute_units=cu_enum,
        compute_precision=comp_prec,
    )
    notes.append(f"converted to CoreML (precision={precision}, compute_units={compute_units})")

    # Optional weight quantization / palettization (with optional per-op mixed precision)
    if prec_low in {"int8", "int4_linear", "int4_palettize"} or site_bits:
        cto = ct.optimize.coreml
        if prec_low == "int4_palettize":
            global_cfg = cto.OpPalettizerConfig(nbits=4, mode="kmeans")
            op_cfgs: Dict[str, Any] = {}
            if site_bits:
                for op_name, bits in site_bits.items():
                    if bits in (4, 8):
                        op_cfgs[op_name] = cto.OpPalettizerConfig(nbits=bits, mode="kmeans")
                    else:
                        op_cfgs[op_name] = None
            cfg = cto.OptimizationConfig(global_config=global_cfg, op_name_configs=op_cfgs or None)
            mlmodel = cto.palettize_weights(mlmodel, cfg)
            notes.append("applied CoreML 4-bit k-means palettization")
        else:
            global_bits = 8 if prec_low == "int8" else (4 if prec_low == "int4_linear" else 16)
            global_cfg = (
                cto.OpLinearQuantizerConfig(
                    mode="linear_symmetric",
                    dtype="int4" if global_bits == 4 else "int8",
                    granularity="per_block",
                    block_size=int(group_size),
                )
                if global_bits in (4, 8)
                else None
            )
            op_cfgs = {}
            if site_bits:
                for op_name, bits in site_bits.items():
                    if bits in (4, 8):
                        op_cfgs[op_name] = cto.OpLinearQuantizerConfig(
                            mode="linear_symmetric",
                            dtype="int4" if bits == 4 else "int8",
                            granularity="per_block",
                            block_size=int(group_size),
                        )
                    else:
                        op_cfgs[op_name] = None
            cfg = cto.OptimizationConfig(global_config=global_cfg, op_name_configs=op_cfgs or None)
            mlmodel = cto.linear_quantize_weights(mlmodel, cfg)
            notes.append(f"applied CoreML linear weight quantization (global_bits={global_bits}, group_size={group_size})")

    mlmodel.save(str(out))
    size_bytes = _path_size_bytes(out)

    verified = False
    max_diff: Optional[float] = None
    cos_sim: Optional[float] = None
    p50_ms: Optional[float] = None
    p95_ms: Optional[float] = None

    if verify:
        try:
            feed = {
                n: (x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x))
                for n, x in zip(in_names, cpu_inputs)
            }
            pred = mlmodel.predict(feed)
            cand_arrays = _flatten_outputs(pred)
            max_diff, cos_sim = _compare_outputs(ref_arrays, cand_arrays)
            finite_ok = bool(np.isfinite(max_diff) and np.isfinite(cos_sim))
            verified = bool(finite_ok and cos_sim >= (0.99 if prec_low in {"fp32", "fp16"} else 0.90))
            for _ in range(3):
                mlmodel.predict(feed)
            times = []
            for _ in range(10):
                t0 = time.perf_counter()
                mlmodel.predict(feed)
                times.append((time.perf_counter() - t0) * 1000.0)
            st = _percentiles_ms(times)
            p50_ms = st["p50_ms"]
            p95_ms = st["p95_ms"]
        except Exception as exc:
            notes.append(f"CoreML runtime verification skipped/failed: {exc}")

    return ExportReport(
        format=f"coreml_{prec_low}",
        out_path=str(out),
        size_bytes=size_bytes,
        size_mb=size_bytes / (1024.0 * 1024.0),
        verified=verified,
        max_abs_diff=max_diff,
        cosine_sim=cos_sim,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        notes=notes,
    )


def _bench_pytorch(
    model: nn.Module,
    inputs_tuple: Tuple[Any, ...],
    device: torch.device,
    iters: int,
    warmup: int,
) -> Dict[str, Any]:
    m = copy.deepcopy(model).to(device).eval()
    dev_inputs = tuple(
        x.to(device) if isinstance(x, torch.Tensor) else x for x in inputs_tuple
    )

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(max(1, warmup)):
            _ = m(*dev_inputs)
        _sync()
        times_ms: List[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            _ = m(*dev_inputs)
            _sync()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    res = _percentiles_ms(times_ms)
    res["iters"] = int(iters)
    res["warmup"] = int(warmup)
    res["device"] = str(device)
    return res


def bench_edge(
    model_or_path: Union[nn.Module, str, Path],
    example_inputs: Any,
    *,
    baseline_model: Optional[nn.Module] = None,
    backends: Sequence[str] = ("auto",),
    iters: int = 50,
    warmup: int = 10,
) -> Dict[str, dict]:
    """Benchmark a PyTorch module, ONNX model, or CoreML package across edge backends."""
    inp_tuple = _normalize_inputs(example_inputs)
    requested = list(backends)

    if requested == ["auto"]:
        if isinstance(model_or_path, nn.Module):
            requested = ["pytorch_cpu"]
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                requested.append("pytorch_mps")
            if torch.cuda.is_available():
                requested.append("pytorch_cuda")
        else:
            p = Path(model_or_path)
            if p.suffix == ".onnx":
                requested = ["onnxruntime"]
            elif p.suffix == ".mlpackage":
                requested = ["coreml"]
            else:
                raise ValueError(f"Cannot infer backend for path: {p}")

    results: Dict[str, dict] = {}
    for b in requested:
        key = b.lower().strip()
        if key == "pytorch_cpu":
            if not isinstance(model_or_path, nn.Module):
                raise TypeError("`pytorch_cpu` backend requires an nn.Module.")
            res = _bench_pytorch(model_or_path, inp_tuple, torch.device("cpu"), iters, warmup)
            if baseline_model is not None:
                base = _bench_pytorch(baseline_model, inp_tuple, torch.device("cpu"), iters, warmup)
                res["baseline_p50_ms"] = base["p50_ms"]
                res["speedup_vs_baseline"] = base["p50_ms"] / max(1e-9, res["p50_ms"])
            results[key] = res

        elif key == "pytorch_mps":
            if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
                results[key] = {"skipped": True, "reason": "MPS not available"}
                continue
            if not isinstance(model_or_path, nn.Module):
                raise TypeError("`pytorch_mps` backend requires an nn.Module.")
            res = _bench_pytorch(model_or_path, inp_tuple, torch.device("mps"), iters, warmup)
            if baseline_model is not None:
                base = _bench_pytorch(baseline_model, inp_tuple, torch.device("mps"), iters, warmup)
                res["baseline_p50_ms"] = base["p50_ms"]
                res["speedup_vs_baseline"] = base["p50_ms"] / max(1e-9, res["p50_ms"])
            results[key] = res

        elif key == "pytorch_cuda":
            if not torch.cuda.is_available():
                results[key] = {"skipped": True, "reason": "CUDA not available"}
                continue
            if not isinstance(model_or_path, nn.Module):
                raise TypeError("`pytorch_cuda` backend requires an nn.Module.")
            res = _bench_pytorch(model_or_path, inp_tuple, torch.device("cuda"), iters, warmup)
            if baseline_model is not None:
                base = _bench_pytorch(baseline_model, inp_tuple, torch.device("cuda"), iters, warmup)
                res["baseline_p50_ms"] = base["p50_ms"]
                res["speedup_vs_baseline"] = base["p50_ms"] / max(1e-9, res["p50_ms"])
            results[key] = res

        elif key == "onnxruntime":
            try:
                import onnxruntime as ort
            except ImportError:
                results[key] = {"skipped": True, "reason": "onnxruntime not installed"}
                continue
            p = Path(model_or_path)  # type: ignore[arg-type]
            sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            in_names = [i.name for i in sess.get_inputs()]
            feed = _to_ort_feed(inp_tuple, in_names)
            for _ in range(max(1, warmup)):
                sess.run(None, feed)
            times_ms: List[float] = []
            for _ in range(max(1, iters)):
                t0 = time.perf_counter()
                sess.run(None, feed)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            res = _percentiles_ms(times_ms)
            res["iters"] = int(iters)
            res["warmup"] = int(warmup)
            res["path"] = str(p)
            results[key] = res

        elif key == "coreml":
            try:
                import coremltools as ct
            except ImportError:
                results[key] = {"skipped": True, "reason": "coremltools not installed"}
                continue
            p = Path(model_or_path)  # type: ignore[arg-type]
            mlm = ct.models.MLModel(str(p))
            spec_inputs = [inp.name for inp in mlm.get_spec().description.input]
            feed = {
                n: (x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x))
                for n, x in zip(spec_inputs, inp_tuple)
            }
            for _ in range(max(1, warmup)):
                mlm.predict(feed)
            times_ms = []
            for _ in range(max(1, iters)):
                t0 = time.perf_counter()
                mlm.predict(feed)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            res = _percentiles_ms(times_ms)
            res["iters"] = int(iters)
            res["warmup"] = int(warmup)
            res["path"] = str(p)
            results[key] = res

        else:
            raise ValueError(
                f"Unknown benchmark backend '{b}'. Expected one of: auto, pytorch_cpu, pytorch_mps, pytorch_cuda, onnxruntime, coreml."
            )

    return results


# ---------------------------------------------------------------------------
# Generic split-graph export + edge exporter registry
# ---------------------------------------------------------------------------
_EDGE_EXPORTERS: Dict[str, Callable[..., Dict[str, ExportReport]]] = {}


def register_edge_exporter(
    name: str,
    exporter_fn: Callable[..., Dict[str, ExportReport]],
) -> None:
    """Register a named split-graph edge exporter."""
    if not name or not isinstance(name, str):
        raise ValueError("Edge exporter name must be a non-empty string.")
    _EDGE_EXPORTERS[name] = exporter_fn


def export_split_edge(
    model: nn.Module,
    subgraphs: Sequence[Dict[str, Any]],
    out_dir: str | Path,
    *,
    backend: str = "onnx",
    opset_version: int = 17,
    quantize: Optional[str] = None,
    verify: bool = True,
    **kwargs: Any,
) -> Dict[str, ExportReport]:
    """Export multiple named subgraphs of ``model`` to ONNX or CoreML artifacts.

    Each entry in ``subgraphs`` is a dict with keys:
      ``name``, ``module``, ``example_inputs``, ``input_names``, ``output_names``,
      and optional ``dynamic_axes`` (default ``None``) and ``filename_stem`` (default ``name``).
    """
    del model  # kept in public signature for custom backends / metadata hooks
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fmt = backend.lower().strip()
    if fmt not in {"onnx", "coreml"}:
        raise ValueError(f"Unsupported format '{backend}'. Expected 'onnx' or 'coreml'.")

    coreml_kwargs = dict(kwargs)
    coreml_prec = quantize or coreml_kwargs.pop("precision", "fp16")
    reports: Dict[str, ExportReport] = {}

    for sg in subgraphs:
        name = str(sg["name"])
        sub_mod = sg["module"]
        example_inputs = sg["example_inputs"]
        input_names = sg.get("input_names")
        output_names = sg.get("output_names")
        dynamic_axes = sg.get("dynamic_axes")
        stem = str(sg.get("filename_stem") or name)

        if fmt == "onnx":
            reports[name] = export_onnx(
                sub_mod,
                example_inputs,
                out / f"{stem}.onnx",
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                quantize=quantize,
                verify=verify,
                **kwargs,
            )
        else:
            reports[name] = export_coreml(
                sub_mod,
                example_inputs,
                out / f"{stem}.mlpackage",
                input_names=input_names,
                output_names=output_names,
                precision=coreml_prec,
                verify=verify,
                **coreml_kwargs,
            )
    return reports


class _HaasEncoderExportWrapper(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, mel: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(mel, lengths)


class _HaasJointExportWrapper(nn.Module):
    def __init__(self, joint: nn.Module) -> None:
        super().__init__()
        self.joint = joint

    def forward(self, enc_h: torch.Tensor, pred_g: torch.Tensor) -> torch.Tensor:
        return self.joint(enc_h, pred_g)


def export_haas_edge(
    model: nn.Module,
    out_dir: str | Path,
    *,
    n_mels: int = 128,
    sample_frames: int = 200,
    opset_version: int = 17,
    quantize: Optional[str] = None,
    format: str = "onnx",
    verify: bool = True,
) -> Dict[str, ExportReport]:
    """Export HaasJaModel as split edge graphs (encoder + joint)."""
    enc_wrap = _HaasEncoderExportWrapper(model.encoder).eval()
    mel = torch.randn(1, n_mels, sample_frames, dtype=torch.float32)
    lengths = torch.tensor([sample_frames], dtype=torch.long)

    enc_dim = model.joint.enc.in_features
    pred_dim = model.joint.pred.in_features
    joint_wrap = _HaasJointExportWrapper(model.joint).eval()
    enc_h = torch.randn(1, 16, enc_dim, dtype=torch.float32)
    pred_g = torch.randn(1, 1, pred_dim, dtype=torch.float32)

    subgraphs = [
        {
            "name": "encoder",
            "filename_stem": "haas_encoder",
            "module": enc_wrap,
            "example_inputs": (mel, lengths),
            "input_names": ["mel", "lengths"],
            "output_names": ["enc_out", "enc_len"],
            "dynamic_axes": {
                "mel": {0: "batch", 2: "time"},
                "lengths": {0: "batch"},
                "enc_out": {0: "batch", 1: "out_time"},
            },
        },
        {
            "name": "joint",
            "filename_stem": "haas_joint",
            "module": joint_wrap,
            "example_inputs": (enc_h, pred_g),
            "input_names": ["enc_h", "pred_g"],
            "output_names": ["logits"],
            "dynamic_axes": {
                "enc_h": {0: "batch", 1: "out_time"},
                "pred_g": {0: "batch"},
                "logits": {0: "batch", 1: "out_time"},
            },
        },
    ]
    return export_split_edge(
        model,
        subgraphs,
        out_dir,
        backend=format,
        opset_version=opset_version,
        quantize=quantize,
        verify=verify,
    )


class _WhisperEncoderExportWrapper(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_features)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


class _WhisperDecoderExportWrapper(nn.Module):
    def __init__(self, decoder: nn.Module, proj_out: nn.Module) -> None:
        super().__init__()
        self.decoder = decoder
        self.proj_out = proj_out

    def forward(self, input_ids: torch.Tensor, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        out = self.decoder(input_ids=input_ids, encoder_hidden_states=encoder_hidden_states, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.proj_out(hidden)


def export_whisper_edge(
    model: nn.Module,
    out_dir: str | Path,
    *,
    n_mels: Optional[int] = None,
    mel_frames: int = 3000,
    seq_len: int = 16,
    opset_version: int = 17,
    quantize: Optional[str] = None,
    format: str = "onnx",
    verify: bool = True,
) -> Dict[str, ExportReport]:
    """Export a HF WhisperForConditionalGeneration model as split edge graphs (encoder + decoder)."""
    cfg = getattr(model, "config", None)
    mel_bins = int(n_mels or (getattr(cfg, "num_mel_bins", 80) if cfg is not None else 80))
    d_model = int(getattr(cfg, "d_model", 384) if cfg is not None else 384)
    enc_seq_len = mel_frames // 2

    enc_mod = model.model.encoder
    dec_mod = model.model.decoder
    proj_out = model.proj_out

    enc_wrap = _WhisperEncoderExportWrapper(enc_mod).eval()
    dec_wrap = _WhisperDecoderExportWrapper(dec_mod, proj_out).eval()

    mel = torch.randn(1, mel_bins, mel_frames, dtype=torch.float32)
    input_ids = torch.zeros(1, seq_len, dtype=torch.long)
    enc_hidden = torch.randn(1, enc_seq_len, d_model, dtype=torch.float32)

    subgraphs = [
        {
            "name": "encoder",
            "filename_stem": "whisper_encoder",
            "module": enc_wrap,
            "example_inputs": (mel,),
            "input_names": ["input_features"],
            "output_names": ["last_hidden_state"],
            "dynamic_axes": {"input_features": {0: "batch"}, "last_hidden_state": {0: "batch"}},
        },
        {
            "name": "decoder",
            "filename_stem": "whisper_decoder",
            "module": dec_wrap,
            "example_inputs": (input_ids, enc_hidden),
            "input_names": ["input_ids", "encoder_hidden_states"],
            "output_names": ["logits"],
            "dynamic_axes": {
                "input_ids": {0: "batch", 1: "seq_len"},
                "encoder_hidden_states": {0: "batch", 1: "enc_seq_len"},
                "logits": {0: "batch", 1: "seq_len"},
            },
        },
    ]
    return export_split_edge(
        model,
        subgraphs,
        out_dir,
        backend=format,
        opset_version=opset_version,
        quantize=quantize,
        verify=verify,
    )


register_edge_exporter("haas", export_haas_edge)
register_edge_exporter("whisper", export_whisper_edge)
