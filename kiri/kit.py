"""Standalone KIRI Optimization SDK (`kiri.kit`).

Anyone can optimize, quantize, polish, verify, and export ANY PyTorch model using
the fluent `kiri.Recipe` API or a standalone `kiri.ModelAdapter` plugin:

    import kiri

    recipe = (
        kiri.Recipe(model, name="my-model")
        .quantize(
            default="2.5bit",
            rules={"*attn*": "4bit", "*blocks.0.*": "4bit", "*embed*": "2bit"},
            calibrate=lambda m: [m(x) for x in calib_batches],
        )
        .polish(loss_fn=..., val_fn=..., steps=200)
    )
    report = recipe.export(
        "out_bundle",
        functions=[
            kiri.GraphFn(
                name="main",
                module=model,
                inputs={"x": torch.zeros(1, 16, 64)},
                outputs=["y"],
                dynamic={"x": {1: "T"}},
                max_dims={"T": 512},
            )
        ],
        verify=True,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
import fnmatch
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.polish import enable_qat_ste, finalize_qat_ste
from kiri.quant import (
    QuantSpec,
    QuantizedEmbedding,
    QuantizedLinear,
    pack_int4,
    quantize_groupwise_rtn,
    reverse_cholesky_obq,
)
from kiri.seed_vq import SeedVQLinear, SeedVQSpec, encode_seed_vq_block_obq
from kiri.sites import get_module_by_path, set_module_by_path

__all__ = [
    # Core fluent builder & embedding
    "Recipe",
    "SeedVQEmbedding",
    # Export & adapter framework
    "GraphFn",
    "GraphFunction",
    "ModelAdapter",
    "TraceableRMSNorm",
    "ConstTensor",
    "OneHotStepTable",
    "TraceableResidualBypass",
    "is_sub_block_bypass",
    "is_residual_bypass_block",
    "is_affine_bypass_ffn",
    "make_sub_block_const",
    "choose_safe_trace_len",
    "extract_anchor_1",
    "bundle_runtime_summary",
    "import_kiri_runtime",
    "normalize_activation_dtype",
    "prepare_for_export",
    "verify_bundle_functions",
    "parse_size_budget",
    "parse_latency_budget",
    "build_opt_pipeline",
    "register_adapter",
    "get_adapter",
    "list_adapters",
    "load_adapter_from_file",
    "build_model",
    # Quantization, Cross-Residual, Polish, Diagnostics
    "collect_grams",
    "cholesky_from_gram",
    "quantize_model",
    "apply_cross_residual",
    "polish_model",
    "hf_mr_stft_loss",
    "compute_jacobian_metric",
    "spectral_band_report",
    "physical_size_breakdown",
]

_MODE_TO_BPB: Dict[str, int] = {
    "e8_1p0": 8,
    "1bit": 8,
    "e8_1p5": 12,
    "1.5bit": 12,
    "e8_2p0": 16,
    "2bit": 16,
    "e8_2p5": 20,
    "2.5bit": 20,
    "e8_3p0": 24,
    "3bit": 24,
}

_CANON_E8_MODE: Dict[str, str] = {
    "1bit": "e8_1p0",
    "e8_1p0": "e8_1p0",
    "1.5bit": "e8_1p5",
    "e8_1p5": "e8_1p5",
    "2bit": "e8_2p0",
    "e8_2p0": "e8_2p0",
    "2.5bit": "e8_2p5",
    "e8_2p5": "e8_2p5",
    "3bit": "e8_3p0",
    "e8_3p0": "e8_3p0",
}


# ---------------------------------------------------------------------------
# Runtime Import & Export Primitives
# ---------------------------------------------------------------------------


def import_kiri_runtime() -> Any:
    """Import `kiri_runtime`, checking `KIRI_RUNTIME_PYTHON` or sibling workspace if not pip-installed."""
    try:
        return importlib.import_module("kiri_runtime")
    except ImportError:
        pass

    candidates: List[Path] = []
    env_path = os.environ.get("KIRI_RUNTIME_PYTHON")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    here = Path(__file__).resolve().parents[2]
    candidates.append(here / "kiri-runtime" / "bindings" / "python")
    candidates.append(Path.home() / "Workspace" / "yieldspace" / "kiri-runtime" / "bindings" / "python")

    for cand in candidates:
        if cand.is_dir() and (cand / "kiri_runtime").is_dir():
            cand_str = str(cand.resolve())
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            return importlib.import_module("kiri_runtime")

    raise ImportError(
        "Could not import `kiri_runtime`. Install via `pip install kiri-runtime[torch]` "
        "or set KIRI_RUNTIME_PYTHON."
    )


def normalize_activation_dtype(dtype: str) -> str:
    dt = str(dtype).lower().strip()
    if dt in ("f32", "fp32", "float32"):
        return "f32"
    if dt in ("f16", "fp16", "float16"):
        return "f16"
    raise ValueError(f"Unsupported activation dtype {dtype!r}; expected 'f32' or 'f16'")


def extract_anchor_1(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1)[:1]


def choose_safe_trace_len(
    preferred: int,
    avoid: Tuple[int, ...],
    *,
    min_len: int = 5,
    max_len: Optional[int] = None,
) -> int:
    bad = set(int(v) for v in avoid) | {0, 1}
    cand = max(int(min_len), int(preferred))
    while cand in bad:
        cand += 1
    if max_len is not None and cand > int(max_len):
        for v in range(int(max_len), int(min_len) - 1, -1):
            if v not in bad:
                return v
    return cand


def bundle_runtime_summary(bs: Any) -> Dict[str, Any]:
    st = bs.stats()
    return {
        "backend": st.get("backend"),
        "device_name": st.get("device_name"),
        "total_arena_bytes": st.get("total_arena_bytes"),
        "total_ops_before": st.get("total_ops_before"),
        "total_ops_after": st.get("total_ops_after"),
        "total_gpu_ops_dispatched": st.get("total_gpu_ops_dispatched"),
        "total_cpu_fallback_ops": st.get("total_cpu_fallback_ops"),
        "total_run_alloc_count": st.get("total_run_alloc_count"),
    }


class ConstTensor(nn.Module):
    """Traceable constant float tensor emitter backed by a zero-weight Linear + bias."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        v = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
        self.target_shape: Tuple[int, ...] = tuple(int(d) for d in v.shape)
        n = int(v.numel())
        self.proj = nn.Linear(1, n, bias=True)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.copy_(v.reshape(n))

    def forward(self, anchor_1: torch.Tensor) -> torch.Tensor:
        out = self.proj(anchor_1)
        if len(self.target_shape) == 1 and self.target_shape[0] == int(out.shape[0]):
            return out
        return out.reshape(self.target_shape)


class OneHotStepTable(nn.Module):
    """Traceable position-indexed lookup table `[max_len, dim]` for AR `decode_step`."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        t = table.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if t.ndim != 2:
            raise ValueError(f"OneHotStepTable expects 2D [max_len, dim] table, got {tuple(t.shape)}")
        self.max_len = int(t.shape[0])
        self.dim = int(t.shape[1])
        self.const_one = ConstTensor(torch.ones(1, 1, dtype=torch.float32))
        self.lookup = nn.Linear(self.max_len, self.dim, bias=False)
        with torch.no_grad():
            self.lookup.weight.copy_(t.t().contiguous())

    def advance(self, pos_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor_1 = extract_anchor_1(pos_state)
        one = self.const_one(anchor_1)
        if self.max_len > 1:
            next_pos_state = torch.cat([one, pos_state[:, : self.max_len - 1]], dim=1)
        else:
            next_pos_state = one
        one_hot = next_pos_state - pos_state
        row = self.lookup(one_hot)
        return row, next_pos_state, one_hot


def is_sub_block_bypass(mod: Optional[nn.Module]) -> bool:
    return mod is not None and mod.__class__.__name__ == "SubBlockBypass" and hasattr(mod, "mode")


def is_residual_bypass_block(mod: Optional[nn.Module]) -> bool:
    return mod is not None and mod.__class__.__name__ == "ResidualBypassBlock" and hasattr(mod, "mode")


def is_affine_bypass_ffn(mod: Optional[nn.Module]) -> bool:
    return (
        mod is not None
        and mod.__class__.__name__ == "AffineBypassFFN"
        and hasattr(mod, "bypass_a")
        and hasattr(mod, "bypass_b")
    )


def make_sub_block_const(mod: nn.Module, *, scale: float = 1.0) -> Optional[ConstTensor]:
    """Build a traceable constant emitter for `SubBlockBypass(mode='const')`, or None for `zero`."""
    if not is_sub_block_bypass(mod):
        return None
    if getattr(mod, "mode", "zero") == "const" and getattr(mod, "const_vec", None) is not None:
        vec = mod.const_vec.detach().float() * float(scale)
        return ConstTensor(vec.reshape(1, 1, -1))
    return None


class TraceableResidualBypass(nn.Module):
    """Traceable adapter for `ResidualBypassBlock` (`identity`, `affine`, `low_rank`, `const`)."""

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.mode = str(getattr(block, "mode", "identity"))
        self.scale_const: Optional[ConstTensor] = None
        self.bias_const: Optional[ConstTensor] = None
        self.proj_a: Optional[nn.Module] = None
        self.proj_b: Optional[nn.Module] = None
        if self.mode == "affine":
            if getattr(block, "scale", None) is not None:
                self.scale_const = ConstTensor(block.scale.detach().float().reshape(1, 1, -1))
            if getattr(block, "bias", None) is not None:
                self.bias_const = ConstTensor(block.bias.detach().float().reshape(1, 1, -1))
        elif self.mode == "low_rank":
            self.proj_a = getattr(block, "proj_a", None)
            self.proj_b = getattr(block, "proj_b", None)
            if getattr(block, "bias", None) is not None:
                self.bias_const = ConstTensor(block.bias.detach().float().reshape(1, 1, -1))
        elif self.mode == "const":
            if getattr(block, "bias", None) is not None:
                self.bias_const = ConstTensor(block.bias.detach().float().reshape(1, 1, -1))

    def forward(self, x: torch.Tensor, anchor_1: torch.Tensor) -> torch.Tensor:
        if self.mode == "identity":
            return x
        if self.mode == "affine":
            y = x * self.scale_const(anchor_1) if self.scale_const is not None else x
            if self.bias_const is not None:
                y = y + self.bias_const(anchor_1)
            return y
        if self.mode == "low_rank" and self.proj_a is not None and self.proj_b is not None:
            y = x + self.proj_b(self.proj_a(x))
            if self.bias_const is not None:
                y = y + self.bias_const(anchor_1)
            return y
        if self.mode == "const" and self.bias_const is not None:
            return x * 0.0 + self.bias_const(anchor_1)
        return x


class _UnitRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), None, self.eps)


class _RMSNorm1d(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.detach().float())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (int(self.weight.shape[0]),), self.weight, self.eps)


class _TraceablePerHeadNorm(nn.Module):
    def __init__(self, weight_2d: torch.Tensor, eps: float = 1e-5) -> None:
        super().__init__()
        w = weight_2d.detach().float()
        self._unit = _UnitRMSNorm(int(w.shape[-1]), eps)
        self.register_buffer("_scale_4d", w.view(1, 1, int(w.shape[0]), int(w.shape[1])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._unit(x) * self._scale_4d


def TraceableRMSNorm(orig_or_weight: Union[nn.Module, torch.Tensor], eps: float = 1e-5) -> nn.Module:
    """Wrap a 1D or 2D `(H, Dh)` RMSNorm module/weight into a Graph-IR-safe module."""
    if isinstance(orig_or_weight, nn.Module):
        w = orig_or_weight.weight.detach().float()
        eff_eps = float(getattr(orig_or_weight, "eps", eps))
    else:
        w = orig_or_weight.detach().float()
        eff_eps = float(eps)
    if w.ndim == 1:
        return _RMSNorm1d(w, eff_eps)
    if w.ndim == 2:
        return _TraceablePerHeadNorm(w, eff_eps)
    raise ValueError(f"TraceableRMSNorm expects 1D or 2D weight, got shape {tuple(w.shape)}")


class SeedVQEmbedding(nn.Module):
    """On-the-fly lattice quantized embedding (`1bit` / `1.5bit` / `2bit` / `2.5bit` / `3bit`)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        spec: SeedVQSpec,
        codes: torch.Tensor,
        scales: torch.Tensor,
        scale_row: Optional[torch.Tensor] = None,
        padding_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.spec = spec
        self.padding_idx = padding_idx
        self.register_buffer("codes", codes.detach().contiguous())
        self.register_buffer("scales", scales.detach().contiguous())
        if scale_row is not None:
            self.register_buffer("scale_row", scale_row.detach().to(torch.float16).contiguous())
        else:
            self.scale_row = None

    @classmethod
    def from_embedding(
        cls,
        emb: nn.Embedding,
        spec: SeedVQSpec,
        *,
        chunk_rows: int = 8192,
        device: Optional[torch.device] = None,
    ) -> "SeedVQEmbedding":
        w = emb.weight.detach()
        dev = device if device is not None else w.device
        v_sz, d = int(w.shape[0]), int(w.shape[1])
        c_parts, s_parts, sr_parts = [], [], []
        for r0 in range(0, v_sz, chunk_rows):
            r1 = min(v_sz, r0 + chunk_rows)
            sub = w[r0:r1].to(device=dev, dtype=torch.float32)
            res = encode_seed_vq_block_obq(sub, spec, scale_refit_sweeps=2)
            sl = SeedVQLinear.from_encode_result(res, d, r1 - r0, spec, bias=None)
            c_parts.append(sl.codes.detach().cpu())
            s_parts.append(sl.scales.detach().cpu())
            if getattr(sl, "scale_row", None) is not None:
                sr_parts.append(sl.scale_row.detach().cpu())
        codes_all = torch.cat(c_parts, dim=0).to(dev).contiguous()
        scales_all = torch.cat(s_parts, dim=0).to(dev).contiguous()
        sr_all = torch.cat(sr_parts, dim=0).to(dev).contiguous() if sr_parts else None
        return cls(
            v_sz,
            d,
            spec,
            codes=codes_all,
            scales=scales_all,
            scale_row=sr_all,
            padding_idx=emb.padding_idx,
        )

    def _apply(self, fn):
        c0 = self._buffers.get("codes")
        s0 = self._buffers.get("scales")
        sr0 = self._buffers.get("scale_row")
        self._buffers["codes"] = None
        self._buffers["scales"] = None
        if "scale_row" in self._buffers:
            self._buffers["scale_row"] = None
        try:
            res = super()._apply(fn)
        finally:
            ref_dev = fn(torch.empty(0, device=c0.device, dtype=torch.float32)).device
            self._buffers["codes"] = c0.to(device=ref_dev, dtype=torch.uint8)
            s_dt = torch.uint8 if self.spec.scale_quant == "uint8_row" else self.spec.scale_dtype
            self._buffers["scales"] = s0.to(device=ref_dev, dtype=s_dt)
            if sr0 is not None:
                self._buffers["scale_row"] = sr0.to(device=ref_dev, dtype=torch.float16)
        return res

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat = input_ids.reshape(-1).long().clamp(0, self.num_embeddings - 1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        c_sub = self.codes[uniq]
        s_sub = self.scales[uniq]
        sr_sub = self.scale_row[uniq] if self.scale_row is not None else None
        tmp = SeedVQLinear(
            in_features=self.embedding_dim,
            out_features=int(uniq.numel()),
            spec=self.spec,
            codes=c_sub,
            scales=s_sub,
            scale_row=sr_sub,
            bias=None,
        )
        w_uniq = tmp.dequantize_weight(dtype=torch.float32)
        return w_uniq[inv].reshape(*orig_shape, self.embedding_dim)


def prepare_for_export(model: nn.Module, *, use_fused_kernels: bool = False) -> nn.Module:
    """Move a PyTorch module to CPU eval mode and normalize FP16 dense weights for tracing."""
    cpu_model = model.to("cpu").eval()
    inner = getattr(cpu_model, "model", None)
    emb_m = getattr(inner, "embed_tokens", None) if inner is not None else getattr(cpu_model, "embed_tokens", None)
    lm_m = getattr(cpu_model, "lm_head", None)
    if emb_m is not None and lm_m is not None:
        for bname in ("qweight_packed", "qweight", "scales"):
            eb = getattr(emb_m, bname, None)
            lb = getattr(lm_m, bname, None)
            if (
                isinstance(eb, torch.Tensor)
                and isinstance(lb, torch.Tensor)
                and eb.shape == lb.shape
                and eb.dtype == lb.dtype
                and torch.equal(eb, lb)
            ):
                setattr(lm_m, bname, eb)
    for mod in cpu_model.modules():
        if hasattr(mod, "use_fused_kernels"):
            mod.use_fused_kernels = bool(use_fused_kernels)
    for p in cpu_model.parameters():
        if p.is_floating_point() and p.dtype == torch.float16:
            p.data = p.data.float()
    return cpu_model


def _to_numpy(val: Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val
    if isinstance(val, torch.Tensor):
        return val.detach().cpu().numpy()
    return np.asarray(val)


@torch.no_grad()
def verify_bundle_functions(
    bundle_dir: Union[str, Path],
    calls: Sequence[Tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    *,
    device: str = "auto",
) -> Dict[str, Any]:
    """Verify exported Graph IR v2 bundle functions against PyTorch reference outputs."""
    kr = import_kiri_runtime()
    bp = Path(bundle_dir)
    graph_path = bp / "kiri_graph.json" if bp.is_dir() else bp
    report: Dict[str, Any] = {}
    with kr.BundleSession.load(graph_path, device=device) as bs:
        for fn_name, feeds, expected in calls:
            np_feeds = {k: _to_numpy(v) for k, v in feeds.items()}
            got_all = bs.call(fn_name, np_feeds)
            fn_rep: Dict[str, Any] = {}
            for out_name, ref_val in expected.items():
                got = got_all[out_name]
                ref = _to_numpy(ref_val)
                abs_e = float(np.max(np.abs(got - ref)))
                rel_e = float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-9))
                fn_rep[out_name] = {
                    "max_abs_err": round(abs_e, 6),
                    "rel_l2": round(rel_e, 6),
                    "finite": bool(np.all(np.isfinite(got))),
                }
            report[fn_name] = next(iter(fn_rep.values())) if len(expected) == 1 else fn_rep
        report["runtime"] = bundle_runtime_summary(bs)
    return report


# ---------------------------------------------------------------------------
# Budget Parsing & C++23 Pipeline Builder
# ---------------------------------------------------------------------------


def parse_size_budget(raw: Union[str, float, int]) -> Tuple[float, float]:
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val <= 0:
            raise ValueError("size budget must be positive")
        return (0.0, val) if val <= 1.0 else (val, 0.0)
    s = str(raw).strip().lower()
    if not s:
        raise ValueError("empty size budget")
    for suf, mult in (("gb", 1e9), ("mb", 1e6), ("kb", 1e3), ("g", 1e9), ("m", 1e6), ("k", 1e3), ("b", 1.0)):
        if s.endswith(suf):
            val = float(s[: -len(suf)])
            if val <= 0:
                raise ValueError("size budget must be positive")
            return val * mult, 0.0
    val = float(s)
    if val <= 0:
        raise ValueError("size budget must be positive")
    return (0.0, val) if val <= 1.0 else (val, 0.0)


def parse_latency_budget(raw: Union[str, float, int]) -> float:
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val <= 0:
            raise ValueError("latency budget must be positive")
        return val
    s = str(raw).strip().lower()
    if not s:
        raise ValueError("empty latency budget")
    for suf, mult in (("ms", 1000.0), ("us", 1.0), ("s", 1e6)):
        if s.endswith(suf):
            val = float(s[: -len(suf)])
            if val <= 0:
                raise ValueError("latency budget must be positive")
            return val * mult
    val = float(s)
    if val <= 0:
        raise ValueError("latency budget must be positive")
    return val


def build_opt_pipeline(
    *,
    opt_level: str = "O3",
    passes: Optional[str] = None,
    precision: Optional[str] = None,
    embed_precision: Optional[str] = None,
    fp16: bool = False,
    residual_rank: Optional[int] = None,
    entropy_weight: Optional[float] = None,
    quant_effort: str = "balanced",
    min_quant_params: Optional[int] = None,
    layer_rules: Optional[str] = None,
    embed_rules: Optional[str] = None,
    scale_quant: Optional[str] = None,
    protect: Optional[str] = None,
    group_size: Optional[int] = None,
    size_budget: Optional[Union[str, float, int]] = None,
    latency_budget: Optional[Union[str, float, int]] = None,
    no_shared_fwht: bool = False,
    no_obq: bool = False,
    no_fwht: bool = False,
    has_calib: bool = False,
    no_const_fold: bool = False,
    prune_width: Optional[float] = None,
    fuse_siblings: bool = False,
    optimize_conv: bool = False,
    prune_conv: Optional[float] = None,
    skip_blocks: Optional[float] = None,
    keep_blocks: Optional[float] = None,
    threads: int = 0,
) -> str:
    pipeline = passes or opt_level
    prefix: List[str] = []
    protect_opt = f";protect={protect}" if protect else ""
    has_quant_stage = bool(embed_precision or precision or layer_rules)

    if optimize_conv or prune_conv is not None:
        copts = [f"lower_pointwise={1 if optimize_conv else 0}"]
        if prune_conv is not None:
            copts.append(f"budget={prune_conv}")
        prefix.append(f"graph-conv1d-opt<{';'.join(copts)}{protect_opt}>")
    if skip_blocks is not None or keep_blocks is not None:
        bopts = []
        if skip_blocks is not None:
            bopts.append(f"max_ratio={skip_blocks}")
        if keep_blocks is not None:
            bopts.append(f"keep_ratio={keep_blocks}")
        prefix.append(f"graph-block-bypass<{';'.join(bopts)}{protect_opt}>")
    if has_calib and not no_const_fold:
        prefix.append("graph-const-fold")
    if prune_width is not None:
        prefix.append(f"graph-width-carve<budget={prune_width}{protect_opt}>")
    if has_quant_stage or fuse_siblings:
        prefix.extend(["dce", "identity-elim", "cse", "algebraic-simplify"])
    if fuse_siblings:
        fopts = ["force=1"]
        if layer_rules:
            fopts.append(f"rules={layer_rules}")
        prefix.append(f"horizontal-linear-fuse<{';'.join(fopts)}{protect_opt}>")
    if embed_precision or embed_rules:
        eopts = [f"mode={embed_precision or '2bit'}"]
        if group_size is not None:
            eopts.append(f"group_size={group_size}")
        if min_quant_params is not None:
            eopts.append(f"min_elements={min_quant_params}")
        if scale_quant:
            eopts.append(f"scale_quant={scale_quant}")
        if quant_effort:
            eopts.append(f"effort={quant_effort}")
        if embed_rules:
            eopts.append(f"rules={embed_rules}")
        if no_obq:
            eopts.append("use_obq=0")
        if no_fwht:
            eopts.append("use_fwht=0")
        if threads and threads > 0:
            eopts.append(f"threads={int(threads)}")
        prefix.append(f"graph-quantize-embed<{';'.join(eopts)}{protect_opt}>")
    if precision or layer_rules:
        qopts = [f"mode={precision or '2bit'}"]
        if group_size is not None:
            qopts.append(f"group_size={group_size}")
        if residual_rank is not None:
            qopts.append(f"lrq_rank={residual_rank}")
        if entropy_weight is not None:
            qopts.append(f"ecvq_lambda={entropy_weight}")
        if quant_effort:
            qopts.append(f"effort={quant_effort}")
        if scale_quant:
            qopts.append(f"scale_quant={scale_quant}")
        if min_quant_params is not None:
            qopts.append(f"min_elements={min_quant_params}")
        if layer_rules:
            qopts.append(f"rules={layer_rules}")
        if no_shared_fwht:
            qopts.append("shared_fwht=0")
        if no_obq:
            qopts.append("use_obq=0")
        if no_fwht:
            qopts.append("use_fwht=0")
        if size_budget is not None:
            bb, br = parse_size_budget(size_budget)
            if bb > 0:
                qopts.append(f"budget_bytes={bb}")
            if br > 0:
                qopts.append(f"budget_ratio={br}")
        if latency_budget is not None:
            qopts.append(f"budget_latency_us={parse_latency_budget(latency_budget)}")
        if threads and threads > 0:
            qopts.append(f"threads={int(threads)}")
        prefix.append(f"graph-quantize<{';'.join(qopts)}{protect_opt}>")
    if fp16:
        prefix.append(f"graph-mixed-precision<keep_io_f32=1{protect_opt}>")
    return (",".join(prefix) + "," + pipeline) if prefix else pipeline


# ---------------------------------------------------------------------------
# Quantization, Cross-Residual, Perceptual Polish & Spectral Diagnostics
# ---------------------------------------------------------------------------


def _infer_device(model: nn.Module, explicit: Optional[Union[str, torch.device]] = None) -> torch.device:
    if explicit is not None:
        return torch.device(explicit)
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _make_e8_spec(
    mode: str,
    *,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    in_features: int = 768,
    salt_str: str = "",
) -> SeedVQSpec:
    canon = _CANON_E8_MODE.get(mode, mode)
    bpb = _MODE_TO_BPB[canon]
    fbs = int(fwht_block_size)
    while fbs >= 8 and (in_features % fbs != 0):
        fbs //= 2
    use_fwht = (fbs >= 8) and (in_features % fbs == 0)
    salt = (abs(hash(salt_str)) % 1_000_000) if salt_str else 0
    return SeedVQSpec(
        mode=canon,
        bits_per_block=bpb,
        group_size=group_size,
        use_fwht=use_fwht,
        fwht_block_size=fbs if use_fwht else 0,
        fwht_seed=salt,
        layer_salt=salt,
        scale_quant=scale_quant,
        ecvq_lambda=ecvq_lambda,
    )


def cholesky_from_gram(cov: torch.Tensor, damping_alpha: float = 1e-2) -> torch.Tensor:
    from kiri.solvers import _safe_cholesky

    return _safe_cholesky(cov, base_rel=damping_alpha)


@torch.no_grad()
def collect_grams(
    model: nn.Module,
    run_calib_fn: Callable[[nn.Module], Any],
    *,
    target_paths: Optional[Sequence[str]] = None,
    max_rows_per_step: int = 8192,
    max_dim: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Collect input Gram matrices `E[x^T x]` for `nn.Linear` and pointwise 1x1 `nn.Conv1d` layers via forward hooks."""
    grams: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []

    def _make_hook(path: str):
        def _hook(_mod, inp, _out):
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            t = inp[0].detach().float()
            if isinstance(_mod, nn.Conv1d):
                if t.ndim != 3:
                    return
                t = t.transpose(1, 2)
            if t.ndim < 2 or (max_dim is not None and t.shape[-1] > max_dim):
                return
            x = t.reshape(-1, t.shape[-1])
            if x.shape[0] <= 0:
                return
            if max_rows_per_step > 0 and x.shape[0] > max_rows_per_step:
                step = max(1, x.shape[0] // max_rows_per_step)
                x = x[::step]
            g = x.T @ x
            if path not in grams:
                grams[path] = g.clone()
                counts[path] = int(x.shape[0])
            else:
                grams[path].add_(g)
                counts[path] += int(x.shape[0])

        return _hook

    wanted = set(target_paths) if target_paths is not None else None
    for path, mod in model.named_modules():
        is_pw_conv1d = isinstance(mod, nn.Conv1d) and tuple(mod.kernel_size) == (1,) and int(mod.groups) == 1
        if (isinstance(mod, nn.Linear) or is_pw_conv1d) and path and (wanted is None or path in wanted):
            hooks.append(mod.register_forward_hook(_make_hook(path)))
    try:
        run_calib_fn(model)
    finally:
        for h in hooks:
            h.remove()

    return {path: grams[path] / max(1, counts[path]) for path in grams}


def _match_rule(path: str, default: str, rules: Optional[Mapping[str, str]]) -> str:
    mode = default
    if rules:
        # Later matching rule wins (matches compiler rule precedence: general -> specific)
        for pat, val in rules.items():
            if fnmatch.fnmatchcase(path, pat):
                mode = val
    return mode


@torch.no_grad()
def quantize_model(
    model: nn.Module,
    *,
    default: str = "2.5bit",
    rules: Optional[Mapping[str, str]] = None,
    grams: Optional[Mapping[str, torch.Tensor]] = None,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    min_in_features: int = 16,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, int]:
    """Quantize `nn.Linear` and `nn.Embedding` modules in-place using glob rules.

    Supported modes: `1bit`, `1.5bit`, `2bit`, `2.5bit`, `3bit`, `4bit`, `8bit`,
    `fp16`, `keep`. Group width for `4bit`/`8bit` uses `group_size` (default `64`).
    """
    dev = _infer_device(model, device)
    targets = [(name, mod) for name, mod in list(model.named_modules()) if isinstance(mod, (nn.Linear, nn.Embedding))]
    counts = {"linear": 0, "embedding": 0, "skipped": 0}

    for path, mod in targets:
        mode = _match_rule(path, default, rules).strip().lower()
        if mode in ("keep", "fp32", "fp16", "none", ""):
            counts["skipped"] += 1
            continue

        is_int_q = mode in ("4bit", "8bit", "w4", "w8", "w4_g64", "w4_g128")
        if isinstance(mod, nn.Embedding):
            v_sz, d = int(mod.num_embeddings), int(mod.embedding_dim)
            if d < min_in_features or d % 8 != 0:
                counts["skipped"] += 1
                continue
            if is_int_q:
                bits = 8 if mode in ("8bit", "w8") else 4
                gs = 128 if mode == "w4_g128" else int(group_size)
                gs = gs if (d % gs == 0 and d >= gs) else d
                spec_q = QuantSpec(bits=bits, group_size=gs, symmetric=True, scale_bits=16, mse_scale_search=True)
                q_parts, s_parts = [], []
                w = mod.weight.detach()
                for r0 in range(0, v_sz, 16384):
                    r1 = min(v_sz, r0 + 16384)
                    res = quantize_groupwise_rtn(w[r0:r1].to(device=dev, dtype=torch.float32), spec_q)
                    packed = pack_int4(res.q_int, symmetric=True) if bits == 4 else res.q_int.to(torch.int8)
                    q_parts.append(packed.cpu())
                    s_parts.append(res.scales.to(torch.float16).cpu())
                emb_kw: Dict[str, Any] = {
                    "padding_idx": mod.padding_idx,
                    "scales": torch.cat(s_parts, dim=0).to(dev).contiguous(),
                    "bits": bits,
                    "group_size": gs,
                }
                if bits == 4:
                    emb_kw["qweight_packed"] = torch.cat(q_parts, dim=0).to(dev).contiguous()
                else:
                    emb_kw["qweight"] = torch.cat(q_parts, dim=0).to(dev).contiguous()
                q_emb = QuantizedEmbedding(v_sz, d, **emb_kw).to(dev)
                set_module_by_path(model, path, q_emb)
            else:
                spec = _make_e8_spec(
                    mode,
                    group_size=group_size,
                    fwht_block_size=fwht_block_size,
                    scale_quant=scale_quant,
                    ecvq_lambda=ecvq_lambda,
                    in_features=d,
                    salt_str=f"emb_{path}",
                )
                set_module_by_path(model, path, SeedVQEmbedding.from_embedding(mod, spec, device=dev))
            counts["embedding"] += 1
            continue

        # nn.Linear
        in_f, out_f = int(mod.in_features), int(mod.out_features)
        if in_f < min_in_features:
            counts["skipped"] += 1
            continue
        w = mod.weight.detach().to(device=dev, dtype=torch.float32)
        cov = grams.get(path) if grams else None

        if is_int_q:
            bits = 8 if mode in ("8bit", "w8") else 4
            gs = 128 if mode == "w4_g128" else int(group_size)
            gs = gs if (in_f % gs == 0 and in_f >= gs) else in_f
            spec_q = QuantSpec(bits=bits, group_size=gs, symmetric=True, scale_bits=16, mse_scale_search=True)
            if cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all():
                cov_d = cov.to(device=dev, dtype=torch.float32)
                L = cholesky_from_gram(cov_d, damping_alpha=1e-2)
                res_q = reverse_cholesky_obq(w, L, spec_q, gram_raw=cov_d, scale_refit_sweeps=2)
            else:
                res_q = quantize_groupwise_rtn(w, spec_q)
            q_mod = QuantizedLinear(
                in_f,
                out_f,
                spec_q,
                q_int=res_q.q_int,
                scales=res_q.scales,
                zeros=res_q.zeros,
                bias=mod.bias,
            ).to(dev)
            set_module_by_path(model, path, q_mod)
        else:
            spec = _make_e8_spec(
                mode,
                group_size=group_size,
                fwht_block_size=fwht_block_size,
                scale_quant=scale_quant,
                ecvq_lambda=ecvq_lambda,
                in_features=in_f,
                salt_str=path,
            )
            if cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all():
                cov_d = cov.to(device=dev, dtype=torch.float32)
                L = cholesky_from_gram(cov_d, damping_alpha=1e-2)
                res = encode_seed_vq_block_obq(w, spec, L_gram=L, gram_raw=cov_d, scale_refit_sweeps=2)
            else:
                res = encode_seed_vq_block_obq(w, spec, scale_refit_sweeps=2)
            set_module_by_path(model, path, SeedVQLinear.from_encode_result(res, in_f, out_f, spec, bias=mod.bias).to(dev))
        counts["linear"] += 1

    return counts


@torch.no_grad()
def apply_cross_residual(
    target_module: nn.Module,
    base_module: nn.Module,
    *,
    delta_mode: str = "1bit",
    emb_delta_mode: Optional[str] = None,
    grams: Optional[Mapping[str, torch.Tensor]] = None,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, int]:
    """Replace matching `nn.Linear` / `nn.Embedding` layers in `target_module` with
    `CrossResidualLinear` / `CrossResidualEmbedding` anchored on `base_module`.
    """
    kr = import_kiri_runtime()
    CrossResidualLinear = getattr(kr, "CrossResidualLinear", None)
    CrossResidualEmbedding = getattr(kr, "CrossResidualEmbedding", None)
    if CrossResidualLinear is None or CrossResidualEmbedding is None:
        raise RuntimeError(
            "apply_cross_residual requires a newer kiri-runtime with "
            "CrossResidualLinear/CrossResidualEmbedding support."
        )
    dev = _infer_device(target_module, device)
    e_mode = emb_delta_mode or delta_mode
    counts = {"linear": 0, "embedding": 0}

    targets = [(p, m) for p, m in list(target_module.named_modules()) if isinstance(m, (nn.Linear, nn.Embedding))]
    for path, tgt_m in targets:
        try:
            base_m = get_module_by_path(base_module, path)
        except Exception:
            continue
        if base_m is None:
            continue

        if isinstance(tgt_m, nn.Embedding):
            if int(tgt_m.embedding_dim) % 8 != 0:
                continue
            d_spec = _make_e8_spec(
                e_mode,
                group_size=group_size,
                fwht_block_size=fwht_block_size,
                scale_quant=scale_quant,
                ecvq_lambda=ecvq_lambda,
                in_features=int(tgt_m.embedding_dim),
                salt_str=f"cr_emb_{path}",
            )
            cr_emb = CrossResidualEmbedding.from_embedding(
                tgt_m,
                base_m,
                lambda emb_r, _sp=d_spec: SeedVQEmbedding.from_embedding(emb_r, _sp, device=dev),
            )
            set_module_by_path(target_module, path, cr_emb)
            counts["embedding"] += 1
        elif isinstance(tgt_m, nn.Linear):
            in_f, out_f = int(tgt_m.in_features), int(tgt_m.out_features)
            if in_f < 16:
                continue
            d_spec = _make_e8_spec(
                delta_mode,
                group_size=group_size,
                fwht_block_size=fwht_block_size,
                scale_quant=scale_quant,
                ecvq_lambda=ecvq_lambda,
                in_features=in_f,
                salt_str=f"cr_{path}",
            )
            cov = grams.get(path) if grams else None
            L = (
                cholesky_from_gram(cov.to(device=dev, dtype=torch.float32), damping_alpha=1e-2)
                if (cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all())
                else None
            )
            gram_d = (
                cov.to(device=dev, dtype=torch.float32)
                if (cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all())
                else None
            )

            def _enc(r_w: torch.Tensor, b_w: Optional[torch.Tensor], _sp=d_spec, _in=in_f, _out=out_f, _L=L, _g=gram_d):
                res = encode_seed_vq_block_obq(r_w, _sp, L_gram=_L, gram_raw=_g, scale_refit_sweeps=2)
                return SeedVQLinear.from_encode_result(res, _in, _out, _sp, bias=b_w).to(dev)

            set_module_by_path(target_module, path, CrossResidualLinear.from_linear(tgt_m, base_m, _enc, per_row=True))
            counts["linear"] += 1

    return counts


def polish_model(
    module: nn.Module,
    step_loss_fn: Callable[[int], torch.Tensor],
    val_loss_fn: Callable[[], float],
    *,
    steps: int = 200,
    lr: float = 3e-4,
    scale_lr_mult: float = 4.0,
    grad_accum: int = 4,
    eval_every: int = 40,
    max_trainable_param_elems: int = 120_000,
    tag: str = "polish",
) -> Tuple[float, float]:
    """Validation-guarded Frozen-Code + LSQ scale + CrossResidual `alpha` + tiny-param polish.

    Guaranteed monotonic: restores the exact best validation snapshot (never worse than init).
    """
    if steps <= 0:
        return 0.0, 0.0

    for p in module.parameters():
        p.requires_grad_(False)
    enable_qat_ste(module, learn_scales=True, init_from_comp=True, learn_weights=False, lrq_learn_weights=True)

    param_groups: List[Dict[str, Any]] = []
    trainable: List[nn.Parameter] = []
    seen = set()

    for _name, m in module.named_modules():
        cls_name = m.__class__.__name__
        if isinstance(m, (nn.Embedding, QuantizedEmbedding, SeedVQEmbedding)) or cls_name == "CrossResidualEmbedding":
            if cls_name == "CrossResidualEmbedding" and isinstance(getattr(m, "alpha", None), nn.Parameter):
                a = m.alpha
                if id(a) not in seen:
                    a.requires_grad_(True)
                    param_groups.append({"params": [a], "lr": lr * 2.0})
                    trainable.append(a)
                    seen.add(id(a))
            continue

        if isinstance(m, (SeedVQLinear, QuantizedLinear)):
            scale_attr = "_polish_scales" if isinstance(m, SeedVQLinear) else "_qat_scales"
            sc = getattr(m, scale_attr, None)
            if isinstance(sc, nn.Parameter) and id(sc) not in seen:
                sc.requires_grad_(True)
                med = float(sc.detach().abs().median().clamp_min(1e-3).item())
                param_groups.append({"params": [sc], "lr": lr * scale_lr_mult * med})
                trainable.append(sc)
                seen.add(id(sc))
            if m.bias is not None and id(m.bias) not in seen:
                m.bias.requires_grad_(True)
                param_groups.append({"params": [m.bias], "lr": lr})
                trainable.append(m.bias)
                seen.add(id(m.bias))
        else:
            for _pn, p in m.named_parameters(recurse=False):
                if id(p) in seen or not p.is_floating_point():
                    continue
                if p.numel() < max_trainable_param_elems:
                    p.requires_grad_(True)
                    param_groups.append({"params": [p], "lr": lr})
                    trainable.append(p)
                    seen.add(id(p))

    if not trainable:
        finalize_qat_ste(module)
        return 0.0, 0.0

    module.eval()
    with torch.no_grad():
        val_init = float(val_loss_fn())
    best_val = val_init
    best_snap = [p.detach().cpu().clone() for p in trainable]

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.time()
    for step in range(1, steps + 1):
        module.train()
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        for g_i in range(grad_accum):
            loss = step_loss_fn(step * grad_accum + g_i)
            if not torch.isfinite(loss):
                continue
            (loss / grad_accum).backward()
            acc += float(loss.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            module.eval()
            with torch.no_grad():
                v = float(val_loss_fn())
            improved = v < best_val
            if improved:
                best_val = v
                best_snap = [p.detach().cpu().clone() for p in trainable]
            if step in (eval_every, steps) or improved:
                mark = "*" if improved else ""
                print(
                    f"  [{tag}] step {step:3d}/{steps} train={acc:.5f} val={v:.5f} "
                    f"(init={val_init:.5f} best={best_val:.5f}{mark}) ({time.time()-t0:.1f}s)"
                )

    with torch.no_grad():
        for p, snap in zip(trainable, best_snap):
            p.copy_(snap.to(device=p.device, dtype=p.dtype))
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    finalize_qat_ste(module)
    return val_init, best_val


def hf_mr_stft_loss(pred: torch.Tensor, target: torch.Tensor, hf_boost: float = 4.0) -> torch.Tensor:
    """High-frequency weighted multi-resolution STFT loss (protects 6-24 kHz clarity & sibilants)."""
    p = pred.squeeze(1).float() if pred.ndim == 3 else pred.float()
    t = target.squeeze(1).float() if target.ndim == 3 else target.float()
    if p.ndim == 1:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
    n = min(p.shape[-1], t.shape[-1])
    p, t = p[:, :n], t[:, :n]
    loss = F.l1_loss(p, t) * 1.5
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256), (2048, 512)):
        if n < n_fft:
            continue
        win = torch.hann_window(n_fft, device=p.device, dtype=torch.float32)
        sp = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        st = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        n_bins = st.shape[-2]
        w_f = (1.0 + hf_boost * torch.linspace(0.0, 1.0, n_bins, device=p.device, dtype=torch.float32)).view(1, n_bins, 1)
        sc = ((st - sp) * w_f).norm(p="fro") / ((st * w_f).norm(p="fro") + 1e-6)
        lm = (torch.abs(torch.log(sp.clamp_min(1e-5)) - torch.log(st.clamp_min(1e-5))) * w_f).mean()
        loss = loss + 0.45 * (sc + lm)
    return loss


def compute_jacobian_metric(
    decoder_fn: Callable[[torch.Tensor], torch.Tensor],
    latents: Sequence[torch.Tensor],
    *,
    loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    device: Optional[Union[str, torch.device]] = None,
    num_clips: int = 8,
    max_frames: int = 40,
    noise_std: float = 0.02,
    damp: float = 0.25,
) -> torch.Tensor:
    """Estimate empirical `[D, D]` perceptual latent Jacobian metric `M = E[g_z^T g_z]`."""
    eff_loss = loss_fn or (lambda p, r: hf_mr_stft_loss(p, r, hf_boost=6.0))
    cov: Optional[torch.Tensor] = None
    d = 0
    n_obs = 0
    for i in range(min(num_clips, len(latents))):
        z0 = latents[i][:max_frames].unsqueeze(0)
        if device is not None:
            z0 = z0.to(device=torch.device(device), dtype=torch.float32)
        else:
            z0 = z0.to(dtype=torch.float32)
        d = int(z0.shape[-1])
        if cov is None:
            cov = torch.zeros((d, d), device=z0.device, dtype=torch.float32)
        with torch.no_grad():
            ref = decoder_fn(z0).detach()
        z_var = (z0 + noise_std * torch.randn_like(z0)).detach().requires_grad_(True)
        pred = decoder_fn(z_var)
        loss = eff_loss(pred, ref)
        grad = torch.autograd.grad(loss, z_var)[0].detach().reshape(-1, d)
        cov += grad.T @ grad
        n_obs += int(grad.shape[0])
    if cov is None:
        raise ValueError("compute_jacobian_metric requires at least one latent clip")
    if n_obs > 0:
        cov = cov / float(n_obs)
    diag_mean = float(torch.diag(cov).mean().clamp_min(1e-12).item())
    cov = cov / diag_mean
    cov = 0.5 * (cov + cov.T) + float(damp) * torch.eye(d, device=cov.device, dtype=torch.float32)
    cov = cov / float(torch.diag(cov).mean().item())
    return cov.detach()


def spectral_band_report(
    ref_wav: Union[np.ndarray, torch.Tensor],
    pred_wav: Union[np.ndarray, torch.Tensor],
    sr: int = 48000,
    band_hz: int = 2000,
    max_hz: Optional[int] = None,
) -> Dict[str, float]:
    """Compare band-by-band spectral energy (dB, `pred - ref`) to diagnose muffling/rolloff."""
    w0 = _to_numpy(ref_wav).astype(np.float32).reshape(-1)
    w1 = _to_numpy(pred_wav).astype(np.float32).reshape(-1)
    n = min(len(w0), len(w1))
    f0 = np.abs(np.fft.rfft(w0[:n])) ** 2
    f1 = np.abs(np.fft.rfft(w1[:n])) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    top = int(max_hz if max_hz is not None else min(20000, sr // 2))
    out: Dict[str, float] = {}
    for lo in range(0, top, int(band_hz)):
        hi = lo + int(band_hz)
        m = (freqs >= lo) & (freqs < hi)
        if not np.any(m):
            continue
        db = 10.0 * np.log10((float(f1[m].mean()) + 1e-18) / (float(f0[m].mean()) + 1e-18))
        out[f"{lo//1000}-{hi//1000}k"] = round(float(db), 2)
    return out


def physical_size_breakdown(model: nn.Module) -> Dict[str, float]:
    """Deduplicated physical storage size in MB per top-level child module plus `total_mb`."""
    seen = set()
    total = 0
    parts: Dict[str, int] = {}
    for name, child in model.named_children():
        c_bytes = 0
        for t in list(child.parameters()) + list(child.buffers()):
            ptr = t.untyped_storage().data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            sz = int(t.numel() * t.element_size())
            c_bytes += sz
            total += sz
        parts[name] = c_bytes
    for t in list(model.parameters(recurse=False)) + list(model.buffers(recurse=False)):
        ptr = t.untyped_storage().data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.numel() * t.element_size())
    out = {k: round(v / 1e6, 2) for k, v in parts.items()}
    out["total_mb"] = round(total / 1e6, 2)
    return out


# ---------------------------------------------------------------------------
# GraphFn / Fluent Recipe / ModelAdapter
# ---------------------------------------------------------------------------


@dataclass
class GraphFn:
    """Declarative specification for one function inside a Graph IR v2 bundle."""

    name: str
    module: nn.Module
    inputs: Mapping[str, torch.Tensor]
    outputs: Sequence[str]
    dynamic: Mapping[str, Mapping[int, str]] = field(default_factory=dict)
    max_dims: Mapping[str, int] = field(default_factory=dict)
    state_pairs: Optional[Mapping[str, str]] = None
    preferred_backend: str = "auto"
    activation_dtype: Optional[str] = None

    def to_export_spec(self, default_activation_dtype: str = "f32") -> Dict[str, Any]:
        input_names = list(self.inputs.keys())
        example_inputs = tuple(self.inputs[k] for k in input_names)
        spec: Dict[str, Any] = {
            "model": self.module,
            "example_inputs": example_inputs,
            "input_names": input_names,
            "output_names": list(self.outputs),
            "dynamic_axes": {k: dict(v) for k, v in self.dynamic.items()},
            "max_dims": dict(self.max_dims),
            "activation_dtype": normalize_activation_dtype(self.activation_dtype or default_activation_dtype),
            "preferred_backend": self.preferred_backend,
        }
        if self.state_pairs:
            spec["state_pairs"] = dict(self.state_pairs)
        return spec


GraphFunction = GraphFn


class Recipe:
    """Fluent, zero-boilerplate optimization builder for any PyTorch model."""

    def __init__(self, model: nn.Module, *, name: str = "model", device: Optional[Union[str, torch.device]] = None) -> None:
        self.model = model
        self.name = str(name)
        self.device = _infer_device(model, device)
        self.history: List[Dict[str, Any]] = []

    def quantize(
        self,
        *,
        default: str = "2.5bit",
        rules: Optional[Mapping[str, str]] = None,
        calibrate: Optional[Callable[[nn.Module], Any]] = None,
        group_size: int = 64,
        fwht_block_size: int = 128,
        scale_quant: str = "uint8_row",
        ecvq_lambda: float = 0.0,
        min_in_features: int = 16,
    ) -> "Recipe":
        grams = collect_grams(self.model, calibrate) if calibrate is not None else None
        counts = quantize_model(
            self.model,
            default=default,
            rules=rules,
            grams=grams,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            ecvq_lambda=ecvq_lambda,
            min_in_features=min_in_features,
            device=self.device,
        )
        self.history.append({"step": "quantize", "default": default, "scale_quant": scale_quant, "counts": counts})
        return self

    def cross_residual(
        self,
        *,
        target: nn.Module,
        base: nn.Module,
        delta_mode: str = "1bit",
        emb_delta_mode: Optional[str] = None,
        calibrate: Optional[Callable[[nn.Module], Any]] = None,
        group_size: int = 64,
        fwht_block_size: int = 128,
        scale_quant: str = "uint8_row",
    ) -> "Recipe":
        grams = collect_grams(target, calibrate) if calibrate is not None else None
        counts = apply_cross_residual(
            target,
            base,
            delta_mode=delta_mode,
            emb_delta_mode=emb_delta_mode,
            grams=grams,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            device=self.device,
        )
        self.history.append({"step": "cross_residual", "delta_mode": delta_mode, "counts": counts})
        return self

    def polish(
        self,
        loss_fn: Callable[[int], torch.Tensor],
        val_fn: Callable[[], float],
        *,
        module: Optional[nn.Module] = None,
        steps: int = 200,
        lr: float = 3e-4,
        scale_lr_mult: float = 4.0,
        grad_accum: int = 4,
        eval_every: int = 40,
        tag: str = "polish",
    ) -> "Recipe":
        v_init, v_best = polish_model(
            module if module is not None else self.model,
            loss_fn,
            val_fn,
            steps=steps,
            lr=lr,
            scale_lr_mult=scale_lr_mult,
            grad_accum=grad_accum,
            eval_every=eval_every,
            tag=tag,
        )
        self.history.append({"step": "polish", "tag": tag, "val_init": round(v_init, 6), "val_best": round(v_best, 6)})
        return self

    def summary(self) -> Dict[str, Any]:
        return {"name": self.name, "size_mb": physical_size_breakdown(self.model), "history": list(self.history)}

    def export(
        self,
        out_dir: Union[str, Path],
        *,
        functions: Sequence[GraphFn],
        activation_dtype: str = "f32",
        graph_opt: str = "none",
        target: str = "auto",
        runtime_device: str = "auto",
        verify: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
        extra_files: Optional[Dict[str, Union[bytes, str]]] = None,
    ) -> Dict[str, Any]:
        kr = import_kiri_runtime()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        dt = normalize_activation_dtype(activation_dtype)

        fn_list = list(functions)
        refs: List[Tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
        if verify:
            with torch.no_grad():
                for gf in fn_list:
                    mod = gf.module.eval()
                    args = tuple(gf.inputs[k] for k in gf.inputs.keys())
                    raw_out = mod(*args)
                    outs = {gf.outputs[0]: raw_out} if len(gf.outputs) == 1 else {n: v for n, v in zip(gf.outputs, raw_out)}
                    refs.append((gf.name, gf.inputs, {k: v.detach().cpu() for k, v in outs.items()}))

        fn_map = {gf.name: gf.to_export_spec(dt) for gf in fn_list}
        for spec in fn_map.values():
            spec["model"] = prepare_for_export(spec["model"])

        kr.export_kiri_bundle(
            functions=fn_map,
            out_dir=out_path,
            name=self.name,
            default_function=fn_list[0].name,
            metadata=metadata,
            extra_files=extra_files,
        )

        opt_report = None
        if graph_opt and graph_opt.lower() != "none":
            from kiri.optimizer import resolve_auto_target
            from kiri.optimizer.native_engine import KiriOptimizer

            eff_target = resolve_auto_target(target)
            with KiriOptimizer() as opt:
                opt_report = opt.optimize_files(
                    out_path / "kiri_graph.json",
                    weights_path=out_path / "model.safetensors",
                    out_dir=out_path,
                    pipeline=graph_opt,
                    target=eff_target,
                )

        w_bytes = (out_path / "model.safetensors").stat().st_size
        report: Dict[str, Any] = {
            "name": self.name,
            "bundle_dir": str(out_path),
            "weights_mb": round(w_bytes / 1e6, 2),
            "history": list(self.history),
            "compiler_report": opt_report,
        }
        if verify:
            report["verify"] = verify_bundle_functions(out_path, refs, device=runtime_device)
        return report


class ModelAdapter:
    """Base class for KIRI model recipes & adapters.

    Lifecycle inside `build()`:
      load() -> [optimize() / polish] -> [evaluate()] -> export() -> [C++23 opt] -> [verify / bench]
    """

    name: str = ""
    description: str = ""
    default_function: str = "main"
    default_ckpt: Optional[str] = None
    profiles: Mapping[str, Dict[str, Any]] = {}

    def load(self, ckpt: Union[str, Path], **kwargs: Any) -> Any:
        raise NotImplementedError(f"{self.__class__.__name__}.load() must be implemented")

    def functions(self, model: Any, **kwargs: Any) -> Sequence[GraphFn]:
        raise NotImplementedError(f"{self.__class__.__name__} must implement either functions() or export()")

    def optimizer(self) -> Any:
        """Optionally return a `kiri.optimizer.Optimizer` for PyTorch optimization / polish."""
        return None

    def list_profiles(self) -> List[str]:
        names = set(self.profiles.keys())
        opt = self.optimizer()
        if opt is not None and hasattr(opt, "profiles"):
            names.update(opt.profiles.keys())
        return sorted(names)

    def optimize(
        self,
        model: Any,
        *,
        profile: Optional[str] = None,
        polish: bool = False,
        device: str = "auto",
        out_dir: Optional[Union[str, Path]] = None,
        overrides: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Any:
        """Run optional PyTorch optimization (and Frozen-Code Polish when `polish=True`)."""
        opt = self.optimizer()
        if opt is None:
            return model
        prof_name = profile or getattr(opt, "default_profile", None)
        if not prof_name or prof_name not in opt.profiles:
            return model
        eff_overrides: List[str] = list(overrides or [])
        if not polish and not any(o.startswith(("frozen_code_polish.", "polish.")) for o in eff_overrides):
            eff_overrides.append("frozen_code_polish.steps=0")
        eff_dev = None if device == "auto" else device
        res = opt.optimize(
            prof_name,
            overrides=eff_overrides,
            device=eff_dev,
            out_dir=Path(out_dir) if out_dir is not None else None,
            run_eval=False,
        )
        return res.model

    def evaluate(self, model: Any, **kwargs: Any) -> Dict[str, Any]:
        """Optional task-level evaluation hook (CER / MCD / perplexity / etc.)."""
        return {}

    def metadata(self, model: Any, **kwargs: Any) -> Dict[str, Any]:
        return {"adapter": self.name}

    def extra_files(self, model: Any, **kwargs: Any) -> Dict[str, Union[bytes, str]]:
        return {}

    def calib_batches(self, model: Any, **kwargs: Any) -> Optional[Sequence[Any]]:
        return None

    def calib_forward(self, model: Any, batch: Any) -> Any:
        if isinstance(batch, Mapping):
            return model(**batch)
        if isinstance(batch, (tuple, list)):
            return model(*batch)
        return model(batch)

    def default_opt_kwargs(self, profile: Optional[str] = None) -> Dict[str, Any]:
        return dict(self.profiles[profile]) if (profile and profile in self.profiles) else {}

    def bench_kwargs(self) -> Dict[str, Any]:
        return {}

    def export(
        self,
        model: Any,
        out_dir: Union[str, Path],
        *,
        activation_dtype: str = "f32",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        kr = import_kiri_runtime()
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        dt = normalize_activation_dtype(activation_dtype)
        fns = list(self.functions(model, **kwargs))
        if not fns:
            raise ValueError(f"Adapter {self.name!r} returned no GraphFunctions")
        fn_map = {gf.name: gf.to_export_spec(dt) for gf in fns}
        default_fn = self.default_function if self.default_function in fn_map else fns[0].name
        return kr.export_kiri_bundle(
            functions=fn_map,
            out_dir=out_path,
            name=self.name or out_path.name,
            default_function=default_fn,
            metadata=self.metadata(model, **kwargs),
            extra_files=self.extra_files(model, **kwargs) or None,
        )

    @torch.no_grad()
    def verify(
        self,
        model: Any,
        bundle_dir: Union[str, Path],
        *,
        device: str = "auto",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        fns = list(self.functions(model, **kwargs))
        calls: List[Tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
        for gf in fns:
            mod = gf.module.to("cpu").eval()
            args = tuple(gf.inputs[k] for k in gf.inputs.keys())
            raw_out = mod(*args)
            outs = {gf.outputs[0]: raw_out} if len(gf.outputs) == 1 else {n: v for n, v in zip(gf.outputs, raw_out)}
            calls.append((gf.name, gf.inputs, outs))
        return verify_bundle_functions(bundle_dir, calls, device=device)

    def build(
        self,
        ckpt_or_model: Any,
        out_dir: Union[str, Path],
        *,
        profile: Optional[str] = None,
        activation_dtype: str = "f32",
        opt_level: str = "O3",
        passes: Optional[str] = None,
        target: str = "auto",
        target_file: Optional[Union[str, Path]] = None,
        runtime_device: str = "auto",
        goal: str = "speed",
        batch_size: int = 1,
        precision: Optional[str] = None,
        embed_precision: Optional[str] = None,
        fp16: bool = False,
        fuse_siblings: bool = False,
        size_budget: Optional[Union[str, float, int]] = None,
        latency_budget: Optional[Union[str, float, int]] = None,
        entropy_weight: Optional[float] = None,
        quant_effort: str = "balanced",
        min_quant_params: Optional[int] = None,
        scale_quant: Optional[str] = None,
        residual_rank: Optional[int] = None,
        layer_rules: Optional[str] = None,
        embed_rules: Optional[str] = None,
        protect: Optional[str] = None,
        group_size: Optional[int] = None,
        no_shared_fwht: bool = False,
        no_obq: bool = False,
        no_fwht: bool = False,
        skip_blocks: Optional[float] = None,
        keep_blocks: Optional[float] = None,
        prune_width: Optional[float] = None,
        optimize_conv: bool = False,
        prune_conv: Optional[float] = None,
        no_const_fold: bool = False,
        threads: int = 0,
        calib_path: Optional[Union[str, Path]] = None,
        collect_calib: bool = False,
        verify: bool = False,
        bench: bool = False,
        verify_each: bool = False,
        polish: bool = False,
        run_eval: bool = False,
        opt_device: str = "auto",
        overrides: Optional[Sequence[str]] = None,
        optimize_kwargs: Optional[Dict[str, Any]] = None,
        export_kwargs: Optional[Dict[str, Any]] = None,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        from kiri.cli import benchmark_graph_bundle
        from kiri.optimizer import collect_graph_pgo, resolve_auto_target
        from kiri.optimizer.native_engine import KiriOptimizer

        ek = dict(export_kwargs or {})
        lk = dict(load_kwargs or {})
        ok = dict(optimize_kwargs or {})
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        eff_ckpt = ckpt_or_model if ckpt_or_model is not None else self.default_ckpt
        if eff_ckpt is None:
            raise ValueError(f"Recipe {self.name!r} requires --ckpt <path> (no default_ckpt defined)")

        has_custom_opt = type(self).optimize is not ModelAdapter.optimize
        opt_obj = self.optimizer()
        opt_profiles = set(getattr(opt_obj, "profiles", {}).keys()) if opt_obj is not None else set()
        want_pytorch_opt = bool(polish) or bool(overrides) or (
            profile is not None and (profile in opt_profiles or (has_custom_opt and profile not in self.profiles))
        )

        # Avoid loading an unoptimized teacher twice when `self.optimizer()` manages its own loader
        if want_pytorch_opt and not has_custom_opt and opt_obj is not None and isinstance(eff_ckpt, (str, Path)):
            model = self.optimize(
                None,
                profile=profile,
                polish=polish,
                device=opt_device,
                out_dir=out_path,
                overrides=overrides,
                **ok,
            )
            pytorch_optimized = True
        else:
            model = self.load(eff_ckpt, **lk) if isinstance(eff_ckpt, (str, Path)) else eff_ckpt
            pytorch_optimized = False
            if want_pytorch_opt:
                model = self.optimize(
                    model,
                    profile=profile,
                    polish=polish,
                    device=opt_device,
                    out_dir=out_path,
                    overrides=overrides,
                    **ok,
                )
                pytorch_optimized = True

        eval_report: Optional[Dict[str, Any]] = None
        if run_eval:
            eval_report = self.evaluate(model, **ok)

        exp_summary = self.export(model, out_path, activation_dtype=activation_dtype, **ek)
        raw_weight_bytes = (out_path / "model.safetensors").stat().st_size

        eff_calib = Path(calib_path) if calib_path else None
        if eff_calib is None and collect_calib:
            batches = self.calib_batches(model, **ek)
            if batches:
                eff_calib = out_path / "pgo.safetensors"
                target_mod = model[0] if isinstance(model, tuple) else model
                collect_graph_pgo(target_mod, batches, eff_calib, forward_fn=self.calib_forward)

        explicit_c_opt = any([
            passes is not None,
            precision is not None,
            embed_precision is not None,
            bool(fp16),
            bool(fuse_siblings),
            size_budget is not None,
            latency_budget is not None,
            layer_rules is not None,
            embed_rules is not None,
            prune_width is not None,
            bool(optimize_conv),
            prune_conv is not None,
            skip_blocks is not None,
            keep_blocks is not None,
        ])
        prof_opts = {} if (pytorch_optimized and not explicit_c_opt) else self.default_opt_kwargs(profile)
        skip_c_opt = (opt_level.lower() == "none") and not explicit_c_opt and not prof_opts

        opt_report: Optional[Dict[str, Any]] = None
        eff_pipeline = "none"
        eff_target = resolve_auto_target(target)
        if not skip_c_opt:
            base_opt_level = "O0" if opt_level.lower() == "none" else opt_level
            eff_pipeline = passes if passes is not None else prof_opts.get("pipeline")
            if eff_pipeline is None:
                eff_pipeline = build_opt_pipeline(
                    opt_level=base_opt_level,
                    precision=precision if precision is not None else prof_opts.get("precision"),
                    embed_precision=embed_precision if embed_precision is not None else prof_opts.get("embed_precision"),
                    fp16=bool(fp16 or prof_opts.get("fp16", False)),
                    residual_rank=residual_rank if residual_rank is not None else prof_opts.get("residual_rank"),
                    entropy_weight=entropy_weight if entropy_weight is not None else prof_opts.get("entropy_weight"),
                    quant_effort=quant_effort if quant_effort != "balanced" else prof_opts.get("quant_effort", "balanced"),
                    min_quant_params=min_quant_params if min_quant_params is not None else prof_opts.get("min_quant_params"),
                    scale_quant=scale_quant if scale_quant is not None else prof_opts.get("scale_quant"),
                    layer_rules=layer_rules if layer_rules is not None else prof_opts.get("layer_rules"),
                    embed_rules=embed_rules if embed_rules is not None else prof_opts.get("embed_rules"),
                    protect=protect if protect is not None else prof_opts.get("protect"),
                    group_size=group_size if group_size is not None else prof_opts.get("group_size"),
                    size_budget=size_budget if size_budget is not None else prof_opts.get("size_budget"),
                    latency_budget=latency_budget if latency_budget is not None else prof_opts.get("latency_budget"),
                    no_shared_fwht=no_shared_fwht,
                    no_obq=no_obq,
                    no_fwht=no_fwht,
                    has_calib=(eff_calib is not None),
                    no_const_fold=no_const_fold,
                    prune_width=prune_width,
                    fuse_siblings=bool(fuse_siblings or prof_opts.get("fuse_siblings", False)),
                    optimize_conv=optimize_conv,
                    prune_conv=prune_conv,
                    skip_blocks=skip_blocks,
                    keep_blocks=keep_blocks,
                    threads=threads,
                )

            obj_map = {"speed": "latency", "latency": "latency", "size": "size", "balanced": "balanced"}
            with KiriOptimizer() as opt:
                if target_file:
                    eff_target = str(opt.register_target(json.loads(Path(target_file).read_text(encoding="utf-8"))))
                if eff_calib is not None and eff_calib.is_file():
                    opt.load_pgo_file(eff_calib)
                opt_report = opt.optimize_files(
                    out_path / "kiri_graph.json",
                    weights_path=out_path / "model.safetensors",
                    out_dir=out_path,
                    pipeline=eff_pipeline,
                    target=eff_target,
                    batch_tokens=batch_size,
                    objective=obj_map.get(goal, "latency"),
                    verify_each=verify_each,
                )

        opt_weight_bytes = (out_path / "model.safetensors").stat().st_size
        result: Dict[str, Any] = {
            "adapter": self.name,
            "profile": profile,
            "pytorch_optimized": pytorch_optimized,
            "polish": bool(polish),
            "bundle_dir": str(out_path),
            "graph_path": str(out_path / "kiri_graph.json"),
            "weights_path": str(out_path / "model.safetensors"),
            "pipeline": eff_pipeline,
            "target": eff_target,
            "raw_weight_bytes": int(raw_weight_bytes),
            "opt_weight_bytes": int(opt_weight_bytes),
            "compression_ratio": round(raw_weight_bytes / max(1, opt_weight_bytes), 3),
            "default_function": exp_summary.get("default_function"),
            "num_functions": len(exp_summary.get("functions", {})),
            "compiler_report": opt_report,
        }
        if eval_report is not None:
            result["eval"] = eval_report
        if verify:
            result["verify"] = self.verify(model, out_path, device=runtime_device, **ek)
        if bench:
            result["bench"] = benchmark_graph_bundle(
                out_path / "kiri_graph.json",
                weights_path=out_path / "model.safetensors",
                device=runtime_device,
                **dict(self.bench_kwargs()),
            )
        return result


# ---------------------------------------------------------------------------
# Adapter Registry (Entry-point plugins + optional repo-local `examples/`)
# ---------------------------------------------------------------------------

_ADAPTER_REGISTRY: Dict[str, ModelAdapter] = {}
_ADAPTERS_DISCOVERED = False


def register_adapter(cls_or_instance: Union[Type[ModelAdapter], ModelAdapter, str]) -> Any:
    if isinstance(cls_or_instance, str):
        custom_name = cls_or_instance

        def _decorator(cls: Type[ModelAdapter]) -> Type[ModelAdapter]:
            inst = cls()
            inst.name = custom_name
            _ADAPTER_REGISTRY[custom_name] = inst
            return cls

        return _decorator
    if isinstance(cls_or_instance, ModelAdapter):
        if not cls_or_instance.name:
            raise ValueError("ModelAdapter instance must define a non-empty `name`")
        _ADAPTER_REGISTRY[cls_or_instance.name] = cls_or_instance
        return cls_or_instance
    inst = cls_or_instance()
    if not inst.name:
        raise ValueError(f"{cls_or_instance.__name__} must define a non-empty `name`")
    _ADAPTER_REGISTRY[inst.name] = inst
    return cls_or_instance


def _discover_adapters() -> None:
    global _ADAPTERS_DISCOVERED
    if _ADAPTERS_DISCOVERED:
        return
    _ADAPTERS_DISCOVERED = True

    # 1. Discover installed Python entry-point plugins (`kiri.adapters`).
    try:
        eps = importlib.metadata.entry_points(group="kiri.adapters")
    except Exception:
        eps = ()
    for ep in eps:
        try:
            obj = ep.load()
            if isinstance(obj, ModelAdapter):
                inst = obj
            elif isinstance(obj, type) and issubclass(obj, ModelAdapter):
                inst = obj()
            else:
                warnings.warn(
                    f"Ignoring 'kiri.adapters' entry point {ep.name!r}: expected ModelAdapter subclass or instance.",
                    stacklevel=2,
                )
                continue
            if not inst.name:
                inst.name = ep.name
            if inst.name not in _ADAPTER_REGISTRY:
                _ADAPTER_REGISTRY[inst.name] = inst
        except Exception as exc:
            warnings.warn(
                f"Failed to load 'kiri.adapters' entry point {ep.name!r}: {exc}",
                stacklevel=2,
            )

    # 2. Discover repo-local reference examples (`examples/qwen3`, `examples/laya`).
    for cand in (Path.cwd(), Path(__file__).resolve().parents[1]):
        if (cand / "examples" / "qwen3" / "recipe.py").is_file():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            try:
                import examples  # noqa: F401
            except ImportError:
                pass
            break


def list_adapters() -> List[Dict[str, str]]:
    _discover_adapters()
    return [
        {"name": name, "description": ad.description, "default_function": ad.default_function}
        for name, ad in sorted(_ADAPTER_REGISTRY.items())
    ]


def get_adapter(ref: Union[str, Path, ModelAdapter]) -> ModelAdapter:
    if isinstance(ref, ModelAdapter):
        return ref
    raw = str(ref)
    selector: Optional[str] = None
    if ":" in raw and not Path(raw).exists():
        head, tail = raw.rsplit(":", 1)
        if Path(head).expanduser().suffix == ".py" and Path(head).expanduser().is_file():
            raw, selector = head, tail.strip()
    p = Path(raw).expanduser()
    if p.suffix == ".py" and p.is_file():
        return load_adapter_from_file(p, selector=selector)
    _discover_adapters()
    key = raw.strip().lower()
    if key in _ADAPTER_REGISTRY:
        return _ADAPTER_REGISTRY[key]
    raise KeyError(
        f"Unknown adapter {ref!r}. Available: {sorted(_ADAPTER_REGISTRY)} "
        "(register plugins via the `kiri.adapters` entry-point group, or pass a path to a standalone `.py` adapter file)."
    )


class _OptimizerAdapter(ModelAdapter):
    """Wraps a standalone `kiri.optimizer.Optimizer` script as a `ModelAdapter`."""

    default_ckpt = "<optimizer>"

    def __init__(self, opt: Any) -> None:
        self._opt = opt
        self.name = str(getattr(opt, "name", "optimizer"))
        self.description = f"Optimizer script ({self.name})"
        self.default_function = str((getattr(opt, "bundle_bench_kwargs", None) or {}).get("function", "main"))

    def optimizer(self) -> Any:
        return self._opt

    def load(self, ckpt: Union[str, Path], **kwargs: Any) -> Any:
        _ = ckpt, kwargs
        return self._opt.model(torch.device("cpu"))

    def export(self, model: Any, out_dir: Union[str, Path], *, activation_dtype: str = "f32", **kwargs: Any) -> Dict[str, Any]:
        fn = getattr(self._opt, "export_bundle", None)
        if fn is None:
            raise ValueError(f"Optimizer {self.name!r} does not define `export_bundle`")
        return fn(model, Path(out_dir), activation_dtype=activation_dtype, **kwargs)

    def verify(self, model: Any, bundle_dir: Union[str, Path], *, device: str = "auto", **kwargs: Any) -> Dict[str, Any]:
        fn = getattr(self._opt, "verify_bundle", None)
        if fn is None:
            return {}
        return fn(model, Path(bundle_dir), device=device)

    def bench_kwargs(self) -> Dict[str, Any]:
        return dict(getattr(self._opt, "bundle_bench_kwargs", None) or {})


def load_adapter_from_file(py_path: Union[str, Path], *, selector: Optional[str] = None) -> ModelAdapter:
    path = Path(py_path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location(f"kiri_user_adapter_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load adapter module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if selector:
        if selector in _ADAPTER_REGISTRY:
            return _ADAPTER_REGISTRY[selector]
        cand = getattr(mod, selector, None)
        if isinstance(cand, ModelAdapter):
            return cand
        if isinstance(cand, type) and issubclass(cand, ModelAdapter) and cand is not ModelAdapter:
            return cand()
        for obj in vars(mod).values():
            if isinstance(obj, ModelAdapter) and obj.name == selector:
                return obj
        raise ValueError(f"Selector {selector!r} not found as a `ModelAdapter` in {path}")
    explicit = getattr(mod, "adapter", None)
    if isinstance(explicit, ModelAdapter):
        return explicit
    for obj in vars(mod).values():
        if isinstance(obj, ModelAdapter):
            return obj
    for obj in vars(mod).values():
        if isinstance(obj, type) and issubclass(obj, ModelAdapter) and obj is not ModelAdapter:
            return obj()
    # Fallback: wrap a standalone `kiri.optimizer.Optimizer` instance
    try:
        from kiri.optimizer import Optimizer

        for attr in ("opt", "optimizer", "OPTIMIZER"):
            cand = getattr(mod, attr, None)
            if isinstance(cand, Optimizer):
                return _OptimizerAdapter(cand)
        for obj in vars(mod).values():
            if isinstance(obj, Optimizer):
                return _OptimizerAdapter(obj)
        factory = getattr(mod, "create_optimizer", None) or getattr(mod, "kiri_optimize", None)
        if callable(factory):
            cand = factory()
            if isinstance(cand, Optimizer):
                return _OptimizerAdapter(cand)
    except Exception:
        pass
    raise ValueError(f"No `ModelAdapter` or `Optimizer` found in {path}")


def build_model(adapter_ref: Union[str, Path, ModelAdapter], ckpt_or_model: Any, out_dir: Union[str, Path], **kwargs: Any) -> Dict[str, Any]:
    return get_adapter(adapter_ref).build(ckpt_or_model, out_dir, **kwargs)
