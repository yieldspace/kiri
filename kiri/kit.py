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
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Type, Union
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.polish import enable_qat_ste, finalize_qat_ste
from kiri.quant import (
    QuantSpec,
    QuantizedConv1d,
    QuantizedEmbedding,
    QuantizedLinear,
    pack_int4,
    quantize_groupwise_rtn,
    reverse_cholesky_obq,
)
from kiri.rate_alloc import (
    TrellisAllocationReport,
    allocate_trellis_rates,
    collect_output_fisher,
    linear_mode_bytes,
)
from kiri.intra_fold import (
    JointGatedMLP,
    JointMLPInputReport,
    KVHeadFoldReport,
    NeuronFoldReport,
    SmoothSwiGLUReport,
    factorize_joint_gated_mlp,
    fold_kv_heads,
    fold_mlp_neurons,
    smooth_swiglu_gauge,
)
from kiri.loop_fold import (
    DiagonalAdaptedLoopLinear,
    IsomorphicContainerReport,
    IsomorphicPair,
    LoopFoldReport,
    QuantizedLowRankLinear,
    SharedLoopBlock,
    SharedLoopSubBlock,
    align_attention_weights,
    align_block_gauge,
    align_gated_mlp_weights,
    allocate_hybrid_loop_rates,
    block_mode_bytes,
    block_physical_bytes,
    collect_block_output_fisher,
    compute_joint_centroid_target,
    detect_isomorphic_blocks,
    fold_blocks_hybrid,
    quantize_blocks_hybrid_asymmetric,
    select_similarity_anchors,
)
from kiri.seed_vq import SeedVQConv1d, SeedVQLinear, SeedVQSpec, encode_seed_vq_block_obq
from kiri.sites import get_module_by_path, set_module_by_path

__all__ = [
    # Core fluent builder & embedding
    "Recipe",
    "SeedVQEmbedding",
    "ZipfMixedEmbedding",
    # Export & adapter framework
    "GraphFn",
    "ModelAdapter",
    "TraceableRMSNorm",
    "ConstTensor",
    "OneHotStepTable",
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
    "collect_token_counts",
    "collect_output_fisher",
    "allocate_trellis_rates",
    "TrellisAllocationReport",
    "linear_mode_bytes",
    "cholesky_from_gram",
    "quantize_model",
    "quantize_blocks_asymmetric",
    "apply_cross_residual",
    "refine_trellis_codes",
    "polish_model",
    # Inter-layer loop folding
    "IsomorphicPair",
    "IsomorphicContainerReport",
    "LoopFoldReport",
    "SharedLoopBlock",
    "SharedLoopSubBlock",
    "DiagonalAdaptedLoopLinear",
    "QuantizedLowRankLinear",
    "detect_isomorphic_blocks",
    "align_gated_mlp_weights",
    "align_attention_weights",
    "align_block_gauge",
    "collect_block_output_fisher",
    "compute_joint_centroid_target",
    "select_similarity_anchors",
    "allocate_hybrid_loop_rates",
    "quantize_blocks_hybrid_asymmetric",
    "fold_blocks_hybrid",
    # Intra-layer structural folding & gauge smoothing
    "SmoothSwiGLUReport",
    "KVHeadFoldReport",
    "NeuronFoldReport",
    "JointGatedMLP",
    "JointMLPInputReport",
    "smooth_swiglu_gauge",
    "fold_kv_heads",
    "fold_mlp_neurons",
    "factorize_joint_gated_mlp",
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
    "e8-1bit": "e8_1p0",
    "1.5bit": "e8_1p5",
    "e8-1.5bit": "e8_1p5",
    "2bit": "e8_2p0",
    "e8-2bit": "e8_2p0",
    "2.5bit": "e8_2p5",
    "e8-2.5bit": "e8_2p5",
    "3bit": "e8_3p0",
    "e8-3bit": "e8_3p0",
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


_ZIPF_EMB_PRESETS: Dict[str, Tuple[str, str]] = {
    "zipf_4_1": ("4bit", "1bit"),
    "zipf_4_1.5": ("4bit", "1.5bit"),
    "zipf_2.5_1": ("2.5bit", "1bit"),
    "zipf_2.5_1.5": ("2.5bit", "1.5bit"),
}


class ZipfMixedEmbedding(nn.Module):
    """Frequency-adaptive mixed-precision embedding (hot vocab high-bit, cold tail low-bit).

    Maps token ID `t` via `int32` buffer `row_map[num_embeddings]`:
      - `row_map[t] >= 0` -> `hot_emb[row_map[t]]`
      - `row_map[t] <  0` -> `cold_emb[~row_map[t]]`
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        hot_emb: nn.Module,
        cold_emb: nn.Module,
        row_map: torch.Tensor,
        *,
        hot_mode: str = "4bit",
        cold_mode: str = "1bit",
        padding_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.hot_emb = hot_emb
        self.cold_emb = cold_emb
        self.hot_mode = str(hot_mode)
        self.cold_mode = str(cold_mode)
        self.padding_idx = padding_idx
        self.register_buffer("row_map", row_map.detach().to(torch.int32).contiguous())

    @classmethod
    @torch.no_grad()
    def _encode_sub_embedding(
        cls,
        weight: torch.Tensor,
        mode: str,
        *,
        group_size: int,
        fwht_block_size: int,
        scale_quant: str,
        salt_str: str,
        padding_idx: Optional[int],
        dev: torch.device,
    ) -> nn.Module:
        v_sub, d = int(weight.shape[0]), int(weight.shape[1])
        m = mode.strip().lower()
        if m in ("4bit", "8bit", "w4", "w8", "w4_g64", "w4_g128"):
            bits = 8 if m in ("8bit", "w8") else 4
            gs = 128 if m == "w4_g128" else int(group_size)
            gs = gs if (d % gs == 0 and d >= gs) else d
            spec_q = QuantSpec(bits=bits, group_size=gs, symmetric=True, scale_bits=16, mse_scale_search=True)
            q_parts, s_parts = [], []
            for r0 in range(0, v_sub, 16384):
                r1 = min(v_sub, r0 + 16384)
                res = quantize_groupwise_rtn(weight[r0:r1].to(device=dev, dtype=torch.float32), spec_q)
                packed = pack_int4(res.q_int, symmetric=True) if bits == 4 else res.q_int.to(torch.int8)
                q_parts.append(packed.cpu())
                s_parts.append(res.scales.to(torch.float16).cpu())
            emb_kw: Dict[str, Any] = {
                "padding_idx": padding_idx,
                "scales": torch.cat(s_parts, dim=0).to(dev).contiguous(),
                "bits": bits,
                "group_size": gs,
            }
            if bits == 4:
                emb_kw["qweight_packed"] = torch.cat(q_parts, dim=0).to(dev).contiguous()
            else:
                emb_kw["qweight"] = torch.cat(q_parts, dim=0).to(dev).contiguous()
            return QuantizedEmbedding(v_sub, d, **emb_kw).to(dev)
        spec = _make_e8_spec(
            m,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            in_features=d,
            salt_str=salt_str,
        )
        tmp = nn.Embedding(v_sub, d)
        tmp.weight.data.copy_(weight.detach().to(dtype=tmp.weight.dtype))
        return SeedVQEmbedding.from_embedding(tmp, spec, device=dev)

    @classmethod
    @torch.no_grad()
    def from_embedding(
        cls,
        emb: nn.Embedding,
        *,
        hot_k: int = 4096,
        hot_mode: str = "4bit",
        cold_mode: str = "1bit",
        token_counts: Optional[torch.Tensor] = None,
        hot_ids: Optional[Sequence[int]] = None,
        group_size: int = 64,
        fwht_block_size: int = 128,
        scale_quant: str = "uint8_row",
        salt_str: str = "zipf_emb",
        device: Optional[Union[str, torch.device]] = None,
    ) -> "ZipfMixedEmbedding":
        w = emb.weight.detach()
        v_sz, d = int(w.shape[0]), int(w.shape[1])
        dev = device if device is not None else w.device
        dev = torch.device(dev)
        k = max(1, min(v_sz - 1, int(hot_k))) if v_sz > 1 else v_sz

        if hot_ids is not None:
            chosen = [int(i) for i in hot_ids if 0 <= int(i) < v_sz]
            seen = set(chosen)
            for i in range(v_sz):
                if len(chosen) >= k:
                    break
                if i not in seen:
                    chosen.append(i)
                    seen.add(i)
            hot_idx = torch.tensor(chosen[:k], dtype=torch.long)
        elif token_counts is not None:
            cnt = token_counts.detach().cpu().to(torch.float64).reshape(-1)
            if cnt.numel() < v_sz:
                padded = torch.zeros(v_sz, dtype=torch.float64)
                padded[: cnt.numel()] = cnt
                cnt = padded
            # Tie-break by lower token ID (BPE merge frequency prior)
            tie = -torch.arange(v_sz, dtype=torch.float64) * 1e-9
            hot_idx = torch.argsort(cnt[:v_sz] + tie, descending=True)[:k]
        else:
            hot_idx = torch.arange(k, dtype=torch.long)

        hot_mask = torch.zeros(v_sz, dtype=torch.bool)
        hot_mask[hot_idx] = True
        hot_idx = torch.nonzero(hot_mask, as_tuple=False).reshape(-1)
        cold_idx = torch.nonzero(~hot_mask, as_tuple=False).reshape(-1)

        row_map = torch.empty(v_sz, dtype=torch.int32)
        row_map[hot_idx] = torch.arange(hot_idx.numel(), dtype=torch.int32)
        row_map[cold_idx] = ~torch.arange(cold_idx.numel(), dtype=torch.int32)

        hot_emb = cls._encode_sub_embedding(
            w[hot_idx],
            hot_mode,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            salt_str=f"{salt_str}_hot",
            padding_idx=None,
            dev=dev,
        )
        cold_emb = cls._encode_sub_embedding(
            w[cold_idx],
            cold_mode,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            salt_str=f"{salt_str}_cold",
            padding_idx=None,
            dev=dev,
        )
        return cls(
            v_sz,
            d,
            hot_emb,
            cold_emb,
            row_map.to(dev),
            hot_mode=hot_mode,
            cold_mode=cold_mode,
            padding_idx=emb.padding_idx,
        )

    def physical_bytes(self) -> int:
        seen = set()
        total = 0
        for t in list(self.parameters()) + list(self.buffers()):
            ptr = t.untyped_storage().data_ptr()
            if ptr in seen:
                continue
            seen.add(ptr)
            total += int(t.numel()) * int(t.element_size())
        return total

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat = input_ids.reshape(-1).long().clamp(0, self.num_embeddings - 1)
        mapped = self.row_map[flat].long()
        is_hot = mapped >= 0
        out = torch.empty((flat.numel(), self.embedding_dim), dtype=torch.float32, device=input_ids.device)
        if bool(is_hot.any()):
            out[is_hot] = self.hot_emb(mapped[is_hot]).to(dtype=torch.float32, device=input_ids.device)
        is_cold = ~is_hot
        if bool(is_cold.any()):
            out[is_cold] = self.cold_emb(~mapped[is_cold]).to(dtype=torch.float32, device=input_ids.device)
        return out.reshape(*orig_shape, self.embedding_dim)

    def dequantize_weight(self, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None) -> torch.Tensor:
        idx = torch.arange(self.num_embeddings, dtype=torch.long, device=self.row_map.device)
        w = self.forward(idx)
        return w.to(device=device if device is not None else w.device, dtype=dtype)


@torch.no_grad()
def collect_token_counts(
    model: nn.Module,
    run_calib_fn: Callable[[nn.Module], Any],
) -> Dict[str, torch.Tensor]:
    """Collect per-`nn.Embedding` token frequency histograms from a calibration pass."""
    counts: Dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(path: str, v_sz: int):
        def _hook(_mod, inp, _out):
            if not inp or not isinstance(inp[0], torch.Tensor):
                return
            ids = inp[0].detach().reshape(-1).long()
            ids = ids[(ids >= 0) & (ids < v_sz)].cpu()
            if ids.numel() == 0:
                return
            bc = torch.bincount(ids, minlength=v_sz)
            if path not in counts:
                counts[path] = bc
            else:
                counts[path].add_(bc)

        return _hook

    for path, mod in model.named_modules():
        if isinstance(mod, nn.Embedding) and path:
            hooks.append(mod.register_forward_hook(_make_hook(path, int(mod.num_embeddings))))
    try:
        run_calib_fn(model)
    finally:
        for h in hooks:
            h.remove()
    return counts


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
    """Verify exported Graph IR bundle functions against PyTorch reference outputs."""
    kr = import_kiri_runtime()
    bp = Path(bundle_dir)
    graph_path = bp / "kiri_graph.json" if bp.is_dir() else bp
    report: Dict[str, Any] = {}
    with kr.Session.load(graph_path, device=device) as bs:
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


def _map_scale_format(scale_format: Optional[str]) -> Optional[str]:
    if not scale_format:
        return None
    sf = str(scale_format).strip().lower()
    if sf == "compact":
        return "uint8_row"
    if sf in ("fp16", "f16"):
        return "f16"
    return sf


def build_opt_pipeline(
    *,
    opt_level: str = "O3",
    passes: Optional[str] = None,
    precision: Optional[str] = None,
    embedding_precision: Optional[str] = None,
    hot_vocab_ratio: Optional[float] = None,
    hot_embedding_precision: Optional[str] = None,
    cold_embedding_precision: Optional[str] = None,
    auto_fp16: bool = False,
    low_rank_residual: Optional[int] = None,
    entropy_weight: Optional[float] = None,
    effort: str = "balanced",
    min_layer_size: Optional[int] = None,
    layer_rules: Optional[str] = None,
    embedding_rules: Optional[str] = None,
    scale_format: Optional[str] = None,
    protect: Optional[str] = None,
    group_size: Optional[int] = None,
    size_budget: Optional[Union[str, float, int]] = None,
    latency_budget: Optional[Union[str, float, int]] = None,
    no_shared_rotation: bool = False,
    no_error_compensation: bool = False,
    no_rotation: bool = False,
    has_calibration_data: bool = False,
    no_constant_folding: bool = False,
    fold_loops: bool = False,
    loop_min_similarity: Optional[float] = None,
    loop_cluster_size: Optional[int] = None,
    loop_max_distance: Optional[int] = None,
    keep_mlp_width: Optional[float] = None,
    merge_parallel_linears: bool = False,
    conv1x1_to_linear: bool = False,
    keep_conv_channels: Optional[float] = None,
    drop_redundant_blocks: Optional[float] = None,
    keep_block_ratio: Optional[float] = None,
    bypass_scope: Optional[str] = None,
    share_kv_stride: Optional[int] = None,
    lm_head_rank: Optional[int] = None,
    low_rank_weight_budget: Optional[float] = None,
    share_linear_basis: bool = False,
    shared_basis_rank_ratio: Optional[float] = None,
    dedup_scaled_weights: bool = False,
    specialize_decode: bool = False,
    generate_draft: bool = False,
    draft_keep_ratio: Optional[float] = None,
    draft_bypass_scope: Optional[str] = None,
    draft_kv_stride: Optional[int] = None,
    draft_lm_head_vocab: Optional[int] = None,
    draft_early_exit: Optional[int] = None,
    draft_keep_layers: Optional[str] = None,
    verify_max_tokens: Optional[int] = None,
    threads: int = 0,
) -> str:
    pipeline = passes or opt_level
    prefix: List[str] = []
    suffix: List[str] = []
    protect_opt = f";protect={protect}" if protect else ""
    eff_scale_quant = _map_scale_format(scale_format)
    has_quant_stage = bool(embedding_precision or precision or layer_rules)

    if conv1x1_to_linear or keep_conv_channels is not None:
        copts = [f"lower_pointwise={1 if conv1x1_to_linear else 0}"]
        if keep_conv_channels is not None:
            copts.append(f"budget={keep_conv_channels}")
        prefix.append(f"graph-conv1d-opt<{';'.join(copts)}{protect_opt}>")
    if drop_redundant_blocks is not None or keep_block_ratio is not None:
        bopts = []
        if drop_redundant_blocks is not None:
            bopts.append(f"max_ratio={drop_redundant_blocks}")
        if keep_block_ratio is not None:
            bopts.append(f"keep_ratio={keep_block_ratio}")
        if bypass_scope:
            bopts.append(f"scope={bypass_scope}")
        prefix.append(f"graph-block-bypass<{';'.join(bopts)}{protect_opt}>")
    if share_kv_stride is not None and int(share_kv_stride) >= 2:
        prefix.append(f"graph-kv-share<stride={int(share_kv_stride)}>")
        prefix.append("dce")
    if lm_head_rank is not None and int(lm_head_rank) > 0:
        prefix.append(f"graph-lm-head-opt<rank={int(lm_head_rank)}{protect_opt}>")
    if has_calibration_data and not no_constant_folding:
        prefix.append("graph-const-fold")
    if fold_loops or loop_min_similarity is not None or loop_cluster_size is not None or loop_max_distance is not None:
        lopts = ["align_gauge=1", "keep_own_norms=1", "centroid=1"]
        if loop_min_similarity is not None:
            lopts.append(f"min_cosine={loop_min_similarity}")
        if loop_cluster_size is not None:
            lopts.append(f"max_cluster_size={int(loop_cluster_size)}")
        if loop_max_distance is not None:
            lopts.append(f"max_distance={int(loop_max_distance)}")
        prefix.append(f"graph-loop-fold<{';'.join(lopts)}{protect_opt}>")
    if keep_mlp_width is not None:
        prefix.append(f"graph-width-carve<budget={keep_mlp_width}{protect_opt}>")
    if low_rank_weight_budget is not None:
        prefix.append(f"graph-low-rank<budget={low_rank_weight_budget}{protect_opt}>")
    if share_linear_basis or shared_basis_rank_ratio is not None:
        rr = shared_basis_rank_ratio if shared_basis_rank_ratio is not None else 0.5
        prefix.append(f"graph-shared-basis<rank_ratio={rr}{protect_opt}>")
    if has_quant_stage or merge_parallel_linears:
        prefix.extend(["dce", "identity-elim", "cse", "algebraic-simplify"])
    if merge_parallel_linears:
        fopts = ["force=1"]
        if layer_rules:
            fopts.append(f"rules={layer_rules}")
        prefix.append(f"horizontal-linear-fuse<{';'.join(fopts)}{protect_opt}>")
    if hot_vocab_ratio is not None or hot_embedding_precision or cold_embedding_precision:
        zopts = [
            f"hot_ratio={hot_vocab_ratio if hot_vocab_ratio is not None else 0.1}",
            f"hot_mode={hot_embedding_precision or 'fp16'}",
            f"cold_mode={cold_embedding_precision or '2bit'}",
        ]
        if group_size is not None:
            zopts.append(f"group_size={group_size}")
        if effort:
            zopts.append(f"effort={effort}")
        if no_rotation:
            zopts.append("use_fwht=0")
        prefix.append(f"graph-zipf-embed<{';'.join(zopts)}{protect_opt}>")
    elif embedding_precision or embedding_rules:
        eopts = [f"mode={embedding_precision or '2bit'}"]
        if group_size is not None:
            eopts.append(f"group_size={group_size}")
        if min_layer_size is not None:
            eopts.append(f"min_elements={min_layer_size}")
        if eff_scale_quant:
            eopts.append(f"scale_quant={eff_scale_quant}")
        if effort:
            eopts.append(f"effort={effort}")
        if embedding_rules:
            eopts.append(f"rules={embedding_rules}")
        if no_error_compensation:
            eopts.append("use_obq=0")
        if no_rotation:
            eopts.append("use_fwht=0")
        if threads and threads > 0:
            eopts.append(f"threads={int(threads)}")
        prefix.append(f"graph-quantize-embed<{';'.join(eopts)}{protect_opt}>")
    if precision or layer_rules:
        qopts = [f"mode={precision or '2bit'}"]
        if group_size is not None:
            qopts.append(f"group_size={group_size}")
        if low_rank_residual is not None:
            qopts.append(f"lrq_rank={low_rank_residual}")
        if entropy_weight is not None:
            qopts.append(f"ecvq_lambda={entropy_weight}")
        if effort:
            qopts.append(f"effort={effort}")
        if eff_scale_quant:
            qopts.append(f"scale_quant={eff_scale_quant}")
        if min_layer_size is not None:
            qopts.append(f"min_elements={min_layer_size}")
        if layer_rules:
            qopts.append(f"rules={layer_rules}")
        if no_shared_rotation:
            qopts.append("shared_fwht=0")
        if no_error_compensation:
            qopts.append("use_obq=0")
        if no_rotation:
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
    if auto_fp16:
        prefix.append(f"graph-mixed-precision<keep_io_f32=1{protect_opt}>")
    if dedup_scaled_weights:
        suffix.append("weight-dedup<dedup_scaled=1>")
        suffix.append("arena-plan")
    if specialize_decode:
        suffix.append("specialize-fn")
    if (
        generate_draft
        or draft_keep_ratio is not None
        or draft_lm_head_vocab is not None
        or draft_early_exit is not None
        or draft_keep_layers is not None
    ):
        dopts = [f"keep_ratio={draft_keep_ratio if draft_keep_ratio is not None else 0.5}"]
        if draft_bypass_scope:
            dopts.append(f"scope={draft_bypass_scope}")
        if draft_kv_stride is not None and int(draft_kv_stride) >= 2:
            dopts.append(f"kv_share_stride={int(draft_kv_stride)}")
        if draft_lm_head_vocab is not None and int(draft_lm_head_vocab) > 0:
            dopts.append(f"lm_head_vocab={int(draft_lm_head_vocab)}")
        if draft_early_exit is not None and int(draft_early_exit) > 0:
            dopts.append(f"early_exit_layers={int(draft_early_exit)}")
        if draft_keep_layers:
            dopts.append(f"keep_layers={draft_keep_layers}")
        if verify_max_tokens is not None and int(verify_max_tokens) >= 2:
            dopts.append(f"max_verify_tokens={int(verify_max_tokens)}")
        suffix.append(f"graph-gen-draft<{';'.join(dopts)}{protect_opt}>")
    parts = [*prefix, pipeline, *suffix]
    return ",".join(p for p in parts if p)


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


_CANON_TRELLIS_MODE = frozenset({"1bit", "1.5bit", "2bit", "2.5bit", "3bit"})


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
    if mode not in _CANON_E8_MODE:
        raise ValueError(f"Unsupported E8 quantization mode {mode!r}; expected one of {sorted(_CANON_E8_MODE)}")
    canon = _CANON_E8_MODE[mode]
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
    token_counts: Optional[Mapping[str, torch.Tensor]] = None,
    zipf_hot_k: int = 4096,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    min_in_features: int = 16,
    device: Optional[Union[str, torch.device]] = None,
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    sparse_outlier_frac: float = 0.0,
    lrq_rank: int = 0,
    lrq_bits: int = 8,
) -> Dict[str, int]:
    """Quantize `nn.Linear` and `nn.Embedding` modules in-place using glob rules.

    Supported modes:
      - `nn.Linear`: `1bit`, `1.5bit`, `2bit`, `2.5bit`, `3bit` (Col-Trellis default),
        `e8-1bit`..`e8-3bit` (explicit E8 lattice), `4bit`, `8bit`, `fp16`, `keep`.
      - `nn.Embedding`: `zipf_4_1`, `zipf_4_1.5`, `zipf_2.5_1`, `zipf_2.5_1.5`,
        `4bit`, `8bit`, `1bit`..`3bit` (E8), `fp16`, `keep`.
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
            if mode in _ZIPF_EMB_PRESETS:
                h_mode, c_mode = _ZIPF_EMB_PRESETS[mode]
                tc = token_counts.get(path) if token_counts else None
                z_emb = ZipfMixedEmbedding.from_embedding(
                    mod,
                    hot_k=zipf_hot_k,
                    hot_mode=h_mode,
                    cold_mode=c_mode,
                    token_counts=tc,
                    group_size=group_size,
                    fwht_block_size=fwht_block_size,
                    scale_quant=scale_quant,
                    salt_str=f"zipf_{path}",
                    device=dev,
                )
                set_module_by_path(model, path, z_emb)
            elif is_int_q:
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

        # nn.Linear — delegate to unified `_quantize_single_linear`
        in_f = int(mod.in_features)
        if in_f < min_in_features:
            counts["skipped"] += 1
            continue
        cov = grams.get(path) if grams else None
        has_gram = cov is not None and cov.shape[0] == in_f and torch.isfinite(cov).all()
        L_gram = cholesky_from_gram(cov.to(device="cpu", dtype=torch.float64), damping_alpha=1e-2) if has_gram else None
        q_mod = _quantize_single_linear(
            mod,
            path,
            mode,
            mod.weight.detach(),
            L_gram,
            cov if has_gram else None,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            ecvq_lambda=ecvq_lambda,
            trellis_L=trellis_L,
            trellis_codebook=trellis_codebook,
            trellis_tile_n=trellis_tile_n,
            sparse_outlier_frac=sparse_outlier_frac,
            dev=dev,
            lrq_rank=lrq_rank,
            lrq_bits=lrq_bits,
        )
        set_module_by_path(model, path, q_mod)
        counts["linear"] += 1

    return counts


@torch.no_grad()
def _clone_arg_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_arg_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_clone_arg_tree(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _clone_arg_tree(v) for k, v in obj.items()}
    return obj


def _extract_primary_tensor(obj: Any) -> Optional[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)) and obj and isinstance(obj[0], torch.Tensor):
        return obj[0]
    if isinstance(obj, dict):
        for k in ("hidden_states", "x", "inp"):
            if k in obj and isinstance(obj[k], torch.Tensor):
                return obj[k]
    return None


def _replace_primary_tensor(args: tuple, kwargs: dict, new_h: torch.Tensor) -> Tuple[tuple, dict]:
    if args and isinstance(args[0], torch.Tensor):
        return (new_h,) + tuple(args[1:]), dict(kwargs)
    for k in ("hidden_states", "x", "inp"):
        if k in kwargs and isinstance(kwargs[k], torch.Tensor):
            kw = dict(kwargs)
            kw[k] = new_h
            return tuple(args), kw
    return tuple(args), dict(kwargs)


def _quantize_single_linear(
    mod: nn.Linear,
    path: str,
    mode: str,
    w_target: torch.Tensor,
    L_gram: Optional[torch.Tensor],
    gram_raw: Optional[torch.Tensor],
    *,
    group_size: int,
    fwht_block_size: int,
    scale_quant: str,
    ecvq_lambda: float,
    trellis_L: int,
    trellis_codebook: str,
    trellis_tile_n: int,
    sparse_outlier_frac: float,
    dev: torch.device,
    lrq_rank: int = 0,
    lrq_bits: int = 8,
) -> nn.Module:
    in_f, out_f = int(mod.in_features), int(mod.out_features)
    if mode in ("4bit", "8bit", "w4", "w8", "w4_g64", "w4_g128"):
        bits = 8 if mode in ("8bit", "w8") else 4
        gs = 128 if mode == "w4_g128" else int(group_size)
        gs = gs if (in_f % gs == 0 and in_f >= gs) else in_f
        spec_q = QuantSpec(bits=bits, group_size=gs, symmetric=True, scale_bits=16, mse_scale_search=True)
        if L_gram is not None and L_gram.shape[0] == in_f and torch.isfinite(L_gram).all():
            res_q = reverse_cholesky_obq(
                w_target.to(device=dev, dtype=torch.float32),
                L_gram.to(device=dev, dtype=torch.float32),
                spec_q,
                gram_raw=gram_raw.to(device=dev, dtype=torch.float32) if gram_raw is not None else None,
                scale_refit_sweeps=2,
            )
        else:
            res_q = quantize_groupwise_rtn(w_target.to(device=dev, dtype=torch.float32), spec_q)
        return QuantizedLinear(
            in_f, out_f, spec_q, q_int=res_q.q_int, scales=res_q.scales, zeros=res_q.zeros, bias=mod.bias
        ).to(dev)
    if mode in _CANON_TRELLIS_MODE:
        from kiri.trellis_vq import TrellisVQLinear, make_trellis_spec

        t_mode = mode
        fbs = int(fwht_block_size)
        while fbs >= 8 and (in_f % fbs != 0):
            fbs //= 2
        use_fwht = (fbs >= 8) and (in_f % fbs == 0)
        spec_t = make_trellis_spec(
            t_mode,
            L=int(trellis_L),
            codebook_mode=str(trellis_codebook),
            group_size=int(group_size),
            scale_quant=str(scale_quant),
            use_fwht=use_fwht,
            fwht_block_size=fbs if use_fwht else 0,
            tile_n=int(trellis_tile_n),
            act_order=True,
            sparse_outlier_frac=float(sparse_outlier_frac),
        )
        if int(lrq_rank) > 0:
            from kiri.lrq import fit_lrq_linear

            cov_d = (
                gram_raw.to(device="cpu", dtype=torch.float64)
                if gram_raw is not None
                else torch.eye(in_f, dtype=torch.float64)
            )
            L_t = (
                L_gram.to(device="cpu", dtype=torch.float64)
                if L_gram is not None
                else cholesky_from_gram(cov_d, damping_alpha=1e-2)
            )
            t_mod, _, _ = fit_lrq_linear(
                w_target.to(device="cpu", dtype=torch.float64),
                cov_d,
                L_t,
                None,
                spec_t,
                int(lrq_rank),
                lrq_bits=int(lrq_bits),
                bias=mod.bias,
                group_size=int(group_size),
                scale_refit_sweeps=2,
            )
            return t_mod.to(dev)
        t_mod, _ = TrellisVQLinear.from_linear(
            mod,
            spec_t,
            weight_override=w_target.to(device=dev),
            L_gram=L_gram.to(device=dev, dtype=torch.float64) if L_gram is not None else None,
            gram_raw=gram_raw.to(device=dev, dtype=torch.float64) if gram_raw is not None else None,
            scale_refit_sweeps=2,
            rtn_guard=False,
            compute_weight_hat=False,
        )
        return t_mod
    spec = _make_e8_spec(
        mode,
        group_size=group_size,
        fwht_block_size=fwht_block_size,
        scale_quant=scale_quant,
        ecvq_lambda=ecvq_lambda,
        in_features=in_f,
        salt_str=path,
    )
    res = encode_seed_vq_block_obq(
        w_target.to(device=dev, dtype=torch.float32),
        spec,
        L_gram=L_gram.to(device=dev, dtype=torch.float32) if L_gram is not None else None,
        gram_raw=gram_raw.to(device=dev, dtype=torch.float32) if gram_raw is not None else None,
        scale_refit_sweeps=2,
    )
    return SeedVQLinear.from_encode_result(res, in_f, out_f, spec, bias=mod.bias).to(dev)


@torch.no_grad()
def quantize_blocks_asymmetric(
    model: nn.Module,
    blocks_attr: str,
    run_calib_fn: Callable[[nn.Module], Any],
    *,
    default: str = "1.5bit",
    rules: Optional[Mapping[str, str]] = None,
    damp_rel: float = 0.01,
    intra_block: bool = True,
    max_rows_per_step: int = 8192,
    group_size: int = 64,
    fwht_block_size: int = 128,
    scale_quant: str = "uint8_row",
    ecvq_lambda: float = 0.0,
    min_in_features: int = 16,
    trellis_L: int = 12,
    trellis_codebook: str = "ih4",
    trellis_tile_n: int = 256,
    sparse_outlier_frac: float = 0.0,
    lrq_rank: int = 0,
    lrq_bits: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, int]:
    """Generic Sequential Asymmetric (Error-Absorbing / GPTAQ-style) OBQ over a block stack.

    Captures exact per-block `(args, kwargs)` templates via a single teacher calibration pass
    (preserving per-layer attention masks, RoPE, etc.), then quantizes blocks `0..L-1` in
    lockstep `(X_teacher, X_student)` using closed-form `compute_asymmetric_target`.
    """
    from kiri.trellis_vq import compute_asymmetric_target

    dev = _infer_device(model, device)
    blocks = get_module_by_path(model, blocks_attr)
    n_blocks = len(blocks)
    if n_blocks == 0:
        return {"linear": 0, "skipped": 0}

    block_templates: List[List[Tuple[tuple, dict]]] = [[] for _ in range(n_blocks)]
    pre_hooks = []
    for i, blk in enumerate(blocks):
        def _make_pre(bi: int):
            def _pre(_mod, args, kwargs):
                block_templates[bi].append((_clone_arg_tree(args), _clone_arg_tree(kwargs)))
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
        raise RuntimeError(f"quantize_blocks_asymmetric: no calibration batches reached '{blocks_attr}.0'")

    student_h: List[Optional[torch.Tensor]] = [
        _extract_primary_tensor(a) if _extract_primary_tensor(a) is not None else _extract_primary_tensor(kw)
        for a, kw in block_templates[0]
    ]
    counts = {"linear": 0, "skipped": 0}

    def _subsample_2d(t: torch.Tensor) -> torch.Tensor:
        x = t.detach().reshape(-1, t.shape[-1]).to(dtype=torch.float64, device="cpu")
        if max_rows_per_step > 0 and x.shape[0] > max_rows_per_step:
            step = max(1, x.shape[0] // max_rows_per_step)
            x = x[::step]
        return x

    for bi in range(n_blocks):
        blk = blocks[bi]
        prefix = f"{blocks_attr}.{bi}"
        lin_map: Dict[str, nn.Linear] = {}
        for sub, m in list(blk.named_modules()):
            if isinstance(m, nn.Linear) and int(m.in_features) >= min_in_features:
                full = f"{prefix}.{sub}" if sub else prefix
                mode = _match_rule(full, default, rules).strip().lower()
                if mode in ("keep", "fp32", "fp16", "none", ""):
                    counts["skipped"] += 1
                    continue
                lin_map[sub] = m

        if not lin_map:
            next_h: List[Optional[torch.Tensor]] = []
            for b_idx in range(n_batches):
                args, kwargs = block_templates[bi][b_idx]
                if student_h[b_idx] is not None:
                    args, kwargs = _replace_primary_tensor(args, kwargs, student_h[b_idx])
                out = blk(*args, **kwargs)
                pt = _extract_primary_tensor(out)
                next_h.append(pt.detach().clone() if pt is not None else None)
            student_h = next_h
            continue

        # 1. Capture teacher inputs X_t and firing order / shared-input groups
        x_teacher: Dict[str, List[torch.Tensor]] = {sub: [] for sub in lin_map}
        firing_groups: List[List[str]] = []
        seen_order: Dict[int, List[str]] = {}
        t_hooks = []
        for sub, m in lin_map.items():
            def _make_th(s: str):
                def _th(_m, inp, _out):
                    if not inp or not isinstance(inp[0], torch.Tensor):
                        return
                    x_teacher[s].append(_subsample_2d(inp[0]))
                    if len(x_teacher[s]) == 1 and intra_block:
                        ptr = inp[0].data_ptr()
                        if ptr not in seen_order:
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
        finally:
            for h in t_hooks:
                h.remove()

        if not intra_block or not firing_groups:
            firing_groups = [list(lin_map.keys())]

        # 2. Quantize each group using lockstep (X_t, X_s) Asymmetric OBQ
        for grp_subs in firing_groups:
            active_subs = [s for s in grp_subs if x_teacher.get(s)]
            if not active_subs:
                continue
            x_student: Dict[str, List[torch.Tensor]] = {s: [] for s in active_subs}
            s_hooks = []
            for s in active_subs:
                mod_s = get_module_by_path(blk, s)
                def _make_sh(sn: str):
                    def _sh(_m, inp, _out):
                        if inp and isinstance(inp[0], torch.Tensor):
                            x_student[sn].append(_subsample_2d(inp[0]))
                    return _sh
                s_hooks.append(mod_s.register_forward_hook(_make_sh(s)))
            try:
                for b_idx in range(n_batches):
                    args, kwargs = block_templates[bi][b_idx]
                    if student_h[b_idx] is not None:
                        args, kwargs = _replace_primary_tensor(args, kwargs, student_h[b_idx])
                    blk(*args, **kwargs)
            finally:
                for h in s_hooks:
                    h.remove()

            for s in active_subs:
                mod_s = lin_map[s]
                full = f"{prefix}.{s}" if s else prefix
                mode = _match_rule(full, default, rules).strip().lower()
                xt_list = x_teacher[s]
                xs_list = x_student[s]
                if xs_list and len(xs_list) == len(xt_list):
                    xt = torch.cat(xt_list, dim=0)
                    xs = torch.cat(xs_list, dim=0)
                    if xt.shape[0] == xs.shape[0] and xt.shape[0] > 0:
                        n_tok = float(xs.shape[0])
                        g_hat = (xs.T @ xs) / n_tok
                        c_mat = (xt.T @ xs) / n_tok
                        w_star, L_hat = compute_asymmetric_target(
                            mod_s.weight.detach().to(device="cpu", dtype=torch.float64),
                            g_hat,
                            c_mat,
                            damp_rel=damp_rel,
                        )
                    else:
                        g_hat, L_hat = None, None
                        w_star = mod_s.weight.detach().to(device="cpu", dtype=torch.float64)
                else:
                    g_hat, L_hat = None, None
                    w_star = mod_s.weight.detach().to(device="cpu", dtype=torch.float64)

                q_mod = _quantize_single_linear(
                    mod_s,
                    full,
                    mode,
                    w_star,
                    L_hat,
                    g_hat,
                    group_size=group_size,
                    fwht_block_size=fwht_block_size,
                    scale_quant=scale_quant,
                    ecvq_lambda=ecvq_lambda,
                    trellis_L=trellis_L,
                    trellis_codebook=trellis_codebook,
                    trellis_tile_n=trellis_tile_n,
                    sparse_outlier_frac=sparse_outlier_frac,
                    dev=dev,
                    lrq_rank=lrq_rank,
                    lrq_bits=lrq_bits,
                )
                set_module_by_path(blk, s, q_mod)
                counts["linear"] += 1

        # 3. Propagate student hidden states through the fully-quantized block
        next_h = []
        for b_idx in range(n_batches):
            args, kwargs = block_templates[bi][b_idx]
            if student_h[b_idx] is not None:
                args, kwargs = _replace_primary_tensor(args, kwargs, student_h[b_idx])
            out = blk(*args, **kwargs)
            pt = _extract_primary_tensor(out)
            next_h.append(pt.detach().clone() if pt is not None else None)
        student_h = next_h
        block_templates[bi].clear()

    if was_training:
        model.train()
    return counts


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


def _is_trellis_linear(m: nn.Module) -> bool:
    return m.__class__.__name__ == "TrellisVQLinear"


def polish_model(
    module: nn.Module,
    step_loss_fn: Callable[[int], torch.Tensor],
    val_loss_fn: Callable[[], float],
    *,
    steps: int = 200,
    lr: float = 3e-4,
    scale_lr_mult: float = 4.0,
    lrq_lr_mult: float = 0.25,
    grad_accum: int = 4,
    eval_every: int = 40,
    max_trainable_param_elems: int = 120_000,
    lrq_learn_weights: bool = False,
    tag: str = "polish",
) -> Tuple[float, float]:
    """Validation-guarded Frozen-Code + LSQ scale + CrossResidual `alpha` + loop `beta` + tiny-param polish.

    Guaranteed monotonic: restores the exact best validation snapshot (never worse than init).
    Supports `QuantizedLinear`, `SeedVQLinear`, `TrellisVQLinear`, `SharedLoopBlock`,
    `SharedLoopSubBlock`, `DiagonalAdaptedLoopLinear`, and `QuantizedLowRankLinear`
    (set `lrq_learn_weights=True` to jointly QAT-STE polish low-rank `(U, V)` factors at
    `lr * lrq_lr_mult` and repack them into INT4/INT8).
    """
    if steps <= 0:
        return 0.0, 0.0

    for p in module.parameters():
        p.requires_grad_(False)
    enable_qat_ste(
        module,
        learn_scales=True,
        init_from_comp=True,
        learn_weights=False,
        lrq_learn_weights=lrq_learn_weights,
    )

    param_groups: List[Dict[str, Any]] = []
    trainable: List[nn.Parameter] = []
    seen = set()

    for _name, m in module.named_modules():
        cls_name = m.__class__.__name__
        if (
            isinstance(m, (nn.Embedding, QuantizedEmbedding, SeedVQEmbedding, ZipfMixedEmbedding))
            or cls_name == "CrossResidualEmbedding"
        ):
            if cls_name == "CrossResidualEmbedding" and isinstance(getattr(m, "alpha", None), nn.Parameter):
                a = m.alpha
                if id(a) not in seen:
                    a.requires_grad_(True)
                    param_groups.append({"params": [a], "lr": lr * 2.0})
                    trainable.append(a)
                    seen.add(id(a))
            continue

        if isinstance(m, (SeedVQLinear, SeedVQConv1d, QuantizedLinear, QuantizedConv1d)) or _is_trellis_linear(m):
            scale_attr = "_polish_scales" if (isinstance(m, (SeedVQLinear, SeedVQConv1d)) or _is_trellis_linear(m)) else "_qat_scales"
            sc = getattr(m, scale_attr, None)
            if isinstance(sc, nn.Parameter) and id(sc) not in seen:
                sc.requires_grad_(True)
                med = float(sc.detach().abs().median().clamp_min(1e-3).item())
                param_groups.append({"params": [sc], "lr": lr * scale_lr_mult * med})
                trainable.append(sc)
                seen.add(id(sc))
            # Respect `lrq_learn_weights=True` enabled by `enable_qat_ste` on LRQ low-rank factors
            qw = getattr(m, "_qat_w", None)
            if isinstance(qw, nn.Parameter) and qw.requires_grad and id(qw) not in seen:
                param_groups.append({"params": [qw], "lr": lr * lrq_lr_mult})
                trainable.append(qw)
                seen.add(id(qw))
            if getattr(m, "bias", None) is not None and isinstance(m.bias, nn.Parameter) and id(m.bias) not in seen:
                m.bias.requires_grad_(True)
                param_groups.append({"params": [m.bias], "lr": lr})
                trainable.append(m.bias)
                seen.add(id(m.bias))
        elif cls_name == "QuantizedLowRankLinear":
            attrs = (
                (("_qat_u", lrq_lr_mult), ("_qat_v", lrq_lr_mult), ("alpha", 2.0), ("extra_alphas", 2.0), ("bias", 1.0))
                if lrq_learn_weights
                else (("u_scale", scale_lr_mult), ("v_scale", scale_lr_mult), ("alpha", 2.0), ("extra_alphas", 2.0), ("bias", 1.0))
            )
            for attr, mult in attrs:
                p = getattr(m, attr, None)
                if isinstance(p, nn.Parameter) and id(p) not in seen:
                    p.requires_grad_(True)
                    param_groups.append({"params": [p], "lr": lr * mult})
                    trainable.append(p)
                    seen.add(id(p))
        elif cls_name == "DiagonalAdaptedLoopLinear":
            for attr, mult in (("s_in", 2.0), ("s_out", 2.0), ("extra_alphas", 2.0), ("bias", 1.0)):
                p = getattr(m, attr, None)
                if isinstance(p, nn.Parameter) and id(p) not in seen:
                    p.requires_grad_(True)
                    param_groups.append({"params": [p], "lr": lr * mult})
                    trainable.append(p)
                    seen.add(id(p))
        elif cls_name in ("SharedLoopBlock", "SharedLoopSubBlock"):
            for attr in ("beta_attn", "beta_mlp", "beta"):
                p = getattr(m, attr, None)
                if isinstance(p, nn.Parameter) and id(p) not in seen:
                    p.requires_grad_(True)
                    param_groups.append({"params": [p], "lr": lr * 2.0})
                    trainable.append(p)
                    seen.add(id(p))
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


def refine_trellis_codes(
    module: nn.Module,
    step_loss_fn: Callable[[int], torch.Tensor],
    val_loss_fn: Callable[[], float],
    *,
    grams: Optional[Mapping[str, torch.Tensor]] = None,
    rounds: int = 2,
    ste_steps: int = 20,
    scale_steps: int = 30,
    ste_lr: float = 2e-4,
    scale_lr: float = 3e-4,
    grad_accum: int = 2,
    eval_every: int = 15,
    max_trainable_param_elems: int = 120_000,
    tag: str = "trellis_refine",
) -> Tuple[float, float]:
    """PV-Tuning-style discrete code refinement for `TrellisVQLinear` layers.

    Each round alternates:
      1. Short continuous STE step on `TrellisVQLinear._ste_weight` (zero-jump init)
      2. Hessian-aware C++20 Viterbi re-projection onto valid Col-Trellis codes
      3. Frozen-code group-scale + tiny-param polish via `polish_model`
      4. Strict monotonic validation guard (keeps snapshot only if `val < best_val`)
    """
    trellis_mods = [(name, m) for name, m in module.named_modules() if _is_trellis_linear(m)]
    if not trellis_mods or rounds <= 0:
        return 0.0, 0.0

    def _snapshot() -> Dict[str, torch.Tensor]:
        snap: Dict[str, torch.Tensor] = {}
        for name, m in trellis_mods:
            for bname in ("codes_packed", "scales", "scale_row", "sp_row_ptr", "sp_col_idx", "sp_vals"):
                buf = m._buffers.get(bname)
                if buf is not None:
                    snap[f"{name}.{bname}"] = buf.detach().cpu().clone()
            if isinstance(getattr(m, "bias", None), nn.Parameter):
                snap[f"{name}.bias"] = m.bias.detach().cpu().clone()
        for pname, p in module.named_parameters():
            if p.is_floating_point() and p.numel() < max_trainable_param_elems:
                snap[f"__p__.{pname}"] = p.detach().cpu().clone()
        return snap

    def _restore(snap: Dict[str, torch.Tensor]) -> None:
        p_map = dict(module.named_parameters())
        with torch.no_grad():
            for name, m in trellis_mods:
                for bname in ("codes_packed", "scales", "scale_row", "sp_row_ptr", "sp_col_idx", "sp_vals"):
                    key = f"{name}.{bname}"
                    if key in snap and m._buffers.get(bname) is not None:
                        m._buffers[bname].copy_(snap[key].to(device=m._buffers[bname].device, dtype=m._buffers[bname].dtype))
                bk = f"{name}.bias"
                if bk in snap and isinstance(getattr(m, "bias", None), nn.Parameter):
                    m.bias.copy_(snap[bk].to(device=m.bias.device, dtype=m.bias.dtype))
                m.clear_cache()
            for key, val in snap.items():
                if key.startswith("__p__."):
                    pn = key[6:]
                    if pn in p_map:
                        p_map[pn].copy_(val.to(device=p_map[pn].device, dtype=p_map[pn].dtype))

    module.eval()
    with torch.no_grad():
        val_init = float(val_loss_fn())
    best_val = val_init
    best_snap = _snapshot()

    t0 = time.time()
    for r_idx in range(1, int(rounds) + 1):
        # Phase 1: short continuous STE step on full weights
        for p in module.parameters():
            p.requires_grad_(False)
        ste_params: List[nn.Parameter] = []
        for _name, m in trellis_mods:
            m.enter_ste_weight_mode()
            ste_params.append(m._ste_weight)

        opt = torch.optim.AdamW(ste_params, lr=ste_lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ste_steps), eta_min=ste_lr * 0.1)
        module.train()
        ste_loss_last = 0.0
        for step in range(1, int(ste_steps) + 1):
            opt.zero_grad(set_to_none=True)
            acc = 0.0
            for g_i in range(grad_accum):
                loss = step_loss_fn((r_idx * 1000 + step) * grad_accum + g_i)
                if not torch.isfinite(loss):
                    continue
                (loss / grad_accum).backward()
                acc += float(loss.item()) / grad_accum
            torch.nn.utils.clip_grad_norm_(ste_params, max_norm=1.0)
            opt.step()
            sched.step()
            ste_loss_last = acc

        # Phase 2: Hessian-aware Viterbi re-projection onto valid Col-Trellis codes
        module.eval()
        for name, m in trellis_mods:
            cov = grams.get(name) if grams else None
            if cov is not None and cov.shape[0] == m.in_features and torch.isfinite(cov).all():
                cov_d = cov.to(device="cpu", dtype=torch.float64)
                L_t = cholesky_from_gram(cov_d, damping_alpha=1e-2)
                m.exit_ste_weight_mode(reencode=True, L_gram=L_t, gram_raw=cov_d, scale_refit_sweeps=2)
            else:
                m.exit_ste_weight_mode(reencode=True, scale_refit_sweeps=2)

        # Phase 3: frozen-code scale + tiny-param polish
        if scale_steps > 0:
            polish_model(
                module,
                step_loss_fn,
                val_loss_fn,
                steps=scale_steps,
                lr=scale_lr,
                grad_accum=grad_accum,
                eval_every=max(1, min(eval_every, scale_steps)),
                max_trainable_param_elems=max_trainable_param_elems,
                tag=f"{tag}.r{r_idx}",
            )

        module.eval()
        with torch.no_grad():
            v_after = float(val_loss_fn())
        improved = v_after < best_val
        if improved:
            best_val = v_after
            best_snap = _snapshot()
            print(
                f"  [{tag}] round {r_idx}/{rounds} ste_loss={ste_loss_last:.5f} "
                f"val={v_after:.5f} (init={val_init:.5f} best={best_val:.5f}*) ({time.time()-t0:.1f}s)"
            )
        else:
            print(
                f"  [{tag}] round {r_idx}/{rounds} ste_loss={ste_loss_last:.5f} "
                f"val={v_after:.5f} (kept best={best_val:.5f}) ({time.time()-t0:.1f}s)"
            )
            _restore(best_snap)

    _restore(best_snap)
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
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
    """Declarative specification for one function inside a Graph IR bundle."""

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
        trellis_L: int = 12,
        trellis_codebook: str = "ih4",
        trellis_tile_n: int = 256,
        sparse_outlier_frac: float = 0.0,
        lrq_rank: int = 0,
        lrq_bits: int = 8,
        asymmetric_blocks: Optional[str] = None,
        asymmetric_damp: float = 0.01,
        zipf_hot_k: int = 4096,
        budget_bytes: Optional[int] = None,
        budget_bpw: Optional[float] = None,
        budget_like_mode: Optional[str] = None,
        rate_candidates: Sequence[str] = ("1bit", "1.5bit", "2bit", "2.5bit"),
        fisher_fn: Optional[Callable[[nn.Module], Iterable[Any]]] = None,
        fisher_mode: str = "kl_gn",
        fisher_probes: int = 4,
        allocation_mode: str = "analytical",
    ) -> "Recipe":
        counts: Dict[str, int] = {"linear": 0, "embedding": 0, "skipped": 0}
        wants_zipf = default.strip().lower() in _ZIPF_EMB_PRESETS or any(
            str(v).strip().lower() in _ZIPF_EMB_PRESETS for v in (rules or {}).values()
        )
        token_counts = collect_token_counts(self.model, calibrate) if (calibrate is not None and wants_zipf) else None
        eff_rules: Optional[Dict[str, str]] = dict(rules) if rules is not None else None
        grams_alloc: Optional[Dict[str, torch.Tensor]] = None
        alloc_summary: Optional[Dict[str, Any]] = None
        wants_alloc = any(x is not None for x in (budget_bytes, budget_bpw, budget_like_mode))
        if wants_alloc:
            grams_alloc = collect_grams(self.model, calibrate) if calibrate is not None else None
            fisher_alloc = (
                collect_output_fisher(self.model, fisher_fn, mode=fisher_mode, num_probes=fisher_probes)
                if fisher_fn is not None
                else None
            )
            alloc_report = allocate_trellis_rates(
                self.model,
                budget_bytes=budget_bytes,
                budget_bpw=budget_bpw,
                budget_like_mode=budget_like_mode,
                candidates=rate_candidates,
                grams=grams_alloc,
                output_fisher=fisher_alloc,
                fixed_rules=rules,
                distortion_mode=allocation_mode,
                damp_rel=asymmetric_damp,
                group_size=group_size,
                fwht_block_size=fwht_block_size,
                scale_quant=scale_quant,
                min_in_features=min_in_features,
                trellis_L=trellis_L,
                trellis_codebook=trellis_codebook,
                trellis_tile_n=trellis_tile_n,
                sparse_outlier_frac=sparse_outlier_frac,
            )
            eff_rules = {**(rules or {}), **alloc_report.rules}
            alloc_summary = {
                "total_bytes": alloc_report.total_bytes,
                "budget_bytes": alloc_report.budget_bytes,
                "avg_bpw": round(alloc_report.avg_bpw, 4),
                "rate_histogram": dict(alloc_report.rate_histogram),
                "predicted_distortion_ratio": (
                    round(alloc_report.predicted_distortion_ratio, 6)
                    if alloc_report.predicted_distortion_ratio is not None
                    else None
                ),
            }
        if asymmetric_blocks is not None and calibrate is not None:
            ac = quantize_blocks_asymmetric(
                self.model,
                asymmetric_blocks,
                calibrate,
                default=default,
                rules=eff_rules,
                damp_rel=asymmetric_damp,
                group_size=group_size,
                fwht_block_size=fwht_block_size,
                scale_quant=scale_quant,
                ecvq_lambda=ecvq_lambda,
                min_in_features=min_in_features,
                trellis_L=trellis_L,
                trellis_codebook=trellis_codebook,
                trellis_tile_n=trellis_tile_n,
                sparse_outlier_frac=sparse_outlier_frac,
                lrq_rank=lrq_rank,
                lrq_bits=lrq_bits,
                device=self.device,
            )
            counts["linear"] += ac.get("linear", 0)
            counts["skipped"] += ac.get("skipped", 0)
            grams = collect_grams(self.model, calibrate)
        elif grams_alloc is not None:
            grams = grams_alloc
        else:
            grams = collect_grams(self.model, calibrate) if calibrate is not None else None
        rem_counts = quantize_model(
            self.model,
            default=default,
            rules=eff_rules,
            grams=grams,
            token_counts=token_counts,
            zipf_hot_k=zipf_hot_k,
            group_size=group_size,
            fwht_block_size=fwht_block_size,
            scale_quant=scale_quant,
            ecvq_lambda=ecvq_lambda,
            min_in_features=min_in_features,
            device=self.device,
            trellis_L=trellis_L,
            trellis_codebook=trellis_codebook,
            trellis_tile_n=trellis_tile_n,
            sparse_outlier_frac=sparse_outlier_frac,
            lrq_rank=lrq_rank,
            lrq_bits=lrq_bits,
        )
        for k in counts:
            counts[k] += rem_counts.get(k, 0)
        entry: Dict[str, Any] = {
            "step": "quantize",
            "default": default,
            "scale_quant": scale_quant,
            "counts": counts,
        }
        if alloc_summary is not None:
            entry["allocation"] = alloc_summary
        self.history.append(entry)
        return self

    def refine_trellis(
        self,
        loss_fn: Callable[[int], torch.Tensor],
        val_fn: Callable[[], float],
        *,
        module: Optional[nn.Module] = None,
        calibrate: Optional[Callable[[nn.Module], Any]] = None,
        rounds: int = 2,
        ste_steps: int = 20,
        scale_steps: int = 30,
        ste_lr: float = 2e-4,
        scale_lr: float = 3e-4,
        grad_accum: int = 2,
        eval_every: int = 15,
        tag: str = "trellis_refine",
    ) -> "Recipe":
        target_mod = module if module is not None else self.model
        grams = collect_grams(target_mod, calibrate) if calibrate is not None else None
        v_init, v_best = refine_trellis_codes(
            target_mod,
            loss_fn,
            val_fn,
            grams=grams,
            rounds=rounds,
            ste_steps=ste_steps,
            scale_steps=scale_steps,
            ste_lr=ste_lr,
            scale_lr=scale_lr,
            grad_accum=grad_accum,
            eval_every=eval_every,
            tag=tag,
        )
        self.history.append({"step": "refine_trellis", "tag": tag, "val_init": round(v_init, 6), "val_best": round(v_best, 6)})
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

    def fold_loops(
        self,
        blocks_attr: str,
        *,
        calibrate: Callable[[nn.Module], Any],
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
    ) -> "Recipe":
        """Automatically detect isomorphic full-block and sub-block (e.g. `.mlp`) repetitions,
        align internal symmetries losslessly, solve Fisher-guided hybrid RD allocation, and
        apply lockstep sequential asymmetric OBQ over `blocks_attr`.
        """
        report = fold_blocks_hybrid(
            self.model,
            blocks_attr,
            calibrate,
            budget_bytes=budget_bytes,
            budget_bpw=budget_bpw,
            budget_like_mode=budget_like_mode,
            block_indices=block_indices,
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
            joint_centroid=joint_centroid,
            centroid_max_follower_weight=centroid_max_follower_weight,
            candidates=candidates,
            mode_by_layer=mode_by_layer,
            loop_anchors=loop_anchors,
            subblock_anchors=subblock_anchors,
            secondary_anchors=secondary_anchors,
            align_gauge=align_gauge,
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
        self.history.append(
            {
                "step": "fold_loops",
                "blocks_attr": blocks_attr,
                "full_rank_only": full_rank_only,
                "allow_subblock_loops": allow_subblock_loops,
                "max_cluster_size": max_cluster_size,
                "allow_non_adjacent": allow_non_adjacent,
                "multi_base": multi_base,
                "data_driven_align": data_driven_align,
                "quantized_base_rd": quantized_base_rd,
                "vector_beta": vector_beta,
                "joint_centroid": joint_centroid,
                "joint_centroid_bases": list(report.joint_centroid_bases),
                "total_bytes": report.total_bytes,
                "budget_bytes": report.budget_bytes,
                "avg_bpw": report.avg_bpw,
                "mode_histogram": dict(report.mode_histogram),
                "loop_anchors": dict(report.loop_anchors),
                "subblock_anchors": {k: list(v) for k, v in report.subblock_anchors.items()},
                "secondary_anchors": dict(report.secondary_anchors),
            }
        )
        return self

    def smooth_mlp_gauge(
        self,
        calibrate: Callable[[nn.Module], Any],
        *,
        alpha: float = 0.5,
        blocks_attr: Optional[str] = None,
        block_indices: Optional[Sequence[int]] = None,
        group_size: int = 64,
        clamp_range: Tuple[float, float] = (0.125, 8.0),
    ) -> "Recipe":
        """Lossless SwiGLU/GeGLU `up_proj <-> down_proj` gauge smoothing to absorb massive activations."""
        rep = smooth_swiglu_gauge(
            self.model,
            calibrate,
            alpha=alpha,
            blocks_attr=blocks_attr,
            block_indices=block_indices,
            group_size=group_size,
            clamp_range=clamp_range,
        )
        self.history.append(
            {
                "step": "smooth_mlp_gauge",
                "num_layers": rep.num_layers,
                "alpha": rep.alpha,
                "spike_ratio_before": rep.spike_ratio_before,
                "spike_ratio_after": rep.spike_ratio_after,
            }
        )
        return self

    def absorb_rms_norms(
        self,
        *,
        blocks_attr: Optional[str] = None,
        block_indices: Optional[Sequence[int]] = None,
    ) -> "Recipe":
        """Losslessly absorb RMSNorm weights into downstream Q/K/V and Gate/Up projections."""
        from kiri.intra_fold import absorb_rms_norms

        rep = absorb_rms_norms(self.model, blocks_attr=blocks_attr, block_indices=block_indices)
        self.history.append(
            {
                "step": "absorb_rms_norms",
                "num_norms_absorbed": rep.num_norms_absorbed,
                "num_linears_updated": rep.num_linears_updated,
            }
        )
        return self

    def factorize_lm_head(
        self,
        calibrate: Optional[Callable[[nn.Module], Any]] = None,
        *,
        rank: Optional[int] = None,
        rank_ratio: float = 0.5,
        align_multiple: int = 32,
        attr_name: str = "lm_head",
        damp_rel: float = 1e-2,
    ) -> "Recipe":
        """C++23 Gram-weighted SVD low-rank bottleneck factorization for large-vocab `lm_head`."""
        from kiri.intra_fold import factorize_lm_head

        rep = factorize_lm_head(
            self.model,
            calibrate,
            rank=rank,
            rank_ratio=rank_ratio,
            align_multiple=align_multiple,
            attr_name=attr_name,
            damp_rel=damp_rel,
        )
        self.history.append(
            {
                "step": "factorize_lm_head",
                "vocab_size": rep.vocab_size,
                "in_features": rep.in_features,
                "bottleneck_rank": rep.bottleneck_rank,
                "param_reduction_pct": rep.param_reduction_pct,
            }
        )
        return self

    def fold_kv_heads(
        self,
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
    ) -> "Recipe":
        """Zero-distillation intra-layer GQA/MHA KV head merging (cuts KV cache & K/V weights)."""
        rep = fold_kv_heads(
            self.model,
            calibrate,
            keep_kv_heads=keep_kv_heads,
            blocks_attr=blocks_attr,
            block_indices=block_indices,
            k_weight=k_weight,
            v_weight=v_weight,
            align_v_procrustes=align_v_procrustes,
            refit_o_proj=refit_o_proj,
            damp_rel=damp_rel,
        )
        self.history.append(
            {
                "step": "fold_kv_heads",
                "num_layers_folded": rep.num_layers_folded,
                "orig_kv_heads": rep.orig_kv_heads,
                "new_kv_heads": rep.new_kv_heads,
                "kv_cache_reduction_pct": rep.kv_cache_reduction_pct,
                "mean_pair_similarity": rep.mean_pair_similarity,
            }
        )
        return self

    def fold_mlp_neurons(
        self,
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
    ) -> "Recipe":
        """Zero-distillation intra-layer SwiGLU/GeGLU neuron folding + anchored ridge `down_proj` refit."""
        rep = fold_mlp_neurons(
            self.model,
            calibrate,
            keep_ratio=keep_ratio,
            align_multiple=align_multiple,
            blocks_attr=blocks_attr,
            block_indices=block_indices,
            merge_similar=merge_similar,
            merge_min_cosine=merge_min_cosine,
            refit_down_proj=refit_down_proj,
            damp_rel=damp_rel,
        )
        self.history.append(
            {
                "step": "fold_mlp_neurons",
                "num_layers_folded": rep.num_layers_folded,
                "orig_width": rep.orig_width,
                "new_width": rep.new_width,
                "width_reduction_pct": rep.width_reduction_pct,
                "neurons_merged_avg": rep.neurons_merged_avg,
            }
        )
        return self

    def factorize_mlp_inputs(
        self,
        calibrate: Callable[[nn.Module], Any],
        *,
        rank: Optional[int] = None,
        rank_ratio: float = 0.65,
        align_multiple: int = 32,
        blocks_attr: Optional[str] = None,
        block_indices: Optional[Sequence[int]] = None,
        activation: str = "silu",
        damp_rel: float = 1e-2,
    ) -> "Recipe":
        """Zero-distillation Gram-weighted joint `[W_gate; W_up]` SVD bottleneck factorization."""
        rep = factorize_joint_gated_mlp(
            self.model,
            calibrate,
            rank=rank,
            rank_ratio=rank_ratio,
            align_multiple=align_multiple,
            blocks_attr=blocks_attr,
            block_indices=block_indices,
            activation=activation,
            damp_rel=damp_rel,
        )
        self.history.append(
            {
                "step": "factorize_mlp_inputs",
                "num_layers_factorized": rep.num_layers_factorized,
                "in_features": rep.in_features,
                "bottleneck_rank": rep.bottleneck_rank,
                "param_reduction_pct": rep.param_reduction_pct,
            }
        )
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
        lrq_lr_mult: float = 0.25,
        lrq_learn_weights: bool = False,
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
            lrq_lr_mult=lrq_lr_mult,
            lrq_learn_weights=lrq_learn_weights,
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

    def list_profiles(self) -> List[str]:
        return sorted(self.profiles.keys())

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
        """Optional PyTorch-side optimization hook (override in subclasses using `kiri.Recipe`)."""
        _ = profile, polish, device, out_dir, overrides, kwargs
        return model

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
        embedding_precision: Optional[str] = None,
        hot_vocab_ratio: Optional[float] = None,
        hot_embedding_precision: Optional[str] = None,
        cold_embedding_precision: Optional[str] = None,
        auto_fp16: bool = False,
        merge_parallel_linears: bool = False,
        size_budget: Optional[Union[str, float, int]] = None,
        latency_budget: Optional[Union[str, float, int]] = None,
        entropy_weight: Optional[float] = None,
        effort: str = "balanced",
        min_layer_size: Optional[int] = None,
        scale_format: Optional[str] = None,
        low_rank_residual: Optional[int] = None,
        layer_rules: Optional[str] = None,
        embedding_rules: Optional[str] = None,
        protect: Optional[str] = None,
        group_size: Optional[int] = None,
        no_shared_rotation: bool = False,
        no_error_compensation: bool = False,
        no_rotation: bool = False,
        fold_loops: bool = False,
        loop_min_similarity: Optional[float] = None,
        loop_cluster_size: Optional[int] = None,
        loop_max_distance: Optional[int] = None,
        drop_redundant_blocks: Optional[float] = None,
        keep_block_ratio: Optional[float] = None,
        bypass_scope: Optional[str] = None,
        share_kv_stride: Optional[int] = None,
        lm_head_rank: Optional[int] = None,
        low_rank_weight_budget: Optional[float] = None,
        share_linear_basis: bool = False,
        shared_basis_rank_ratio: Optional[float] = None,
        dedup_scaled_weights: bool = False,
        specialize_decode: bool = False,
        generate_draft: bool = False,
        draft_keep_ratio: Optional[float] = None,
        draft_bypass_scope: Optional[str] = None,
        draft_kv_stride: Optional[int] = None,
        draft_lm_head_vocab: Optional[int] = None,
        draft_early_exit: Optional[int] = None,
        draft_keep_layers: Optional[str] = None,
        verify_max_tokens: Optional[int] = None,
        keep_mlp_width: Optional[float] = None,
        conv1x1_to_linear: bool = False,
        keep_conv_channels: Optional[float] = None,
        no_constant_folding: bool = False,
        threads: int = 0,
        calibration_data: Optional[Union[str, Path]] = None,
        collect_calibration: bool = False,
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
        want_pytorch_opt = bool(polish) or bool(overrides) or (
            profile is not None and has_custom_opt and profile in self.profiles
        )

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

        eff_calib = Path(calibration_data) if calibration_data else None
        if eff_calib is None and collect_calibration:
            batches = self.calib_batches(model, **ek)
            if batches:
                eff_calib = out_path / "pgo.safetensors"
                target_mod = model[0] if isinstance(model, tuple) else model
                collect_graph_pgo(target_mod, batches, eff_calib, forward_fn=self.calib_forward)

        explicit_c_opt = any([
            passes is not None,
            precision is not None,
            embedding_precision is not None,
            bool(auto_fp16),
            bool(merge_parallel_linears),
            bool(fold_loops),
            loop_min_similarity is not None,
            loop_cluster_size is not None,
            loop_max_distance is not None,
            size_budget is not None,
            latency_budget is not None,
            layer_rules is not None,
            embedding_rules is not None,
            keep_mlp_width is not None,
            bool(conv1x1_to_linear),
            keep_conv_channels is not None,
            drop_redundant_blocks is not None,
            keep_block_ratio is not None,
            share_kv_stride is not None,
            lm_head_rank is not None,
            hot_vocab_ratio is not None,
            hot_embedding_precision is not None,
            cold_embedding_precision is not None,
            low_rank_weight_budget is not None,
            bool(share_linear_basis),
            shared_basis_rank_ratio is not None,
            bool(dedup_scaled_weights),
            bool(specialize_decode),
            bool(generate_draft),
            draft_keep_ratio is not None,
            draft_lm_head_vocab is not None,
            draft_early_exit is not None,
            draft_keep_layers is not None,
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
                    embedding_precision=embedding_precision if embedding_precision is not None else prof_opts.get("embedding_precision", prof_opts.get("embed_precision")),
                    hot_vocab_ratio=hot_vocab_ratio if hot_vocab_ratio is not None else prof_opts.get("hot_vocab_ratio"),
                    hot_embedding_precision=hot_embedding_precision if hot_embedding_precision is not None else prof_opts.get("hot_embedding_precision"),
                    cold_embedding_precision=cold_embedding_precision if cold_embedding_precision is not None else prof_opts.get("cold_embedding_precision"),
                    auto_fp16=bool(auto_fp16 or prof_opts.get("auto_fp16", prof_opts.get("fp16", False))),
                    low_rank_residual=low_rank_residual if low_rank_residual is not None else prof_opts.get("low_rank_residual", prof_opts.get("residual_rank")),
                    entropy_weight=entropy_weight if entropy_weight is not None else prof_opts.get("entropy_weight"),
                    effort=effort if effort != "balanced" else prof_opts.get("effort", prof_opts.get("quant_effort", "balanced")),
                    min_layer_size=min_layer_size if min_layer_size is not None else prof_opts.get("min_layer_size", prof_opts.get("min_quant_params")),
                    scale_format=scale_format if scale_format is not None else prof_opts.get("scale_format", prof_opts.get("scale_quant")),
                    layer_rules=layer_rules if layer_rules is not None else prof_opts.get("layer_rules"),
                    embedding_rules=embedding_rules if embedding_rules is not None else prof_opts.get("embedding_rules", prof_opts.get("embed_rules")),
                    protect=protect if protect is not None else prof_opts.get("protect"),
                    group_size=group_size if group_size is not None else prof_opts.get("group_size"),
                    size_budget=size_budget if size_budget is not None else prof_opts.get("size_budget"),
                    latency_budget=latency_budget if latency_budget is not None else prof_opts.get("latency_budget"),
                    no_shared_rotation=no_shared_rotation,
                    no_error_compensation=no_error_compensation,
                    no_rotation=no_rotation,
                    has_calibration_data=(eff_calib is not None),
                    no_constant_folding=no_constant_folding,
                    fold_loops=bool(fold_loops or prof_opts.get("fold_loops", False)),
                    loop_min_similarity=loop_min_similarity if loop_min_similarity is not None else prof_opts.get("loop_min_similarity"),
                    loop_cluster_size=loop_cluster_size if loop_cluster_size is not None else prof_opts.get("loop_cluster_size"),
                    loop_max_distance=loop_max_distance if loop_max_distance is not None else prof_opts.get("loop_max_distance"),
                    keep_mlp_width=keep_mlp_width,
                    merge_parallel_linears=bool(merge_parallel_linears or prof_opts.get("merge_parallel_linears", prof_opts.get("fuse_siblings", False))),
                    conv1x1_to_linear=conv1x1_to_linear,
                    keep_conv_channels=keep_conv_channels,
                    drop_redundant_blocks=drop_redundant_blocks,
                    keep_block_ratio=keep_block_ratio,
                    bypass_scope=bypass_scope,
                    share_kv_stride=share_kv_stride,
                    lm_head_rank=lm_head_rank,
                    low_rank_weight_budget=low_rank_weight_budget if low_rank_weight_budget is not None else prof_opts.get("low_rank_weight_budget"),
                    share_linear_basis=bool(share_linear_basis or prof_opts.get("share_linear_basis", False)),
                    shared_basis_rank_ratio=shared_basis_rank_ratio if shared_basis_rank_ratio is not None else prof_opts.get("shared_basis_rank_ratio"),
                    dedup_scaled_weights=bool(dedup_scaled_weights or prof_opts.get("dedup_scaled_weights", False)),
                    specialize_decode=bool(specialize_decode or prof_opts.get("specialize_decode", False)),
                    generate_draft=generate_draft,
                    draft_keep_ratio=draft_keep_ratio,
                    draft_bypass_scope=draft_bypass_scope,
                    draft_kv_stride=draft_kv_stride,
                    draft_lm_head_vocab=draft_lm_head_vocab,
                    draft_early_exit=draft_early_exit,
                    draft_keep_layers=draft_keep_layers,
                    verify_max_tokens=verify_max_tokens,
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
    raise ValueError(f"No `ModelAdapter` found in {path}")


def build_model(adapter_ref: Union[str, Path, ModelAdapter], ckpt_or_model: Any, out_dir: Union[str, Path], **kwargs: Any) -> Dict[str, Any]:
    return get_adapter(adapter_ref).build(ckpt_or_model, out_dir, **kwargs)
