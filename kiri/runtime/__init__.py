"""KIRI Lightweight Inference & Deployment Runtime (`kiri.runtime`).

Delegates all inference layers, unified Graph IR `Session`,
Graph IR exporter (`export_kiri_bundle`), cartridge vault, and
fused kernel dispatch directly to `kiri_runtime` as the single source of truth.
Keeps `cast_unquantized_fp16(...)` and external edge exporters (`export_onnx`,
`export_coreml`, `bench_edge`).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from kiri_runtime import (
    AffineBypassFFN,
    BlockContract,
    CompactEmbedding,
    CompactLMHead,
    ConstantBranchModule,
    DeadBranchStub,
    FactorizedConv1d,
    FactorizedConv2d,
    FactorizedLinear,
    ISTFT,
    KVCacheUpdate,
    LICMCachedLinear,
    LRQConv1d,
    LRQLinear,
    LengthRegulate,
    QuantSpec,
    QuantizedConv1d,
    QuantizedEmbedding,
    QuantizedLinear,
    RelShift,
    ResidualBypassBlock,
    RoPE,
    SEED_VQ_PRESETS,
    STFT,
    Session,
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    SharedBasisLinear,
    SharedBasisTable,
    SubBlockBypass,
    VocabRemapWrapper,
    clear_shared_basis_cache,
    clear_vq_caches,
    export_kiri_bundle,
    fused_kernels_enabled,
    kernel_status,
    materialize_vq_caches,
    merge_e8_2p0_nested,
    plan_static_arena,
    reset_shared_basis_cache_stats,
    set_fused_kernels,
    set_shared_basis_cache,
    set_vq_runtime_mode,
    shared_basis_cache_enabled,
    shared_basis_cache_stats,
    shared_basis_scope,
    split_e8_2p0_nested,
)

from kiri.export import ExportReport, bench_edge, export_coreml, export_onnx


def cast_unquantized_fp16(
    model: nn.Module,
    *,
    exclude_prefixes: Sequence[str] = (),
) -> nn.Module:
    """Cast remaining FP32 parameters to FP16 while leaving quantized buffers and excluded modules intact."""
    prefixes = tuple(exclude_prefixes)
    for mod_name, mod in model.named_modules():
        if prefixes and any(mod_name == p or mod_name.startswith(p + ".") for p in prefixes):
            continue
        if isinstance(mod, QuantizedEmbedding) and getattr(mod, "output_dtype", None) == torch.float32:
            mod.output_dtype = torch.float16
        for _pname, p in list(mod.named_parameters(recurse=False)):
            if p is not None and p.is_floating_point() and p.dtype == torch.float32:
                p.data = p.data.to(torch.float16)
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            for bname in ("running_mean", "running_var"):
                buf = getattr(mod, bname, None)
                if isinstance(buf, torch.Tensor) and buf.is_floating_point() and buf.dtype == torch.float32:
                    buf.data = buf.data.to(torch.float16)
    return model


__all__ = [
    "cast_unquantized_fp16",
    "Session",
    "export_kiri_bundle",
    "plan_static_arena",
    "SeedVQLinear",
    "SeedVQConv1d",
    "SeedVQSpec",
    "SEED_VQ_PRESETS",
    "QuantSpec",
    "QuantizedLinear",
    "QuantizedConv1d",
    "QuantizedEmbedding",
    "LRQLinear",
    "LRQConv1d",
    "FactorizedLinear",
    "FactorizedConv1d",
    "FactorizedConv2d",
    "CompactEmbedding",
    "CompactLMHead",
    "VocabRemapWrapper",
    "ConstantBranchModule",
    "DeadBranchStub",
    "BlockContract",
    "ResidualBypassBlock",
    "SubBlockBypass",
    "RoPE",
    "RelShift",
    "STFT",
    "ISTFT",
    "LengthRegulate",
    "KVCacheUpdate",
    "AffineBypassFFN",
    "SharedBasisTable",
    "SharedBasisLinear",
    "LICMCachedLinear",
    "shared_basis_scope",
    "shared_basis_cache_enabled",
    "set_shared_basis_cache",
    "clear_shared_basis_cache",
    "shared_basis_cache_stats",
    "reset_shared_basis_cache_stats",
    "split_e8_2p0_nested",
    "merge_e8_2p0_nested",
    "set_fused_kernels",
    "fused_kernels_enabled",
    "kernel_status",
    "set_vq_runtime_mode",
    "materialize_vq_caches",
    "clear_vq_caches",
    "ExportReport",
    "export_onnx",
    "export_coreml",
    "bench_edge",
]
