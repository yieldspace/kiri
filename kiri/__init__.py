"""KIRI v0.7 — C++23 Graph IR Optimizer (`kiri.optimizer`) & Fused Runtime (`kiri.runtime`).

Top-level attributes are loaded lazily (PEP 562) so production code doing
`from kiri.runtime import load` NEVER imports offline optimizer modules.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

__version__ = "0.8.0"

_LAZY_SUBMODULES = frozenset({"runtime", "optimizer", "kernels"})

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Standalone Public SDK (`kiri.kit`)
    "Recipe": ("kiri.kit", "Recipe"),
    "SeedVQEmbedding": ("kiri.kit", "SeedVQEmbedding"),
    "ZipfMixedEmbedding": ("kiri.kit", "ZipfMixedEmbedding"),
    "GraphFn": ("kiri.kit", "GraphFn"),
    "GraphFunction": ("kiri.kit", "GraphFunction"),
    "ModelAdapter": ("kiri.kit", "ModelAdapter"),
    "register_adapter": ("kiri.kit", "register_adapter"),
    "TraceableRMSNorm": ("kiri.kit", "TraceableRMSNorm"),
    "ConstTensor": ("kiri.kit", "ConstTensor"),
    "prepare_for_export": ("kiri.kit", "prepare_for_export"),
    "verify_bundle_functions": ("kiri.kit", "verify_bundle_functions"),
    "build_opt_pipeline": ("kiri.kit", "build_opt_pipeline"),
    "collect_grams": ("kiri.kit", "collect_grams"),
    "collect_token_counts": ("kiri.kit", "collect_token_counts"),
    "quantize_model": ("kiri.kit", "quantize_model"),
    "quantize_blocks_asymmetric": ("kiri.kit", "quantize_blocks_asymmetric"),
    "apply_cross_residual": ("kiri.kit", "apply_cross_residual"),
    "polish_model": ("kiri.kit", "polish_model"),
    "refine_trellis_codes": ("kiri.kit", "refine_trellis_codes"),
    "hf_mr_stft_loss": ("kiri.kit", "hf_mr_stft_loss"),
    "compute_jacobian_metric": ("kiri.kit", "compute_jacobian_metric"),
    "spectral_band_report": ("kiri.kit", "spectral_band_report"),
    "physical_size_breakdown": ("kiri.kit", "physical_size_breakdown"),
    # KIRI-Trellis v1 (Output-Axis Bitshift-Trellis)
    "TrellisVQSpec": ("kiri.trellis_vq", "TrellisVQSpec"),
    "TrellisVQLinear": ("kiri.trellis_vq", "TrellisVQLinear"),
    "make_trellis_spec": ("kiri.trellis_vq", "make_trellis_spec"),
    "encode_trellis_vq_obq": ("kiri.trellis_vq", "encode_trellis_vq_obq"),
    "compute_asymmetric_target": ("kiri.trellis_vq", "compute_asymmetric_target"),
    "TrellisAllocationReport": ("kiri.rate_alloc", "TrellisAllocationReport"),
    "allocate_trellis_rates": ("kiri.rate_alloc", "allocate_trellis_rates"),
    "collect_output_fisher": ("kiri.rate_alloc", "collect_output_fisher"),
    "linear_mode_bytes": ("kiri.rate_alloc", "linear_mode_bytes"),
    # C++23 Optimizer & Frontend API
    "KiriOptimizer": ("kiri.optimizer", "KiriOptimizer"),
    "collect_graph_pgo": ("kiri.optimizer", "collect_graph_pgo"),
    "compile_torch_model": ("kiri.optimizer", "compile_torch_model"),
    "optimize_exported_bundle": ("kiri.optimizer", "optimize_exported_bundle"),
    "profile_to_graph_dsl": ("kiri.optimizer", "profile_to_graph_dsl"),
    "Optimizer": ("kiri.optimizer", "Optimizer"),
    "OptimizationResult": ("kiri.optimizer", "OptimizationResult"),
    "ArtifactSummary": ("kiri.optimizer", "ArtifactSummary"),
    "Profile": ("kiri.optimizer", "Profile"),
    "Quant": ("kiri.optimizer", "Quant"),
    "Rule": ("kiri.optimizer", "Rule"),
    "SubBlock": ("kiri.optimizer", "SubBlock"),
    "Depth": ("kiri.optimizer", "Depth"),
    "Polish": ("kiri.optimizer", "Polish"),
    "auto_block_size": ("kiri.optimizer", "auto_block_size"),
    "polish_frozen_codes": ("kiri.optimizer", "polish_frozen_codes"),
    "run": ("kiri.optimizer", "run"),
    # Runtime & Checkpoint API
    "load": ("kiri.runtime", "load"),
    "load_with_meta": ("kiri.runtime", "load_with_meta"),
    "save": ("kiri.runtime", "save"),
    "BaseWeightVault": ("kiri.runtime", "BaseWeightVault"),
    "CartridgeRuntime": ("kiri.runtime", "CartridgeRuntime"),
    "save_carved": ("kiri.checkpoint", "save_carved"),
    "load_carved": ("kiri.checkpoint", "load_carved"),
    "inspect_checkpoint": ("kiri.checkpoint", "inspect_checkpoint"),
    "register_sidecar_hook": ("kiri.checkpoint", "register_sidecar_hook"),
    "save_compressed_state_dict": ("kiri.codec", "save_compressed_state_dict"),
    "load_compressed_state_dict": ("kiri.codec", "load_compressed_state_dict"),
    "ExportReport": ("kiri.export", "ExportReport"),
    "export_onnx": ("kiri.export", "export_onnx"),
    "export_coreml": ("kiri.export", "export_coreml"),
    "bench_edge": ("kiri.export", "bench_edge"),
    "set_fused_kernels": ("kiri.kernels", "set_fused_kernels"),
    "kernel_status": ("kiri.kernels", "kernel_status"),
    # Sites & Module Helpers
    "CircuitSite": ("kiri.sites", "CircuitSite"),
    "NeuronSite": ("kiri.sites", "NeuronSite"),
    "SubspaceSite": ("kiri.sites", "SubspaceSite"),
    "HeadSite": ("kiri.sites", "HeadSite"),
    "VocabSite": ("kiri.sites", "VocabSite"),
    "BranchSite": ("kiri.sites", "BranchSite"),
    "DiagonalOpSpec": ("kiri.sites", "DiagonalOpSpec"),
    "FactorizedLinear": ("kiri.sites", "FactorizedLinear"),
    "FactorizedConv1d": ("kiri.sites", "FactorizedConv1d"),
    "FactorizedConv2d": ("kiri.sites", "FactorizedConv2d"),
    "VocabRemapWrapper": ("kiri.sites", "VocabRemapWrapper"),
    "ConstantBranchModule": ("kiri.sites", "ConstantBranchModule"),
    "DeadBranchStub": ("kiri.sites", "DeadBranchStub"),
    "count_parameters": ("kiri.sites", "count_parameters"),
    "physical_size_bytes": ("kiri.sites", "physical_size_bytes"),
    "LRQLinear": ("kiri.lrq", "LRQLinear"),
    "LRQConv1d": ("kiri.lrq", "LRQConv1d"),
    # Quant & Seed-VQ
    "QuantSpec": ("kiri.quant", "QuantSpec"),
    "QuantConfig": ("kiri.quant", "QuantConfig"),
    "OBQResult": ("kiri.quant", "OBQResult"),
    "QuantizedLinear": ("kiri.quant", "QuantizedLinear"),
    "QuantizedConv1d": ("kiri.quant", "QuantizedConv1d"),
    "QuantizedEmbedding": ("kiri.quant", "QuantizedEmbedding"),
    "weight_bytes": ("kiri.quant", "weight_bytes"),
    "quantize_groupwise_rtn": ("kiri.quant", "quantize_groupwise_rtn"),
    "reverse_cholesky_obq": ("kiri.quant", "reverse_cholesky_obq"),
    "dct_sign_orthogonal": ("kiri.quant", "dct_sign_orthogonal"),
    "apply_factorized_gauge": ("kiri.quant", "apply_factorized_gauge"),
    "apply_neuron_gauge": ("kiri.quant", "apply_neuron_gauge"),
    "apply_prenorm_smooth_folding": ("kiri.quant", "apply_prenorm_smooth_folding"),
    "fold_prenorm_scale": ("kiri.quant", "fold_prenorm_scale"),
    "quantize_linear_module": ("kiri.quant", "quantize_linear_module"),
    "SeedVQSpec": ("kiri.seed_vq", "SeedVQSpec"),
    "E8VQSpec": ("kiri.seed_vq", "E8VQSpec"),
    "SEED_VQ_PRESETS": ("kiri.seed_vq", "SEED_VQ_PRESETS"),
    "SeedVQLinear": ("kiri.seed_vq", "SeedVQLinear"),
    "SeedVQConv1d": ("kiri.seed_vq", "SeedVQConv1d"),
    "E8VQLinear": ("kiri.seed_vq", "E8VQLinear"),
    "VQEncodeResult": ("kiri.seed_vq", "VQEncodeResult"),
    "seed_vq_bytes": ("kiri.seed_vq", "seed_vq_bytes"),
    "encode_seed_vq_block_obq": ("kiri.seed_vq", "encode_seed_vq_block_obq"),
    "quantize_linear_seed_vq": ("kiri.seed_vq", "quantize_linear_seed_vq"),
    "set_vq_runtime_mode": ("kiri.seed_vq", "set_vq_runtime_mode"),
    "materialize_vq_caches": ("kiri.seed_vq", "materialize_vq_caches"),
    "clear_vq_caches": ("kiri.seed_vq", "clear_vq_caches"),
    "enable_vq_coeff_polish": ("kiri.seed_vq", "enable_vq_coeff_polish"),
    "finalize_vq_coeff_polish": ("kiri.seed_vq", "finalize_vq_coeff_polish"),
    # Roofline & Allocator
    "AllocationResult": ("kiri.allocator", "AllocationResult"),
    "InfeasibleBudgetError": ("kiri.allocator", "InfeasibleBudgetError"),
    "QuantStructChoice": ("kiri.allocator", "QuantStructChoice"),
    "SiteOptionCurve": ("kiri.allocator", "SiteOptionCurve"),
    "allocate_budget": ("kiri.allocator", "allocate_budget"),
    "allocate_hardware_budget": ("kiri.allocator", "allocate_hardware_budget"),
    "solve_multi_pass_rd": ("kiri.allocator", "solve_multi_pass_rd"),
    "HardwareProfile": ("kiri.roofline", "HardwareProfile"),
    "HARDWARE_PRESETS": ("kiri.roofline", "HARDWARE_PRESETS"),
    "align_width": ("kiri.roofline", "align_width"),
    "hw_break_even_rank": ("kiri.roofline", "hw_break_even_rank"),
    "linear_roofline_latency_us": ("kiri.roofline", "linear_roofline_latency_us"),
    "profile_hardware_kernels": ("kiri.roofline", "profile_hardware_kernels"),
    "register_hardware_profile": ("kiri.roofline", "register_hardware_profile"),
    "site_option_cost": ("kiri.roofline", "site_option_cost"),
    # QAT-STE Polish
    "vocab_remapped_kl_loss": ("kiri.polish", "vocab_remapped_kl_loss"),
    "masked_normalized_hidden_mse": ("kiri.polish", "masked_normalized_hidden_mse"),
    "enable_qat_ste": ("kiri.polish", "enable_qat_ste"),
    "finalize_qat_ste": ("kiri.polish", "finalize_qat_ste"),
    "polish_carved_model": ("kiri.polish", "polish_carved_model"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"kiri.{name}")
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'kiri' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | _LAZY_SUBMODULES | set(_LAZY_ATTRS.keys()))


__all__ = ["__version__", *sorted(_LAZY_SUBMODULES), *sorted(_LAZY_ATTRS.keys())]
