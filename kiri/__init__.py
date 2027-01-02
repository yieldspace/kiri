"""KIRI v0.11 — C++23 Graph IR Optimizer (`kiri.optimizer`) & Fused Runtime (`kiri.runtime`).

Top-level attributes are loaded lazily (PEP 562) so production code doing
`from kiri.runtime import Session` NEVER imports offline optimizer modules.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

__version__ = "0.11.0"

_LAZY_SUBMODULES = frozenset({"runtime", "optimizer", "kernels"})

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Standalone Public SDK (`kiri.kit`)
    "Recipe": ("kiri.kit", "Recipe"),
    "SeedVQEmbedding": ("kiri.kit", "SeedVQEmbedding"),
    "ZipfMixedEmbedding": ("kiri.kit", "ZipfMixedEmbedding"),
    "GraphFn": ("kiri.kit", "GraphFn"),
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
    # KIRI-Trellis (Output-Axis Bitshift-Trellis)
    "TrellisVQSpec": ("kiri.trellis_vq", "TrellisVQSpec"),
    "TrellisVQLinear": ("kiri.trellis_vq", "TrellisVQLinear"),
    "make_trellis_spec": ("kiri.trellis_vq", "make_trellis_spec"),
    "encode_trellis_vq_obq": ("kiri.trellis_vq", "encode_trellis_vq_obq"),
    "compute_asymmetric_target": ("kiri.trellis_vq", "compute_asymmetric_target"),
    "TrellisAllocationReport": ("kiri.rate_alloc", "TrellisAllocationReport"),
    "allocate_trellis_rates": ("kiri.rate_alloc", "allocate_trellis_rates"),
    "collect_output_fisher": ("kiri.rate_alloc", "collect_output_fisher"),
    "linear_mode_bytes": ("kiri.rate_alloc", "linear_mode_bytes"),
    # Inter-Layer Loop Folding (`kiri.loop_fold`)
    "IsomorphicPair": ("kiri.loop_fold", "IsomorphicPair"),
    "IsomorphicContainerReport": ("kiri.loop_fold", "IsomorphicContainerReport"),
    "LoopFoldReport": ("kiri.loop_fold", "LoopFoldReport"),
    "SharedLoopBlock": ("kiri.loop_fold", "SharedLoopBlock"),
    "SharedLoopSubBlock": ("kiri.loop_fold", "SharedLoopSubBlock"),
    "DiagonalAdaptedLoopLinear": ("kiri.loop_fold", "DiagonalAdaptedLoopLinear"),
    "QuantizedLowRankLinear": ("kiri.loop_fold", "QuantizedLowRankLinear"),
    "detect_isomorphic_blocks": ("kiri.loop_fold", "detect_isomorphic_blocks"),
    "align_gated_mlp_weights": ("kiri.loop_fold", "align_gated_mlp_weights"),
    "align_attention_weights": ("kiri.loop_fold", "align_attention_weights"),
    "align_block_gauge": ("kiri.loop_fold", "align_block_gauge"),
    "block_mode_bytes": ("kiri.loop_fold", "block_mode_bytes"),
    "block_physical_bytes": ("kiri.loop_fold", "block_physical_bytes"),
    "collect_block_output_fisher": ("kiri.loop_fold", "collect_block_output_fisher"),
    "compute_joint_centroid_target": ("kiri.loop_fold", "compute_joint_centroid_target"),
    "select_similarity_anchors": ("kiri.loop_fold", "select_similarity_anchors"),
    "allocate_hybrid_loop_rates": ("kiri.loop_fold", "allocate_hybrid_loop_rates"),
    "quantize_blocks_hybrid_asymmetric": ("kiri.loop_fold", "quantize_blocks_hybrid_asymmetric"),
    "fold_blocks_hybrid": ("kiri.loop_fold", "fold_blocks_hybrid"),
    # Intra-Layer Structural Folding & Gauge Smoothing (`kiri.intra_fold`)
    "SmoothSwiGLUReport": ("kiri.intra_fold", "SmoothSwiGLUReport"),
    "KVHeadFoldReport": ("kiri.intra_fold", "KVHeadFoldReport"),
    "NeuronFoldReport": ("kiri.intra_fold", "NeuronFoldReport"),
    "JointGatedMLP": ("kiri.intra_fold", "JointGatedMLP"),
    "JointMLPInputReport": ("kiri.intra_fold", "JointMLPInputReport"),
    "smooth_swiglu_gauge": ("kiri.intra_fold", "smooth_swiglu_gauge"),
    "fold_kv_heads": ("kiri.intra_fold", "fold_kv_heads"),
    "fold_mlp_neurons": ("kiri.intra_fold", "fold_mlp_neurons"),
    "factorize_joint_gated_mlp": ("kiri.intra_fold", "factorize_joint_gated_mlp"),
    # C++23 Optimizer & Frontend API
    "KiriOptimizer": ("kiri.optimizer", "KiriOptimizer"),
    "collect_graph_pgo": ("kiri.optimizer", "collect_graph_pgo"),
    "compile_torch_model": ("kiri.optimizer", "compile_torch_model"),
    "optimize_exported_bundle": ("kiri.optimizer", "optimize_exported_bundle"),
    # Runtime & Export API
    "Session": ("kiri.runtime", "Session"),
    "export_kiri_bundle": ("kiri.runtime", "export_kiri_bundle"),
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
    "SEED_VQ_PRESETS": ("kiri.seed_vq", "SEED_VQ_PRESETS"),
    "SeedVQLinear": ("kiri.seed_vq", "SeedVQLinear"),
    "SeedVQConv1d": ("kiri.seed_vq", "SeedVQConv1d"),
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
    "HardwareProfile": ("kiri.roofline", "HardwareProfile"),
    "HARDWARE_PRESETS": ("kiri.roofline", "HARDWARE_PRESETS"),
    "align_width": ("kiri.roofline", "align_width"),
    "hw_break_even_rank": ("kiri.roofline", "hw_break_even_rank"),
    "linear_roofline_latency_us": ("kiri.roofline", "linear_roofline_latency_us"),
    "register_hardware_profile": ("kiri.roofline", "register_hardware_profile"),
    "site_option_cost": ("kiri.roofline", "site_option_cost"),
    # QAT-STE Polish
    "vocab_remapped_kl_loss": ("kiri.polish", "vocab_remapped_kl_loss"),
    "masked_normalized_hidden_mse": ("kiri.polish", "masked_normalized_hidden_mse"),
    "capture_block_hiddens": ("kiri.polish", "capture_block_hiddens"),
    "composite_kd_loss": ("kiri.polish", "composite_kd_loss"),
    "enable_qat_ste": ("kiri.polish", "enable_qat_ste"),
    "finalize_qat_ste": ("kiri.polish", "finalize_qat_ste"),
    # Lossless RMSNorm Absorption & lm_head Bottleneck Factorization (C++23 Core)
    "AbsorbRMSNormReport": ("kiri.intra_fold", "AbsorbRMSNormReport"),
    "BottleneckLinear": ("kiri.intra_fold", "BottleneckLinear"),
    "LMHeadFactorizeReport": ("kiri.intra_fold", "LMHeadFactorizeReport"),
    "absorb_rms_norms": ("kiri.intra_fold", "absorb_rms_norms"),
    "factorize_lm_head": ("kiri.intra_fold", "factorize_lm_head"),
    # Self-Speculative Calibration & Shortlist
    "select_draft_layers": ("kiri.speculative", "select_draft_layers"),
    "build_frequency_shortlist": ("kiri.speculative", "build_frequency_shortlist"),
    "inject_shortlist_into_bundle": ("kiri.speculative", "inject_shortlist_into_bundle"),
    "polish_draft_final_norm": ("kiri.speculative", "polish_draft_final_norm"),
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
