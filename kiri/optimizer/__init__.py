"""KIRI Offline Optimizer Package (`kiri.optimizer`).

Powered by the unified vertical C++23 Optimizer Engine (`kiri/engine/`):
    from kiri.optimizer import KiriOptimizer, compile_torch_model, collect_graph_pgo, Optimizer, Profile, run
"""

from kiri.optimizer.engine import (
    ArtifactSummary,
    OptimizationResult,
    Optimizer,
    finalize_v2_bundle,
    polish_frozen_codes,
    resolve_auto_target,
    run,
)
from kiri.optimizer.native_engine import (
    KiriOptimizer,
    OptimizeOutput,
    VerticalOutput,
    export_optimized_bundle,
    export_optimized_graph,
    find_native_optimizer_lib,
    optimize_graph,
    solve_rd,
)
from kiri.optimizer.pgo_export import (
    collect_graph_pgo,
    compile_torch_model,
    optimize_exported_bundle,
    profile_to_graph_dsl,
)
from kiri.optimizer.profile import (
    Depth,
    Passes,
    Polish,
    Profile,
    Quant,
    Rule,
    SubBlock,
    auto_block_size,
    resolve_block_size,
)
from kiri.optimizer.tti_calibrate import calibrate_target
from kiri.optimizer.stages import (
    CANONICAL_PIPELINE_ORDER,
    CUSTOM_STAGE_REGISTRY,
    STAGE_REGISTRY,
    AffineBypass,
    CircuitCarving,
    ConstantFolding,
    CustomStageSpec,
    LICMPeephole,
    PlannedStage,
    SharedBasis,
    StageReport,
    StageSpec,
    TrajectoryCSE,
    canonicalize_stage_order,
    format_stage_registry,
    list_custom_stages,
    register_custom_stage,
    resolve_stage_name,
    unregister_custom_stage,
)
from kiri.polish import enable_qat_ste, finalize_qat_ste

DepthPruning = Depth
SubBlockPruning = SubBlock

__all__ = [
    "Optimizer",
    "OptimizationResult",
    "ArtifactSummary",
    "Profile",
    "Quant",
    "Passes",
    "Rule",
    "SubBlock",
    "SubBlockPruning",
    "Depth",
    "DepthPruning",
    "Polish",
    "CANONICAL_PIPELINE_ORDER",
    "STAGE_REGISTRY",
    "StageSpec",
    "CustomStageSpec",
    "CUSTOM_STAGE_REGISTRY",
    "register_custom_stage",
    "unregister_custom_stage",
    "list_custom_stages",
    "KiriOptimizer",
    "OptimizeOutput",
    "VerticalOutput",
    "find_native_optimizer_lib",
    "optimize_graph",
    "solve_rd",
    "export_optimized_graph",
    "export_optimized_bundle",
    "collect_graph_pgo",
    "compile_torch_model",
    "optimize_exported_bundle",
    "profile_to_graph_dsl",
    "PlannedStage",
    "StageReport",
    "ConstantFolding",
    "TrajectoryCSE",
    "AffineBypass",
    "SharedBasis",
    "CircuitCarving",
    "LICMPeephole",
    "resolve_stage_name",
    "canonicalize_stage_order",
    "format_stage_registry",
    "auto_block_size",
    "resolve_block_size",
    "polish_frozen_codes",
    "finalize_v2_bundle",
    "resolve_auto_target",
    "calibrate_target",
    "run",
    "enable_qat_ste",
    "finalize_qat_ste",
]
