"""KIRI Unified C++23 Graph IR Optimizer (`kiri.optimizer`).

Primary entry points:
    from kiri.optimizer import (
        KiriOptimizer,
        compile_torch_model,
        optimize_exported_bundle,
        collect_graph_pgo,
        calibrate_target,
        solve_rd,
    )
"""

from kiri.optimizer.native_engine import (
    KiriOptimizer,
    OptimizeOutput,
    VerticalOutput,
    align_gated_mlp_native,
    export_optimized_bundle,
    find_native_optimizer_lib,
    hungarian_max_assign_native,
    optimize_graph,
    resolve_auto_target,
    solve_rd,
)
from kiri.optimizer.pgo_export import (
    collect_graph_pgo,
    compile_torch_model,
    optimize_exported_bundle,
)
from kiri.optimizer.tti_calibrate import calibrate_target

__all__ = [
    "KiriOptimizer",
    "OptimizeOutput",
    "VerticalOutput",
    "find_native_optimizer_lib",
    "resolve_auto_target",
    "optimize_graph",
    "solve_rd",
    "hungarian_max_assign_native",
    "align_gated_mlp_native",
    "export_optimized_bundle",
    "collect_graph_pgo",
    "compile_torch_model",
    "optimize_exported_bundle",
    "calibrate_target",
]
