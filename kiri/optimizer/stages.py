"""Canonical Named Optimization Pipeline & Stage Configs (`kiri.optimizer.stages`).

Every KIRI optimization pass / transformation has a unique canonical name, phase,
and deterministic execution order:

  Phase 1 — graph_cleanup (lossless / algebraic pre-cleanup)
    01. `constant_folding`   — Fold dead/near-constant neurons into downstream bias
    02. `trajectory_cse`     — Merge high-cosine correlated neuron twins (safety-gated)

  Phase 2 — structure (coarse-to-fine macro & width compression before quantization)
    03. `depth_pruning`      — Drop redundant residual blocks (`ResidualBypassBlock`)
    04. `subblock_pruning`   — Drop redundant sub-blocks (`SubBlockBypass`, e.g. Macaron ff2)
    05. `affine_bypass`      — Collective Affine Strength Reduction / FFN Linearization (`AffineBypassFFN`)
    06. `shared_basis`       — Cross-Layer Shared Subspace Factorization (`SharedBasisLinear`)
    07. `circuit_carving`    — Zero-SGD Width/Rank Carving (Neuron/Subspace Schur-RD + Streaming SCC)

  Phase 3 — quantize (bit-level compression & low-rank residual codegen)
    08. `quantization`       — KIRI-Seed E8 (1.0-3.0 bpw) / W4 / W8 + OBQ + FWHT + LRQ + ECVQ
    09. `aux_quantization`   — Auxiliary ("dark matter") modules matched by glob (`aux`)

  Phase 4 — refine (optional post-quantization distillation)
    10. `frozen_code_polish` — Magnitude-normalized Frozen-Code QAT-STE polish (scales/LRQ/norms)

  Phase 5 — lowering (zero-error runtime graph lowering & weight packing)
    11. `licm_peephole`      — RelPos LICM (`LICMCachedLinear`) & algebraic peephole fusion
    12. `fp16_pack`          — Cast remaining unquantized FP32 weights to FP16
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple


CANONICAL_PIPELINE_ORDER: Tuple[str, ...] = (
    "constant_folding",
    "trajectory_cse",
    "depth_pruning",
    "subblock_pruning",
    "affine_bypass",
    "shared_basis",
    "circuit_carving",
    "quantization",
    "aux_quantization",
    "frozen_code_polish",
    "licm_peephole",
    "fp16_pack",
)


@dataclass(frozen=True)
class StageSpec:
    order: int
    name: str
    phase: str
    description: str
    aliases: Tuple[str, ...] = ()


STAGE_REGISTRY: Dict[str, StageSpec] = {
    "constant_folding": StageSpec(
        order=1,
        name="constant_folding",
        phase="graph_cleanup",
        description="Fold dead / near-constant neurons directly into downstream bias (exact)",
        aliases=("const_fold", "const_folding"),
    ),
    "trajectory_cse": StageSpec(
        order=2,
        name="trajectory_cse",
        phase="graph_cleanup",
        description="Merge high-cosine correlated neuron twins with held-out safety gate",
        aliases=("cse", "cse_merge"),
    ),
    "depth_pruning": StageSpec(
        order=3,
        name="depth_pruning",
        phase="structure",
        description="Drop redundant residual blocks via ResidualBypassBlock",
        aliases=("depth",),
    ),
    "subblock_pruning": StageSpec(
        order=4,
        name="subblock_pruning",
        phase="structure",
        description="Drop redundant sub-blocks via SubBlockBypass (e.g. Macaron ff2)",
        aliases=("subblock", "sub_block"),
    ),
    "affine_bypass": StageSpec(
        order=5,
        name="affine_bypass",
        phase="structure",
        description="Collective Affine Strength Reduction / Hybrid FFN Linearization (AffineBypassFFN)",
        aliases=("affine_strength_reduction", "affine_sr"),
    ),
    "shared_basis": StageSpec(
        order=6,
        name="shared_basis",
        phase="structure",
        description="Cross-Layer Shared Subspace Factorization (SharedBasisLinear + SharedBasisTable)",
        aliases=("cross_layer_basis", "cross_layer_shared_basis", "cross_layer"),
    ),
    "circuit_carving": StageSpec(
        order=7,
        name="circuit_carving",
        phase="structure",
        description="Zero-SGD Width/Rank Carving (Neuron/Subspace Schur-RD + Streaming SCC)",
        aliases=("carving", "carve", "width_carving"),
    ),
    "quantization": StageSpec(
        order=8,
        name="quantization",
        phase="quantize",
        description="KIRI-Seed E8 (1.0-3.0 bpw) / W4 / W8 + OBQ + FWHT + LRQ + ECVQ",
        aliases=("quant",),
    ),
    "aux_quantization": StageSpec(
        order=9,
        name="aux_quantization",
        phase="quantize",
        description="Auxiliary dark-matter module quantization matched by glob (embed/head/subsample)",
        aliases=("aux", "aux_quant"),
    ),
    "frozen_code_polish": StageSpec(
        order=10,
        name="frozen_code_polish",
        phase="refine",
        description="Magnitude-normalized Frozen-Code QAT-STE distillation polish",
        aliases=("polish", "qat_polish"),
    ),
    "licm_peephole": StageSpec(
        order=11,
        name="licm_peephole",
        phase="lowering",
        description="0.000%-error RelPos LICM (LICMCachedLinear) & algebraic peephole fusion",
        aliases=("licm", "peephole"),
    ),
    "fp16_pack": StageSpec(
        order=12,
        name="fp16_pack",
        phase="lowering",
        description="Cast remaining unquantized FP32 weights to FP16",
        aliases=("fp16", "cast_fp16"),
    ),
}

_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _cname, _spec in STAGE_REGISTRY.items():
    _ALIAS_TO_CANONICAL[_cname] = _cname
    _ALIAS_TO_CANONICAL[_cname.replace("_", "-")] = _cname
    for _al in _spec.aliases:
        _ALIAS_TO_CANONICAL[_al] = _cname
        _ALIAS_TO_CANONICAL[_al.replace("_", "-")] = _cname


def resolve_stage_name(name: str) -> str:
    """Normalize a stage name or alias to its canonical snake_case stage name."""
    key = str(name).strip().lower().replace("-", "_")
    if key in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[key]
    valid = ", ".join(CANONICAL_PIPELINE_ORDER)
    raise ValueError(f"Unknown KIRI pipeline stage {name!r}. Valid canonical stages: [{valid}]")


def canonicalize_stage_order(stages: Iterable[str]) -> Tuple[str, ...]:
    """Deduplicate and sort stage names into strict canonical execution order."""
    resolved = {resolve_stage_name(s) for s in stages}
    return tuple(name for name in CANONICAL_PIPELINE_ORDER if name in resolved)


def format_stage_registry() -> str:
    """Render a human-readable reference table of all 12 canonical KIRI stages."""
    lines = ["Canonical KIRI Optimization Pipeline Stages:"]
    cur_phase = None
    for name in CANONICAL_PIPELINE_ORDER:
        spec = STAGE_REGISTRY[name]
        if spec.phase != cur_phase:
            cur_phase = spec.phase
            lines.append(f"  [{cur_phase}]")
        lines.append(f"    {spec.order:02d}. {spec.name:<20s} — {spec.description}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Typed Per-Stage Immutable Views / Config Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConstantFolding:
    enabled: bool = False
    var_ratio: float = 0.02
    max_rel_mse: float = 0.002

    def override(self, **kwargs: Any) -> "ConstantFolding":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class TrajectoryCSE:
    enabled: bool = False
    min_cosine: float = 0.85
    max_rel_mse: float = 0.015
    max_merge_frac: float = 0.30

    def override(self, **kwargs: Any) -> "TrajectoryCSE":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class AffineBypass:
    enabled: bool = False
    keep_ratio: float = 1.0
    full_linearize: bool = True
    full_max_mse: float = 0.04
    full_max_rank: int = 128
    min_improvement: float = 0.05
    apply_dce_fallback: bool = False

    def override(self, **kwargs: Any) -> "AffineBypass":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class SharedBasis:
    enabled: bool = False
    min_layers: int = 3
    max_rel_mse: float = 0.001
    min_savings: float = 0.25
    align_rank: int = 16

    def override(self, **kwargs: Any) -> "SharedBasis":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class CircuitCarving:
    enabled: bool = False
    budget: float = 1.0
    scc: bool = True
    cost_metric: str = "params"
    joint_3d: bool = False
    min_neuron_ratio: float = 0.15
    min_subspace_ratio: float = 1.0
    damping_alpha: float = 2e-2
    contrast_beta: float = 0.3

    def override(self, **kwargs: Any) -> "CircuitCarving":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class LICMPeephole:
    enabled: bool = False
    max_cache_len: int = 1024
    peephole_fusion: bool = True

    def override(self, **kwargs: Any) -> "LICMPeephole":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class PlannedStage:
    """One entry in `Profile.plan()` showing exact canonical execution order."""

    order: int
    name: str
    phase: str
    enabled: bool
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StageReport:
    """Per-stage execution telemetry recorded by `Optimizer.optimize()`."""

    order: int
    name: str
    phase: str
    status: str  # "executed" | "skipped" | "noop"
    elapsed_sec: float = 0.0
    params_before: int = 0
    params_after: int = 0
    mb_before: float = 0.0
    mb_after: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "order": self.order,
            "name": self.name,
            "phase": self.phase,
            "status": self.status,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "params_before": self.params_before,
            "params_after": self.params_after,
            "mb_before": round(self.mb_before, 3),
            "mb_after": round(self.mb_after, 3),
            "details": self.details,
        }


@dataclass(frozen=True)
class CustomStageSpec:
    """User-registered extensible Python optimization stage managed by C++23 `KiriOptimizer`."""

    name: str
    fn: Callable[..., Any]
    after: str = "circuit_carving"
    phase: str = "custom"
    description: str = ""
    requires: Tuple[str, ...] = ()
    invalidates: Tuple[str, ...] = ()
    is_lossy: bool = False


CUSTOM_STAGE_REGISTRY: Dict[str, CustomStageSpec] = {}


def register_custom_stage(
    name: str,
    fn: Callable[..., Any],
    *,
    after: str = "circuit_carving",
    phase: str = "custom",
    description: str = "",
    requires: Iterable[str] = (),
    invalidates: Iterable[str] = (),
    is_lossy: bool = False,
) -> CustomStageSpec:
    """Register a custom Python stage into C++23 `KiriOptimizer` without editing `engine.py`."""
    key = str(name).strip().lower().replace("-", "_")
    if not key:
        raise ValueError("Custom stage name must be non-empty")
    anchor = resolve_stage_name(after)
    spec = CustomStageSpec(
        name=key,
        fn=fn,
        after=anchor,
        phase=phase,
        description=description,
        requires=tuple(str(r) for r in requires),
        invalidates=tuple(str(i) for i in invalidates),
        is_lossy=bool(is_lossy),
    )
    CUSTOM_STAGE_REGISTRY[key] = spec
    return spec


def unregister_custom_stage(name: str) -> None:
    key = str(name).strip().lower().replace("-", "_")
    CUSTOM_STAGE_REGISTRY.pop(key, None)


def list_custom_stages() -> List[CustomStageSpec]:
    return [CUSTOM_STAGE_REGISTRY[k] for k in sorted(CUSTOM_STAGE_REGISTRY.keys())]


__all__ = [
    "CANONICAL_PIPELINE_ORDER",
    "STAGE_REGISTRY",
    "StageSpec",
    "CustomStageSpec",
    "CUSTOM_STAGE_REGISTRY",
    "register_custom_stage",
    "unregister_custom_stage",
    "list_custom_stages",
    "ConstantFolding",
    "TrajectoryCSE",
    "AffineBypass",
    "SharedBasis",
    "CircuitCarving",
    "LICMPeephole",
    "PlannedStage",
    "StageReport",
    "resolve_stage_name",
    "canonicalize_stage_order",
    "format_stage_registry",
]
