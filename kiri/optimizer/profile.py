"""Python-native Cargo-style Optimization Profiles for KIRI (`kiri.optimizer.profile`).

Design principles:
  - Immutable dataclasses (`Profile`, `Quant`, `Rule`, `SubBlock`, `Depth`, `Polish`)
  - Cargo-style built-in base profiles (`Profile.dev()`, `.release()`, `.release_size()`, `.release_min()`)
  - Recursive deep-merge `.override(...)` (just like Cargo `[profile.<name>]` + `inherits`)
  - Per-layer `group_size="auto"` & `fwht_block_size="auto"` (no manual dim math!)
  - Module-path glob `rules`, `protect`, and `aux` (zero model-specific adapters needed!)
  - Dotted CLI `--set key=value` overrides
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, replace
import fnmatch
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from kiri.optimizer.stages import (
    CANONICAL_PIPELINE_ORDER,
    STAGE_REGISTRY,
    AffineBypass,
    CircuitCarving,
    ConstantFolding,
    LICMPeephole,
    PlannedStage,
    SharedBasis,
    TrajectoryCSE,
    canonicalize_stage_order,
    resolve_stage_name,
)


@dataclass(frozen=True)
class Passes:
    """Immutable configuration for KIRI compiler passes."""

    const_fold: bool = False
    cse_merge: bool = False
    affine_bypass: bool = False
    cross_layer_basis: bool = False
    licm: bool = False

    const_var_ratio: float = 0.02
    const_max_rel_mse: float = 0.002

    cse_min_cosine: float = 0.85
    cse_max_rel_mse: float = 0.015
    cse_max_merge_frac: float = 0.30

    affine_keep_ratio: float = 1.0
    affine_full_linearize: bool = True
    affine_full_max_mse: float = 0.04
    affine_full_max_rank: int = 128
    affine_min_improvement: float = 0.05
    affine_apply_dce_fallback: bool = False

    cross_layer_min_layers: int = 3
    cross_layer_max_rel_mse: float = 0.001
    cross_layer_min_savings: float = 0.25
    cross_layer_align_rank: int = 16

    licm_max_cache_len: int = 1024
    peephole_fusion: bool = True

    val_fraction: float = 0.25
    max_val_samples: int = 2048
    max_pgo_batches: int = 0

    @property
    def any_enabled(self) -> bool:
        return bool(
            self.const_fold
            or self.cse_merge
            or self.affine_bypass
            or self.cross_layer_basis
            or self.licm
        )

    @property
    def needs_pgo_neurons(self) -> bool:
        return bool(self.const_fold or self.cse_merge or self.affine_bypass)

    def override(self, **kwargs: Any) -> "Passes":
        return replace(self, **kwargs)

    @classmethod
    def all_safe(cls, *, affine_keep_ratio: float = 1.0) -> "Passes":
        return cls(
            const_fold=True,
            cse_merge=True,
            affine_bypass=True,
            cross_layer_basis=True,
            licm=True,
            affine_keep_ratio=float(affine_keep_ratio),
        )


def auto_block_size(dim: int, max_block: int = 128) -> int:
    """Return largest power-of-2 in `{128, 64, 32, 16, 8}` dividing `dim`, else `0`."""
    d = int(dim)
    if d < 8:
        return 0
    for cand in (128, 64, 32, 16, 8):
        if cand <= max_block and d % cand == 0:
            return cand
    return 0


def resolve_block_size(setting: Union[int, str], dim: int, *, fallback: int = 128) -> int:
    """Resolve an explicit int or `'auto'` block/group size for a given input dimension."""
    if isinstance(setting, str):
        if setting.strip().lower() == "auto":
            bs = auto_block_size(dim, max_block=128)
            return bs if bs > 0 else min(fallback, max(8, dim))
        return int(setting)
    val = int(setting)
    if val <= 0:
        return auto_block_size(dim, max_block=128)
    return val


def _coerce_cli_value(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low in ("null", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _pattern_specificity(pattern: str) -> Tuple[int, int]:
    """Higher tuple = more specific glob pattern (more literal chars, fewer wildcards)."""
    wildcards = sum(pattern.count(ch) for ch in ("*", "?", "["))
    literals = len(pattern) - wildcards
    return (literals, -wildcards)


def _match_rule_for_paths(
    paths: Sequence[str],
    rules: Mapping[str, "Rule"],
) -> Optional["Rule"]:
    """Return the most specific `Rule` whose glob pattern matches any candidate path."""
    if not rules:
        return None
    best_rule: Optional[Rule] = None
    best_rank: Tuple[int, int, int] = (-1, -10**6, -1)
    for idx, (pattern, rule) in enumerate(rules.items()):
        for p in paths:
            if not p:
                continue
            if p == pattern or fnmatch.fnmatchcase(p, pattern):
                spec = _pattern_specificity(pattern)
                rank = (spec[0], spec[1], idx)
                if rank > best_rank:
                    best_rank = rank
                    best_rule = rule
                break
    return best_rule


def _is_protected(paths: Sequence[str], protect: Sequence[str]) -> bool:
    for pat in protect:
        for p in paths:
            if p and (p == pat or fnmatch.fnmatchcase(p, pat)):
                return True
    return False


def _site_candidate_paths(site: Any) -> List[str]:
    out: List[str] = []
    for attr in ("name", "path", "up_path", "down_path", "gate_path", "group"):
        v = getattr(site, attr, None)
        if isinstance(v, str) and v and v not in out:
            out.append(v)
    return out


# ---------------------------------------------------------------------------
# Immutable Profile Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Quant:
    enabled: bool = True
    algorithm: str = "obq"
    ffn: str = "e8_3p0"
    attn: str = "e8_3p0"
    group_size: Union[int, str] = "auto"
    fwht_block_size: Union[int, str] = "auto"
    use_fwht: bool = True
    lrq_rank: int = 16
    lrq_bits: int = 8
    lrq_alt_iters: int = 2
    ecvq_lambda: float = 0.0
    recalibrate_packed: bool = False
    recalibrate_max_sites: int = 24
    damping_alpha: float = 1e-2
    scale_quant: str = "none"
    scale_refit_sweeps: int = 2
    use_neuron_gauge: bool = True
    allow_diag_scale: bool = False
    use_factorized_gauge: bool = True
    use_prenorm_fold: bool = False

    def override(self, **kwargs: Any) -> "Quant":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Rule:
    """Per-module/glob override (Cargo `[profile.<name>.package.<crate>]` equivalent)."""

    mode: Optional[str] = None
    lrq_rank: Optional[int] = None
    weight: Optional[float] = None
    min_keep_ratio: Optional[float] = None

    @classmethod
    def coerce(cls, value: Union["Rule", Mapping[str, Any]]) -> "Rule":
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            norm = {k.replace("-", "_"): v for k, v in value.items()}
            valid = {f.name for f in fields(cls)}
            unknown = sorted(set(norm.keys()) - valid)
            if unknown:
                raise ValueError(f"Unknown Rule fields: {unknown}")
            return cls(**norm)
        raise TypeError(f"Expected Rule or dict, got {type(value).__name__}")

    def merge(self, other: "Rule") -> "Rule":
        return Rule(
            mode=other.mode if other.mode is not None else self.mode,
            lrq_rank=other.lrq_rank if other.lrq_rank is not None else self.lrq_rank,
            weight=other.weight if other.weight is not None else self.weight,
            min_keep_ratio=other.min_keep_ratio if other.min_keep_ratio is not None else self.min_keep_ratio,
        )


@dataclass(frozen=True)
class SubBlock:
    enabled: bool = False
    max_drop: int = 0
    max_distortion: float = 0.05
    bypass_mode: str = "const"

    def override(self, **kwargs: Any) -> "SubBlock":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Depth:
    enabled: bool = False
    max_drop_blocks: int = 0
    max_distortion: float = 0.05

    def override(self, **kwargs: Any) -> "Depth":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Polish:
    steps: int = 0
    lr: float = 5e-4
    calib_count: int = 0
    learn_scales: bool = True
    lrq_learn_weights: bool = True
    learn_weights: bool = False
    eval_every: int = 150
    scale_lr_mult: float = 10.0
    lrq_lr_mult: float = 0.4
    warmup_steps: int = 50
    grad_clip: float = 1.0

    def override(self, **kwargs: Any) -> "Polish":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class Profile:
    """Immutable Cargo-style KIRI optimization profile."""

    budget: float = 1.0
    scc: bool = True
    cost_metric: str = "params"
    joint_3d: bool = False
    min_neuron_ratio: float = 0.15
    min_subspace_ratio: float = 1.0
    damping_alpha: float = 2e-2
    contrast_beta: float = 0.3
    cast_unquantized_fp16: bool = True
    quant: Quant = field(default_factory=Quant)
    passes: Passes = field(default_factory=Passes)
    subblock: SubBlock = field(default_factory=SubBlock)
    depth: Depth = field(default_factory=Depth)
    polish: Polish = field(default_factory=Polish)
    rules: Dict[str, Rule] = field(default_factory=dict)
    protect: Tuple[str, ...] = ()
    aux: Dict[str, str] = field(default_factory=dict)
    target: Optional[str] = None
    target_batch_tokens: int = 1
    graph_opt_level: Optional[str] = None
    graph_passes: Optional[str] = None
    pipeline_dsl: Optional[str] = None
    custom_stages: Tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        coerced_rules = {str(k): Rule.coerce(v) for k, v in dict(self.rules).items()}
        object.__setattr__(self, "rules", coerced_rules)
        object.__setattr__(self, "protect", tuple(str(p) for p in self.protect))
        object.__setattr__(self, "aux", {str(k): str(v) for k, v in dict(self.aux).items()})
        object.__setattr__(self, "custom_stages", tuple(str(s) for s in self.custom_stages))

    # --- Built-in Cargo-like presets ---

    @classmethod
    def blank(cls, description: str = "Empty pipeline (compose stages explicitly via .enable() / .stage()).") -> "Profile":
        """Clean-slate profile with every optional stage disabled (compose with `.enable()` / `.stage()`)."""
        return cls(
            description=description,
            budget=1.0,
            scc=False,
            cast_unquantized_fp16=False,
            quant=Quant(enabled=False),
            passes=Passes(),
            subblock=SubBlock(enabled=False),
            depth=Depth(enabled=False),
            polish=Polish(steps=0),
        )

    @classmethod
    def dev(cls) -> "Profile":
        """Fast sanity profile (RTN W8, no FWHT, no carving, no polish)."""
        return cls(
            description="Fast sanity check (RTN W8, no FWHT, no carving, no polish).",
            budget=1.0,
            scc=False,
            min_subspace_ratio=1.0,
            quant=Quant(
                algorithm="rtn",
                ffn="w8",
                attn="w8",
                group_size="auto",
                fwht_block_size="auto",
                use_fwht=False,
                lrq_rank=0,
            ),
        )

    @classmethod
    def release(cls) -> "Profile":
        """Near-lossless Zero-SGD default (full width/rank, OBQ + FWHT + E8 3.0 + LRQ-16)."""
        return cls(
            description="Near-lossless Zero-SGD default (full width/rank, OBQ + FWHT + E8 3.0 bpw + LRQ-16).",
            budget=1.0,
            scc=True,
            min_neuron_ratio=0.15,
            min_subspace_ratio=1.0,
            quant=Quant(
                algorithm="obq",
                ffn="e8_3p0",
                attn="e8_3p0",
                group_size="auto",
                fwht_block_size="auto",
                use_fwht=True,
                lrq_rank=16,
            ),
        )

    @classmethod
    def release_size(cls) -> "Profile":
        """Cargo opt-level='z' equivalent: full width, mixed E8 2.0/2.5 bpw + LRQ-8 + ECVQ."""
        return cls.release().override(
            description="Compact Zero-SGD (full width, E8 2.0/2.5 bpw + LRQ-8 + ECVQ).",
            quant=dict(
                ffn="e8_2p0",
                attn="e8_2p5",
                lrq_rank=8,
                ecvq_lambda=0.02,
                recalibrate_packed=True,
            ),
        )

    @classmethod
    def compile(cls) -> "Profile":
        """KIRI v0.7 Neural Optimizing Compiler preset (all PGO-verified passes + E8/LRQ codegen)."""
        return cls.release_size().override(
            description="KIRI v0.7 Neural Optimizing Compiler (ConstFold + CSE + AffineSR + SharedBasis + LICM + E8).",
            passes=Passes.all_safe(affine_keep_ratio=1.0),
        )

    @classmethod
    def release_min(cls) -> "Profile":
        """Extreme footprint: width cut + sub-block pruning + E8 1.5/2.0 bpw + frozen-code polish."""
        return cls.release_size().override(
            description="Extreme footprint (width cut + sub-block drop + E8 1.5/2.0 + polish).",
            budget=0.75,
            quant=dict(ffn="e8_1p5", attn="e8_2p0", lrq_rank=4, ecvq_lambda=0.03),
            subblock=dict(enabled=True, max_drop=2, max_distortion=0.05),
            polish=dict(steps=1000, lr=5e-4),
        )

    # --- Cargo-style inheritance & deep-merge overrides ---

    def override(
        self,
        *,
        rules_replace: Optional[Mapping[str, Union[Rule, Mapping[str, Any]]]] = None,
        protect_replace: Optional[Sequence[str]] = None,
        aux_replace: Optional[Mapping[str, str]] = None,
        **kwargs: Any,
    ) -> "Profile":
        """Return a new `Profile` with deep-merged nested sections (`quant`, `rules`, `polish`, etc.)."""
        upd: Dict[str, Any] = {}
        for k, v in kwargs.items():
            if k == "quant":
                if isinstance(v, Quant):
                    upd["quant"] = v
                elif isinstance(v, Mapping):
                    upd["quant"] = self.quant.override(**{ik.replace("-", "_"): iv for ik, iv in v.items()})
                else:
                    raise TypeError(f"quant must be Quant or dict, got {type(v).__name__}")
            elif k == "passes":
                if isinstance(v, Passes):
                    upd["passes"] = v
                elif isinstance(v, Mapping):
                    upd["passes"] = self.passes.override(**{ik.replace("-", "_"): iv for ik, iv in v.items()})
                else:
                    raise TypeError(f"passes must be Passes or dict, got {type(v).__name__}")
            elif k == "subblock":
                if isinstance(v, SubBlock):
                    upd["subblock"] = v
                elif isinstance(v, Mapping):
                    upd["subblock"] = self.subblock.override(**{ik.replace("-", "_"): iv for ik, iv in v.items()})
                else:
                    raise TypeError(f"subblock must be SubBlock or dict, got {type(v).__name__}")
            elif k == "depth":
                if isinstance(v, Depth):
                    upd["depth"] = v
                elif isinstance(v, Mapping):
                    upd["depth"] = self.depth.override(**{ik.replace("-", "_"): iv for ik, iv in v.items()})
                else:
                    raise TypeError(f"depth must be Depth or dict, got {type(v).__name__}")
            elif k == "polish":
                if isinstance(v, Polish):
                    upd["polish"] = v
                elif isinstance(v, Mapping):
                    upd["polish"] = self.polish.override(**{ik.replace("-", "_"): iv for ik, iv in v.items()})
                else:
                    raise TypeError(f"polish must be Polish or dict, got {type(v).__name__}")
            elif k == "rules":
                merged_rules = dict(self.rules)
                for pat, rval in dict(v).items():
                    coerced = Rule.coerce(rval)
                    if pat in merged_rules:
                        merged_rules[pat] = merged_rules[pat].merge(coerced)
                    else:
                        merged_rules[pat] = coerced
                upd["rules"] = merged_rules
            elif k == "protect":
                existing = list(self.protect)
                for p in v:
                    if str(p) not in existing:
                        existing.append(str(p))
                upd["protect"] = tuple(existing)
            elif k == "aux":
                merged_aux = dict(self.aux)
                for ak, av in dict(v).items():
                    if av is None:
                        merged_aux.pop(str(ak), None)
                    else:
                        merged_aux[str(ak)] = str(av)
                upd["aux"] = merged_aux
            else:
                upd[k] = v

        if rules_replace is not None:
            upd["rules"] = {str(k): Rule.coerce(v) for k, v in rules_replace.items()}
        if protect_replace is not None:
            upd["protect"] = tuple(str(p) for p in protect_replace)
        if aux_replace is not None:
            upd["aux"] = {str(k): str(v) for k, v in aux_replace.items()}

        # Support declarative `pipeline=(...)` shorthand inside `.override(pipeline=...)`
        pipeline_sel = upd.pop("pipeline", None)
        res = replace(self, **upd)
        if pipeline_sel is not None:
            if isinstance(pipeline_sel, str):
                items = [x.strip() for x in pipeline_sel.split(",") if x.strip()]
            else:
                items = list(pipeline_sel)
            res = res.only(*items)
        return res

    def with_target(
        self,
        target: str,
        *,
        batch_tokens: int = 1,
        cost_metric: str = "latency_us",
    ) -> "Profile":
        """Attach a target hardware profile (TTI) driving latency-aware carving & graph optimization."""
        return self.override(
            target=str(target),
            target_batch_tokens=max(1, int(batch_tokens)),
            cost_metric=str(cost_metric),
        )

    def with_graph_opt(
        self,
        opt_level: Optional[str] = None,
        *,
        passes: Optional[str] = None,
    ) -> "Profile":
        """Configure the C++23 `kiri-compiler` Graph IR optimization level or custom pipeline DSL."""
        return self.override(graph_opt_level=opt_level, graph_passes=passes)

    def with_pipeline_dsl(self, dsl: str) -> "Profile":
        """Execute a custom unified C++23 vertical DSL (supports fixpoint, guarded, custom passes)."""
        return self.override(pipeline_dsl=str(dsl))

    def with_custom_stage(self, *stage_names: str) -> "Profile":
        """Enable one or more user-registered custom Python stages on this profile."""
        existing = list(self.custom_stages)
        for s in stage_names:
            key = str(s).strip().lower().replace("-", "_")
            if key not in existing:
                existing.append(key)
        return self.override(custom_stages=tuple(existing))

    # --- Named Canonical Pipeline Views & Fluent Stage Builders ---

    @property
    def constant_folding(self) -> ConstantFolding:
        return ConstantFolding(
            enabled=bool(self.passes.const_fold),
            var_ratio=float(self.passes.const_var_ratio),
            max_rel_mse=float(self.passes.const_max_rel_mse),
        )

    @property
    def trajectory_cse(self) -> TrajectoryCSE:
        return TrajectoryCSE(
            enabled=bool(self.passes.cse_merge),
            min_cosine=float(self.passes.cse_min_cosine),
            max_rel_mse=float(self.passes.cse_max_rel_mse),
            max_merge_frac=float(self.passes.cse_max_merge_frac),
        )

    @property
    def depth_pruning(self) -> Depth:
        return self.depth

    @property
    def subblock_pruning(self) -> SubBlock:
        return self.subblock

    @property
    def affine_bypass(self) -> AffineBypass:
        return AffineBypass(
            enabled=bool(self.passes.affine_bypass),
            keep_ratio=float(self.passes.affine_keep_ratio),
            full_linearize=bool(self.passes.affine_full_linearize),
            full_max_mse=float(self.passes.affine_full_max_mse),
            full_max_rank=int(self.passes.affine_full_max_rank),
            min_improvement=float(self.passes.affine_min_improvement),
            apply_dce_fallback=bool(self.passes.affine_apply_dce_fallback),
        )

    @property
    def shared_basis(self) -> SharedBasis:
        return SharedBasis(
            enabled=bool(self.passes.cross_layer_basis),
            min_layers=int(self.passes.cross_layer_min_layers),
            max_rel_mse=float(self.passes.cross_layer_max_rel_mse),
            min_savings=float(self.passes.cross_layer_min_savings),
            align_rank=int(self.passes.cross_layer_align_rank),
        )

    @property
    def carving(self) -> CircuitCarving:
        return CircuitCarving(
            enabled=bool(self.budget < 0.9999 or self.joint_3d),
            budget=float(self.budget),
            scc=bool(self.scc),
            cost_metric=str(self.cost_metric),
            joint_3d=bool(self.joint_3d),
            min_neuron_ratio=float(self.min_neuron_ratio),
            min_subspace_ratio=float(self.min_subspace_ratio),
            damping_alpha=float(self.damping_alpha),
            contrast_beta=float(self.contrast_beta),
        )

    @property
    def licm_peephole(self) -> LICMPeephole:
        return LICMPeephole(
            enabled=bool(self.passes.licm),
            max_cache_len=int(self.passes.licm_max_cache_len),
            peephole_fusion=bool(self.passes.peephole_fusion),
        )

    def stage_enabled(self, name: str) -> bool:
        """Return whether a canonical stage (or alias) is active on this profile."""
        cname = resolve_stage_name(name)
        if cname == "constant_folding":
            return bool(self.passes.const_fold)
        if cname == "trajectory_cse":
            return bool(self.passes.cse_merge)
        if cname == "depth_pruning":
            return bool(self.depth.enabled and self.depth.max_drop_blocks > 0)
        if cname == "subblock_pruning":
            return bool(self.subblock.enabled and self.subblock.max_drop > 0)
        if cname == "affine_bypass":
            return bool(self.passes.affine_bypass)
        if cname == "shared_basis":
            return bool(self.passes.cross_layer_basis)
        if cname == "circuit_carving":
            return bool(self.budget < 0.9999 or self.joint_3d)
        if cname == "quantization":
            return bool(self.quant.enabled)
        if cname == "aux_quantization":
            return bool(self.aux)
        if cname == "frozen_code_polish":
            return bool(self.polish.steps > 0)
        if cname == "licm_peephole":
            return bool(self.passes.licm)
        if cname == "fp16_pack":
            return bool(self.cast_unquantized_fp16)
        raise AssertionError(f"Unhandled canonical stage {cname!r}")

    @property
    def pipeline(self) -> Tuple[str, ...]:
        """Tuple of enabled canonical stage names in exact execution order."""
        return tuple(name for name in CANONICAL_PIPELINE_ORDER if self.stage_enabled(name))

    def stage(self, name: str, config: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> "Profile":
        """Enable and configure a named canonical stage in one fluent call.

        Examples:
            Profile.release()
                .stage("affine_bypass", keep_ratio=0.70)
                .stage("shared_basis", max_rel_mse=0.002)
                .stage("circuit_carving", budget=0.80, scc=True)
                .stage("quantization", ffn="e8_1p5", attn="e8_2p0", lrq_rank=8)
                .stage("aux_quantization", {"decoder.embed": "int8"})
                .stage("frozen_code_polish", steps=1000, lr=5e-4)
                .stage("licm_peephole", max_cache_len=2048)
        """
        cname = resolve_stage_name(name)
        merged: Dict[str, Any] = {}
        if config is not None:
            if not isinstance(config, Mapping):
                raise TypeError(f"stage({name!r}) config must be a mapping, got {type(config).__name__}")
            merged.update(dict(config))
        merged.update(kwargs)

        enabled_arg = merged.pop("enabled", True)
        enabled = bool(enabled_arg)

        if cname == "constant_folding":
            p_upd: Dict[str, Any] = {"const_fold": enabled}
            key_map = {"var_ratio": "const_var_ratio", "max_rel_mse": "const_max_rel_mse"}
            for k, v in merged.items():
                p_upd[key_map.get(k, k)] = v
            return self.override(passes=p_upd)

        if cname == "trajectory_cse":
            p_upd = {"cse_merge": enabled}
            key_map = {
                "min_cosine": "cse_min_cosine",
                "max_rel_mse": "cse_max_rel_mse",
                "max_merge_frac": "cse_max_merge_frac",
            }
            for k, v in merged.items():
                p_upd[key_map.get(k, k)] = v
            return self.override(passes=p_upd)

        if cname == "depth_pruning":
            d_upd = {"enabled": enabled, **merged}
            if enabled and "max_drop_blocks" not in d_upd and self.depth.max_drop_blocks <= 0:
                d_upd["max_drop_blocks"] = 1
            if not enabled:
                d_upd["max_drop_blocks"] = 0
            return self.override(depth=d_upd)

        if cname == "subblock_pruning":
            s_upd = {"enabled": enabled, **merged}
            if enabled and "max_drop" not in s_upd and self.subblock.max_drop <= 0:
                s_upd["max_drop"] = 1
            if not enabled:
                s_upd["max_drop"] = 0
            return self.override(subblock=s_upd)

        if cname == "affine_bypass":
            p_upd = {"affine_bypass": enabled}
            key_map = {
                "keep_ratio": "affine_keep_ratio",
                "full_linearize": "affine_full_linearize",
                "full_max_mse": "affine_full_max_mse",
                "full_max_rank": "affine_full_max_rank",
                "min_improvement": "affine_min_improvement",
                "apply_dce_fallback": "affine_apply_dce_fallback",
            }
            for k, v in merged.items():
                p_upd[key_map.get(k, k)] = v
            return self.override(passes=p_upd)

        if cname == "shared_basis":
            p_upd = {"cross_layer_basis": enabled}
            key_map = {
                "min_layers": "cross_layer_min_layers",
                "max_rel_mse": "cross_layer_max_rel_mse",
                "min_savings": "cross_layer_min_savings",
                "align_rank": "cross_layer_align_rank",
            }
            for k, v in merged.items():
                p_upd[key_map.get(k, k)] = v
            return self.override(passes=p_upd)

        if cname == "circuit_carving":
            valid_c = {
                "budget", "scc", "cost_metric", "joint_3d",
                "min_neuron_ratio", "min_subspace_ratio", "damping_alpha", "contrast_beta",
            }
            unknown = sorted(set(merged.keys()) - valid_c)
            if unknown:
                raise ValueError(f"Unknown circuit_carving fields: {unknown}")
            c_upd = dict(merged)
            if not enabled:
                c_upd["budget"] = 1.0
                c_upd["joint_3d"] = False
            elif "budget" not in c_upd and not c_upd.get("joint_3d", self.joint_3d) and self.budget >= 0.9999:
                c_upd["budget"] = 0.85
            return self.override(**c_upd)

        if cname == "quantization":
            return self.override(quant={"enabled": enabled, **merged})

        if cname == "aux_quantization":
            if not enabled:
                return self.override(aux_replace={})
            modules_arg = merged.pop("modules", None)
            aux_map = dict(modules_arg) if isinstance(modules_arg, Mapping) else {}
            aux_map.update(merged)
            return self.override(aux=aux_map) if aux_map else self

        if cname == "frozen_code_polish":
            p_upd = dict(merged)
            if not enabled:
                p_upd["steps"] = 0
            elif "steps" not in p_upd and self.polish.steps <= 0:
                p_upd["steps"] = 500
            return self.override(polish=p_upd)

        if cname == "licm_peephole":
            p_upd = {"licm": enabled}
            key_map = {
                "max_cache_len": "licm_max_cache_len",
                "peephole_fusion": "peephole_fusion",
            }
            for k, v in merged.items():
                p_upd[key_map.get(k, k)] = v
            return self.override(passes=p_upd)

        if cname == "fp16_pack":
            if merged:
                raise ValueError(f"Unknown fp16_pack fields: {sorted(merged.keys())}")
            return self.override(cast_unquantized_fp16=enabled)

        raise AssertionError(f"Unhandled stage {cname!r}")

    def enable(self, *stage_names: str) -> "Profile":
        """Enable one or more canonical stages (preserving existing stage settings)."""
        prof = self
        for s in stage_names:
            prof = prof.stage(s, enabled=True)
        return prof

    def disable(self, *stage_names: str) -> "Profile":
        """Disable one or more canonical stages."""
        prof = self
        for s in stage_names:
            prof = prof.stage(s, enabled=False)
        return prof

    def only(self, *stage_names: str) -> "Profile":
        """Enable ONLY the named canonical stages (in canonical order) and disable all others."""
        target = set(canonicalize_stage_order(stage_names))
        prof = self
        for cname in CANONICAL_PIPELINE_ORDER:
            if cname in target:
                if not prof.stage_enabled(cname):
                    prof = prof.stage(cname, enabled=True)
            else:
                if prof.stage_enabled(cname):
                    prof = prof.stage(cname, enabled=False)
        return prof

    def _stage_summary(self, cname: str) -> str:
        if cname == "constant_folding":
            return f"var_ratio={self.passes.const_var_ratio}, max_mse={self.passes.const_max_rel_mse}"
        if cname == "trajectory_cse":
            return f"cos>={self.passes.cse_min_cosine}, max_mse={self.passes.cse_max_rel_mse}"
        if cname == "depth_pruning":
            return f"max_drop={self.depth.max_drop_blocks}, max_dist={self.depth.max_distortion}"
        if cname == "subblock_pruning":
            return f"max_drop={self.subblock.max_drop}, mode={self.subblock.bypass_mode}"
        if cname == "affine_bypass":
            return f"keep={self.passes.affine_keep_ratio}, full_lin={self.passes.affine_full_linearize}"
        if cname == "shared_basis":
            return f"min_layers={self.passes.cross_layer_min_layers}, max_mse={self.passes.cross_layer_max_rel_mse}"
        if cname == "circuit_carving":
            return f"budget={self.budget}, scc={self.scc}, joint_3d={self.joint_3d}"
        if cname == "quantization":
            return (
                f"{self.quant.algorithm} ffn={self.quant.ffn} attn={self.quant.attn} "
                f"fwht={self.quant.use_fwht} lrq={self.quant.lrq_rank}"
            )
        if cname == "aux_quantization":
            return f"{len(self.aux)} globs" + (f" ({', '.join(f'{k}={v}' for k, v in list(self.aux.items())[:3])})" if self.aux else "")
        if cname == "frozen_code_polish":
            return f"steps={self.polish.steps}, lr={self.polish.lr}"
        if cname == "licm_peephole":
            return f"max_cache={self.passes.licm_max_cache_len}, peephole={self.passes.peephole_fusion}"
        if cname == "fp16_pack":
            return "cast unquantized FP32 -> FP16"
        return ""

    def plan(self, *, include_disabled: bool = False) -> List[PlannedStage]:
        """Return the resolved canonical optimization pipeline plan."""
        out: List[PlannedStage] = []
        for cname in CANONICAL_PIPELINE_ORDER:
            spec = STAGE_REGISTRY[cname]
            en = self.stage_enabled(cname)
            if include_disabled or en:
                out.append(
                    PlannedStage(
                        order=spec.order,
                        name=spec.name,
                        phase=spec.phase,
                        enabled=en,
                        summary=self._stage_summary(cname),
                    )
                )
        return out

    def describe_pipeline(self, *, show_all: bool = True) -> str:
        """Return a formatted human-readable overview of this profile's canonical pipeline."""
        lines = []
        if self.description:
            lines.append(f"Profile: {self.description}")
        lines.append("Canonical Execution Pipeline:")
        for st in self.plan(include_disabled=show_all):
            tag = "[ON ]" if st.enabled else "[off]"
            lines.append(f"  {st.order:02d}. {tag} {st.name:<20s} ({st.phase:<13s})  {st.summary}")
        return "\n".join(lines)

    def apply_cli_overrides(self, overrides: Sequence[str]) -> "Profile":
        """Apply dotted `--set key=value` CLI overrides onto this profile.

        Supports both canonical stage paths (e.g. `affine_bypass.keep_ratio=0.70`,
        `circuit_carving.budget=0.80`, `quantization.ffn=e8_1p0`, `pipeline=constant_folding,licm_peephole`)
        and legacy shorthand paths (`budget=0.80`, `quant.ffn=e8_1p0`, `passes.const_fold=true`, `polish.steps=0`).
        """
        prof = self
        for expr in overrides:
            if "=" not in expr:
                raise ValueError(f"Override must be key=value, got {expr!r}")
            raw_k, raw_v = expr.split("=", 1)
            key = raw_k.strip()
            val = _coerce_cli_value(raw_v)

            if key == "pipeline":
                items = [x.strip() for x in str(val).split(",") if x.strip()] if val else []
                prof = prof.only(*items)
            elif key in ("target", "target_batch_tokens", "graph_opt_level", "graph_passes", "pipeline_dsl"):
                prof = prof.override(**{key: val})
            elif key == "custom_stages":
                items = tuple(x.strip() for x in str(val).split(",") if x.strip()) if val else ()
                prof = prof.override(custom_stages=items)
            elif key.startswith("quant."):
                sub = key[len("quant.") :].replace("-", "_")
                prof = prof.override(quant={sub: val})
            elif key.startswith("passes."):
                sub = key[len("passes.") :].replace("-", "_")
                prof = prof.override(passes={sub: val})
            elif key.startswith("polish."):
                sub = key[len("polish.") :].replace("-", "_")
                prof = prof.override(polish={sub: val})
            elif key.startswith("subblock."):
                sub = key[len("subblock.") :].replace("-", "_")
                prof = prof.override(subblock={sub: val})
            elif key.startswith("depth."):
                sub = key[len("depth.") :].replace("-", "_")
                prof = prof.override(depth={sub: val})
            elif key.startswith("aux."):
                mod_pat = key[len("aux.") :]
                prof = prof.override(aux={mod_pat: val})
            elif key.startswith("rules."):
                # e.g. rules.prosody_stack.*.mode=e8_2p5 (last segment is Rule field)
                rest = key[len("rules.") :]
                if "." not in rest:
                    raise ValueError(f"Rule override must be rules.<glob>.<field>=<val>, got {expr!r}")
                pat, rfield = rest.rsplit(".", 1)
                prof = prof.override(rules={pat: {rfield.replace("-", "_"): val}})
            elif "." in key:
                # Canonical stage dotted path: e.g. `affine_bypass.keep_ratio=0.70` or `constant_folding.enabled=true`
                stage_prefix, sub_field = key.split(".", 1)
                cname = resolve_stage_name(stage_prefix)
                if cname == "aux_quantization":
                    prof = prof.override(aux={sub_field: val})
                else:
                    sub_norm = sub_field.replace("-", "_")
                    if sub_norm == "enabled":
                        prof = prof.stage(cname, enabled=bool(val))
                    else:
                        prof = prof.stage(cname, **{sub_norm: val})
            else:
                prof = prof.override(**{key.replace("-", "_"): val})
        return prof

    # --- Compilation into KIRI pipeline policies ---

    def filter_protected_sites(self, sites: Sequence[Any]) -> List[Any]:
        if not self.protect:
            return list(sites)
        return [s for s in sites if not _is_protected(_site_candidate_paths(s), self.protect)]

    def resolve_aux_modules(self, model: Any, covered_paths: Optional[Sequence[str]] = None) -> List[Tuple[str, str]]:
        """Expand glob patterns in `self.aux` into concrete `(module_path, mode)` pairs."""
        if not self.aux:
            return []
        covered = set(covered_paths or ())
        out: List[Tuple[str, str]] = []
        seen = set()
        for mod_path, _mod in model.named_modules():
            if not mod_path or mod_path in covered or mod_path in seen:
                continue
            if _is_protected((mod_path,), self.protect):
                continue
            best_mode: Optional[str] = None
            best_rank: Tuple[int, int, int] = (-1, -10**6, -1)
            for idx, (pat, mode) in enumerate(self.aux.items()):
                if mod_path == pat or fnmatch.fnmatchcase(mod_path, pat):
                    spec = _pattern_specificity(pat)
                    rank = (spec[0], spec[1], idx)
                    if rank > best_rank:
                        best_rank = rank
                        best_mode = mode
            if best_mode is not None:
                out.append((mod_path, best_mode))
                seen.add(mod_path)
        return out

    def group_weights_for_sites(self, sites: Sequence[Any]) -> Dict[str, float]:
        """Compute per-group importance weights from `self.rules` matched against site paths."""
        weights: Dict[str, float] = {}
        for s in sites:
            rule = _match_rule_for_paths(_site_candidate_paths(s), self.rules)
            if rule is not None and rule.weight is not None:
                grp = getattr(s, "group", None) or s.name
                weights[grp] = max(weights.get(grp, 0.0), float(rule.weight))
        return weights

    def to_graph_pipeline_dsl(self, *, has_pgo: bool = True) -> str:
        """Compile this `Profile` into a C++23 Graph IR pipeline DSL string."""
        from kiri.optimizer.pgo_export import profile_to_graph_dsl

        return profile_to_graph_dsl(self, has_pgo=has_pgo)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["pipeline"] = list(self.pipeline)
        return d
