"""Tests for KIRI's canonical 12-stage named optimization pipeline & fluent Profile API."""

from __future__ import annotations

import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.optimizer import (
    CANONICAL_PIPELINE_ORDER,
    STAGE_REGISTRY,
    Optimizer,
    Profile,
    canonicalize_stage_order,
    format_stage_registry,
    resolve_stage_name,
    run as opt_run,
)


# ---------------------------------------------------------------------------
# Tiny toy model with residual blocks, FFN, shared linear projections & rel_pos
# ---------------------------------------------------------------------------


class _ToyFFN(nn.Module):
    def __init__(self, d: int = 32, h: int = 64):
        super().__init__()
        self.up = nn.Linear(d, h)
        self.down = nn.Linear(h, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.up(x)))


class _ToyBlock(nn.Module):
    def __init__(self, d: int = 32, h: int = 64):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.proj = nn.Linear(d, d, bias=False)
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = _ToyFFN(d, h)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.norm1(x)) + self.linear_pos(pos)
        x = x + 0.1 * h
        x = x + 0.1 * self.ffn(self.norm2(x))
        return x


class _ToyNet(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 32, h: int = 64):
        super().__init__()
        self.embed = nn.Linear(d, d)
        self.tok_emb = nn.Embedding(16, d)
        self.blocks = nn.ModuleList([_ToyBlock(d, h) for _ in range(n_layers)])
        self.head = nn.Linear(d, d)
        # Share low-rank structure across layers so shared_basis & constant_folding have real work
        with torch.no_grad():
            u = torch.randn(d, 4)
            for blk in self.blocks:
                blk.linear_pos.weight.copy_(u @ torch.randn(4, d))
                # Make first 4 FFN neurons constant/dead
                blk.ffn.up.weight[:4].zero_()
                blk.ffn.up.bias[:4].fill_(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.blocks[0].norm1.weight.dtype
        x = x.to(dtype=target_dtype)
        h = self.embed(x)
        idx = torch.zeros((x.shape[0], 1), dtype=torch.long, device=x.device)
        h = h + 0.01 * self.tok_emb(idx).to(dtype=h.dtype)
        pos = torch.linspace(-1.0, 1.0, x.shape[-1], device=x.device, dtype=h.dtype).view(1, 1, -1).expand_as(h)
        for blk in self.blocks:
            h = blk(h, pos)
        return self.head(h)


def _make_calib(n: int = 8, b: int = 2, t: int = 8, d: int = 32):
    g = torch.Generator().manual_seed(42)
    return [torch.randn((b, t, d), generator=g) for _ in range(n)]


# ---------------------------------------------------------------------------
# 1. Stage Registry & Canonical Ordering
# ---------------------------------------------------------------------------


def test_stage_registry_integrity_and_aliases():
    assert len(CANONICAL_PIPELINE_ORDER) == 12
    assert len(STAGE_REGISTRY) == 12
    orders = [STAGE_REGISTRY[name].order for name in CANONICAL_PIPELINE_ORDER]
    assert orders == list(range(1, 13))

    # Alias resolution (including hyphen/case normalization)
    assert resolve_stage_name("const_fold") == "constant_folding"
    assert resolve_stage_name("CSE") == "trajectory_cse"
    assert resolve_stage_name("depth") == "depth_pruning"
    assert resolve_stage_name("subblock") == "subblock_pruning"
    assert resolve_stage_name("affine-sr") == "affine_bypass"
    assert resolve_stage_name("cross_layer_basis") == "shared_basis"
    assert resolve_stage_name("carve") == "circuit_carving"
    assert resolve_stage_name("quant") == "quantization"
    assert resolve_stage_name("aux") == "aux_quantization"
    assert resolve_stage_name("polish") == "frozen_code_polish"
    assert resolve_stage_name("licm") == "licm_peephole"
    assert resolve_stage_name("fp16") == "fp16_pack"

    # Canonical sorting regardless of user input order
    scrambled = ["fp16", "polish", "quant", "const_fold", "subblock", "licm", "depth", "carve"]
    ordered = canonicalize_stage_order(scrambled)
    assert ordered == (
        "constant_folding",
        "depth_pruning",
        "subblock_pruning",
        "circuit_carving",
        "quantization",
        "frozen_code_polish",
        "licm_peephole",
        "fp16_pack",
    )

    try:
        resolve_stage_name("nonexistent_pass")
        raise AssertionError("Expected ValueError for unknown stage")
    except ValueError:
        pass

    text = format_stage_registry()
    for name in CANONICAL_PIPELINE_ORDER:
        assert name in text


# ---------------------------------------------------------------------------
# 2. Fluent Profile API (.blank, .stage, .enable, .disable, .only, .plan)
# ---------------------------------------------------------------------------


def test_fluent_profile_builders_and_pipeline_order():
    blank = Profile.blank(description="Empty test")
    assert blank.pipeline == ()
    assert "graph-quantize" not in blank.to_graph_pipeline_dsl(has_pgo=False)
    assert all(not blank.stage_enabled(s) for s in CANONICAL_PIPELINE_ORDER)

    # Configure stages in arbitrary reverse order -> always emits canonical order
    prof = (
        Profile.blank()
        .stage("fp16_pack")
        .stage("licm_peephole", max_cache_len=512)
        .stage("frozen_code_polish", steps=20, lr=1e-3)
        .stage("aux_quantization", {"embed": "w8", "head": "w8"})
        .stage("quantization", ffn="e8_1p5", attn="e8_2p0", lrq_rank=4)
        .stage("circuit_carving", budget=0.80, scc=True)
        .stage("shared_basis", min_layers=3, max_rel_mse=0.002)
        .stage("affine_bypass", keep_ratio=0.75)
        .stage("subblock_pruning", max_drop=2)
        .stage("depth_pruning", max_drop_blocks=1)
        .stage("trajectory_cse", min_cosine=0.99)
        .stage("constant_folding", var_ratio=1e-5)
    )
    assert prof.pipeline == CANONICAL_PIPELINE_ORDER
    assert prof.constant_folding.enabled and prof.constant_folding.var_ratio == 1e-5
    assert prof.trajectory_cse.enabled and prof.trajectory_cse.min_cosine == 0.99
    assert prof.depth_pruning.enabled and prof.depth_pruning.max_drop_blocks == 1
    assert prof.subblock_pruning.enabled and prof.subblock_pruning.max_drop == 2
    assert prof.affine_bypass.enabled and prof.affine_bypass.keep_ratio == 0.75
    assert prof.shared_basis.enabled and prof.shared_basis.min_layers == 3
    assert prof.carving.enabled and prof.carving.budget == 0.80
    assert prof.quant.enabled and prof.quant.ffn == "e8_1p5" and prof.quant.lrq_rank == 4
    assert prof.aux == {"embed": "w8", "head": "w8"}
    assert prof.polish.steps == 20
    assert prof.licm_peephole.enabled and prof.licm_peephole.max_cache_len == 512
    assert prof.cast_unquantized_fp16 is True

    # .disable() and .only()
    trimmed = prof.disable("depth", "polish", "aux")
    assert "depth_pruning" not in trimmed.pipeline
    assert "frozen_code_polish" not in trimmed.pipeline
    assert "aux_quantization" not in trimmed.pipeline

    only_three = prof.only("licm", "constant_folding", "quant")
    assert only_three.pipeline == ("constant_folding", "quantization", "licm_peephole")
    assert only_three.quant.ffn == "e8_1p5"  # preserved existing quant settings!

    # override(pipeline=...) shorthand
    via_override = Profile.compile().override(pipeline=["fp16", "const_fold", "shared_basis"])
    assert via_override.pipeline == ("constant_folding", "shared_basis", "fp16_pack")

    # plan() and describe_pipeline()
    plan_all = only_three.plan(include_disabled=True)
    plan_on = only_three.plan(include_disabled=False)
    assert len(plan_all) == 12
    assert [p.name for p in plan_on] == ["constant_folding", "quantization", "licm_peephole"]
    desc = only_three.describe_pipeline(show_all=True)
    assert "01. [ON ] constant_folding" in desc
    assert "08. [ON ] quantization" in desc
    assert "11. [ON ] licm_peephole" in desc
    assert "12. [off] fp16_pack" in desc


# ---------------------------------------------------------------------------
# 3. CLI `--set` Overrides (Both Canonical Stage Paths & Legacy Paths)
# ---------------------------------------------------------------------------


def test_cli_overrides_canonical_and_legacy():
    p = Profile.release().apply_cli_overrides([
        "constant_folding.enabled=true",
        "affine_bypass.keep_ratio=0.70",
        "shared_basis.max_rel_mse=0.005",
        "circuit_carving.budget=0.80",
        "quantization.ffn=e8_1p0",
        "quantization.lrq_rank=8",
        "frozen_code_polish.steps=50",
        "licm_peephole.enabled=true",
        "fp16_pack.enabled=false",
    ])
    assert p.stage_enabled("constant_folding")
    assert p.stage_enabled("affine_bypass") and abs(p.affine_bypass.keep_ratio - 0.70) < 1e-9
    assert p.stage_enabled("shared_basis") and abs(p.shared_basis.max_rel_mse - 0.005) < 1e-9
    assert p.stage_enabled("circuit_carving") and abs(p.budget - 0.80) < 1e-9
    assert p.quant.ffn == "e8_1p0" and p.quant.lrq_rank == 8
    assert p.polish.steps == 50
    assert p.stage_enabled("licm_peephole")
    assert not p.stage_enabled("fp16_pack")

    # Declarative `pipeline=...` override
    p2 = p.apply_cli_overrides(["pipeline=licm,constant_folding"])
    assert p2.pipeline == ("constant_folding", "licm_peephole")

    # Legacy dotted keys remain 100% compatible
    p3 = Profile.release().apply_cli_overrides([
        "budget=0.75",
        "quant.ffn=e8_1p5",
        "passes.const_fold=true",
        "polish.steps=12",
    ])
    assert abs(p3.budget - 0.75) < 1e-9
    assert p3.quant.ffn == "e8_1p5"
    assert p3.stage_enabled("constant_folding")
    assert p3.polish.steps == 12


# ---------------------------------------------------------------------------
# 4. End-to-End Execution Order & Compiler-Only (Quantization-Free) Pipeline
# ---------------------------------------------------------------------------


def test_end_to_end_compiler_only_and_full_pipeline_execution(tmp_path):
    torch.manual_seed(0)
    calib = _make_calib()

    opt = Optimizer(
        name="toy-pipeline",
        model=lambda: _ToyNet(n_layers=4, d=32, h=64),
        calib=calib,
        profiles={
            "compiler_only": (
                Profile.blank(description="Compiler-only FP16 without quantization")
                .enable("constant_folding", "shared_basis", "licm_peephole", "fp16_pack")
                .stage("shared_basis", min_layers=3, max_rel_mse=0.05)
            ),
            "full_polished": (
                Profile.dev()
                .stage("constant_folding")
                .stage("circuit_carving", budget=0.85, scc=False)
                .stage("quantization", algorithm="rtn", ffn="w8", attn="w8", use_fwht=False, lrq_rank=0)
                .stage("aux_quantization", {"tok_emb": "int8"})
                .stage("frozen_code_polish", steps=2, lr=1e-4, calib_count=4, eval_every=1)
                .stage("licm_peephole")
                .enable("fp16_pack")
            ),
        },
        default_profile="compiler_only",
    )

    # 4a. Compiler-only (quantization disabled!)
    res_comp = opt.optimize("compiler_only", device="cpu", out_dir=tmp_path / "comp", run_eval=False, verbose=False)
    assert len(res_comp.stage_reports) == 12
    assert tuple(r.name for r in res_comp.stage_reports) == CANONICAL_PIPELINE_ORDER
    assert [r.order for r in res_comp.stage_reports] == list(range(1, 13))
    status_by_name = {r.name: r.status for r in res_comp.stage_reports}
    # Legacy PyTorch structural/cleanup passes moved to C++23 Graph IR (`graph-const-fold`, etc.)
    assert status_by_name["constant_folding"] == "skipped"
    assert status_by_name["shared_basis"] == "skipped"
    assert status_by_name["circuit_carving"] == "skipped"
    assert status_by_name["quantization"] == "skipped"
    assert status_by_name["frozen_code_polish"] == "skipped"
    assert status_by_name["licm_peephole"] == "skipped"
    assert status_by_name["fp16_pack"] == "executed"
    # Verify fp16_pack actually cast unquantized weights to FP16 & forward works cleanly
    assert res_comp.zero_sgd_model.embed.weight.dtype == torch.float16
    with torch.no_grad():
        y = res_comp.zero_sgd_model(calib[0])
    assert torch.isfinite(y).all()

    # 4b. Full pipeline with quant + aux + polish + fp16
    res_full = opt.optimize("full_polished", device="cpu", out_dir=tmp_path / "full", run_eval=False, verbose=False)
    assert res_full.polished is not None and res_full.polished_model is not None
    assert tuple(r["name"] for r in res_full.zero_sgd.pipeline_stages) == CANONICAL_PIPELINE_ORDER
    assert tuple(r["name"] for r in res_full.polished.pipeline_stages) == CANONICAL_PIPELINE_ORDER
    assert tuple(r.name for r in res_full.stage_reports) == CANONICAL_PIPELINE_ORDER

    z_status = {r["name"]: r["status"] for r in res_full.zero_sgd.pipeline_stages}
    p_status = {r["name"]: r["status"] for r in res_full.polished.pipeline_stages}
    assert z_status["frozen_code_polish"] == "skipped"
    assert p_status["frozen_code_polish"] == "executed"
    assert p_status["quantization"] == "executed"
    assert p_status["aux_quantization"] == "executed"
    assert p_status["fp16_pack"] == "executed"

    with torch.no_grad():
        y_pol = res_full.polished_model(calib[0])
    assert torch.isfinite(y_pol).all()

    # 4c. CLI flags `--list-stages`, `--show-pipeline`, and `--show-profile`
    r_stages = opt_run(opt, argv=["--list-stages"])
    assert tuple(r_stages["stages"]) == CANONICAL_PIPELINE_ORDER
    r_plan = opt_run(opt, argv=["--show-pipeline", "compiler_only", "--set", "licm_peephole.enabled=false"])
    assert r_plan["pipeline"] == ["constant_folding", "shared_basis", "fp16_pack"]
    r_show = opt_run(opt, argv=["--show-profile", "compiler_only", "--set", "licm_peephole.enabled=false"])
    assert "licm_peephole" not in r_show["pipeline"]


# ---------------------------------------------------------------------------
# 5. Runtime Isolation Guard (`kiri.runtime` must never import `kiri.optimizer`)
# ---------------------------------------------------------------------------


def test_runtime_isolation_after_stages_refactor():
    code = (
        "import sys, kiri.runtime; "
        "bad = [m for m in sys.modules if m.startswith('kiri.optimizer')]; "
        "assert not bad, f'kiri.runtime imported optimizer modules: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout
