"""Unit tests for KIRI v0.6 two-package architecture (`kiri.runtime` + `kiri.optimizer`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn as nn

import kiri
from kiri.optimizer import (
    Optimizer,
    Polish,
    Profile,
    Quant,
    Rule,
    SubBlock,
    auto_block_size,
    run as opt_run,
)
from kiri.runtime import (
    QuantizedEmbedding,
    SeedVQLinear,
    inspect as runtime_inspect,
    load as runtime_load,
    save as runtime_save,
)
from kiri.sites import NeuronSite, SubspaceSite, physical_size_bytes


def test_runtime_is_isolated_from_optimizer():
    """Importing `kiri.runtime` must NEVER pull in `kiri.optimizer`, `kiri.solvers`, or `kiri.pipeline`."""
    code = (
        "import sys; import kiri.runtime as rt; "
        "assert hasattr(rt, 'load') and hasattr(rt, 'save') and hasattr(rt, 'SeedVQLinear'); "
        "bad = [m for m in ('kiri.optimizer', 'kiri.solvers', 'kiri.allocator', 'kiri.scc', 'kiri.polish', 'kiri.pipeline') if m in sys.modules]; "
        "assert not bad, f'kiri.runtime pulled in optimizer modules: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_auto_block_size_and_profile_overrides():
    assert auto_block_size(256) == 128
    assert auto_block_size(192) == 64
    assert auto_block_size(640) == 128
    assert auto_block_size(576) == 64
    assert auto_block_size(2432) == 128
    assert auto_block_size(96) == 32
    assert auto_block_size(30) == 0

    base = Profile.release()
    assert base.budget == 1.0 and base.quant.group_size == "auto" and base.quant.fwht_block_size == "auto"
    rs = Profile.release_size()
    assert rs.quant.ffn == "e8_2p0" and rs.quant.attn == "e8_2p5" and rs.quant.ecvq_lambda == 0.02

    p1 = base.override(
        rules={
            "prosody_stack.*": Rule(mode="e8_3p0", lrq_rank=16, weight=3.0),
            "encoder.*": {"mode": "e8_2p0", "lrq_rank": 8},
            "encoder.blocks.0.*": {"mode": "e8_2p5", "lrq_rank": 12},
        },
        protect=["vocoder.*", "duration.*"],
        aux={"decoder.embed": "int8"},
    )
    # Deep merge preserves existing rules while overriding only targeted keys
    p2 = p1.override(
        rules={"encoder.*": {"mode": "e8_1p5"}},
        polish=dict(steps=500, lr=2e-4),
    )
    assert p2.rules["prosody_stack.*"].mode == "e8_3p0"
    assert p2.rules["encoder.*"].mode == "e8_1p5"
    assert p2.rules["encoder.*"].lrq_rank == 8  # preserved via Rule.merge!
    assert p2.polish.steps == 500 and p2.polish.lr == 2e-4

    # Dotted CLI overrides
    p3 = p2.apply_cli_overrides([
        "budget=0.9",
        "quant.ecvq_lambda=0.04",
        "rules.prosody_stack.*.mode=e8_2p5",
        "polish.steps=0",
        "aux.text_head=e8_3p0",
    ])
    assert p3.budget == 0.9
    assert p3.quant.ecvq_lambda == 0.04
    assert p3.rules["prosody_stack.*"].mode == "e8_2p5"
    assert p3.rules["prosody_stack.*"].lrq_rank == 16
    assert p3.polish.steps == 0
    assert p3.aux["text_head"] == "e8_3p0" and p3.aux["decoder.embed"] == "int8"

    # Glob rules compile directly into C++23 Graph IR pipeline DSL
    dsl = p2.to_graph_pipeline_dsl(has_pgo=True)
    assert "encoder.blocks.0.*:e8_2p5:lrq=12" in dsl
    assert "encoder.*:e8_1p5:lrq=8" in dsl


class _MixedDimTinyNet(nn.Module):
    """Generic PyTorch model with mixed 192 & 256 dims + protected head + embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 192)
        self.enc_up = nn.Linear(192, 384)
        self.enc_down = nn.Linear(384, 192)
        self.proj = nn.Linear(192, 256)
        self.dec_up = nn.Linear(256, 512)
        self.dec_down = nn.Linear(512, 256)
        self.head = nn.Linear(256, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        h = h + self.enc_down(torch.nn.functional.gelu(self.enc_up(h)))
        h = torch.nn.functional.silu(self.proj(h))
        h = h + self.dec_down(torch.nn.functional.silu(self.dec_up(h)))
        return self.head(h)


def test_generic_optimizer_auto_blocks_polish_and_runtime_roundtrip(tmp_path: Path):
    """Zero-adapter Graph AutoAdapter + auto block sizing + glob rules + polish + kiri.runtime.load."""
    torch.manual_seed(0)
    batches = [torch.randint(0, 32, (2, 12)) for _ in range(4)]

    prof = Profile.release().override(
        budget=1.0,
        quant=Quant(ffn="e8_2p0", attn="e8_2p5", group_size="auto", fwht_block_size="auto", lrq_rank=4),
        rules={"dec_*": Rule(mode="e8_3p0", lrq_rank=8)},
        protect=["head"],
        aux={"embed": "int8"},
        polish=Polish(steps=12, lr=5e-4, eval_every=6, warmup_steps=3),
    )
    opt = Optimizer(
        name="tiny-mixed",
        model=lambda: _MixedDimTinyNet(),
        calib=batches,
        profiles={"custom": prof},
        default_profile="custom",
    )

    res = opt.optimize("custom", device="cpu", out_dir=tmp_path, verbose=False)
    assert res.zero_sgd.physical_mb < physical_size_bytes(_MixedDimTinyNet()) / 1e6
    assert isinstance(res.zero_sgd_model.embed, QuantizedEmbedding)
    # Protected head must remain untouched nn.Linear!
    assert isinstance(res.zero_sgd_model.head, nn.Linear)
    # Polish ran with magnitude-normalized LR, monotonic rollback, and cleanly finalized QAT-STE
    assert res.polished is not None and res.polished_model is not None
    assert res.polished.polish_info is not None
    assert res.polished.polish_info["best_val_loss"] <= res.polished.polish_info["init_val_loss"] + 1e-6

    # Reload via lightweight kiri.runtime.load() and verify exact parity
    ckpt_dir = Path(res.polished.ckpt_dir)
    assert (ckpt_dir / "profile.json").exists()
    info = runtime_inspect(ckpt_dir)
    assert info["num_modules"] > 0

    reloaded = runtime_load(ckpt_dir, device="cpu", model_fn=_MixedDimTinyNet)
    tx = torch.randint(0, 32, (2, 10))
    with torch.no_grad():
        y1 = res.polished_model(tx)
        y2 = reloaded(tx)
    assert torch.allclose(y1, y2, atol=1e-4, rtol=1e-4)


def test_quantized_embedding_and_qwen3_cli_profiles(tmp_path: Path):
    """Verify synthetic QuantizedEmbedding + runtime_load roundtrip and `kiri list profiles` on Qwen3."""
    class TinyEmbedNet(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 64):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.proj(self.embed(ids))

    torch.manual_seed(1)
    sample = torch.randint(0, 32, (2, 8))
    emb_opt = Optimizer(
        name="tiny-embed-net",
        model=lambda: TinyEmbedNet(),
        calib=[sample],
        profiles={"fast": Profile.dev()},
        default_profile="fast",
    )
    r = emb_opt.optimize("fast", device="cpu", out_dir=tmp_path / "embed_net", verbose=False)
    reloaded = runtime_load(r.zero_sgd.ckpt_dir, device="cpu", model_fn=lambda: TinyEmbedNet())
    with torch.no_grad():
        assert torch.isfinite(reloaded(sample)).all()

    net_q = TinyEmbedNet().eval()
    net_q.embed = QuantizedEmbedding.from_embedding(net_q.embed)
    with torch.no_grad():
        out = net_q(sample)
    assert out.shape == (2, 8, 64) and torch.isfinite(out).all()

    # Verify unified `kiri list profiles <script.py>` & `--show`
    repo = Path(__file__).resolve().parents[1]
    for script, expected_profiles, show_prof in (
        ("examples/qwen3/recipe.py", ("hero", "compact"), "compact"),
        ("examples/laya/recipe.py", ("w4",), "w4"),
    ):
        p_list = subprocess.run(
            [sys.executable, "-m", "kiri.cli", "list", "profiles", str(repo / script)],
            capture_output=True, text=True, check=False,
        )
        assert p_list.returncode == 0, f"{script} list profiles failed: {p_list.stderr}"
        for prof in expected_profiles:
            assert prof in p_list.stdout

        if script == "examples/qwen3/recipe.py":
            p_show = subprocess.run(
                [sys.executable, "-m", "kiri.cli", "list", "profiles", str(repo / script), "--show", show_prof, "--set", "polish.steps=0", "--json"],
                capture_output=True, text=True, check=False,
            )
            assert p_show.returncode == 0, f"{script} list profiles --show failed: {p_show.stderr}"
            parsed = json.loads(p_show.stdout)
            assert parsed["polish"]["steps"] == 0
