"""End-to-end tests using synthetic modules and tiny Qwen3."""

from __future__ import annotations

import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import torch

import kiri
from kiri.cli import main as cli_main
from kiri.optimizer import Optimizer, Profile
from examples.qwen3.export import export_qwen3_bundle, verify_qwen3_bundle
from examples.qwen3.model import Qwen3Config, Qwen3ForCausalLM


def _make_tiny_qwen3(seed: int = 919) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen3ForCausalLM(cfg).eval()


def test_qwen3_export_and_native_generate_parity(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(seed=901)
    out_dir = tmp_path / "qwen3_bundle"
    export_qwen3_bundle(model, out_dir, max_seq_len=32, activation_dtype="f32")

    ver = verify_qwen3_bundle(
        model,
        out_dir,
        prompt_ids=(1, 2, 3, 4),
        max_new_tokens=6,
        device="auto",
    )
    assert ver["exact_tokens"], f"Qwen3 token mismatch: {ver}"
    assert ver["bit_exact_replay"], f"Qwen3 replay mismatch: {ver}"
    assert ver["native_generate_match"], f"Qwen3 native generate() mismatch: {ver}"
    assert ver["backend"] in ("cpu", "metal", "cuda") and ver["device_name"]
    assert ver["total_run_alloc_count"] == 0

    bench_buf = io.StringIO()
    with redirect_stdout(bench_buf):
        cli_main(
            [
                "bench",
                str(out_dir),
                "--device", "auto",
                "--generate", "4",
                "--prompt", "1,2,3,4",
                "--warmup", "1",
                "--iters", "2",
                "--json",
            ]
        )
    bench_rep = json.loads(bench_buf.getvalue())
    assert bench_rep["mode"] == "generate"
    assert bench_rep["backend"] in ("cpu", "metal", "cuda")
    assert bench_rep["generated_tokens"] >= 1
    assert bench_rep["total_run_alloc_count"] == 0


def test_qwen3_unified_kiri_run_v2_end_to_end(tmp_path: Path) -> None:
    """End-to-end `kiri.run` v2 lifecycle: Optimize -> post_optimize -> Export -> C++23 O3 -> Verify -> Bench."""
    fast_prof = Profile.blank().with_target("auto").with_pipeline_dsl("fp16_pack")
    q_model = _make_tiny_qwen3(seed=919)
    post_opt_called = []

    def _q_post(m, _prof, _dev):
        post_opt_called.append(True)
        return m

    q_opt = Optimizer(
        name="tiny-qwen3-v2",
        model=lambda dev: copy.deepcopy(q_model).to(dev).eval(),
        calib=lambda teacher, device: [],
        profiles={"fast": fast_prof},
        default_profile="fast",
        post_optimize=_q_post,
        export_bundle=lambda m, d, activation_dtype="f32": export_qwen3_bundle(
            m, d, max_seq_len=32, activation_dtype=activation_dtype
        ),
        verify_bundle=lambda m, d, device="auto": verify_qwen3_bundle(
            m, d, prompt_ids=(1, 2, 3, 4), max_new_tokens=6, device=device
        ),
        bundle_bench_kwargs={"generate": 4, "prompt": "1,2,3,4", "warmup": 1, "iters": 2},
    )
    q_bundle = tmp_path / "qwen3_v2_bundle"
    q_report_path = tmp_path / "qwen3_v2_summary.json"
    with redirect_stdout(io.StringIO()):
        q_res = kiri.run(
            q_opt,
            [
                "--profile", "fast",
                "--no-eval",
                "--out", str(tmp_path / "qwen_out"),
                "--export-bundle", str(q_bundle),
                "--graph-opt", "O3",
                "--target", "auto",
                "--runtime-device", "auto",
                "--verify-bundle",
                "--bench-bundle",
                "--report-json", str(q_report_path),
                "--quiet",
            ],
        )
    assert post_opt_called == [True]
    assert (q_bundle / "v2_report.json").is_file()
    assert q_report_path.is_file()
    q_brep = q_res[0].bundle_report
    assert q_brep is not None
    assert q_brep["graph_opt"]["verified"] is True
    assert q_brep["verify"]["exact_tokens"] is True
    assert q_brep["verify"]["native_generate_match"] is True
    assert q_brep["verify"]["total_run_alloc_count"] == 0
    assert q_brep["bench"]["mode"] == "generate"
    assert q_brep["bench"]["backend"] in ("cpu", "metal", "cuda")
    assert q_brep["bench"]["median_ms"] > 0.0
    assert q_brep["bench"]["total_run_alloc_count"] == 0


def test_model_adapter_and_kiri_build_end_to_end(tmp_path: Path) -> None:
    adapter_py = tmp_path / "mini_adapter.py"
    adapter_py.write_text(
        """
import torch, torch.nn as nn
from kiri.kit import GraphFn, ModelAdapter, TraceableRMSNorm

class MiniBlock(nn.Module):
    def __init__(self, d=64, h=4):
        super().__init__()
        self.h, self.dh = h, d // h
        self.n1 = TraceableRMSNorm(torch.ones(d))
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.n2 = TraceableRMSNorm(torch.ones(h, d // h))
    def forward(self, x):
        xn = self.n1(x)
        q = self.n2(self.q(xn).reshape(1, -1, self.h, self.dh)).reshape(1, -1, self.h * self.dh)
        return q + self.k(xn) + self.v(xn)

class MiniAdapter(ModelAdapter):
    name = "mini-test"
    description = "Minimal custom adapter smoke test"
    def load(self, ckpt, **kwargs):
        torch.manual_seed(0)
        return MiniBlock().eval()
    def functions(self, model, **kwargs):
        return [
            GraphFn(
                name="main", module=model,
                inputs={"x": torch.randn(1, 4, 64)},
                outputs=["y"], dynamic={"x": {1: "T"}}, max_dims={"T": 32},
            )
        ]
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "mini_bundle"
    rep_json = tmp_path / "mini_report.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli_main([
            "build", str(adapter_py),
            "--ckpt", "unused",
            "-o", str(out_dir),
            "--precision", "4bit",
            "--min-quant-params", "64",
            "--fuse-siblings",
            "--fp16",
            "--target", "auto",
            "--device", "auto",
            "--verify",
            "--bench",
            "--report-json", str(rep_json),
            "--json",
        ])
    rep = json.loads(buf.getvalue())
    assert rep_json.is_file()
    assert rep["compiler_report"]["verified"] is True
    assert rep["opt_weight_bytes"] < rep["raw_weight_bytes"]
    assert rep["verify"]["main"]["finite"] is True
    assert rep["verify"]["runtime"]["total_run_alloc_count"] == 0
    assert rep["bench"]["median_ms"] > 0.0

    # Verify `--polish --eval -O none --verify --json` lifecycle on a custom recipe
    polish_py = tmp_path / "mini_polish_recipe.py"
    polish_py.write_text(
        """
import torch, torch.nn as nn
from kiri.kit import GraphFn, ModelAdapter

class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)
    def forward(self, x):
        return self.proj(x)

class TinyPolishRecipe(ModelAdapter):
    name = "mini-polish-test"
    def load(self, ckpt, **kwargs):
        torch.manual_seed(1)
        return TinyLinear().eval()
    def optimize(self, model, *, profile=None, polish=False, device="auto", **kwargs):
        with torch.no_grad():
            model.proj.weight.mul_(2.0 if polish else 1.0)
        return model
    def evaluate(self, model, **kwargs):
        return {"weight_norm": round(float(model.proj.weight.norm().item()), 4)}
    def functions(self, model, **kwargs):
        return [GraphFn(name="main", module=model, inputs={"x": torch.randn(1, 4, 16)}, outputs=["y"], dynamic={"x": {1: "T"}}, max_dims={"T": 16})]
""",
        encoding="utf-8",
    )
    p_out = tmp_path / "mini_polish_bundle"
    pbuf = io.StringIO()
    with redirect_stdout(pbuf):
        cli_main(["build", str(polish_py), "--ckpt", "unused", "-o", str(p_out), "--polish", "--eval", "-O", "none", "--verify", "--json"])
    prep = json.loads(pbuf.getvalue())
    assert prep["pytorch_optimized"] is True
    assert prep["polish"] is True
    assert prep["compiler_report"] is None
    assert prep["eval"]["weight_norm"] > 0.0
    assert prep["verify"]["main"]["finite"] is True
