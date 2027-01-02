"""Tests for the unified 8-command Rich CLI (`kiri.cli`)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from kiri.cli import main as cli_main


@pytest.mark.parametrize(
    "removed_cmd",
    ["passes", "targets", "stages", "bench-graph", "bench-edge", "calibrate-target"],
)
def test_removed_duplicate_commands_fail(removed_cmd: str) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main([removed_cmd])
    assert exc.value.code != 0


def test_bare_kiri_shows_help_and_exits_zero() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli_main([])
    txt = buf.getvalue()
    for cmd in ("build", "opt", "run", "bench", "export", "info", "list", "calibrate", "doctor", "skills"):
        assert cmd in txt


def test_help_surfaces_clean_names_and_zero_legacy_jargon() -> None:
    for argv in (["--help"], ["build", "--help"], ["opt", "--help"], ["run", "--help"], ["bench", "--help"], ["list", "--help"]):
        buf = io.StringIO()
        with redirect_stdout(buf):
            with pytest.raises(SystemExit) as exc:
                cli_main(argv)
            assert exc.value.code == 0
        txt = buf.getvalue()
        assert "e8_1p0" not in txt
        assert "lrq" not in txt.lower()
        if argv == ["--help"]:
            for cmd in ("build", "opt", "run", "bench", "export", "info", "list", "calibrate", "doctor", "skills"):
                assert cmd in txt
        if argv in (["build", "--help"], ["opt", "--help"]):
            assert "--precision" in txt and "2bit" in txt and "--json" in txt
            assert "--fold-loops" in txt and "--scale-format" in txt and "--no-error-compensation" in txt
            for new_flag in (
                "--hot-vocab-ratio",
                "--hot-embedding-precision",
                "--cold-embedding-precision",
                "--low-rank-weight-budget",
                "--share-linear-basis",
                "--shared-basis-rank-ratio",
                "--dedup-scaled-weights",
                "--specialize-decode",
            ):
                assert new_flag in txt
            for legacy in ("--no-obq", "--no-fwht", "--scale-quant", "--fuse-siblings", "--prune-width", "--min-quant-params"):
                assert legacy not in txt


def test_doctor_rich_and_json() -> None:
    buf_rich = io.StringIO()
    with redirect_stdout(buf_rich):
        cli_main(["doctor"])
    assert "KIRI Environment Doctor" in buf_rich.getvalue()
    assert "kiri-runtime" in buf_rich.getvalue()

    buf_json = io.StringIO()
    with redirect_stdout(buf_json):
        cli_main(["doctor", "--json"])
    doc = json.loads(buf_json.getvalue())
    assert "kiri_version" in doc and "kiri_runtime_backends" in doc


def test_list_subcommands_rich_and_json() -> None:
    # recipes
    b = io.StringIO()
    with redirect_stdout(b):
        cli_main(["list", "recipes", "--json"])
    recipes = json.loads(b.getvalue())
    names = {r["name"] for r in recipes}
    assert "qwen3" in names

    # passes (with domain filter)
    b = io.StringIO()
    with redirect_stdout(b):
        cli_main(["list", "passes", "--domain", "graph", "--json"])
    passes = json.loads(b.getvalue())
    assert passes and all(p["domain"] == "graph" for p in passes)
    pass_names = {p["name"] for p in passes}
    for pname in (
        "egraph-opt",
        "specialize-fn",
        "demanded-elements",
        "fuse-elementwise",
        "schedule-locality",
        "graph-zipf-embed",
        "graph-shared-basis",
        "graph-low-rank",
    ):
        assert pname in pass_names

    from kiri.kit import build_opt_pipeline

    dsl = build_opt_pipeline(
        hot_vocab_ratio=0.1,
        hot_embedding_precision="fp16",
        cold_embedding_precision="2bit",
        low_rank_weight_budget=0.75,
        share_linear_basis=True,
        shared_basis_rank_ratio=0.5,
        dedup_scaled_weights=True,
        specialize_decode=True,
    )
    assert "graph-low-rank<budget=0.75>" in dsl
    assert "graph-shared-basis<rank_ratio=0.5>" in dsl
    assert "graph-zipf-embed<hot_ratio=0.1;hot_mode=fp16;cold_mode=2bit" in dsl
    assert "weight-dedup<dedup_scaled=1>" in dsl
    assert dsl.endswith(",specialize-fn")

    # targets
    b = io.StringIO()
    with redirect_stdout(b):
        cli_main(["list", "targets", "--json"])
    assert json.loads(b.getvalue())

    # profiles rich + show
    b = io.StringIO()
    with redirect_stdout(b):
        cli_main(["list", "profiles", "qwen3", "--show", "compact", "--json"])
    prof = json.loads(b.getvalue())
    assert prof["default"] == "2bit"

    b = io.StringIO()
    with redirect_stdout(b):
        cli_main(["list", "profiles", "qwen3"])
    assert "hero" in b.getvalue() and "compact" in b.getvalue()


def test_build_opt_info_bench_json_and_rich(tmp_path: Path) -> None:
    # Build via a custom .py ModelAdapter with --polish --eval --verify --json
    recipe_py = tmp_path / "mini_recipe.py"
    recipe_py.write_text(
        """
import torch, torch.nn as nn
from kiri.kit import GraphFn, ModelAdapter

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 32, bias=False)
    def forward(self, x):
        return self.proj(x)

class TinyRecipe(ModelAdapter):
    name = "tiny-cli-test"
    def load(self, ckpt, **kwargs):
        torch.manual_seed(0)
        return TinyNet().eval()
    def optimize(self, model, *, profile=None, polish=False, device="auto", **kwargs):
        with torch.no_grad():
            model.proj.weight.mul_(1.5 if polish else 1.0)
        return model
    def evaluate(self, model, **kwargs):
        return {"ok": True}
    def functions(self, model, **kwargs):
        return [GraphFn(name="main", module=model, inputs={"x": torch.randn(1, 4, 32)}, outputs=["y"], dynamic={"x": {1: "T"}}, max_dims={"T": 32})]
""",
        encoding="utf-8",
    )
    bundle = tmp_path / "bundle"
    buf = io.StringIO()
    with redirect_stdout(buf):
        cli_main(["build", str(recipe_py), "--ckpt", "unused", "-o", str(bundle), "--polish", "--eval", "-O", "none", "--verify", "--json"])
    res = json.loads(buf.getvalue())
    assert res["pytorch_optimized"] is True and res["polish"] is True and res["eval"]["ok"] is True
    assert res["verify"]["main"]["finite"] is True

    # info (Rich & JSON)
    ib = io.StringIO()
    with redirect_stdout(ib):
        cli_main(["info", str(bundle), "--json"])
    info = json.loads(ib.getvalue())
    assert info["kind"] == "graph_ir" and "main" in info["functions"]

    ib_rich = io.StringIO()
    with redirect_stdout(ib_rich):
        cli_main(["info", str(bundle)])
    assert "tiny-cli-test" in ib_rich.getvalue()

    # opt (bundle dir accepted directly)
    opt_dir = tmp_path / "bundle_opt"
    ob = io.StringIO()
    with redirect_stdout(ob):
        cli_main(["opt", str(bundle), "-o", str(opt_dir), "--precision", "4bit", "--min-layer-size", "64", "--json"])
    orep = json.loads(ob.getvalue())
    assert orep["verified"] is True

    # bench (unified bundle benchmark)
    bb = io.StringIO()
    with redirect_stdout(bb):
        cli_main(["bench", str(opt_dir), "--warmup", "1", "--iters", "2", "--json"])
    brep = json.loads(bb.getvalue())
    assert brep["mode"] == "function" and brep["median_ms"] > 0.0


def test_skills_print_json_path_and_install(tmp_path: Path) -> None:
    # raw SKILL.md
    b_raw = io.StringIO()
    with redirect_stdout(b_raw):
        cli_main(["skills", "--raw"])
    assert "name: kiri-optimize" in b_raw.getvalue()

    # --all --raw includes references
    b_all = io.StringIO()
    with redirect_stdout(b_all):
        cli_main(["skills", "--all", "--raw"])
    all_txt = b_all.getvalue()
    assert "references/cli_reference.md" in all_txt
    assert "references/flags_and_levers.md" in all_txt

    # --path
    b_path = io.StringIO()
    with redirect_stdout(b_path):
        cli_main(["skills", "--path"])
    sdir = Path(b_path.getvalue().strip())
    assert sdir.is_dir() and (sdir / "SKILL.md").is_file()

    # --json
    b_json = io.StringIO()
    with redirect_stdout(b_json):
        cli_main(["skills", "--json"])
    payload = json.loads(b_json.getvalue())
    assert payload["name"] == "kiri-optimize"
    assert "SKILL.md" in payload["files"]
    assert "references/cli_reference.md" in payload["files"]
    assert "references/flags_and_levers.md" in payload["files"]
    assert "references/verification_and_runtime.md" in payload["files"]

    # install, refuse overwrite without --force, succeed with --force
    dest_root = tmp_path / "agent_skills"
    b_inst = io.StringIO()
    with redirect_stdout(b_inst):
        cli_main(["skills", "install", "-o", str(dest_root), "--json"])
    inst = json.loads(b_inst.getvalue())
    dest = Path(inst["destination"])
    assert (dest / "SKILL.md").is_file()
    assert (dest / "references" / "cli_reference.md").is_file()

    with pytest.raises(SystemExit):
        cli_main(["skills", "install", "-o", str(dest_root)])

    b_inst2 = io.StringIO()
    with redirect_stdout(b_inst2):
        cli_main(["skills", "install", "-o", str(dest_root), "--force", "--json"])
    assert json.loads(b_inst2.getvalue())["name"] == "kiri-optimize"


def test_run_tensor_and_llm_and_task_detection(tmp_path: Path) -> None:
    from kiri.runner import detect_bundle_task
    from examples.qwen3.export import export_qwen3_bundle
    from examples.qwen3.model import Qwen3Config, Qwen3ForCausalLM

    assert detect_bundle_task({"pipeline": {"type": "autoregressive"}, "metadata": {"chat_template": "chatml"}, "functions": {"decode_step": {}}}) == "llm"
    assert detect_bundle_task({"pipeline": {"type": "streaming_transducer"}, "functions": {"encoder_chunk": {}, "joiner": {}}}) == "asr"
    assert detect_bundle_task({"pipeline": {"type": "single"}, "functions": {"dit_velocity_step": {}, "dac_decode": {}}}) == "tts"
    assert detect_bundle_task({"pipeline": {"type": "single"}, "functions": {"main": {}}}) == "tensor"

    # Generic tensor run + .npz save
    from kiri_runtime import export_kiri_bundle

    class TinyMul(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(16, 8, bias=False)
        def forward(self, x):
            return self.proj(x)

    t_dir = tmp_path / "tensor_bundle"
    export_kiri_bundle(
        {"main": {"model": TinyMul().eval(), "example_inputs": torch.randn(1, 4, 16), "input_names": ["x"], "output_names": ["y"]}},
        t_dir,
        name="tiny_mul",
    )
    out_npz = tmp_path / "tensor_out.npz"
    tb = io.StringIO()
    with redirect_stdout(tb):
        cli_main(["run", str(t_dir), "--input", "x=randn", "-o", str(out_npz), "--json"])
    trep = json.loads(tb.getvalue())
    assert trep["task"] == "tensor"
    assert out_npz.is_file()
    assert all(meta["finite"] for meta in trep["outputs"].values())

    # Tiny autoregressive LLM run via --prompt-ids
    torch.manual_seed(0)
    q_cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=32, tie_word_embeddings=True, bos_token_id=1, eos_token_id=2,
    )
    q_dir = tmp_path / "llm_bundle"
    export_qwen3_bundle(Qwen3ForCausalLM(q_cfg).eval(), q_dir, max_seq_len=32, activation_dtype="f32")

    lb = io.StringIO()
    with redirect_stdout(lb):
        cli_main(["run", str(q_dir), "--prompt-ids", "1,2,3,4", "--max-tokens", "4", "--json"])
    lrep = json.loads(lb.getvalue())
    assert lrep["task"] == "llm"
    assert lrep["generated_tokens"] >= 1
    assert lrep["tok_per_s"] > 0.0


def test_adapter_entry_point_discovery_and_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata
    import kiri.kit as kit

    class _DummyAdapter(kit.ModelAdapter):
        name = "dummy-ep-plugin"
        description = "Dummy entry-point plugin"

    class _FakeEP:
        name = "dummy-ep-plugin"
        def load(self):
            return _DummyAdapter

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: [_FakeEP()] if group == "kiri.adapters" else [],
    )
    monkeypatch.setattr(kit, "_ADAPTERS_DISCOVERED", False)
    monkeypatch.delitem(kit._ADAPTER_REGISTRY, "dummy-ep-plugin", raising=False)

    adapters = {a["name"]: a for a in kit.list_adapters()}
    assert "dummy-ep-plugin" in adapters
    assert "qwen3" in adapters
    assert "laya" in adapters

    kit._ADAPTER_REGISTRY.pop("dummy-ep-plugin", None)
