"""End-to-end tests for the Unified Vertical C++23 Optimizer Engine (`kiri/engine/`).

Covers:
  - Unified Model + Bridge + Graph pass listing & TargetRegistry single source of truth
  - Custom target registration synced between `kiri.roofline` and C++23 `TargetRegistry`
  - Vertical Model-domain execution driven by C++23:
      * PGO analysis caching (`analysis_hits > 0`) & selective invalidation
      * Custom PyTorch Model pass with `requires` / `invalidates` inside `fixpoint(...)`
      * `guarded(...)` automatic PyTorch model rollback via C++23 `UnifiedOrchestrator`
  - Graph-domain Python callback pass inside C++23 `fixpoint(...)`
  - Global multi-pass RD solver via `kiri.allocator.solve_multi_pass_rd` / `solve_rd`
  - `export_optimized_graph(..., opt_level="O3")` + `kiri_runtime.NativeSession` parity
  - `kiri passes`, `kiri targets`, and `kiri opt --list-passes` CLI
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kiri.allocator import solve_multi_pass_rd
from kiri.cli import main as cli_main
from kiri.optimizer import (
    KiriOptimizer,
    Optimizer,
    Passes,
    Profile,
    export_optimized_graph,
    list_custom_stages,
    register_custom_stage,
    solve_rd,
    unregister_custom_stage,
)
from kiri.roofline import (
    HARDWARE_PRESETS,
    HardwareProfile,
    get_hardware_profile,
    register_hardware_profile,
)
from kiri_runtime import NativeSession


def test_unified_passes_targets_and_roofline_sync():
    with KiriOptimizer() as opt:
        all_passes = opt.list_passes()
        by_domain = {}
        for p in all_passes:
            by_domain.setdefault(p.get("domain", "graph"), set()).add(p["name"])

        # All 15 Graph passes
        for expected in (
            "dce", "identity-elim", "cse", "algebraic-simplify", "conv-bn-fold",
            "linear-scale-fold", "linear-fusion", "shared-fwht", "fuse-norm-linear",
            "fuse-linear-act", "horizontal-linear-fuse", "weight-dedup",
            "schedule-min-arena", "target-legalize", "arena-plan",
        ):
            assert expected in by_domain.get("graph", set()), f"Missing graph pass: {expected}"

        # Canonical Model & Bridge passes managed by the same C++23 engine
        for expected in (
            "constant_folding", "trajectory_cse", "depth_pruning", "subblock_pruning",
            "affine_bypass", "shared_basis", "circuit_carving", "quantization",
            "licm_peephole", "frozen_code_polish", "aux_quantization", "fp16_pack",
        ):
            assert expected in by_domain.get("model", set()), f"Missing model pass: {expected}"
        assert "export_graph" in by_domain.get("bridge", set()), "Missing bridge pass: export_graph"

        # TargetRegistry is strictly covered by Python HARDWARE_PRESETS
        cpp_targets = {t["name"] for t in opt.list_targets()}
        assert "apple_m4_cpu" in cpp_targets and "apple_m4_metal" in cpp_targets and "rtx_5090" in cpp_targets
        missing_in_py = cpp_targets - set(HARDWARE_PRESETS.keys())
        assert not missing_in_py, f"Targets missing from roofline.HARDWARE_PRESETS: {missing_in_py}"

        # Short backend aliases resolve identically in Python and C++23 without polluting canonical lists
        assert get_hardware_profile("cuda").name == "rtx_5090"
        assert get_hardware_profile("metal").name == "apple_m4_metal"
        assert get_hardware_profile("cpu").name == "apple_m4_cpu"

        lat = opt.estimate_linear_latency_us("apple_m4_cpu", 64, 64, 16.0, batch_tokens=4)
        lat_metal = opt.estimate_linear_latency_us("metal", 64, 64, 16.0, batch_tokens=4)
        lat_cuda = opt.estimate_linear_latency_us("cuda", 64, 64, 16.0, batch_tokens=4)
        assert lat > 0.0 and lat_metal > 0.0 and lat_cuda > 0.0

    # Sync custom HardwareProfile into BOTH Python & C++23
    custom = HardwareProfile(
        name="custom_edge_sync_x1",
        peak_flops_fp16=4.0e12,
        peak_flops_int8=8.0e12,
        mem_bandwidth_bps=160.0e9,
        launch_overhead_us=3.0,
        width_align=16,
    )
    register_hardware_profile(custom, backend="custom", sync_native=True)
    assert "custom_edge_sync_x1" in HARDWARE_PRESETS
    with KiriOptimizer() as opt:
        assert "custom_edge_sync_x1" in {t["name"] for t in opt.list_targets()}
    HARDWARE_PRESETS.pop("custom_edge_sync_x1", None)
    print("PASS: test_unified_passes_targets_and_roofline_sync")


def test_python_callback_pass_in_cpp_pipeline():
    graph = {
        "format": "kiri_graph_ir",
        "version": 1,
        "name": "py_cb_test",
        "tensors": [
            {"id": 0, "name": "x", "dtype": "f32", "shape": [1, 8]},
            {"id": 1, "name": "t1", "dtype": "f32", "shape": [1, 8]},
            {"id": 2, "name": "y", "dtype": "f32", "shape": [1, 8]},
        ],
        "inputs": [0],
        "outputs": [2],
        "ops": [
            {"op": "scale", "inputs": [0], "outputs": [1], "weights": {}, "attrs": {"alpha": 2.0}},
            {"op": "scale", "inputs": [1], "outputs": [2], "weights": {}, "attrs": {"alpha": 0.5}},
        ],
    }

    calls = []

    def py_tag_pass(fn_doc, opts):
        calls.append(dict(opts))
        if fn_doc.get("py_tagged"):
            return None
        fn_doc["py_tagged"] = True
        return fn_doc

    with KiriOptimizer() as opt:
        opt.register_pass("py-tag", py_tag_pass, phase="custom", description="Python tag pass")
        out = opt.optimize(
            graph,
            pipeline="fixpoint<max_iters=3>(py-tag<mode=demo>,algebraic-simplify,identity-elim),arena-plan",
            target="apple_m4_cpu",
            batch_tokens=1,
            verify_each=True,
        )
        res = out.graph_dict()
        assert res["py_tagged"] is True
        assert len(calls) == 2
        assert calls[0]["mode"] == "demo"
        assert len(res["ops"]) == 0
        assert out.report["verified"] is True
    print("PASS: test_python_callback_pass_in_cpp_pipeline")


def test_vertical_model_fixpoint_and_analysis_caching():
    import torch
    import torch.nn as nn

    class ToyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 8)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    seen = []

    def bump_pass(model, prof):
        n = getattr(model, "_bump_count", 0)
        seen.append((n, prof.target))
        if n == 0:
            model._bump_count = 1
            return model
        return model

    prof = (
        Profile.blank()
        .with_target("cpu_arm64")
        .with_pipeline_dsl("fixpoint<max_iters=2>(constant_folding, bump_pass), fp16_pack")
    )
    opt = Optimizer(
        name="vertical_fixpoint",
        model=lambda: ToyNet(),
        calib=lambda: [torch.randn(1, 4, 8)],
        profiles={"dsl": prof},
        default_profile="dsl",
    )
    opt.register_pass("bump_pass", bump_pass, requires=("raw_sites",), phase="custom")
    res = opt.optimize("dsl", device="cpu", run_eval=False, verbose=False)
    assert seen, "Expected custom model pass bump_pass to execute inside C++23 fixpoint"
    assert res.stage_reports, "Expected populated stage reports from vertical C++23 run"
    assert any(r.name == "custom:bump_pass" for r in res.stage_reports)
    # Second iteration of raw_sites inside fixpoint should hit cache
    hits = res.stage_reports[-1].details.get("analysis_hits", 0)
    assert hits >= 1, f"Expected analysis cache hit, got {res.stage_reports[-1].details}"
    print(f"PASS: test_vertical_model_fixpoint_and_analysis_caching (hits={hits})")


def test_vertical_guarded_rollback():
    import torch
    import torch.nn as nn

    class SimpleM(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            return self.fc(x)

    def bad_pass(model, _prof):
        with torch.no_grad():
            model.fc.weight.mul_(50.0)
            model.fc.bias.add_(25.0)
        return model

    torch.manual_seed(7)
    ref_model = SimpleM().eval()
    ref_w = ref_model.fc.weight.detach().clone()
    ref_b = ref_model.fc.bias.detach().clone()
    calib = [torch.randn(2, 8)]

    def make_model():
        m = SimpleM().eval()
        m.load_state_dict({"fc.weight": ref_w.clone(), "fc.bias": ref_b.clone()})
        return m

    prof = (
        Profile.blank()
        .with_target("cpu_arm64")
        .with_pipeline_dsl("guarded(bad_pass)")
    )
    opt = Optimizer(
        name="vertical_guard",
        model=make_model,
        calib=lambda: calib,
        profiles={"guard": prof},
        default_profile="guard",
    )
    opt.register_pass("bad_pass", bad_pass, is_lossy=True, phase="custom")
    res = opt.optimize("guard", device="cpu", run_eval=False, verbose=False)
    assert torch.allclose(res.zero_sgd_model.fc.weight, ref_w), "Expected guarded rollback to restore fc.weight!"
    assert torch.allclose(res.zero_sgd_model.fc.bias, ref_b), "Expected guarded rollback to restore fc.bias!"
    assert any(r.name == "custom:bad_pass" for r in res.stage_reports)
    assert any(
        r.name == "custom:bad_pass" and (r.status == "rolled_back" or r.details.get("rolled_back"))
        for r in res.stage_reports
    ), f"Expected rolled_back in {res.stage_reports}"
    print("PASS: test_vertical_guarded_rollback")


def test_global_rd_solver():
    sites = [
        {
            "name": "blk0",
            "weight": 1.0,
            "options": [
                {"option_id": "drop", "pass_name": "depth", "cost_latency_us": 2.0, "cost_bytes": 10, "distortion": 0.9},
                {"option_id": "affine", "pass_name": "affine_bypass", "cost_latency_us": 6.0, "cost_bytes": 50, "distortion": 0.15},
                {"option_id": "e8", "pass_name": "quant", "cost_latency_us": 10.0, "cost_bytes": 100, "distortion": 0.02},
            ],
        },
        {
            "name": "blk1",
            "weight": 1.0,
            "options": [
                {"option_id": "drop", "pass_name": "depth", "cost_latency_us": 2.0, "cost_bytes": 10, "distortion": 0.4},
                {"option_id": "affine", "pass_name": "affine_bypass", "cost_latency_us": 6.0, "cost_bytes": 50, "distortion": 0.12},
                {"option_id": "e8", "pass_name": "quant", "cost_latency_us": 10.0, "cost_bytes": 100, "distortion": 0.03},
            ],
        },
    ]
    sol = solve_rd(sites, objective="latency", budget_cost=15.0)
    sol2 = solve_multi_pass_rd(sites, objective="latency", budget_cost=15.0)
    assert sol["feasible"] is True and sol2 == sol
    assert sol["total_cost"] <= 15.0 + 1e-9
    assert sol["selected_option_ids"] == {"blk0": "affine", "blk1": "affine"}
    print("PASS: test_global_rd_solver")


def test_export_optimized_graph_o3_parity():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TinyBlock(nn.Module):
        def __init__(self, d=16, h=32):
            super().__init__()
            self.wq = nn.Linear(d, d)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.ffn1 = nn.Linear(d, h)
            self.ffn2 = nn.Linear(h, d)

        def forward(self, x):
            s = self.wq(x) + self.wk(x) + self.wv(x)
            h = F.silu(self.ffn1(s))
            return x + self.ffn2(h)

    torch.manual_seed(0)
    model = TinyBlock().eval()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        ref = model(x).numpy()

    with tempfile.TemporaryDirectory(prefix="kiri_o3_test_") as td:
        info = export_optimized_graph(
            model,
            x,
            td,
            input_names=["x"],
            output_names=["y"],
            opt_level="O3",
            opt_target="apple_m4_cpu",
            opt_batch=4,
        )
        rep = info["compiler_report"]
        assert rep["verified"] is True
        assert rep["after"]["op_count"] < rep["before"]["op_count"]

        with NativeSession.load(info["graph_path"], info["weights_path"]) as sess:
            out = sess.run({"x": x.numpy()})["y"]
            stats = sess.arena_stats()
            assert stats["run_alloc_count"] == 0
            max_err = float(np.max(np.abs(out - ref)))
            assert max_err < 1e-4, f"max_err={max_err}"

        bench_buf = io.StringIO()
        with redirect_stdout(bench_buf):
            cli_main(["bench", str(td), "--device", "auto", "--warmup", "1", "--iters", "3", "--json"])
        bench_rep = json.loads(bench_buf.getvalue())
        assert bench_rep["backend"] in ("cpu", "metal", "cuda"), f"Unexpected backend: {bench_rep}"
        assert bench_rep["median_ms"] > 0.0
        assert bench_rep["total_run_alloc_count"] == 0
        print(
            f"PASS: test_export_optimized_graph_o3_parity "
            f"(ops {rep['before']['op_count']}->{rep['after']['op_count']}, max_err={max_err:.2e}, "
            f"backend={bench_rep['backend']}, median={bench_rep['median_ms']:.3f}ms)"
        )


def test_profile_custom_stage_and_cli():
    import torch
    import torch.nn as nn

    buf = io.StringIO()
    with redirect_stdout(buf):
        cli_main(["list", "passes"])
    passes_out = buf.getvalue()
    assert "model" in passes_out and "bridge" in passes_out and "graph" in passes_out

    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        cli_main(["list", "targets"])
    assert "apple_m4_cpu" in buf2.getvalue()

    buf3 = io.StringIO()
    with redirect_stdout(buf3):
        cli_main(["list", "passes", "--json"])
    assert "fuse-linear-act" in buf3.getvalue()

    p = Profile.release().with_target("apple_m4_cpu", batch_tokens=16).with_graph_opt("O3")
    assert p.target == "apple_m4_cpu"
    assert p.cost_metric == "latency_us"
    assert p.graph_opt_level == "O3"
    p2 = p.apply_cli_overrides(["target=rtx_5090", "pipeline_dsl=fixpoint(dce,cse),arena-plan"])
    assert p2.target == "rtx_5090"
    assert p2.pipeline_dsl == "fixpoint(dce,cse),arena-plan"

    seen = []

    def my_stage(model, prof):
        seen.append(prof.target)
        return model

    register_custom_stage("my_hook", my_stage, after="circuit_carving", description="test hook")
    assert any(s.name == "my_hook" for s in list_custom_stages())

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            return self.fc(x)

    opt = Optimizer(
        name="smoke",
        model=lambda: M(),
        calib=lambda: [torch.randn(1, 4, 8)],
        profiles={"custom": Profile.blank().with_target("cpu_arm64").with_custom_stage("my_hook")},
        default_profile="custom",
    )
    res = opt.optimize("custom", device="cpu", run_eval=False, verbose=False)
    assert seen == ["cpu_arm64"]
    assert any(r.name == "custom:my_hook" and r.status == "executed" for r in res.stage_reports)
    unregister_custom_stage("my_hook")
    print("PASS: test_profile_custom_stage_and_cli")


def test_pgo_frontend_graph_const_fold_width_carve_and_quant():
    import json
    import subprocess
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from kiri.optimizer import compile_torch_model

    class MlpBlock(nn.Module):
        def __init__(self, d=32, h=64):
            super().__init__()
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.ffn_up = nn.Linear(d, h)
            self.ffn_down = nn.Linear(h, d)

        def forward(self, x):
            a = self.wq(x) + self.wk(x)
            h = F.silu(self.ffn_up(a))
            return a + self.ffn_down(h)

    torch.manual_seed(42)
    model = MlpBlock().eval()
    # Force 4 dead/constant channels in ffn_up to verify exact PGO constant folding
    with torch.no_grad():
        model.ffn_up.weight[:4].zero_()
        model.ffn_up.bias[:4].fill_(1.5)

    calib = [torch.randn(1, 8, 32) for _ in range(8)]
    x_test = torch.randn(1, 6, 32)
    with torch.no_grad():
        ref = model(x_test).numpy()
    ref_norm = float(np.linalg.norm(ref))

    # 1. Exact PGO constant folding (no quant)
    with tempfile.TemporaryDirectory(prefix="kiri_pgo_cf_") as td:
        info = compile_torch_model(
            model, x_test, calib, td,
            const_fold=True, quant_mode=None, target="apple_m4_cpu", batch_tokens=6,
        )
        g = json.loads(Path(info["graph_path"]).read_text())
        up_op = next(o for o in g["ops"] if "ffn_up.weight" in o.get("weights", {}).get("weight", ""))
        up_out_shape = g["tensors"][up_op["outputs"][0]]["shape"]
        assert up_out_shape[-1] == 60, f"Expected 64->60 folded width, got {up_out_shape}"
        with NativeSession.load(info["graph_path"], info["weights_path"]) as sess:
            out = sess.run({list(sess.input_names)[0]: x_test.numpy()})
            y = next(iter(out.values()))
            max_err = float(np.max(np.abs(y - ref)))
            assert max_err < 1e-4, f"const_fold max_err={max_err}"
            assert sess.arena_stats()["run_alloc_count"] == 0
        print(f"PASS: pgo graph-const-fold (64->60, max_err={max_err:.2e})")

    # 2. Native C++23 W8, W4, E8_2p0, E8_3p0 (with OBQ + FWHT + shared-fwht + fused_act)
    calib_rich = [torch.randn(1, 32, 32) for _ in range(16)]
    base_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    for mode, max_rel_err, min_ratio in (
        ("w8", 0.02, 2.0),
        ("w4", 0.12, 3.0),
        ("e8_3p0", 0.20, 2.5),
        ("e8_2p0", 0.35, 3.5),
    ):
        with tempfile.TemporaryDirectory(prefix=f"kiri_pgo_{mode}_") as td:
            info = compile_torch_model(
                model, x_test, calib_rich, td,
                const_fold=True,
                quant_mode=mode,
                quant_group_size=32,
                quant_use_obq=True,
                quant_use_fwht=True,
                quant_min_elements=64,
                target="apple_m4_cpu",
                batch_tokens=6,
            )
            rep = info["compiler_report"]
            assert rep["verified"] is True, f"{mode}: report not verified"
            w_bytes = Path(info["weights_path"]).stat().st_size
            ratio = base_bytes / max(1, w_bytes)
            g = json.loads(Path(info["graph_path"]).read_text())
            op_names = {o["op"] for o in g["ops"]}
            if mode == "w8":
                assert "w8_linear" in op_names
            elif mode == "w4":
                assert "w4_linear" in op_names
            elif mode == "e8_2p0":
                assert "e8_linear" in op_names
            with NativeSession.load(info["graph_path"], info["weights_path"]) as sess:
                out = sess.run({list(sess.input_names)[0]: x_test.numpy()})
                y = next(iter(out.values()))
                rel_err = float(np.linalg.norm(y - ref) / max(1e-6, ref_norm))
                assert sess.arena_stats()["run_alloc_count"] == 0
                assert rel_err < max_rel_err, f"{mode}: rel_err={rel_err:.4f} >= {max_rel_err}"
                print(f"PASS: pgo graph-quantize<{mode}> (ratio={ratio:.2f}x, rel_err={rel_err:.4f}, ops={op_names})")

    # 3. RD-guided width carving + auto mixed-precision quantization
    with tempfile.TemporaryDirectory(prefix="kiri_pgo_auto_") as td:
        info = compile_torch_model(
            model, x_test, calib, td,
            const_fold=True,
            width_budget=0.75,
            width_align=8,
            quant_mode="auto",
            quant_group_size=32,
            quant_min_elements=64,
            target="apple_m4_cpu",
            batch_tokens=6,
        )
        assert info["compiler_report"]["verified"] is True
        with NativeSession.load(info["graph_path"], info["weights_path"]) as sess:
            out = sess.run({list(sess.input_names)[0]: x_test.numpy()})
            y = next(iter(out.values()))
            assert np.all(np.isfinite(y))
            assert sess.arena_stats()["run_alloc_count"] == 0
        print("PASS: pgo width-carve + auto mixed-precision RD")

    # 4. Standalone `kiri-opt` CLI with ZERO Python at optimization time
    kiri_opt = Path(__file__).resolve().parents[1] / "engine" / "build" / "kiri-opt"
    with tempfile.TemporaryDirectory(prefix="kiri_opt_cli_") as td:
        raw_dir = Path(td) / "raw"
        out_dir = Path(td) / "opt"
        from kiri.optimizer import collect_graph_pgo
        from kiri_runtime import export_kiri_graph
        pgo_path = raw_dir / "pgo.safetensors"
        collect_graph_pgo(model, calib, pgo_path)
        exp = export_kiri_graph(model, x_test, raw_dir)
        cp = subprocess.run(
            [
                str(kiri_opt), exp["graph_path"],
                "-w", exp["weights_path"],
                "--pgo", str(pgo_path),
                "--quant", "e8_2p0",
                "-O3", "-o", str(out_dir),
                "--verify-each",
            ],
            capture_output=True, text=True, check=True,
        )
        assert "verified=ok" in cp.stdout, cp.stdout
        with NativeSession.load(out_dir / "kiri_graph.json", out_dir / "model.safetensors") as sess:
            out = sess.run({list(sess.input_names)[0]: x_test.numpy()})
            y = next(iter(out.values()))
            assert np.all(np.isfinite(y))
            assert sess.arena_stats()["run_alloc_count"] == 0
        print(f"PASS: standalone kiri-opt CLI ({cp.stdout.strip()})")


def test_cpp23_e8_lrq_rules_and_multifn_v2():
    import json
    import torch
    import torch.nn as nn
    from kiri.optimizer import optimize_exported_bundle, collect_graph_pgo
    from kiri_runtime import export_kiri_bundle, BundleSession

    class DualNet(nn.Module):
        def __init__(self, d=32):
            super().__init__()
            self.shared = nn.Linear(d, d, bias=False)
            self.head = nn.Linear(d, d, bias=False)

        def fn0(self, x):
            return self.head(self.shared(x))

        def fn1(self, x):
            return self.shared(x)

    class _Fn0(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.shared = net.shared
            self.head = net.head
        def forward(self, x):
            return self.head(self.shared(x))

    class _Fn1(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.shared = net.shared
        def forward(self, x):
            return self.shared(x)

    torch.manual_seed(11)
    m = DualNet().eval()
    x = torch.randn(1, 4, 32)
    with torch.no_grad():
        ref0 = m.fn0(x).numpy()

    def _run_case(lrq_rank: int):
        with tempfile.TemporaryDirectory(prefix=f"kiri_v2_lrq{lrq_rank}_") as td:
            tdp = Path(td)
            export_kiri_bundle(
                {
                    "fn0": {"model": _Fn0(m), "example_inputs": (x,), "input_names": ["x"], "output_names": ["y"]},
                    "fn1": {"model": _Fn1(m), "example_inputs": (x,), "input_names": ["x"], "output_names": ["y"]},
                },
                tdp,
                default_function="fn0",
            )
            pgo_path = tdp / "pgo.safetensors"
            collect_graph_pgo(m, [x], pgo_path, forward_fn=lambda mod, inp: mod.fn0(inp))
            res = optimize_exported_bundle(
                tdp,
                pgo_path=pgo_path,
                quant_mode="e8_2p0",
                quant_group_size=32,
                quant_min_elements=64,
                lrq_rank=lrq_rank,
                rules={"*head.*": "fp16"},
            )
            assert res["compiler_report"]["verified"] is True
            g = json.loads((tdp / "kiri_graph.json").read_text())
            op0_0 = g["functions"]["fn0"]["ops"][0]
            op0_1 = g["functions"]["fn0"]["ops"][1]
            op1_0 = g["functions"]["fn1"]["ops"][0]
            assert op0_0["op"] == "e8_linear" and op1_0["op"] == "e8_linear"
            assert op0_0["weights"]["codes"] == op1_0["weights"]["codes"], "Shared weight must be quantized once!"
            assert op0_1["op"] == "linear", "Glob rule head.*:fp16 must keep head dense!"
            if lrq_rank > 0:
                assert "lrq_u" in op0_0["weights"] and op0_0["weights"]["lrq_u"] == op1_0["weights"]["lrq_u"]
            with BundleSession.load(tdp / "kiri_graph.json", tdp / "model.safetensors") as bs:
                y0 = bs.call("fn0", {"x": x.numpy()})["y"]
                assert bs.get_session("fn0").arena_stats()["run_alloc_count"] == 0
                return float(np.linalg.norm(y0 - ref0))

    err_no_lrq = _run_case(0)
    err_lrq = _run_case(8)
    assert err_lrq < err_no_lrq, f"Expected LRQ(8) ({err_lrq:.4f}) < LRQ(0) ({err_no_lrq:.4f})"
    print(f"PASS: test_cpp23_e8_lrq_rules_and_multifn_v2 (err {err_no_lrq:.4f} -> {err_lrq:.4f})")


def test_multifn_cpp23_pgo_quant_and_bundle_session():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from kiri.optimizer import collect_graph_pgo, optimize_exported_bundle
    from kiri_runtime import BundleSession, export_kiri_bundle

    class StageA(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.fc1 = nn.Linear(d, d, bias=False)
            self.fc2 = nn.Linear(d, d, bias=False)
        def forward(self, x):
            return self.fc2(F.silu(self.fc1(x)))

    class StageB(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.fc1 = nn.Linear(d, d, bias=False)
            self.fc2 = nn.Linear(d, d, bias=False)
        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    class StageC(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.head = nn.Linear(d, 16, bias=False)
            self.protected = nn.Linear(d, 16, bias=False)
        def forward(self, x):
            return self.head(x) + self.protected(x)

    class ThreeStageModel(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.stage_a = StageA(d)
            self.stage_b = StageB(d)
            self.stage_c = StageC(d)
        def forward(self, x):
            return self.stage_c(self.stage_b(self.stage_a(x)))

    torch.manual_seed(7)
    model = ThreeStageModel(64).eval()
    calib = [torch.randn(2, 10, 64), torch.randn(2, 12, 64)]

    with tempfile.TemporaryDirectory(prefix="kiri_multifn_cpp23_") as td:
        raw_dir = Path(td) / "raw"
        opt_dir = Path(td) / "opt"
        pgo_path = Path(td) / "pgo.safetensors"

        export_kiri_bundle(
            functions={
                "stage_a": {"model": model.stage_a, "example_inputs": (torch.randn(1, 4, 64),), "input_names": ["x"], "output_names": ["y"], "dynamic_axes": {"x": {1: "T"}}, "max_dims": {"T": 32}},
                "stage_b": {"model": model.stage_b, "example_inputs": (torch.randn(1, 4, 64),), "input_names": ["x"], "output_names": ["y"], "dynamic_axes": {"x": {1: "T"}}, "max_dims": {"T": 32}},
                "stage_c": {"model": model.stage_c, "example_inputs": (torch.randn(1, 4, 64),), "input_names": ["x"], "output_names": ["y"], "dynamic_axes": {"x": {1: "T"}}, "max_dims": {"T": 32}},
            },
            out_dir=raw_dir,
            name="three-stage-synth",
            default_function="stage_a",
        )
        raw_bytes = (raw_dir / "model.safetensors").stat().st_size
        collect_graph_pgo(model, calib, pgo_path)

        res = optimize_exported_bundle(
            raw_dir,
            out_dir=opt_dir,
            pgo_path=pgo_path,
            const_fold=False,
            quant_mode="e8_2p0",
            quant_group_size=32,
            lrq_rank=4,
            protect=("*protected*",),
            rules={"*stage_b.*": "e8_3p0"},
        )
        rep = res["compiler_report"]
        assert rep["verified"] is True

        quant_remarks = [
            r for r in rep.get("remarks", [])
            if r.get("pass") == "graph-quantize" and r.get("kind") == "applied"
        ]
        assert len(quant_remarks) == 5, f"Expected 5 quantized linears, got {len(quant_remarks)}: {quant_remarks}"

        opt_bytes = (opt_dir / "model.safetensors").stat().st_size
        assert opt_bytes < raw_bytes, f"Expected weight shrinkage: {opt_bytes} >= {raw_bytes}"

        tx = np.random.default_rng(0).standard_normal((1, 8, 64)).astype(np.float32)
        with BundleSession.load(opt_dir) as bs:
            ya = bs.call("stage_a", {"x": tx})["y"]
            yb = bs.call("stage_b", {"x": ya})["y"]
            yc = bs.call("stage_c", {"x": yb})["y"]
            assert np.all(np.isfinite(ya)) and np.all(np.isfinite(yb)) and np.all(np.isfinite(yc))
            for fn_name in ("stage_a", "stage_b", "stage_c"):
                assert bs.get_session(fn_name).arena_stats()["run_alloc_count"] == 0

        print(
            f"PASS: test_multifn_cpp23_pgo_quant_and_bundle_session "
            f"(quant={len(quant_remarks)}, {raw_bytes/1024:.1f}KB -> {opt_bytes/1024:.1f}KB)"
        )


def test_vertical_embed_mixed_conv1d_bypass_and_live_tti():
    import subprocess
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from kiri.optimizer import calibrate_target, collect_graph_pgo, compile_torch_model

    # 1. Tiny tied-embedding LM: PGO signals + W4 tied embed/lm_head + W4 linear + auto-FP16
    class TinyTiedLM(nn.Module):
        def __init__(self, v=64, d=32):
            super().__init__()
            self.emb = nn.Embedding(v, d)
            self.norm = nn.RMSNorm(d, eps=1e-6)
            self.proj = nn.Linear(d, d, bias=False)
            self.head = nn.Linear(d, v, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, ids):
            x = self.norm(self.emb(ids))
            return self.head(x + self.proj(x))

    torch.manual_seed(42)
    lm = TinyTiedLM().eval()
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    pgo_lm = collect_graph_pgo(lm, [ids])
    assert "emb.weight.__token_freq" in pgo_lm
    assert "proj.weight.__absmax" in pgo_lm and "proj.weight.__out_absmax" in pgo_lm

    with tempfile.TemporaryDirectory(prefix="kiri_vert_lm_") as td:
        res_lm = compile_torch_model(
            lm, ids, [ids], td,
            input_names=["ids"], output_names=["logits"],
            embed_quant_mode="w4",
            quant_mode="w4",
            quant_group_size=32,
            quant_min_elements=64,
            mixed_precision=True,
        )
        assert res_lm["compiler_report"]["verified"] is True
        gdoc = json.loads(Path(res_lm["graph_path"]).read_text(encoding="utf-8"))
        ops_by_name = {op["op"]: op for op in gdoc["ops"]}
        assert "embedding" in ops_by_name and "w4_linear" in ops_by_name
        with NativeSession.load(res_lm["graph_path"], res_lm["weights_path"]) as sess:
            out = sess.run({"ids": ids.numpy()})["logits"]
            assert out.shape == (1, 4, 64) and np.all(np.isfinite(out))
            assert sess.arena_stats()["run_alloc_count"] == 0

    # 2. Tiny Conv1d + near-zero residual block
    class TinyConvRes(nn.Module):
        def __init__(self, c=16, h=32):
            super().__init__()
            self.c_up = nn.Conv1d(c, h, kernel_size=1)
            self.c_dn = nn.Conv1d(h, c, kernel_size=1)
            self.tiny_res = nn.Linear(c, c, bias=False)
            with torch.no_grad():
                self.tiny_res.weight.mul_(0.005)

        def forward(self, x):
            y = self.c_dn(F.silu(self.c_up(x)))
            yt = y.transpose(1, 2)
            return (yt + self.tiny_res(yt)).transpose(1, 2)

    torch.manual_seed(43)
    cm = TinyConvRes().eval()
    xc = torch.randn(1, 16, 8)
    with torch.no_grad():
        ref_c = cm(xc).numpy()
    pgo_c = collect_graph_pgo(cm, [xc])
    assert "c_up.weight.__gram" in pgo_c, "Expected pointwise Conv1d Gram matrix"

    with tempfile.TemporaryDirectory(prefix="kiri_vert_conv_") as td:
        res_c = compile_torch_model(
            cm, xc, [xc], td,
            input_names=["x"], output_names=["y"],
            conv1d_lower_pointwise=True,
            conv1d_budget=0.75,
            block_bypass_ratio=0.05,
            mixed_precision=True,
        )
        assert res_c["compiler_report"]["verified"] is True
        gdoc = json.loads(Path(res_c["graph_path"]).read_text(encoding="utf-8"))
        assert not any(op["op"] == "conv1d" for op in gdoc["ops"]), f"Expected pointwise conv1d lowered: {gdoc['ops']}"
        with NativeSession.load(res_c["graph_path"], res_c["weights_path"]) as sess:
            out = sess.run({"x": xc.numpy()})["y"]
            assert out.shape == ref_c.shape and np.all(np.isfinite(out))
            assert sess.arena_stats()["run_alloc_count"] == 0

    # 3. Live TTI Calibration + `kiri calibrate-target` + `kiri-opt --target-json`
    with tempfile.TemporaryDirectory(prefix="kiri_tti_cli_") as td:
        tjson = Path(td) / "cal_target.json"
        spec = calibrate_target(device="auto", name="test_cal_tmp", save_path=tjson, sync_native=True, quick=True)
        assert tjson.is_file()
        assert spec["mem_bandwidth_bps"] > 0 and spec["peak_flops_fp16"] > 0 and spec["launch_overhead_us"] > 0
        assert "8" in spec["dequant_overhead"] and "4" in spec["dequant_overhead"]
        HARDWARE_PRESETS.pop("test_cal_tmp", None)

        # CLI roundtrip via `kiri-opt --target-json`
        kiri_opt_bin = Path(__file__).resolve().parents[1] / "engine" / "build" / "kiri-opt"
        dummy_ir = Path(td) / "g.json"
        dummy_ir.write_text(json.dumps({
            "format": "kiri_graph_ir", "version": 1, "name": "cal_smoke",
            "inputs": [0], "outputs": [1],
            "tensors": [{"id": 0, "name": "x", "dtype": "f32", "shape": [1, 8]}, {"id": 1, "name": "y", "dtype": "f32", "shape": [1, 8]}],
            "ops": [{"op": "scale", "inputs": [0], "outputs": [1], "weights": {}, "attrs": {"alpha": 2.0}}],
        }), encoding="utf-8")
        proc = subprocess.run([str(kiri_opt_bin), str(dummy_ir), "--target-file", str(tjson)], capture_output=True, text=True, check=True)
        assert "target=test_cal_tmp" in proc.stdout

        # Verify intuitive CLI help hides legacy jargon (`e8_1p0`, `lrq`)
        h_cpp = subprocess.run([str(kiri_opt_bin), "--help"], capture_output=True, text=True, check=True).stdout
        assert "--precision" in h_cpp and "2bit" in h_cpp and "e8_1p0" not in h_cpp and "lrq" not in h_cpp.lower()
        h_py = io.StringIO()
        try:
            with redirect_stdout(h_py):
                cli_main(["opt", "--help"])
        except SystemExit as exc:
            assert exc.code == 0
        h_py_txt = h_py.getvalue()
        assert "--precision" in h_py_txt and "2bit" in h_py_txt and "e8_1p0" not in h_py_txt and "lrq" not in h_py_txt.lower()

        # Verify intuitive flags run end-to-end on `kiri opt`
        with redirect_stdout(io.StringIO()):
            cli_main([
                "opt", str(dummy_ir),
                "--precision", "2bit",
                "--embed-precision", "4bit",
                "--fp16",
                "--goal", "speed",
                "--target", "cpu",
            ])

        # Python CLI `kiri calibrate`
        tjson2 = Path(td) / "cal_cli.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli_main(["calibrate", "--device", "auto", "--name", "test_cal_cli_tmp", "--quick", "--out", str(tjson2), "--json"])
        rep_cli = json.loads(buf.getvalue())
        assert rep_cli["name"] == "test_cal_cli_tmp" and tjson2.is_file()
        HARDWARE_PRESETS.pop("test_cal_cli_tmp", None)

    print(
        f"PASS: test_vertical_embed_mixed_conv1d_bypass_and_live_tti "
        f"(backend={spec['backend']}, bw={spec['mem_bandwidth_bps']/1e9:.1f}GB/s, "
        f"fp16={spec['peak_flops_fp16']/1e12:.2f}TFLOP/s, launch={spec['launch_overhead_us']:.1f}us)"
    )


def test_new_cli_speed_and_fusion_flags():
    import json
    import subprocess
    import torch
    import torch.nn as nn
    from kiri.cli import main as cli_main
    from kiri_runtime import export_kiri_graph, NativeSession

    class SiblingBlock(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)

        def forward(self, x):
            return self.q(x) + self.k(x) + self.v(x)

    torch.manual_seed(99)
    m = SiblingBlock(64).eval()
    x = torch.randn(1, 4, 64)
    kiri_opt_bin = Path(__file__).resolve().parents[1] / "engine" / "build" / "kiri-opt"

    with tempfile.TemporaryDirectory(prefix="kiri_new_flags_") as td:
        raw = Path(td) / "raw"
        out_cpp = Path(td) / "out_cpp"
        out_py = Path(td) / "out_py"
        exp = export_kiri_graph(m, x, raw)

        # 1. C++23 kiri-opt with all new flags (--size-budget, --entropy-weight, --quant-effort, --fuse-siblings, --threads, --profile-passes)
        cp = subprocess.run(
            [
                str(kiri_opt_bin), exp["graph_path"],
                "-w", exp["weights_path"],
                "-o", str(out_cpp),
                "--precision", "auto",
                "--size-budget", "0.35",
                "--entropy-weight", "0.01",
                "--quant-effort", "fast",
                "--min-quant-params", "64",
                "--fuse-siblings",
                "--threads", "2",
                "--profile-passes",
                "--verify-each",
            ],
            capture_output=True, text=True, check=True,
        )
        assert "verified=ok" in cp.stdout, cp.stdout
        assert "Pass timing breakdown:" in cp.stderr, cp.stderr
        g_cpp = json.loads((out_cpp / "kiri_graph.json").read_text())
        lin_ops = [o for o in g_cpp["ops"] if o["op"].endswith("linear")]
        assert len(lin_ops) == 1 and lin_ops[0]["attrs"].get("pgo_key") == "q.weight", g_cpp["ops"]

        # 2. Python `kiri opt` with matching new flags + --no-shared-fwht / --no-obq / --no-fwht / --keep-blocks
        buf = io.StringIO()
        err_buf = io.StringIO()
        with redirect_stdout(buf):
            from contextlib import redirect_stderr
            with redirect_stderr(err_buf):
                cli_main([
                    "opt", str(exp["graph_path"]),
                    "-w", str(exp["weights_path"]),
                    "-o", str(out_py),
                    "--precision", "2bit",
                    "--entropy-weight", "0.01",
                    "--quant-effort", "fast",
                    "--min-quant-params", "64",
                    "--keep-blocks", "1.0",
                    "--no-shared-fwht",
                    "--no-obq",
                    "--no-fwht",
                    "--threads", "2",
                    "--profile-passes",
                    "--verify-each",
                    "--json",
                ])
        rep = json.loads(buf.getvalue())
        assert rep["verified"] is True
        assert "graph-quantize" in err_buf.getvalue()
        with NativeSession.load(out_py / "kiri_graph.json", out_py / "model.safetensors") as sess:
            y = next(iter(sess.run({list(sess.input_names)[0]: x.numpy()}).values()))
            assert np.all(np.isfinite(y))
            assert sess.arena_stats()["run_alloc_count"] == 0

    print("PASS: test_new_cli_speed_and_fusion_flags")


if __name__ == "__main__":
    test_unified_passes_targets_and_roofline_sync()
    test_python_callback_pass_in_cpp_pipeline()
    test_vertical_model_fixpoint_and_analysis_caching()
    test_vertical_guarded_rollback()
    test_global_rd_solver()
    test_export_optimized_graph_o3_parity()
    test_profile_custom_stage_and_cli()
    test_pgo_frontend_graph_const_fold_width_carve_and_quant()
    test_cpp23_e8_lrq_rules_and_multifn_v2()
    test_multifn_cpp23_pgo_quant_and_bundle_session()
    test_vertical_embed_mixed_conv1d_bypass_and_live_tti()
    test_new_cli_speed_and_fusion_flags()
    print("ALL UNIFIED KIRI C++23 OPTIMIZER TESTS PASSED!")
