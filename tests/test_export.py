"""Tests for ONNX/CoreML edge exporters & benchmarking (kiri/export.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from kiri.export import (
    _EDGE_EXPORTERS,
    ExportReport,
    bench_edge,
    export_coreml,
    export_haas_edge,
    export_onnx,
    export_split_edge,
    export_whisper_edge,
    register_edge_exporter,
)


class TinyMLP(nn.Module):
    def __init__(self, d_in: int = 16, d_hid: int = 32, d_out: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def test_bench_edge_pytorch_cpu_and_speedup():
    torch.manual_seed(0)
    big = TinyMLP(16, 128, 8).eval()
    small = TinyMLP(16, 16, 8).eval()
    x = torch.randn(2, 16)

    res = bench_edge(small, x, baseline_model=big, backends=("pytorch_cpu",), iters=10, warmup=3)
    assert "pytorch_cpu" in res
    stats = res["pytorch_cpu"]
    assert stats["p50_ms"] > 0
    assert stats["p95_ms"] >= stats["p50_ms"]
    assert stats["speedup_vs_baseline"] > 0


def test_export_onnx_and_ort_verify(tmp_path: Path):
    pytest.importorskip("onnx")
    model = TinyMLP().eval()
    x = torch.randn(2, 16)
    out_file = tmp_path / "tiny.onnx"

    rep = export_onnx(
        model,
        x,
        out_file,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
        opset_version=17,
        verify=True,
    )
    assert isinstance(rep, ExportReport)
    assert rep.format == "onnx"
    assert out_file.exists()
    assert rep.size_bytes > 0

    ort = pytest.importorskip("onnxruntime")
    assert rep.verified is True
    assert rep.max_abs_diff is not None and rep.max_abs_diff < 1e-4
    assert rep.cosine_sim is not None and rep.cosine_sim > 0.9999

    # Dynamic batch shape check (batch=5 != export batch=2)
    sess = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
    x5 = torch.randn(5, 16)
    with torch.no_grad():
        ref5 = model(x5).numpy()
    out5 = sess.run(None, {"x": x5.numpy()})[0]
    assert out5.shape == (5, 8)
    assert float(abs(ref5 - out5).max()) < 1e-4

    # Bench ORT path
    b_res = bench_edge(out_file, x, backends=("onnxruntime",), iters=10, warmup=3)
    assert "onnxruntime" in b_res
    assert b_res["onnxruntime"]["p50_ms"] > 0


def test_export_onnx_int8_dynamic(tmp_path: Path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    model = TinyMLP(32, 64, 16).eval()
    x = torch.randn(4, 32)
    out_file = tmp_path / "tiny_q8.onnx"
    rep = export_onnx(model, x, out_file, quantize="int8_dynamic", verify=True)
    assert rep.format == "onnx_int8_dynamic"
    assert out_file.exists()
    assert rep.size_bytes > 0
    assert rep.cosine_sim is not None


def test_export_coreml_graceful_fallback(tmp_path: Path):
    model = TinyMLP().eval()
    x = torch.randn(1, 16)
    out_file = tmp_path / "tiny.mlpackage"
    try:
        import coremltools  # noqa: F401
        has_ct = True
    except ImportError:
        has_ct = False

    if not has_ct:
        with pytest.raises(ImportError, match="coremltools"):
            export_coreml(model, x, out_file)
    else:
        rep = export_coreml(model, x, out_file, precision="fp16", verify=False)
        assert rep.format == "coreml_fp16"
        assert rep.size_bytes > 0


def test_compare_outputs_strict_guards():
    # Audit E-4: shape mismatch, NaN, zero-vector cosine, and int64 exact equality
    import numpy as np
    from kiri.export import _compare_outputs, _flatten_outputs

    # Shape mismatch raises even when total element count matches
    with pytest.raises(ValueError, match="shape mismatch"):
        _compare_outputs([np.ones((2, 3), dtype=np.float32)], [np.ones((3, 2), dtype=np.float32)])

    # Output arity mismatch raises
    with pytest.raises(ValueError, match="arity mismatch"):
        _compare_outputs([np.ones((2,))], [np.ones((2,)), np.ones((2,))])

    # Non-finite candidate returns inf diff & 0.0 cosine
    d_nan, c_nan = _compare_outputs(
        [np.array([1.0, 2.0], dtype=np.float32)],
        [np.array([float("nan"), 2.0], dtype=np.float32)],
    )
    assert not np.isfinite(d_nan) and c_nan == 0.0

    # Zero vector vs non-zero vector must NOT report cosine=1.0
    _, c_zero = _compare_outputs(
        [np.array([1.0, 2.0], dtype=np.float32)],
        [np.array([0.0, 0.0], dtype=np.float32)],
    )
    assert c_zero == 0.0

    # Large int64 IDs preserve exact dtype & reject off-by-one
    ref_i = _flatten_outputs(torch.tensor([10**15 + 1], dtype=torch.int64))
    cand_i = _flatten_outputs(torch.tensor([10**15 + 2], dtype=torch.int64))
    assert ref_i[0].dtype == np.int64
    d_int, c_int = _compare_outputs(ref_i, cand_i)
    assert d_int == 1.0 and c_int == 0.0


def test_export_onnx_unused_input_and_temp_isolation(tmp_path: Path):
    # Audit E-5 & E-7: pruned unused input gets right named feed; existing .fp32.onnx is untouched
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    class UnusedFirst(nn.Module):
        def forward(self, unused: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    out_file = tmp_path / "model.onnx"
    sentinel_fp32 = tmp_path / "model.fp32.onnx"
    sentinel_fp32.write_bytes(b"SENTINEL")

    rep = export_onnx(
        UnusedFirst().eval(),
        (torch.tensor([1.0]), torch.tensor([7.0])),
        out_file,
        input_names=["unused", "x"],
        output_names=["y"],
        verify=True,
    )
    assert rep.verified is True
    assert sentinel_fp32.read_bytes() == b"SENTINEL"


def test_export_onnx_quantized_linear_int4_and_int8_dynamic(tmp_path: Path):
    # Audit E-1 & E-3: packed INT4 auto-bumps opset>=18; int8_dynamic materializes & verifies qops > 0
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    quant_mod = pytest.importorskip("kiri.quant")
    from kiri.export import _count_quantized_onnx_ops

    class QWrap(nn.Module):
        def __init__(self, in_f: int, out_f: int, gs: int) -> None:
            super().__init__()
            lin = nn.Linear(in_f, out_f, bias=True)
            self.q = quant_mod.quantize_linear_module(lin, quant_mod.QuantSpec(bits=4, group_size=gs))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.q(x)

    # E-1: opset=17 auto-bumps to 18 for packed INT4
    m4 = QWrap(7, 5, 3).eval()
    rep4 = export_onnx(m4, torch.randn(2, 7), tmp_path / "q4.onnx", opset_version=17, verify=True)
    assert rep4.verified is True
    assert any("18" in n for n in rep4.notes)

    # E-3: int8_dynamic on QuantizedLinear materializes FP32 initializer & produces real integer ops > 0
    m64 = QWrap(64, 32, 4).eval()
    out_q8 = tmp_path / "q4_to_q8.onnx"
    rep8 = export_onnx(m64, torch.randn(4, 64), out_q8, quantize="int8_dynamic", verify=True)
    assert rep8.verified is True
    assert _count_quantized_onnx_ops(onnx.load(str(out_q8))) > 0

    # E-3: model with 0 quantizable ops must raise RuntimeError
    class PureRelu(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(x)

    with pytest.raises(RuntimeError, match="0 quantized integer ops"):
        export_onnx(PureRelu().eval(), torch.randn(2, 4), tmp_path / "no_ops.onnx", quantize="int8_dynamic", verify=False)


def test_export_split_edge_and_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class TwoStageToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stage1 = nn.Linear(8, 6)
            self.stage2 = nn.Linear(6, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.stage2(torch.relu(self.stage1(x)))

    model = TwoStageToy().eval()
    x1 = torch.randn(2, 8)
    x2 = torch.randn(2, 6)
    subgraphs = [
        {
            "name": "stage1",
            "module": model.stage1,
            "example_inputs": (x1,),
            "input_names": ["x"],
            "output_names": ["h"],
            "dynamic_axes": {"x": {0: "batch"}, "h": {0: "batch"}},
        },
        {
            "name": "stage2",
            "filename_stem": "custom_head",
            "module": model.stage2,
            "example_inputs": (x2,),
            "input_names": ["h"],
            "output_names": ["y"],
        },
    ]

    saved_exporters = dict(_EDGE_EXPORTERS)
    try:
        # Built-in split exporters are registered at module init
        assert "haas" in _EDGE_EXPORTERS
        assert "whisper" in _EDGE_EXPORTERS

        def _custom_exporter(m: nn.Module, out_dir: str | Path, **kwargs):
            return export_split_edge(m, subgraphs, out_dir, **kwargs)

        register_edge_exporter("toy_two_stage", _custom_exporter)
        assert _EDGE_EXPORTERS["toy_two_stage"] is _custom_exporter

        with pytest.raises(ValueError, match="Unsupported format"):
            export_split_edge(model, subgraphs, tmp_path / "bad_fmt", backend="tflite")

        # Verify split-edge dispatch contract (defaults, stems, kwargs) without requiring onnx
        calls = []

        def _fake_export_onnx(sub_mod, ex_in, out_path, **kw):
            calls.append((sub_mod, Path(out_path), kw))
            return ExportReport(
                format="onnx",
                out_path=str(out_path),
                size_bytes=123,
                size_mb=123 / (1024.0 * 1024.0),
                verified=False,
            )

        with monkeypatch.context() as mp:
            mp.setattr("kiri.export.export_onnx", _fake_export_onnx)
            reps = _EDGE_EXPORTERS["toy_two_stage"](
                model,
                tmp_path / "stub_out",
                backend="onnx",
                opset_version=18,
                verify=False,
            )
            assert set(reps.keys()) == {"stage1", "stage2"}
            assert [c[1].name for c in calls] == ["stage1.onnx", "custom_head.onnx"]
            assert calls[0][2]["dynamic_axes"] == {"x": {0: "batch"}, "h": {0: "batch"}}
            assert calls[1][2]["dynamic_axes"] is None
            assert calls[0][2]["opset_version"] == 18

            # Verify haas & whisper delegate through export_split_edge with exact stems
            calls.clear()

            class _FakeHaas(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.encoder = nn.Linear(4, 4)
                    self.joint = nn.Module()
                    self.joint.enc = nn.Linear(4, 4)
                    self.joint.pred = nn.Linear(4, 4)

            export_haas_edge(_FakeHaas(), tmp_path / "haas_stub", n_mels=8, sample_frames=16, verify=False)
            assert [c[1].name for c in calls] == ["haas_encoder.onnx", "haas_joint.onnx"]

            calls.clear()

            class _FakeWhisper(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.config = type("Cfg", (), {"num_mel_bins": 8, "d_model": 16})()
                    self.model = nn.Module()
                    self.model.encoder = nn.Linear(4, 4)
                    self.model.decoder = nn.Linear(4, 4)
                    self.proj_out = nn.Linear(4, 4)

            export_whisper_edge(_FakeWhisper(), tmp_path / "whisper_stub", mel_frames=32, seq_len=4, verify=False)
            assert [c[1].name for c in calls] == ["whisper_encoder.onnx", "whisper_decoder.onnx"]

        # Real ONNX export & ORT execution check when available
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        real_reps = _EDGE_EXPORTERS["toy_two_stage"](
            model,
            tmp_path / "real_out",
            backend="onnx",
            opset_version=17,
            verify=True,
        )
        assert set(real_reps.keys()) == {"stage1", "stage2"}
        assert real_reps["stage1"].verified is True
        assert real_reps["stage2"].verified is True
        assert Path(real_reps["stage2"].out_path).name == "custom_head.onnx"

        s1 = ort.InferenceSession(real_reps["stage1"].out_path, providers=["CPUExecutionProvider"])
        s2 = ort.InferenceSession(real_reps["stage2"].out_path, providers=["CPUExecutionProvider"])
        h = s1.run(None, {"x": x1.numpy()})[0]
        h_relu = torch.relu(torch.from_numpy(h)).numpy()
        y = s2.run(None, {"h": h_relu})[0]
        with torch.no_grad():
            ref_y = model(x1).numpy()
        assert float(abs(ref_y - y).max()) < 1e-4
    finally:
        _EDGE_EXPORTERS.clear()
        _EDGE_EXPORTERS.update(saved_exporters)
