"""End-to-end KIRI-Trellis v1 runtime tests (`kiri.Recipe` -> export -> `kiri-runtime`)."""

from __future__ import annotations

import os
from pathlib import Path
import time

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import kiri
from kiri_runtime.ir.bundle import BundleSession
from kiri_runtime.kernels._build import find_native_runtime_lib
from kiri_runtime.kernels import cpu_backend


class _TinyTrellisMLP(nn.Module):
    def __init__(self, d_in: int = 128, d_hid: int = 300, d_out: int = 128, bias: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid, bias=bias)
        self.fc2 = nn.Linear(d_hid, d_out, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


def _ensure_local_runtime_lib() -> None:
    lib = find_native_runtime_lib()
    assert lib is not None and Path(lib).is_file(), f"libkiri_runtime not found: {lib}"


def test_trellis_recipe_export_and_cpu_parity(tmp_path: Path) -> None:
    _ensure_local_runtime_lib()
    torch.manual_seed(42)
    model = _TinyTrellisMLP(128, 300, 128, bias=True).eval()
    calib = [torch.randn(1, 8, 128) for _ in range(4)]

    recipe = kiri.Recipe(model, name="tiny-trellis").quantize(
        default="1.5bit",
        rules={"fc2": "2bit"},
        calibrate=lambda m: [m(x) for x in calib],
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
    )
    assert isinstance(model.fc1, kiri.TrellisVQLinear)
    assert isinstance(model.fc2, kiri.TrellisVQLinear)

    out_dir = tmp_path / "trellis_bundle"
    x_test = torch.randn(1, 6, 128)
    with torch.no_grad():
        y_ref = model(x_test).numpy()

    report = recipe.export(
        out_dir,
        functions=[
            kiri.GraphFn(
                name="main",
                module=model,
                inputs={"x": torch.zeros(1, 6, 128)},
                outputs=["y"],
                dynamic={"x": {1: "T"}},
                max_dims={"T": 32},
            )
        ],
        graph_opt="none",
        verify=True,
        runtime_device="cpu",
    )
    assert report is not None

    sess = BundleSession.load(out_dir, device="cpu")
    y_rt = sess.call("main", {"x": x_test.numpy()})["y"]
    max_err = float(np.max(np.abs(y_rt - y_ref)))
    assert max_err < 1e-4, f"CPU BundleSession Trellis parity exceeded 1e-4: {max_err}"

    # Verify direct Python cpu_backend binding matches as well
    t1 = model.fc1
    from kiri_runtime.layers.seed_vq import _get_fwht_signs_i8

    signs = _get_fwht_signs_i8(t1.in_features, t1.spec.fwht_seed, torch.device("cpu"))
    y_c = cpu_backend.fwht_trellis_linear(
        x_test, signs, t1.spec.fwht_block_size,
        t1.codes_packed, t1.scales, t1.scale_row, t1.bias,
        t1.in_features,
        L=t1.spec.L, k_bits=t1.spec.k_bits, tile_n=t1.spec.tile_n,
        group_size=t1.spec.group_size, codebook_mode=t1.spec.codebook_mode,
        seed=t1.spec.seed,
    )
    assert float((y_c - t1(x_test)).abs().max().item()) < 1e-4


def test_trellis_sparse_outliers_cpu_export(tmp_path: Path) -> None:
    _ensure_local_runtime_lib()
    torch.manual_seed(7)
    lin = nn.Linear(128, 64, bias=True).eval()
    with torch.no_grad():
        lin.weight[0, 5] = 25.0
        lin.weight[13, 99] = -30.0
    model = nn.Sequential(lin).eval()

    recipe = kiri.Recipe(model, name="sparse-trellis").quantize(
        default="1bit",
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
        sparse_outlier_frac=0.01,
    )
    assert model[0].sp_vals is not None and model[0].sp_vals.numel() > 0

    out_dir = tmp_path / "trellis_sparse_bundle"
    x_test = torch.randn(2, 128)
    with torch.no_grad():
        y_ref = model(x_test).numpy()

    recipe.export(
        out_dir,
        functions=[
            kiri.GraphFn(
                name="main",
                module=model,
                inputs={"x": torch.zeros(2, 128)},
                outputs=["y"],
            )
        ],
        graph_opt="none",
        verify=True,
        runtime_device="cpu",
    )
    sess = BundleSession.load(out_dir, device="cpu")
    y_rt = sess.call("main", {"x": x_test.numpy()})["y"]
    max_err = float(np.max(np.abs(y_rt - y_ref)))
    assert max_err < 1e-4, f"CPU sparse CSR Trellis parity exceeded 1e-4: {max_err}"


def test_trellis_recipe_metal_parity_if_available(tmp_path: Path) -> None:
    _ensure_local_runtime_lib()
    import ctypes
    lib = ctypes.CDLL(str(find_native_runtime_lib()))
    lib.kiri_available_backends.restype = ctypes.c_uint32
    if not (lib.kiri_available_backends() & (1 << 3)):  # KIRI_BACKEND_METAL = 3
        pytest.skip("Metal backend unavailable in current environment")

    torch.manual_seed(99)
    model = _TinyTrellisMLP(128, 300, 128, bias=True).eval()
    recipe = kiri.Recipe(model, name="tiny-trellis-mtl").quantize(
        default="1.5bit",
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
    )
    out_dir = tmp_path / "trellis_mtl_bundle"
    x_test = torch.randn(1, 6, 128)
    with torch.no_grad():
        y_ref = model(x_test).numpy()
    recipe.export(
        out_dir,
        functions=[
            kiri.GraphFn(
                name="main",
                module=model,
                inputs={"x": torch.zeros(1, 6, 128)},
                outputs=["y"],
                dynamic={"x": {1: "T"}},
                max_dims={"T": 32},
            )
        ],
        graph_opt="none",
        verify=False,
    )
    sess = BundleSession.load(out_dir, device="metal")
    y_rt = sess.call("main", {"x": x_test.numpy()})["y"]
    max_err = float(np.max(np.abs(y_rt - y_ref)))
    assert max_err < 1e-3, f"Metal BundleSession Trellis parity exceeded 1e-3: {max_err}"


def test_trellis_shared_fwht_graph_opt_and_parity(tmp_path: Path) -> None:
    import json

    _ensure_local_runtime_lib()
    torch.manual_seed(17)

    class _QKV(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.q(x) + self.k(x) + self.v(x)

    model = _QKV(128).eval()
    calib = [torch.randn(1, 8, 128) for _ in range(3)]
    recipe = kiri.Recipe(model, name="qkv-trellis-sfwht").quantize(
        default="1.5bit",
        calibrate=lambda m: [m(x) for x in calib],
        group_size=64,
        fwht_block_size=128,
        scale_quant="uint8_row",
    )
    out_dir = tmp_path / "qkv_sfwht"
    recipe.export(
        out_dir,
        functions=[
            kiri.GraphFn(
                name="main",
                module=model,
                inputs={"x": torch.zeros(1, 4, 128)},
                outputs=["y"],
                dynamic={"x": {1: "T"}},
                max_dims={"T": 32},
            )
        ],
        graph_opt="shared-fwht",
        verify=False,
    )
    gdoc = json.loads((out_dir / "kiri_graph.json").read_text(encoding="utf-8"))
    ops = gdoc.get("functions", {}).get("main", gdoc).get("ops", [])
    n_shared = sum(1 for op in ops if op.get("op") == "shared_fwht")
    n_prerot = sum(
        1 for op in ops if op.get("op") == "trellis_linear" and op.get("attrs", {}).get("pre_rotated") is True
    )
    assert n_shared == 1 and n_prerot == 3, f"Expected 1 shared_fwht + 3 pre_rotated trellis_linear, got {n_shared}, {n_prerot}"

    x_test = torch.randn(1, 16, 128)
    with torch.no_grad():
        y_ref = model(x_test).numpy()
    for dev in ("cpu", "metal"):
        if dev == "metal":
            import ctypes
            lib = ctypes.CDLL(str(find_native_runtime_lib()))
            lib.kiri_available_backends.restype = ctypes.c_uint32
            if not (lib.kiri_available_backends() & (1 << 3)):
                continue
        sess = BundleSession.load(out_dir, device=dev)
        y_rt = sess.call("main", {"x": x_test.numpy()})["y"]
        err = float(np.max(np.abs(y_rt - y_ref)))
        assert err < 1e-4, f"{dev} shared-fwht Trellis parity exceeded 1e-4: {err}"


def test_trellis_1bit_lrq_accuracy_and_runtime_export(tmp_path: Path) -> None:
    import copy

    _ensure_local_runtime_lib()
    torch.manual_seed(23)
    base = _TinyTrellisMLP(128, 256, 128, bias=True).eval()
    with torch.no_grad():
        u = torch.randn(256, 8)
        v = torch.randn(8, 128)
        base.fc1.weight.copy_(0.15 * (u @ v) + 0.02 * torch.randn(256, 128))
    calib = [torch.randn(1, 16, 128) for _ in range(16)]

    m_plain = copy.deepcopy(base)
    m_lrq = copy.deepcopy(base)
    kiri.Recipe(m_plain, name="plain-1b").quantize(
        default="1bit", calibrate=lambda m: [m(x) for x in calib], group_size=64, fwht_block_size=128
    )
    recipe_lrq = kiri.Recipe(m_lrq, name="lrq-1b").quantize(
        default="1bit", calibrate=lambda m: [m(x) for x in calib], group_size=64, fwht_block_size=128,
        lrq_rank=16, lrq_bits=8,
    )
    assert isinstance(m_lrq.fc1, kiri.LRQLinear)
    assert isinstance(m_lrq.fc1.base, kiri.TrellisVQLinear)

    x_test = torch.randn(1, 16, 128)
    with torch.no_grad():
        fc1_fp = base.fc1(x_test)
        fc1_err_plain = float((m_plain.fc1(x_test) - fc1_fp).pow(2).mean().item())
        fc1_err_lrq = float((m_lrq.fc1(x_test) - fc1_fp).pow(2).mean().item())
        y_fp = base(x_test)
        err_plain = float((m_plain(x_test) - y_fp).pow(2).mean().item())
        err_lrq = float((m_lrq(x_test) - y_fp).pow(2).mean().item())
        y_ref = m_lrq(x_test).numpy()
    assert fc1_err_lrq < fc1_err_plain * 0.4, f"Expected fc1 LRQ MSE ({fc1_err_lrq:.5f}) << plain ({fc1_err_plain:.5f})"
    assert err_lrq < err_plain * 0.75, f"Expected LRQ MSE ({err_lrq:.5f}) < 0.75 * plain ({err_plain:.5f})"

    out_dir = tmp_path / "trellis_lrq"
    recipe_lrq.export(
        out_dir,
        functions=[
            kiri.GraphFn(
                name="main",
                module=m_lrq,
                inputs={"x": torch.zeros(1, 16, 128)},
                outputs=["y"],
            )
        ],
        graph_opt="none",
        verify=True,
        runtime_device="cpu",
    )
    for dev in ("cpu", "metal"):
        if dev == "metal":
            import ctypes
            lib = ctypes.CDLL(str(find_native_runtime_lib()))
            lib.kiri_available_backends.restype = ctypes.c_uint32
            if not (lib.kiri_available_backends() & (1 << 3)):
                continue
        sess = BundleSession.load(out_dir, device=dev)
        y_rt = sess.call("main", {"x": x_test.numpy()})["y"]
        assert float(np.max(np.abs(y_rt - y_ref))) < 1e-4, f"{dev} LRQ parity failed"
