"""Comprehensive tests for Shared Input FWHT, Single-Kernel FWHT->E8/W4/W8(+LRQ), C++ Binding & CUDA Graph."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from kiri.kernels import (
    fused_fwht_e8_linear,
    fused_fwht_w4_linear,
    fused_fwht_w8_linear,
    set_fused_kernels,
)
from kiri.lrq import LRQLinear, fit_lrq_linear
from kiri.quant import QuantSpec, quantize_linear_module
from kiri.seed_vq import (
    SeedVQLinear,
    SeedVQSpec,
    clear_shared_fwht_cache,
    fwht_cache_stats,
    fwht_transform,
    get_fwht_signs_for_graph,
    quantize_linear_seed_vq,
    reset_fwht_cache_stats,
    set_shared_fwht,
    shared_fwht_enabled,
    shared_fwht_scope,
)
from kiri.solvers import _safe_cholesky

_E8_MODES = [("e8_1p5", 12), ("e8_2p0", 16), ("e8_2p5", 20), ("e8_3p0", 24)]


def _avail_gpu_devices() -> list[torch.device]:
    devs: list[torch.device] = []
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _make_lrq(lin: nn.Linear, base_spec: SeedVQSpec, rank: int, lrq_bits: int) -> LRQLinear:
    torch.manual_seed(1234)
    x = torch.randn(max(64, lin.in_features), lin.in_features)
    cov = x.T @ x + 1e-2 * torch.eye(lin.in_features)
    L_g = _safe_cholesky(cov)
    mod, _d, _r = fit_lrq_linear(
        lin.weight.data,
        cov,
        L_g,
        None,
        base_spec,
        rank=rank,
        lrq_bits=lrq_bits,
        bias=lin.bias.data if lin.bias is not None else None,
        group_size=base_spec.group_size,
    )
    if not isinstance(mod, LRQLinear):
        # Construct explicitly when random weights didn't trip the 2% improvement guard
        base = quantize_linear_seed_vq(lin, spec=base_spec)
        v_lin = nn.Linear(lin.in_features, rank, bias=False)
        u_lin = nn.Linear(rank, lin.out_features, bias=False)
        if lrq_bits in (4, 8):
            q_spec = QuantSpec(bits=lrq_bits, group_size=min(32, rank, lin.in_features), symmetric=True)
            v_mod = quantize_linear_module(v_lin, q_spec)
            u_mod = quantize_linear_module(u_lin, q_spec)
        else:
            v_mod = v_lin.to(torch.float16)
            u_mod = u_lin.to(torch.float16)
        mod = LRQLinear(base=base, lrq_v=v_mod, lrq_u=u_mod, rank=rank, lrq_bits=lrq_bits)
    return mod


# ---------------------------------------------------------------------------
# 1. Shared Input FWHT Cache Safety & Bit-Exactness
# ---------------------------------------------------------------------------


def test_shared_fwht_cache_hits_and_version_safety() -> None:
    clear_shared_fwht_cache()
    reset_fwht_cache_stats()
    assert shared_fwht_enabled()

    x = torch.randn(4, 256)
    with torch.no_grad():
        y1 = fwht_transform(x, seed=0, inverse=False, block_size=128)
        y2 = fwht_transform(x, seed=0, inverse=False, block_size=128)
        st = fwht_cache_stats()
        assert st["hits"] == 1 and st["misses"] == 1
        assert torch.equal(y1, y2)

        x.add_(1.0)
        y3 = fwht_transform(x, seed=0, inverse=False, block_size=128)
        st2 = fwht_cache_stats()
        assert st2["misses"] == 2
        assert not torch.allclose(y1, y3)

        y4 = fwht_transform(x, seed=7, inverse=False, block_size=128)
        assert not torch.allclose(y3, y4)

    reset_fwht_cache_stats()
    with torch.inference_mode():
        xi = torch.randn(2, 128)
        a = fwht_transform(xi, seed=0, inverse=False, block_size=128)
        b = fwht_transform(xi, seed=0, inverse=False, block_size=128)
        assert torch.equal(a, b)
        assert fwht_cache_stats()["hits"] == 0

        # Inference tensors have no version counter, so caching stays disabled
        # even inside shared_fwht_scope() to avoid returning stale results after in-place writes.
        with shared_fwht_scope():
            c = fwht_transform(xi, seed=0, inverse=False, block_size=128)
            d = fwht_transform(xi, seed=0, inverse=False, block_size=128)
            assert torch.equal(c, d)
            assert fwht_cache_stats()["hits"] == 0

    reset_fwht_cache_stats()
    with torch.no_grad():
        xs = torch.randn(2, 128)
        with shared_fwht_scope():
            e = fwht_transform(xs, seed=0, inverse=False, block_size=128)
            f = fwht_transform(xs, seed=0, inverse=False, block_size=128)
            assert torch.equal(e, f)
            assert fwht_cache_stats()["hits"] == 1
        # Scope exit clears its isolated cache without populating the global ring.
        _ = fwht_transform(xs, seed=0, inverse=False, block_size=128)
        assert fwht_cache_stats()["hits"] == 1

    xg = torch.randn(2, 128, requires_grad=True)
    reset_fwht_cache_stats()
    _ = fwht_transform(xg, seed=0, inverse=False, block_size=128)
    _ = fwht_transform(xg, seed=0, inverse=False, block_size=128)
    assert fwht_cache_stats()["hits"] == 0

    set_shared_fwht(False)
    try:
        reset_fwht_cache_stats()
        with torch.no_grad():
            _ = fwht_transform(x, seed=0, inverse=False, block_size=128)
            _ = fwht_transform(x, seed=0, inverse=False, block_size=128)
        assert fwht_cache_stats()["hits"] == 0
    finally:
        set_shared_fwht(True)


# ---------------------------------------------------------------------------
# 2. Single-Kernel FWHT -> E8 / E8+LRQ / W4 / W8 Parity (CUDA & Metal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("e8_mode,bpb", _E8_MODES)
@pytest.mark.parametrize("block_size", [32, 64, 128, 256])
def test_single_kernel_fwht_e8_parity(e8_mode: str, bpb: int, block_size: int) -> None:
    devs = _avail_gpu_devices()
    if not devs:
        pytest.skip("No CUDA or MPS GPU available")

    torch.manual_seed(99)
    in_f, out_f = 256, 131  # odd N!
    lin = nn.Linear(in_f, out_f, bias=True)
    spec = SeedVQSpec(mode=e8_mode, bits_per_block=bpb, group_size=64, use_fwht=True, fwht_block_size=block_size)
    q_cpu = quantize_linear_seed_vq(lin, spec=spec)
    assert isinstance(q_cpu, SeedVQLinear)

    for dev in devs:
        q = q_cpu.to(dev)
        dt = torch.float16
        if q.bias is not None:
            q.bias.data = q.bias.data.to(dt)
        x = torch.randn(1, in_f, device=dev, dtype=dt)
        signs = get_fwht_signs_for_graph(in_f, spec.fwht_seed, block_size, dev)

        with torch.no_grad():
            set_fused_kernels(False)
            y_ref = q(x)
            set_fused_kernels(True)

            y_fused = fused_fwht_e8_linear(
                x, signs, q.codes, q._effective_scales(), q.bias,
                in_f, spec.e8_k, q.group_blocks, block_size,
            )
            assert y_fused is not None, f"Single-kernel FWHT->E8 returned None on {dev} {e8_mode} bs={block_size}"
            max_diff = (y_fused.float() - y_ref.float()).abs().max().item()
            assert max_diff < 5e-2, f"{dev} {e8_mode} bs={block_size}: max_diff={max_diff}"

            y_fwd = q(x)
            assert (y_fwd.float() - y_ref.float()).abs().max().item() < 5e-2


@pytest.mark.parametrize("u_bits", [4, 8, 16])
def test_single_kernel_fwht_e8_lrq_parity(u_bits: int) -> None:
    devs = _avail_gpu_devices()
    if not devs:
        pytest.skip("No CUDA or MPS GPU available")

    torch.manual_seed(77)
    in_f, out_f, rank = 256, 129, 32
    lin = nn.Linear(in_f, out_f, bias=True)
    base_spec = SeedVQSpec(mode="e8_2p0", bits_per_block=16, group_size=64, use_fwht=True, fwht_block_size=128)
    lrq_cpu = _make_lrq(lin, base_spec, rank=rank, lrq_bits=u_bits)

    for dev in devs:
        lrq = lrq_cpu.to(dev)
        if lrq.base.bias is not None:
            lrq.base.bias.data = lrq.base.bias.data.to(torch.float16)
        x = torch.randn(1, in_f, device=dev, dtype=torch.float16)
        with torch.no_grad():
            set_fused_kernels(False)
            y_ref = lrq(x)
            set_fused_kernels(True)
            y_fwd = lrq(x)
            max_diff = (y_fwd.float() - y_ref.float()).abs().max().item()
            assert max_diff < 8e-2, f"{dev} u_bits={u_bits}: max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_single_kernel_fwht_w4_w8() -> None:
    from kiri.kernels import cuda_backend

    assert cuda_backend.is_available(), "Expected kiri_runtime CUDA backend on CUDA!"
    torch.manual_seed(5)
    dev = torch.device("cuda")
    in_f, out_f = 256, 133

    for bits, fn in ((4, fused_fwht_w4_linear), (8, fused_fwht_w8_linear)):
        lin = nn.Linear(in_f, out_f, bias=True).to(dev)
        spec = QuantSpec(bits=bits, group_size=64, symmetric=True, use_fwht=True, fwht_block_size=128)
        q = quantize_linear_module(lin, spec).to(dev)
        q.bias.data = q.bias.data.to(torch.float16)
        x = torch.randn(2, in_f, device=dev, dtype=torch.float16)
        signs = get_fwht_signs_for_graph(in_f, spec.fwht_seed, 128, dev)
        qw = q.qweight_packed if bits == 4 else q.qweight

        with torch.no_grad():
            y_ref = q(x)
            y_fused = fn(x, signs, qw, q.scales, None, q.bias, in_f, spec.group_size, spec.symmetric, 128)
            assert y_fused is not None
            max_diff = (y_fused.float() - y_ref.float()).abs().max().item()
            assert max_diff < 5e-2, f"CUDA FWHT->W{bits}: max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 3. Eager vs Fused Parity & CUDA Graph Capture/Replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_capture_and_replay() -> None:
    from kiri.kernels import cuda_backend
    from kiri.kernels.cuda_graph import capture_cuda_graph, prepare_for_cuda_graph

    assert cuda_backend.is_available()
    dev = torch.device("cuda")
    torch.manual_seed(2026)

    class _MiniBlock(nn.Module):
        def __init__(self, d: int = 256) -> None:
            super().__init__()
            spec_e8 = SeedVQSpec(mode="e8_2p0", bits_per_block=16, group_size=64, use_fwht=True, fwht_block_size=128)
            spec_w4 = QuantSpec(bits=4, group_size=64, symmetric=True)
            self.q = quantize_linear_seed_vq(nn.Linear(d, d, bias=True), spec_e8)
            self.k = quantize_linear_seed_vq(nn.Linear(d, d, bias=True), spec_e8)
            self.v = _make_lrq(nn.Linear(d, d, bias=True), spec_e8, rank=16, lrq_bits=8)
            self.o = quantize_linear_module(nn.Linear(d, d, bias=True), spec_w4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o(self.q(x) + self.k(x) + self.v(x))

    blk = _MiniBlock(256).to(dev).eval()
    for m in blk.modules():
        if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter):
            m.bias.data = m.bias.data.to(torch.float16)

    prepare_for_cuda_graph(blk, device=dev)

    x1 = torch.randn(1, 256, device=dev, dtype=torch.float16)
    x2 = torch.randn(1, 256, device=dev, dtype=torch.float16)

    with torch.no_grad(), shared_fwht_scope():
        y1_eager = blk(x1).clone()
        y2_eager = blk(x2).clone()

    runner = capture_cuda_graph(lambda t: blk(t), (x1,), warmup=3, clone_output=True)
    y1_g = runner(x1)
    y2_g = runner(x2)
    assert torch.allclose(y1_g, y1_eager, atol=1e-3, rtol=1e-3)
    assert torch.allclose(y2_g, y2_eager, atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 4. `kiri_runtime` Fused CPU & CUDA Dispatch + BF16 Tests
# ---------------------------------------------------------------------------


def test_kiri_runtime_cpu_fused_and_bf16() -> None:
    import kiri_runtime
    from kiri.kernels import cpu_backend, fused_e8_linear, fused_w4_linear, fused_w8_linear, kernel_status

    assert cpu_backend.is_available()
    assert cpu_backend.cpp_std() in ("c++20", "c++17")
    assert fused_e8_linear is kiri_runtime.kernels.fused_e8_linear
    st = kernel_status()
    assert st["enabled"] is True
    assert st["cpu"] is True

    torch.manual_seed(321)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        in_f, out_f = 128, 65
        lin = nn.Linear(in_f, out_f, bias=True)
        x = torch.randn(3, in_f, dtype=dt)

        for bits, fn in ((4, fused_w4_linear), (8, fused_w8_linear)):
            q = quantize_linear_module(lin, QuantSpec(bits=bits, group_size=64, symmetric=True))
            qw = q.qweight_packed if bits == 4 else q.qweight
            bi = q.bias.to(dt) if q.bias is not None else None
            with torch.no_grad():
                set_fused_kernels(False)
                y_ref = (q.dequantize_weight(torch.float32) @ x.float().T).T + q.bias.float()
                set_fused_kernels(True)
                y_op = fn(x, qw, q.scales, None, bi, in_f, 64, True)
                assert y_op is not None and y_op.dtype == dt
                tol = 6e-2 if dt == torch.bfloat16 else 2e-2
                assert (y_op.float() - y_ref.float()).abs().max().item() < tol

        qe = quantize_linear_seed_vq(lin, SeedVQSpec(mode="e8_2p0", bits_per_block=16, group_size=64))
        bi = qe.bias.to(dt) if qe.bias is not None else None
        with torch.no_grad():
            y_ref = (qe.dequantize_weight(torch.float32) @ x.float().T).T + qe.bias.float()
            y_op = fused_e8_linear(x, qe.codes, qe._effective_scales(), bi, in_f, qe.spec.e8_k, qe.group_blocks)
            assert y_op is not None and y_op.dtype == dt
            tol = 6e-2 if dt == torch.bfloat16 else 2e-2
            assert (y_op.float() - y_ref.float()).abs().max().item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kiri_runtime_cuda_fused_and_bf16() -> None:
    from kiri.kernels import cpu_backend, cuda_backend, fused_e8_linear, fused_w4_linear

    assert cuda_backend.is_available()
    assert cpu_backend.cpp_std() in ("c++20", "c++17")
    assert cuda_backend.cpp_std() in ("c++20", "c++17")

    dev = torch.device("cuda")
    torch.manual_seed(654)
    in_f, out_f = 256, 129
    lin = nn.Linear(in_f, out_f, bias=True).to(dev)
    x = torch.randn(2, in_f, device=dev, dtype=torch.bfloat16)

    q_w4 = quantize_linear_module(lin, QuantSpec(bits=4, group_size=64, symmetric=True)).to(dev)
    bi4 = q_w4.bias.to(torch.bfloat16)
    with torch.no_grad():
        y_ref = (q_w4.dequantize_weight(torch.float32) @ x.float().T).T + q_w4.bias.float()
        y_op = fused_w4_linear(x, q_w4.qweight_packed, q_w4.scales, None, bi4, in_f, 64, True)
        assert y_op is not None and y_op.dtype == torch.bfloat16
        assert (y_op.float() - y_ref.float()).abs().max().item() < 1.5e-1

    q_e8 = quantize_linear_seed_vq(lin, SeedVQSpec(mode="e8_2p0", bits_per_block=16, group_size=64)).to(dev)
    bie = q_e8.bias.to(torch.bfloat16)
    with torch.no_grad():
        y_ref_e = (q_e8.dequantize_weight(torch.float32) @ x.float().T).T + q_e8.bias.float()
        y_op_e = fused_e8_linear(x, q_e8.codes, q_e8._effective_scales(), bie, in_f, q_e8.spec.e8_k, q_e8.group_blocks)
        assert y_op_e is not None and y_op_e.dtype == torch.bfloat16
        assert (y_op_e.float() - y_ref_e.float()).abs().max().item() < 1.5e-1

