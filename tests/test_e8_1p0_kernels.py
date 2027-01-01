"""Parity, edge-case, and CUDA Graph tests for dedicated C++20/CUDA/WASM `e8_1p0` (k=2) kernels."""

from __future__ import annotations

import os
import tempfile

import torch
import torch.nn as nn

from kiri.kernels import (
    cpu_backend,
    fused_e8_linear,
    fused_fwht_e8_linear,
    set_fused_kernels,
)
from kiri.seed_vq import (
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    _get_fwht_signs_i8,
    effective_group_blocks,
    encode_seed_vq_block_obq,
)


def _make_e8_1p0_linear(
    in_features: int,
    out_features: int,
    *,
    group_size: int = 64,
    use_fwht: bool = False,
    fwht_block_size: int = 64,
    bias: bool = True,
    scale_bits: int = 16,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> SeedVQLinear:
    g = torch.Generator().manual_seed(seed)
    lin = nn.Linear(in_features, out_features, bias=bias)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(out_features, in_features, generator=g) * 0.05)
        if bias:
            lin.bias.copy_(torch.randn(out_features, generator=g) * 0.02)
    spec = SeedVQSpec(
        mode="e8_1p0",
        block_dim=8,
        bits_per_block=8,
        group_size=group_size,
        scale_bits=scale_bits,
        use_fwht=use_fwht,
        fwht_block_size=fwht_block_size,
    )
    res = encode_seed_vq_block_obq(lin.weight.detach(), spec)
    mod = SeedVQLinear.from_encode_result(
        res,
        in_features,
        out_features,
        spec,
        bias=lin.bias.detach() if bias else None,
    )
    return mod.to(device=device, dtype=dtype if dtype != torch.float32 else None)


def _ref_forward(mod: SeedVQLinear, x: torch.Tensor) -> torch.Tensor:
    set_fused_kernels(False)
    try:
        with torch.no_grad():
            return mod(x)
    finally:
        set_fused_kernels(True)


def test_e8_1p0_spec_is_e8_k2() -> None:
    spec = SeedVQSpec(mode="e8_1p0", block_dim=8, bits_per_block=8, group_size=64)
    assert spec.is_e8 is True
    assert spec.e8_k == 2


def test_cpu_e8_1p0_parity_all_regimes() -> None:
    assert cpu_backend.is_available(), "CPU C++20 kernel backend must be available"
    g = torch.Generator().manual_seed(123)

    configs = [
        # (M, N, K, group_size, use_fwht, bias, dtype, scale_bits)
        (1, 64, 128, 64, False, True, torch.float32, 16),
        (1, 37, 100, 64, False, True, torch.float32, 16),   # tail K & tail N
        (1, 1, 64, 32, False, False, torch.float32, 32),    # N=1, no bias
        (2, 67, 136, 32, False, True, torch.float32, 16),   # small M, tail N
        (4, 128, 256, 64, False, True, torch.float32, 16),
        (16, 128, 256, 64, False, True, torch.float32, 16),
        (33, 71, 100, 64, False, True, torch.float32, 16),  # GEMM tile + tail M/N/K
        (64, 128, 256, -1, False, False, torch.float32, 32),
        (1, 64, 128, 64, True, True, torch.float32, 16),    # FWHT M=1
        (16, 64, 128, 64, True, True, torch.float32, 16),   # FWHT M=16
        (1, 64, 128, 64, False, True, torch.float16, 16),   # FP16
        (16, 64, 128, 64, False, True, torch.bfloat16, 16), # BF16
    ]

    for m, n, k, gs, use_fwht, has_bias, dtype, sbits in configs:
        mod = _make_e8_1p0_linear(
            k, n, group_size=gs, use_fwht=use_fwht, bias=has_bias, scale_bits=sbits
        )
        if has_bias and mod.bias is not None:
            mod.bias.data = mod.bias.data.to(dtype)
        x = torch.randn(m, k, generator=g).to(dtype)
        y_ref = _ref_forward(mod, x)
        set_fused_kernels(True)
        with torch.no_grad():
            y_fused = mod(x)
        err = (y_fused.float() - y_ref.float()).abs().max().item()
        tol = 2e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)
        assert err < tol, (
            f"CPU parity failed for M={m},N={n},K={k},gs={gs},fwht={use_fwht},dtype={dtype}: "
            f"max_err={err:.6e} >= {tol}"
        )


def test_cpu_e8_1p0_conv1d_and_checkpoint_roundtrip() -> None:
    from kiri.checkpoint import load_carved, save_carved

    g = torch.Generator().manual_seed(77)
    conv = nn.Conv1d(32, 48, kernel_size=3, padding=1)
    with torch.no_grad():
        conv.weight.copy_(torch.randn_like(conv.weight, generator=g) * 0.05)
        conv.bias.copy_(torch.randn_like(conv.bias, generator=g) * 0.02)

    spec = SeedVQSpec(mode="e8_1p0", block_dim=8, bits_per_block=8, group_size=32)
    w2d = conv.weight.detach().reshape(48, -1)
    res = encode_seed_vq_block_obq(w2d, spec)
    qconv = SeedVQConv1d.from_encode_result(
        res,
        32,
        48,
        spec,
        kernel_size=3,
        padding=1,
        bias=conv.bias.detach(),
    )

    x = torch.randn(2, 32, 17, generator=g)
    set_fused_kernels(False)
    with torch.no_grad():
        y_ref = qconv(x)
    set_fused_kernels(True)
    with torch.no_grad():
        y_fused = qconv(x)
    assert (y_fused - y_ref).abs().max().item() < 2e-4

    # Checkpoint save/load roundtrip with compression (verifies codec.py skips Voronoi shell_rank for k=2)
    lin = _make_e8_1p0_linear(128, 64, group_size=64, use_fwht=True, bias=True)
    model = nn.Sequential(lin)
    x_lin = torch.randn(4, 128, generator=g)
    with torch.no_grad():
        y_before = model(x_lin)
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "e8_1p0_ckpt")
        save_carved(model, ckpt, compress="auto")
        loaded, _ = load_carved(ckpt, model_fn=lambda: nn.Sequential(nn.Linear(128, 64, bias=True)))
        with torch.no_grad():
            y_after = loaded(x_lin)
    assert (y_before - y_after).abs().max().item() < 1e-6


def test_mps_e8_1p0_graceful_fallback() -> None:
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    mod = _make_e8_1p0_linear(128, 64, group_size=64, use_fwht=False, bias=True).to("mps")
    x = torch.randn(4, 128, device="mps", dtype=torch.float16)
    with torch.no_grad():
        y_fused = mod(x)
        y_ref = _ref_forward(mod, x)
    assert (y_fused.float() - y_ref.float()).abs().max().item() < 5e-3


def test_cuda_e8_1p0_parity_lrq_and_cudagraph() -> None:
    if not torch.cuda.is_available():
        return
    from kiri.kernels import cuda_backend
    from kiri.lrq import LRQLinear

    assert cuda_backend.is_available(), "CUDA kernel backend must be available"
    cuda_backend.init_e8_tables()
    g = torch.Generator().manual_seed(2026)

    # 1. All M regimes & dtypes (M=1 m1_fast, M=3 small_m<4>, M=7 small_m<8>, M=16 wmma, M=64/200 chunked cuBLAS)
    cases = [
        (1, 128, 256, 64, False, True, torch.float16),
        (1, 37, 100, 64, False, True, torch.float16),
        (3, 128, 256, 64, False, True, torch.float16),
        (7, 128, 256, 64, False, False, torch.float16),
        (16, 128, 256, 64, False, True, torch.float16),
        (64, 128, 256, 64, False, True, torch.float16),
        (200, 256, 256, 64, False, True, torch.float16),
        (1, 128, 256, 64, False, True, torch.bfloat16),
        (32, 128, 256, 64, False, True, torch.bfloat16),
        (1, 128, 256, 64, False, True, torch.float32),
        (20, 128, 256, 64, False, True, torch.float32),  # e8_large_m_kernel<2>
        (40, 128, 256, 64, False, True, torch.float32),  # e8_large_m_kernel<4>
        (1, 128, 256, 64, True, True, torch.float16),    # fused FWHT+E8 M=1
        (4, 128, 256, 64, True, True, torch.float16),    # fused FWHT+E8 M=4
        (32, 128, 256, 64, True, True, torch.float16),   # FWHT + chunked/wmma M=32
    ]
    for m, n, k, gs, use_fwht, has_bias, dtype in cases:
        mod = _make_e8_1p0_linear(k, n, group_size=gs, use_fwht=use_fwht, bias=has_bias).to("cuda")
        if has_bias and mod.bias is not None:
            mod.bias.data = mod.bias.data.to(dtype)
        x = torch.randn(m, k, generator=g).to(device="cuda", dtype=dtype)
        y_ref = _ref_forward(mod, x)
        set_fused_kernels(True)
        with torch.no_grad():
            y_fused = mod(x)
        err = (y_fused.float() - y_ref.float()).abs().max().item()
        tol = 3e-4 if dtype == torch.float32 else (5e-3 if dtype == torch.float16 else 2e-2)
        assert err < tol, (
            f"CUDA parity failed for M={m},N={n},K={k},fwht={use_fwht},dtype={dtype}: "
            f"max_err={err:.6e} >= {tol}"
        )

    # 2. Fused FWHT -> E8 direct check (returns non-None tensor on CUDA for M<=4)
    mod_fw = _make_e8_1p0_linear(256, 128, group_size=64, use_fwht=True, fwht_block_size=64).to("cuda")
    mod_fw.bias.data = mod_fw.bias.data.half()
    signs = _get_fwht_signs_i8(256, mod_fw.spec.fwht_seed, torch.device("cuda"))
    x_fw = torch.randn(2, 256, device="cuda", dtype=torch.float16)
    y_dir = fused_fwht_e8_linear(
        x_fw, signs, mod_fw.codes, mod_fw.scales, mod_fw.bias,
        256, 2, effective_group_blocks(256, mod_fw.spec), 64,
    )
    assert y_dir is not None, "fused_fwht_e8_linear must return fused CUDA output for k=2"
    assert (y_dir.float() - _ref_forward(mod_fw, x_fw).float()).abs().max().item() < 5e-3

    # 3. LRQLinear with e8_1p0 base (M=1 single-pass e8_lrq_m1, M=4 fwht_e8_lrq, M=64 chunked)
    base_lrq = _make_e8_1p0_linear(256, 128, group_size=64, use_fwht=True, fwht_block_size=64, bias=True).to("cuda")
    base_lrq.bias.data = base_lrq.bias.data.half()
    v_mod = nn.Linear(256, 16, bias=False).cuda().half()
    u_mod = nn.Linear(16, 128, bias=False).cuda().half()
    with torch.no_grad():
        v_mod.weight.mul_(0.05)
        u_mod.weight.mul_(0.05)
    lrq = LRQLinear(base_lrq, v_mod, u_mod, rank=16, lrq_bits=16).cuda()
    assert isinstance(lrq, LRQLinear)
    for m in (1, 4, 64):
        x_lrq = torch.randn(m, 256, device="cuda", dtype=torch.float16)
        set_fused_kernels(False)
        with torch.no_grad():
            y_ref = lrq(x_lrq)
        set_fused_kernels(True)
        with torch.no_grad():
            y_fused = lrq(x_lrq)
        err = (y_fused.float() - y_ref.float()).abs().max().item()
        assert err < 8e-3, f"CUDA LRQ+e8_1p0 parity failed for M={m}: err={err:.6e}"

    # 4. CUDA Graph capture & replay safety
    mod_g = _make_e8_1p0_linear(256, 128, group_size=64, use_fwht=True, fwht_block_size=64).to("cuda")
    mod_g.bias.data = mod_g.bias.data.half()
    x_static = torch.randn(1, 256, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        y_eager = mod_g(x_static).clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_graph = mod_g(x_static)
    graph.replay()
    torch.cuda.synchronize()
    assert (y_graph.float() - y_eager.float()).abs().max().item() < 1e-4


if __name__ == "__main__":
    test_e8_1p0_spec_is_e8_k2()
    print("[PASS] test_e8_1p0_spec_is_e8_k2")
    test_cpu_e8_1p0_parity_all_regimes()
    print("[PASS] test_cpu_e8_1p0_parity_all_regimes")
    test_cpu_e8_1p0_conv1d_and_checkpoint_roundtrip()
    print("[PASS] test_cpu_e8_1p0_conv1d_and_checkpoint_roundtrip")
    test_mps_e8_1p0_graceful_fallback()
    print("[PASS] test_mps_e8_1p0_graceful_fallback")
    test_cuda_e8_1p0_parity_lrq_and_cudagraph()
    print("[PASS] test_cuda_e8_1p0_parity_lrq_and_cudagraph")
    print("ALL e8_1p0 KERNEL TESTS PASSED!")
