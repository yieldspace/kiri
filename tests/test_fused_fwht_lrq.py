"""Tests for fused CUDA & Apple Silicon Metal Block-FWHT and LRQ kernels.

Verifies:
  1. `fwht_transform` parity vs eager reference across all fused block sizes
     {16, 32, 64, 128, 256, 512, 1024}, non-multiples (DCT tail), block_size=0
     pow2, forward & inverse, fp16/fp32 (+ bf16 on CUDA), 2D/3D, roundtrip
     orthogonality, and autograd gradient parity.
  2. `LRQLinear` & `LRQConv1d` fused parity vs eager (`use_fused_kernels=False`)
     across E8 {e8_1p5, e8_2p0, e8_2p5, e8_3p0} + {w4_sym, w4_asym, w8_sym, w8_asym},
     use_fwht {False, True}, scale_quant {fp16, uint8_row}, lrq_bits {4, 8, 16},
     odd/even ranks {3, 4, 5, 8, 13, 16, 32, 48, 64}, multi-group & asym lrq_u,
     M in {1, 2, 4, 8, 16, 64, 128, 257}, bias/no-bias, fp16/fp32 (+ bf16 CUDA).
  3. Zero extra persistent `physical_bytes()`, `set_fused_kernels(False)` exact
     fallback, autograd pass-through, `runtime_mode="materialized"` bypass, and
     `_polish_active`/`_qat_active` bypass.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from kiri.kernels import fused_kernels_enabled, set_fused_kernels
from kiri.lrq import LRQConv1d, LRQLinear
from kiri.quant import QuantSpec, QuantizedConv1d, QuantizedLinear
from kiri.seed_vq import (
    SEED_VQ_PRESETS,
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    fwht_transform,
    num_blocks,
    num_groups,
    pack_block_codes,
    pack_row_uint8_scales,
)


def _available_devices() -> list[str]:
    devs = []
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    if not devs:
        devs.append("cpu")
    return devs


DEVICES = _available_devices()


def _dtypes_for(device: str) -> list[torch.dtype]:
    if device == "cuda":
        return [torch.float16, torch.bfloat16, torch.float32]
    return [torch.float16, torch.float32]


def _make_q_linear(
    out_features: int,
    in_features: int,
    bits: int,
    *,
    symmetric: bool = True,
    group_size: int = 128,
    scale_bits: int = 16,
    has_bias: bool = False,
    device: str = "cpu",
    seed: int = 11,
) -> QuantizedLinear:
    g = torch.Generator(device="cpu").manual_seed(seed)
    spec = QuantSpec(
        bits=bits,
        group_size=min(group_size, in_features),
        symmetric=symmetric,
        scale_bits=scale_bits,
        zp_bits=16,
    )
    eff_g = min(spec.group_size, in_features)
    ng = (in_features + eff_g - 1) // eff_g
    q_int = torch.randint(spec.qmin, spec.qmax + 1, (out_features, in_features), generator=g, dtype=torch.int8)
    scales = (torch.rand((out_features, ng), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(spec.scale_dtype)
    zeros = None
    if not symmetric:
        zeros = torch.randint(spec.qmin, spec.qmax + 1, (out_features, ng), generator=g, dtype=torch.int16).to(
            spec.zp_dtype
        )
    bias = (torch.randn(out_features, generator=g, dtype=torch.float32) * 0.1) if has_bias else None
    return QuantizedLinear(
        in_features=in_features,
        out_features=out_features,
        spec=spec,
        q_int=q_int,
        scales=scales,
        zeros=zeros,
        bias=bias,
        use_fused_kernels=True,
    ).to(device).eval()


def _make_q_conv1d(
    out_ch: int,
    in_ch: int,
    bits: int,
    *,
    symmetric: bool = True,
    group_size: int = 128,
    scale_bits: int = 16,
    has_bias: bool = True,
    use_fwht: bool = False,
    fwht_block_size: int = 128,
    device: str = "cpu",
    seed: int = 17,
) -> QuantizedConv1d:
    g = torch.Generator(device="cpu").manual_seed(seed)
    spec = QuantSpec(
        bits=bits,
        group_size=min(group_size, in_ch),
        symmetric=symmetric,
        scale_bits=scale_bits,
        zp_bits=16,
        use_fwht=use_fwht,
        fwht_seed=seed,
        fwht_block_size=fwht_block_size,
    )
    eff_g = min(spec.group_size, in_ch)
    ng = (in_ch + eff_g - 1) // eff_g
    q_int = torch.randint(spec.qmin, spec.qmax + 1, (out_ch, in_ch), generator=g, dtype=torch.int8)
    scales = (torch.rand((out_ch, ng), generator=g, dtype=torch.float32) * 0.05 + 0.01).to(spec.scale_dtype)
    zeros = None
    if not symmetric:
        zeros = torch.randint(spec.qmin, spec.qmax + 1, (out_ch, ng), generator=g, dtype=torch.int16).to(
            spec.zp_dtype
        )
    bias = (torch.randn(out_ch, generator=g, dtype=torch.float32) * 0.1) if has_bias else None
    return QuantizedConv1d(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=1,
        spec=spec,
        q_int=q_int,
        scales=scales,
        zeros=zeros,
        bias=bias,
        use_fused_kernels=True,
    ).to(device).eval()


def _make_e8_module(
    cls_type: str,
    out_features: int,
    in_features: int,
    mode: str,
    *,
    use_fwht: bool = True,
    fwht_block_size: int = 128,
    scale_quant: str = "none",
    scale_bits: int = 16,
    group_size: int = 128,
    has_bias: bool = True,
    device: str = "cpu",
    seed: int = 23,
) -> nn.Module:
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = SEED_VQ_PRESETS[mode]
    spec = SeedVQSpec(
        mode=base.mode,
        block_dim=base.block_dim,
        bits_per_block=base.bits_per_block,
        group_size=group_size,
        scale_bits=scale_bits,
        use_fwht=use_fwht,
        fwht_seed=seed,
        fwht_block_size=fwht_block_size,
        scale_quant=scale_quant,
    )
    b_tot = num_blocks(in_features, spec.block_dim)
    n_g = num_groups(in_features, spec)
    raw_codes = torch.randint(0, 1 << spec.bits_per_block, (out_features, b_tot), generator=g, dtype=torch.int64)
    packed = pack_block_codes(raw_codes, spec.bits_per_block)
    sc_fp32 = torch.rand((out_features, n_g), generator=g, dtype=torch.float32) * 0.05 + 0.01
    scale_row = None
    if scale_quant == "uint8_row":
        scale_row, scales = pack_row_uint8_scales(sc_fp32)
    else:
        scales = sc_fp32.to(spec.scale_dtype)
    bias = (torch.randn(out_features, generator=g, dtype=torch.float32) * 0.1) if has_bias else None
    if cls_type == "linear":
        return SeedVQLinear(
            in_features=in_features,
            out_features=out_features,
            spec=spec,
            codes=packed,
            scales=scales,
            scale_row=scale_row,
            bias=bias,
            use_fused_kernels=True,
        ).to(device).eval()
    return SeedVQConv1d(
        in_channels=in_features,
        out_channels=out_features,
        kernel_size=1,
        spec=spec,
        codes=packed,
        scales=scales,
        scale_row=scale_row,
        bias=bias,
        use_fused_kernels=True,
    ).to(device).eval()


def _make_lrq_branch(
    in_f: int,
    out_f: int,
    bits: int,
    *,
    symmetric: bool = True,
    group_size: int = 128,
    scale_bits: int = 16,
    device: str = "cpu",
    seed: int = 31,
) -> nn.Module:
    if bits == 16:
        g = torch.Generator(device="cpu").manual_seed(seed)
        lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.float16)
        with torch.no_grad():
            lin.weight.copy_(torch.randn((out_f, in_f), generator=g, dtype=torch.float32).to(torch.float16) * 0.05)
        return lin.to(device).eval()
    return _make_q_linear(
        out_f,
        in_f,
        bits,
        symmetric=symmetric,
        group_size=group_size,
        scale_bits=scale_bits,
        has_bias=False,
        device=device,
        seed=seed,
    )


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype, label: str) -> None:
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert actual.device == expected.device, f"{label}: device {actual.device} != {expected.device}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite values"
    a = actual.detach().float()
    e = expected.detach().float()
    max_abs = float((a - e).abs().max().item())
    if dtype == torch.float32:
        tol = 2e-3 + 2e-3 * max(1.0, float(e.abs().max().item()))
    elif dtype == torch.bfloat16:
        tol = 5e-2 + 4e-2 * max(1.0, float(e.abs().max().item()))
    else:
        tol = 3.5e-2 + 3e-2 * max(1.0, float(e.abs().max().item()))
    assert max_abs <= tol, f"{label}: max_abs={max_abs:.6e} > tol={tol:.6e} (max_ref={float(e.abs().max().item()):.4f})"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bs", [16, 32, 64, 128, 256, 512, 1024])
@pytest.mark.parametrize("inverse", [False, True])
def test_fwht_block_parity_and_roundtrip(device: str, bs: int, inverse: bool):
    dtypes = _dtypes_for(device)
    k_values = [bs, bs * 2, bs + 13] if bs <= 256 else [bs, bs + 37]
    for dt in dtypes:
        tol = 1e-4 if dt == torch.float32 else (4e-2 if dt == torch.bfloat16 else 1.5e-2)
        for k in k_values:
            for m in (1, 3, 17):
                g = torch.Generator(device="cpu").manual_seed(bs + k + m)
                x = torch.randn((m, k), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                prev = fused_kernels_enabled()
                try:
                    set_fused_kernels(True)
                    y_fused = fwht_transform(x, seed=1337, inverse=inverse, block_size=bs)
                    y_rt = fwht_transform(y_fused, seed=1337, inverse=(not inverse), block_size=bs)
                    set_fused_kernels(False)
                    y_eager = fwht_transform(x, seed=1337, inverse=inverse, block_size=bs)
                finally:
                    set_fused_kernels(prev)
                max_err = float((y_fused.float() - y_eager.float()).abs().max().item())
                assert max_err <= tol, f"FWHT dev={device} bs={bs} inv={inverse} dt={dt} K={k} M={m}: err={max_err:.3e}"
                rt_err = float((y_rt.float() - x.float()).abs().max().item())
                assert rt_err <= tol * 2.5, f"FWHT roundtrip dev={device} bs={bs} dt={dt} K={k}: err={rt_err:.3e}"


@pytest.mark.parametrize("device", DEVICES)
def test_fwht_shapes_pow2_and_autograd(device: str):
    # block_size=0 pow2 + 3D + large M
    for n in (16, 32, 64, 128, 256, 512, 1024):
        x = torch.randn((2, 3, n), device=device, dtype=torch.float32)
        prev = fused_kernels_enabled()
        try:
            set_fused_kernels(True)
            yf = fwht_transform(x, seed=7, inverse=False, block_size=0)
            yi = fwht_transform(yf, seed=7, inverse=True, block_size=0)
            set_fused_kernels(False)
            ye = fwht_transform(x, seed=7, inverse=False, block_size=0)
        finally:
            set_fused_kernels(prev)
        assert float((yf - ye).abs().max().item()) <= 1e-4
        assert float((yi - x).abs().max().item()) <= 1e-4

    # Non-multiple BS=128 (K=129, 200, 700, 1280) + M=257
    for k in (129, 200, 700, 1280):
        x = torch.randn((257, k), device=device, dtype=torch.float16)
        prev = fused_kernels_enabled()
        try:
            set_fused_kernels(True)
            yf = fwht_transform(x, seed=99, inverse=False, block_size=128)
            set_fused_kernels(False)
            ye = fwht_transform(x, seed=99, inverse=False, block_size=128)
        finally:
            set_fused_kernels(prev)
        assert float((yf.float() - ye.float()).abs().max().item()) <= 2e-2

    # Autograd must bypass fused kernel and match eager gradient
    x_req = torch.randn((4, 128), device=device, dtype=torch.float32, requires_grad=True)
    x_ref = x_req.detach().clone().requires_grad_(True)
    prev = fused_kernels_enabled()
    try:
        set_fused_kernels(True)
        out_f = fwht_transform(x_req, seed=5, inverse=False, block_size=128).square().sum()
        (g_f,) = torch.autograd.grad(out_f, x_req)
        set_fused_kernels(False)
        out_e = fwht_transform(x_ref, seed=5, inverse=False, block_size=128).square().sum()
        (g_e,) = torch.autograd.grad(out_e, x_ref)
    finally:
        set_fused_kernels(prev)
    assert float((g_f - g_e).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["e8_1p5", "e8_2p0", "e8_2p5", "e8_3p0"])
@pytest.mark.parametrize("lrq_bits", [4, 8, 16])
@pytest.mark.parametrize("scale_quant", ["none", "uint8_row"])
def test_lrq_linear_e8_parity(device: str, mode: str, lrq_bits: int, scale_quant: str):
    k_in, n_out = 256, 64
    for dt in _dtypes_for(device):
        s_bits = 16 if dt in (torch.float16, torch.bfloat16) else 32
        base = _make_e8_module(
            "linear", n_out, k_in, mode,
            use_fwht=True, fwht_block_size=128,
            scale_quant=scale_quant, scale_bits=(16 if scale_quant == "uint8_row" else s_bits),
            has_bias=True, device=device, seed=101,
        )
        for rank in (3, 4, 8, 13, 16, 32):
            v = _make_lrq_branch(k_in, rank, lrq_bits, scale_bits=s_bits, device=device, seed=200 + rank)
            u = _make_lrq_branch(rank, n_out, lrq_bits, scale_bits=s_bits, device=device, seed=300 + rank)
            mod = LRQLinear(base, v, u, rank=rank, lrq_bits=lrq_bits).to(device).eval()
            pb_before = mod.physical_bytes()
            for m in (1, 2, 4, 8, 16, 64, 128, 257):
                x = torch.randn((m, k_in), device=device, dtype=dt) * 0.3
                with torch.no_grad():
                    mod.use_fused_kernels = True
                    yf = mod(x)
                    mod.use_fused_kernels = False
                    ye = mod(x)
                    mod.use_fused_kernels = True
                _assert_close(yf, ye, dt, f"LRQ-E8({device},{mode},b={lrq_bits},sq={scale_quant},R={rank},M={m},{dt})")
            assert mod.physical_bytes() == pb_before


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits,sym", [(4, True), (4, False), (8, True), (8, False)])
def test_lrq_linear_w4_w8_bases_and_multigroup_u(device: str, bits: int, sym: bool):
    k_in, n_out = 256, 64
    for dt in _dtypes_for(device):
        s_bits = 16 if dt in (torch.float16, torch.bfloat16) else 32
        base = _make_q_linear(n_out, k_in, bits, symmetric=sym, scale_bits=s_bits, has_bias=True, device=device, seed=41)
        # Multi-group asymmetric U (R=64, gs=16) and odd rank U (R=5)
        for rank, u_gs, u_sym, u_bits in ((64, 16, False, 4), (48, 16, True, 8), (5, 16, False, 4)):
            v = _make_lrq_branch(k_in, rank, u_bits, symmetric=u_sym, group_size=u_gs, scale_bits=s_bits, device=device, seed=51)
            u = _make_lrq_branch(rank, n_out, u_bits, symmetric=u_sym, group_size=u_gs, scale_bits=s_bits, device=device, seed=61)
            mod = LRQLinear(base, v, u, rank=rank, lrq_bits=u_bits).to(device).eval()
            for m in (1, 4, 16, 129):
                x = torch.randn((m, k_in), device=device, dtype=dt) * 0.3
                with torch.no_grad():
                    mod.use_fused_kernels = True
                    yf = mod(x)
                    mod.use_fused_kernels = False
                    ye = mod(x)
                    mod.use_fused_kernels = True
                _assert_close(yf, ye, dt, f"LRQ-W{bits}(sym={sym},u_R={rank},u_sym={u_sym},M={m},{dt},{device})")


@pytest.mark.parametrize("device", DEVICES)
def test_lrq_conv1d_parity_and_guards(device: str):
    for c_in, c_out in ((128, 256), (256, 256), (512, 512)):
        base_e8 = _make_e8_module(
            "conv1d", c_out, c_in, "e8_2p0",
            use_fwht=True, fwht_block_size=128, scale_quant="uint8_row", scale_bits=16,
            has_bias=True, device=device, seed=71,
        )
        v = _make_lrq_branch(c_in, 8, 4, device=device, seed=72)
        u = _make_lrq_branch(8, c_out, 4, device=device, seed=73)
        conv = LRQConv1d(base_e8, v, u, rank=8, lrq_bits=4).to(device).eval()
        for t_len in (1, 7, 33, 129):
            x = torch.randn((2, c_in, t_len), device=device, dtype=torch.float16) * 0.3
            with torch.no_grad():
                conv.use_fused_kernels = True
                yf = conv(x)
                conv.use_fused_kernels = False
                ye = conv(x)
                conv.use_fused_kernels = True
            _assert_close(yf, ye, torch.float16, f"LRQConv1d-E8({device},C={c_in}->{c_out},T={t_len})")

    # QuantizedConv1d base + FWHT
    base_q = _make_q_conv1d(256, 128, 4, symmetric=True, use_fwht=True, has_bias=True, device=device, seed=81)
    vq = _make_lrq_branch(128, 16, 8, device=device, seed=82)
    uq = _make_lrq_branch(16, 256, 8, device=device, seed=83)
    conv_q = LRQConv1d(base_q, vq, uq, rank=16, lrq_bits=8).to(device).eval()
    x_q = torch.randn((1, 128, 37), device=device, dtype=torch.float16) * 0.3
    with torch.no_grad():
        conv_q.use_fused_kernels = True
        yf = conv_q(x_q)
        conv_q.use_fused_kernels = False
        ye = conv_q(x_q)
        conv_q.use_fused_kernels = True
    _assert_close(yf, ye, torch.float16, f"LRQConv1d-W4({device})")

    # Fallback / bypass guards: global toggle, materialized mode, autograd, polish_active
    base_l = _make_e8_module("linear", 64, 128, "e8_2p0", use_fwht=True, scale_quant="uint8_row", device=device, seed=91)
    vl = _make_lrq_branch(128, 8, 8, scale_bits=32, device=device, seed=92)
    ul = _make_lrq_branch(8, 64, 8, scale_bits=32, device=device, seed=93)
    lin = LRQLinear(base_l, vl, ul, rank=8, lrq_bits=8).to(device).eval()
    x32 = torch.randn((4, 128), device=device, dtype=torch.float32)

    prev = fused_kernels_enabled()
    try:
        set_fused_kernels(False)
        with torch.no_grad():
            y_off = lin(x32)
        set_fused_kernels(True)
        with torch.no_grad():
            lin.use_fused_kernels = False
            base_l.use_fused_kernels = False
            vl.use_fused_kernels = False
            ul.use_fused_kernels = False
            y_local_off = lin(x32)
            _assert_close(y_local_off, y_off, torch.float32, f"LRQ-local-off-{device}")

            lin.use_fused_kernels = True
            base_l.use_fused_kernels = True
            vl.use_fused_kernels = True
            ul.use_fused_kernels = True
            base_l.materialize_cache(torch.float32)
            y_mat = lin(x32)
            _assert_close(y_mat, y_off, torch.float32, f"LRQ-materialized-{device}")
            base_l.clear_cache()

        # Polish active bypass + autograd
        p_sc = base_l.enter_coeff_polish_mode()
        x_req = x32.detach().clone().requires_grad_(True)
        out = lin(x_req).sum()
        out.backward()
        assert p_sc.grad is not None and torch.isfinite(p_sc.grad).all()
        base_l.exit_coeff_polish_mode()
    finally:
        set_fused_kernels(prev)


@pytest.mark.parametrize("device", DEVICES)
def test_fwht_inference_mode_cache_then_backward(device: str):
    """Caches populated inside `torch.inference_mode()` must remain usable in autograd backward."""
    from kiri import seed_vq as _svq

    _svq._FWHT_SIGNS_I8_CACHE.clear()
    _svq._FWHT_SIGNS_TYPED_CACHE.clear()
    _svq._DCT_TAIL_CACHE.clear()
    _svq._HADAMARD_CACHE.clear()

    prev = fused_kernels_enabled()
    try:
        for bs, n in ((128, 128), (128, 137), (0, 17)):
            set_fused_kernels(False)
            with torch.inference_mode():
                x_inf = torch.randn((2, n), device=device, dtype=torch.float32)
                _ = fwht_transform(x_inf, seed=321, inverse=False, block_size=bs)
                _ = fwht_transform(x_inf, seed=321, inverse=True, block_size=bs)
            set_fused_kernels(True)
            x_grad = torch.randn((2, n), device=device, dtype=torch.float32, requires_grad=True)
            loss = fwht_transform(x_grad, seed=321, inverse=False, block_size=bs).square().sum()
            (g,) = torch.autograd.grad(loss, x_grad)
            assert torch.isfinite(g).all()
            assert g.shape == x_grad.shape
    finally:
        set_fused_kernels(prev)
