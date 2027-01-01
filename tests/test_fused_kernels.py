"""Tests for unified fused quantized linear kernels (CPU / MPS / CUDA).

Verifies:
  - Numerical parity vs PyTorch eager (`use_fused_kernels=False`) across:
      * K in (1, 7, 13, 29, 129, 256, 1024)
      * M in (1, 3, 16, 33)
      * W4 sym/asym, W8 sym/asym
      * E8 Voronoi ladder: e8_1p5, e8_2p0, e8_2p5, e8_3p0
      * Both fp32 and fp16 activations & scales
  - Direct `QuantizedLinear.forward()` and `SeedVQLinear.forward()` dispatch
  - 3D activation tensors (B, T, K) and bias / no-bias variants
  - Zero extra persistent `physical_bytes()`
  - `set_fused_kernels(False)` fallback and clean restore
  - `kernel_status()` reporting and `SeedVQLinear` runtime_mode in ("packed", "fused", "materialized")
  - Runs automatically across all available devices (cpu, plus mps/cuda if present).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import kiri
from kiri.kernels import fused_kernels_enabled, kernel_status, set_fused_kernels
from kiri.quant import (
    QuantSpec,
    QuantizedLinear,
    weight_bytes,
)
from kiri.seed_vq import (
    SEED_VQ_PRESETS,
    SeedVQLinear,
    SeedVQSpec,
    num_blocks,
    num_groups,
    pack_block_codes,
    seed_vq_bytes,
    set_vq_runtime_mode,
)

K_VALUES = (1, 7, 13, 29, 129, 256, 1024)
M_VALUES = (1, 3, 16, 33)
E8_MODES = ("e8_1p5", "e8_2p0", "e8_2p5", "e8_3p0")


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


DEVICES = _available_devices()


def _make_quant_linear(
    out_features: int,
    in_features: int,
    bits: int,
    symmetric: bool,
    scale_bits: int,
    *,
    group_size: int = 128,
    has_bias: bool = True,
    device: str = "cpu",
    seed: int = 42,
) -> QuantizedLinear:
    g = torch.Generator(device="cpu").manual_seed(seed)
    spec = QuantSpec(
        bits=bits,
        group_size=group_size,
        symmetric=symmetric,
        scale_bits=scale_bits,
        zp_bits=16 if not symmetric else 16,
    )
    ng = (in_features + min(group_size, in_features) - 1) // min(group_size, in_features)
    q_int = torch.randint(spec.qmin, spec.qmax + 1, (out_features, in_features), generator=g, dtype=torch.int8)
    scales = (torch.rand((out_features, ng), generator=g, dtype=torch.float32) * 0.08 + 0.01).to(spec.scale_dtype)
    zeros = None
    if not symmetric:
        zeros = torch.randint(spec.qmin, spec.qmax + 1, (out_features, ng), generator=g, dtype=torch.int16).to(
            spec.zp_dtype
        )
    bias = (torch.randn(out_features, generator=g, dtype=torch.float32) * 0.1) if has_bias else None
    mod = QuantizedLinear(
        in_features=in_features,
        out_features=out_features,
        spec=spec,
        q_int=q_int,
        scales=scales,
        zeros=zeros,
        bias=bias,
        use_fused_kernels=True,
    )
    return mod.to(device).eval()


def _make_seed_vq_linear(
    out_features: int,
    in_features: int,
    mode: str,
    scale_bits: int,
    *,
    group_size: int = 128,
    has_bias: bool = True,
    device: str = "cpu",
    seed: int = 123,
) -> SeedVQLinear:
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = SEED_VQ_PRESETS[mode]
    spec = SeedVQSpec(
        mode=base.mode,
        block_dim=base.block_dim,
        bits_per_block=base.bits_per_block,
        group_size=group_size,
        scale_bits=scale_bits,
        use_fwht=False,
    )
    b_tot = num_blocks(in_features, spec.block_dim)
    n_g = num_groups(in_features, spec)
    max_code = (1 << spec.bits_per_block)
    raw_codes = torch.randint(0, max_code, (out_features, b_tot), generator=g, dtype=torch.int64)
    packed = pack_block_codes(raw_codes, spec.bits_per_block)
    scales = (torch.rand((out_features, n_g), generator=g, dtype=torch.float32) * 0.08 + 0.01).to(spec.scale_dtype)
    bias = (torch.randn(out_features, generator=g, dtype=torch.float32) * 0.1) if has_bias else None
    mod = SeedVQLinear(
        in_features=in_features,
        out_features=out_features,
        spec=spec,
        codes=packed,
        scales=scales,
        bias=bias,
        use_fused_kernels=True,
    )
    return mod.to(device).eval()


def _assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    act_dtype: torch.dtype,
    label: str,
) -> None:
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    assert actual.device == expected.device, f"{label}: device {actual.device} != {expected.device}"
    assert torch.isfinite(actual).all(), f"{label}: non-finite values in output"

    a = actual.detach().float()
    e = expected.detach().float()
    if act_dtype == torch.float32:
        atol, rtol = 2e-3, 2e-3
    else:
        atol, rtol = 3e-2, 3e-2

    max_abs = float((a - e).abs().max().item())
    scale = max(1.0, float(e.abs().max().item()))
    assert torch.allclose(a, e, atol=atol, rtol=rtol) or max_abs <= atol + rtol * scale, (
        f"{label}: max_abs={max_abs:.6e}, max_ref={float(e.abs().max().item()):.6e}, "
        f"atol={atol}, rtol={rtol}"
    )

    # Extra directional sanity check for non-trivial outputs
    e_norm = float(e.norm().item())
    a_norm = float(a.norm().item())
    if e_norm > 1e-4:
        cos = float(torch.dot(a.reshape(-1), e.reshape(-1)).item() / (max(a_norm, 1e-12) * e_norm))
        min_cos = 0.9999 if act_dtype == torch.float32 else 0.999
        assert cos >= min_cos, f"{label}: cosine similarity {cos:.6f} < {min_cos}"


def test_exports_and_kernel_status():
    assert hasattr(kiri, "set_fused_kernels")
    assert hasattr(kiri, "kernel_status")
    st = kernel_status()
    assert isinstance(st, dict)
    assert set(("enabled", "cpu", "cuda", "mps")).issubset(st.keys())
    assert isinstance(st["enabled"], bool)
    for key in ("cpu", "cuda", "mps"):
        assert isinstance(st[key], bool)

    prev = fused_kernels_enabled()
    try:
        set_fused_kernels(False)
        assert fused_kernels_enabled() is False
        assert kernel_status()["enabled"] is False
        set_fused_kernels(True)
        assert fused_kernels_enabled() is True
        assert kernel_status()["enabled"] is True
    finally:
        set_fused_kernels(prev)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits,symmetric", [(4, True), (4, False), (8, True), (8, False)])
@pytest.mark.parametrize("act_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("k_in", K_VALUES)
def test_quantized_linear_parity_and_footprint(
    device: str,
    bits: int,
    symmetric: bool,
    act_dtype: torch.dtype,
    k_in: int,
):
    n_out = 32
    scale_bits = 16 if act_dtype == torch.float16 else 32
    mod = _make_quant_linear(
        n_out,
        k_in,
        bits=bits,
        symmetric=symmetric,
        scale_bits=scale_bits,
        group_size=128,
        has_bias=True,
        device=device,
    )
    bias_bytes = int(mod.bias.numel() * mod.bias.element_size()) if mod.bias is not None else 0
    expected_bytes = weight_bytes(n_out, k_in, mod.spec) + bias_bytes
    assert mod.physical_bytes() == expected_bytes

    g = torch.Generator(device="cpu").manual_seed(1000 + k_in)
    for m in M_VALUES:
        x = (torch.randn((m, k_in), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dtype)
        with torch.no_grad():
            mod.use_fused_kernels = True
            y_fused = mod(x)
            mod.use_fused_kernels = False
            y_eager = mod(x)
            mod.use_fused_kernels = True
        _assert_close(
            y_fused,
            y_eager,
            act_dtype,
            f"QuantLinear(dev={device}, w{bits}, sym={symmetric}, dt={act_dtype}, M={m}, K={k_in})",
        )

    # Zero extra persistent bytes after fused forward
    assert mod.physical_bytes() == expected_bytes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", E8_MODES)
@pytest.mark.parametrize("act_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("k_in", K_VALUES)
def test_seed_vq_e8_parity_and_footprint(
    device: str,
    mode: str,
    act_dtype: torch.dtype,
    k_in: int,
):
    n_out = 24
    scale_bits = 16 if act_dtype == torch.float16 else 32
    mod = _make_seed_vq_linear(
        n_out,
        k_in,
        mode=mode,
        scale_bits=scale_bits,
        group_size=128,
        has_bias=True,
        device=device,
    )
    bias_bytes = int(mod.bias.numel() * mod.bias.element_size()) if mod.bias is not None else 0
    expected_bytes = seed_vq_bytes(n_out, k_in, mod.spec) + bias_bytes
    assert mod.physical_bytes() == expected_bytes

    g = torch.Generator(device="cpu").manual_seed(2000 + k_in)
    for m in M_VALUES:
        x = (torch.randn((m, k_in), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dtype)
        with torch.no_grad():
            mod.use_fused_kernels = True
            mod.runtime_mode = "fused"
            y_fused = mod(x)
            mod.use_fused_kernels = False
            mod.runtime_mode = "packed"
            y_eager = mod(x)
            mod.use_fused_kernels = True
        _assert_close(
            y_fused,
            y_eager,
            act_dtype,
            f"SeedVQLinear(dev={device}, mode={mode}, dt={act_dtype}, M={m}, K={k_in})",
        )

    assert mod.physical_bytes() == expected_bytes


@pytest.mark.parametrize("device", DEVICES)
def test_cross_dtype_scales_3d_input_and_no_bias(device: str):
    """Test fp32 activations with fp16 scales, fp16 activations with fp32 scales, 3D input, and bias=None."""
    g = torch.Generator(device="cpu").manual_seed(77)
    x32 = torch.randn((2, 5, 129), generator=g, dtype=torch.float32).to(device)
    x16 = x32.to(torch.float16)

    for act, s_bits in ((x32, 16), (x16, 32)):
        for bits in (4, 8):
            qmod = _make_quant_linear(
                16, 129, bits=bits, symmetric=True, scale_bits=s_bits, has_bias=False, device=device
            )
            with torch.no_grad():
                qmod.use_fused_kernels = True
                yf = qmod(act)
                qmod.use_fused_kernels = False
                ye = qmod(act)
            _assert_close(yf, ye, act.dtype, f"3D-nobias-w{bits}-s{s_bits}-{device}")

        emod = _make_seed_vq_linear(
            16, 129, mode="e8_2p0", scale_bits=s_bits, has_bias=False, device=device
        )
        with torch.no_grad():
            emod.use_fused_kernels = True
            yf = emod(act)
            emod.use_fused_kernels = False
            ye = emod(act)
        _assert_close(yf, ye, act.dtype, f"3D-nobias-e8_2p0-s{s_bits}-{device}")


@pytest.mark.parametrize("device", DEVICES)
def test_global_toggle_fallback_and_runtime_modes(device: str):
    """Verify set_fused_kernels(False) fallback and SeedVQLinear runtime_mode switching."""
    qmod = _make_quant_linear(128, 128, bits=4, symmetric=True, scale_bits=16, device=device)
    emod = _make_seed_vq_linear(16, 128, mode="e8_2p0", scale_bits=16, device=device)
    model = nn.Sequential(qmod, emod)
    x = torch.randn((4, 128), device=device, dtype=torch.float32)

    prev = fused_kernels_enabled()
    try:
        with torch.no_grad():
            set_fused_kernels(False)
            y_global_off = model(x)

            set_fused_kernels(True)
            qmod.use_fused_kernels = False
            emod.use_fused_kernels = False
            y_local_off = model(x)
            assert torch.equal(y_global_off, y_local_off)

            qmod.use_fused_kernels = True
            emod.use_fused_kernels = True
            assert set_vq_runtime_mode(model, "fused") == 1
            assert emod.runtime_mode == "fused"
            assert emod._cached_weight is None
            y_fused_mode = model(x)
            _assert_close(y_fused_mode, y_local_off, torch.float32, f"runtime-fused-{device}")

            assert set_vq_runtime_mode(model, "materialized") == 1
            assert emod.runtime_mode == "materialized"
            assert emod._cached_weight is not None
            y_mat_mode = model(x)
            _assert_close(y_mat_mode, y_local_off, torch.float32, f"runtime-mat-{device}")

            assert set_vq_runtime_mode(model, "packed") == 1
            assert emod.runtime_mode == "packed"
            assert emod._cached_weight is None
    finally:
        set_fused_kernels(prev)
