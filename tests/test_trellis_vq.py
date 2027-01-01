"""Unit tests for KIRI-Trellis Output-Axis (`Col-Trellis`) prototype (`kiri.trellis_vq`)."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn

from kiri.seed_vq import SeedVQSpec, encode_seed_vq_block_obq
from kiri.solvers import _safe_cholesky
from kiri.trellis_vq import (
    TrellisVQLinear,
    build_trellis_lut_py,
    compute_asymmetric_target,
    decode_trellis_packed_cpp,
    decode_trellis_packed_py,
    encode_trellis_vq_obq,
    get_trellis_lut,
    make_trellis_spec,
    pack_trellis_col_tiles_py,
    trellis_vq_bytes,
)


@pytest.mark.parametrize("L", [10, 12])
@pytest.mark.parametrize("codebook_mode", ["gauss_inv", "ih4"])
def test_lut_and_decode_parity(L: int, codebook_mode: str) -> None:
    lut_py = build_trellis_lut_py(L, codebook_mode=codebook_mode)
    lut_cpp = get_trellis_lut(L, codebook_mode=codebook_mode)
    assert lut_cpp.shape == (1 << L, 2)
    max_err = float((lut_py - lut_cpp).abs().max().item())
    assert max_err < 1e-5, f"LUT mismatch for L={L}, mode={codebook_mode}: max_err={max_err}"

    std = float(lut_cpp.std().item())
    assert 0.90 < std < 1.10

    # Test non-divisible n_out (257 -> 1 full tile 256 + 1 tail row) and in_features=65
    gen = torch.Generator().manual_seed(42 + L)
    n_out, in_features, k_bits, gs, tile_n = 257, 65, 3, 32, 256
    state_bits = L - k_bits
    t_s0 = []
    t_bs = []
    for p, tr in enumerate([256, 1]):
        steps = (tr + 1) // 2
        t_s0.append(torch.randint(0, 1 << state_bits, (in_features,), generator=gen, dtype=torch.int64))
        t_bs.append(torch.randint(0, 1 << k_bits, (in_features, steps), generator=gen, dtype=torch.uint8))
    packed = pack_trellis_col_tiles_py(t_s0, t_bs, n_out, in_features, L, k_bits, tile_n=tile_n)

    ng = (in_features + gs - 1) // gs
    scales_f16 = torch.rand((n_out, ng), generator=gen).clamp_min(1e-3).to(torch.float16)
    dec_py = decode_trellis_packed_py(packed, scales_f16, None, lut_cpp, n_out, in_features, L, k_bits, gs, "f16", tile_n=tile_n)
    dec_cpp = decode_trellis_packed_cpp(packed, scales_f16, None, lut_cpp, n_out, in_features, L, k_bits, gs, "f16", tile_n=tile_n)
    assert float((dec_py - dec_cpp).abs().max().item()) < 1e-5

    scale_row = torch.rand((n_out, 1), generator=gen).clamp_min(1e-2).to(torch.float16)
    scales_u8 = torch.randint(1, 256, (n_out, ng), generator=gen, dtype=torch.uint8)
    dec_py_u8 = decode_trellis_packed_py(packed, scales_u8, scale_row, lut_cpp, n_out, in_features, L, k_bits, gs, "uint8_row", tile_n=tile_n)
    dec_cpp_u8 = decode_trellis_packed_cpp(packed, scales_u8, scale_row, lut_cpp, n_out, in_features, L, k_bits, gs, "uint8_row", tile_n=tile_n)
    assert float((dec_py_u8 - dec_cpp_u8).abs().max().item()) < 1e-5


@pytest.mark.parametrize("mode", ["trellis_1p0", "trellis_1p5", "trellis_2p0", "trellis_2p5", "trellis_3p0"])
@pytest.mark.parametrize("shape", [(31, 63), (64, 130), (257, 128), (300, 65)])
def test_output_axis_roundtrip(mode: str, shape: tuple[int, int]) -> None:
    torch.manual_seed(123)
    n_out, in_features = shape
    w = torch.randn(n_out, in_features)
    spec = make_trellis_spec(mode, L=12, group_size=64, scale_quant="f16", use_fwht=False, tile_n=256)
    eye = torch.eye(in_features, dtype=torch.float64)
    res = encode_trellis_vq_obq(w, spec, L_gram=eye, gram_raw=eye, scale_refit_sweeps=1, rtn_guard=False)

    lut = get_trellis_lut(spec.L, spec.codebook_mode, spec.seed)
    w_dec = decode_trellis_packed_cpp(
        res.codes_packed, res.scales, res.scale_row, lut,
        n_out, in_features, spec.L, spec.k_bits, spec.group_size, spec.scale_quant, tile_n=spec.tile_n
    )
    max_err = float((w_dec - res.weight_hat.float()).abs().max().item())
    assert max_err < 1e-5, f"Roundtrip mismatch mode={mode}, shape={shape}: max_err={max_err}"


def test_physical_bytes_exact() -> None:
    torch.manual_seed(7)
    for n_out in (32, 256, 300):
        lin = nn.Linear(256, n_out, bias=True)
        for scale_quant in ("f16", "uint8_row"):
            for sp_frac in (0.0, 0.0025):
                spec = make_trellis_spec(
                    "trellis_1p5", L=12, group_size=64, scale_quant=scale_quant,
                    tile_n=256, sparse_outlier_frac=sp_frac
                )
                mod, res = TrellisVQLinear.from_linear(lin, spec, scale_refit_sweeps=1)
                expected = trellis_vq_bytes(
                    lin.out_features, lin.in_features, spec, sparse_nnz=res.sparse_nnz, has_bias=True
                )
                assert mod.physical_bytes() == expected


def test_gaussian_rd_beats_e8() -> None:
    torch.manual_seed(2027)
    n_out, in_features = 256, 512
    w = torch.randn(n_out, in_features)
    var = float(w.pow(2).mean().item())

    for t_mode, e_mode, e_bpb in [
        ("trellis_1p0", "e8_1p0", 8),
        ("trellis_1p5", "e8_1p5", 12),
        ("trellis_2p0", "e8_2p0", 16),
    ]:
        e_spec = SeedVQSpec(
            mode=e_mode, block_dim=8, bits_per_block=e_bpb,
            group_size=64, scale_quant="uint8_row", use_fwht=False, refine_240=True
        )
        e_res = encode_seed_vq_block_obq(w, e_spec, L_gram=None, gram_raw=None, scale_refit_sweeps=0)
        e_mse = float((e_res.weight_hat.double() - w.double()).pow(2).mean().item())

        t_spec = make_trellis_spec(t_mode, L=12, codebook_mode="ih4", group_size=64, scale_quant="uint8_row", use_fwht=False)
        t_res = encode_trellis_vq_obq(w, t_spec, L_gram=None, gram_raw=None, scale_refit_sweeps=2)
        t_mse = float((t_res.weight_hat.double() - w.double()).pow(2).mean().item())

        e_sqnr = 10.0 * math.log10(var / e_mse)
        t_sqnr = 10.0 * math.log10(var / t_mse)
        assert t_mse < e_mse, f"{t_mode} ({t_sqnr:.2f} dB) did not beat {e_mode} ({e_sqnr:.2f} dB)"


def test_anisotropic_obq_beats_e8() -> None:
    """Col-Trellis 1-col OBQ must crush E8 OBQ by > 0.8 dB on correlated anisotropic Hessian."""
    torch.manual_seed(2028)
    n_out, K = 256, 256
    w = torch.randn(n_out, K, dtype=torch.float64)
    # Correlated AR(1) + anisotropic spectrum (cond ~ 1000)
    idx = torch.arange(K, dtype=torch.float64)
    cov = (0.85 ** (idx[:, None] - idx[None, :]).abs())
    d_scale = torch.linspace(1.0, 10.0, K, dtype=torch.float64)
    g = (d_scale[:, None] * cov * d_scale[None, :])
    g = 0.5 * (g + g.T)
    g_reg = g + 0.005 * torch.diagonal(g).mean() * torch.eye(K, dtype=torch.float64)
    L_g = _safe_cholesky(g_reg, base_rel=1e-10)
    y_norm = float(((w @ g) * w).sum().item())

    es = SeedVQSpec(
        mode="e8_1p5", block_dim=8, bits_per_block=12, group_size=64,
        scale_quant="uint8_row", use_fwht=True, fwht_block_size=128, refine_240=True
    )
    e_res = encode_seed_vq_block_obq(w, es, L_gram=L_g, gram_raw=g, scale_refit_sweeps=2)
    e_err = float((((e_res.weight_hat.double() - w) @ g) * (e_res.weight_hat.double() - w)).sum().item())
    e_sqnr = 10.0 * math.log10(y_norm / e_err)

    ts = make_trellis_spec(
        "trellis_1p5", L=12, codebook_mode="ih4", group_size=64,
        scale_quant="uint8_row", use_fwht=True, fwht_block_size=128, tile_n=256, act_order=True
    )
    t_res = encode_trellis_vq_obq(w, ts, L_gram=L_g, gram_raw=g, scale_refit_sweeps=2, rtn_guard=False)
    t_err = float((((t_res.weight_hat.double() - w) @ g) * (t_res.weight_hat.double() - w)).sum().item())
    t_sqnr = 10.0 * math.log10(y_norm / t_err)

    assert t_sqnr > e_sqnr + 0.8, f"Expected > +0.8 dB gain: Col-Trellis={t_sqnr:.2f} dB vs E8={e_sqnr:.2f} dB"


def test_asymmetric_obq_exact() -> None:
    torch.manual_seed(99)
    n_out, K, N = 32, 64, 512
    w = torch.randn(n_out, K, dtype=torch.float64)
    x = torch.randn(N, K, dtype=torch.float64)
    g = x.T @ x

    w_id, _ = compute_asymmetric_target(w, g, g, damp_rel=0.01)
    assert float((w_id - w).abs().max().item()) < 1e-10

    x_hat = x + 0.35 * torch.randn_like(x)
    g_hat = x_hat.T @ x_hat
    c_mat = x.T @ x_hat
    w_star, L_hat = compute_asymmetric_target(w, g_hat, c_mat, damp_rel=0.01)

    spec = make_trellis_spec("trellis_1p5", L=12, group_size=64, scale_quant="uint8_row", use_fwht=True, tile_n=32)
    y_true = x @ w.T
    L_sym = _safe_cholesky(g_hat + 0.01 * torch.diagonal(g_hat).mean() * torch.eye(K, dtype=torch.float64))
    res_sym = encode_trellis_vq_obq(w, spec, L_gram=L_sym, gram_raw=g_hat)
    res_asym = encode_trellis_vq_obq(w_star, spec, L_gram=L_hat, gram_raw=g_hat)

    err_sym = float((x_hat @ res_sym.weight_hat.double().T - y_true).pow(2).sum().item())
    err_asym = float((x_hat @ res_asym.weight_hat.double().T - y_true).pow(2).sum().item())
    assert err_asym < err_sym, f"Asymmetric OBQ err={err_asym:.4f} >= symmetric err={err_sym:.4f}"


def test_trellis_linear_forward_and_sparse() -> None:
    torch.manual_seed(555)
    lin = nn.Linear(128, 64, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(64, 128))
        # Inject 5 extreme Super Weights
        lin.weight[0, 3] = 100.0
        lin.weight[7, 42] = -95.0
        lin.weight[19, 100] = 88.0
        lin.weight[33, 64] = -110.0
        lin.weight[61, 12] = 120.0

    spec_no_sp = make_trellis_spec("trellis_1p0", L=12, group_size=64, use_fwht=True, sparse_outlier_frac=0.0)
    spec_sp = make_trellis_spec("trellis_1p0", L=12, group_size=64, use_fwht=True, sparse_outlier_frac=0.0025)

    _, res_no_sp = TrellisVQLinear.from_linear(lin, spec_no_sp)
    mod_sp, res_sp = TrellisVQLinear.from_linear(lin, spec_sp)

    mse_no_sp = float((res_no_sp.weight_hat - lin.weight.data).pow(2).mean().item())
    mse_sp = float((res_sp.weight_hat - lin.weight.data).pow(2).mean().item())
    assert res_sp.sparse_nnz == 20
    # FWHT smears a spike of ~100 into +/-8.83 across that row; extracting it prevents row-scale inflation.
    assert mse_sp < mse_no_sp * 0.8
    # And compare spike rows' MSE directly (much sharper drop than full-matrix average).
    spike_rows = [0, 7, 19, 33, 61]
    row_mse_no_sp = float((res_no_sp.weight_hat[spike_rows] - lin.weight.data[spike_rows]).pow(2).mean().item())
    row_mse_sp = float((res_sp.weight_hat[spike_rows] - lin.weight.data[spike_rows]).pow(2).mean().item())
    assert row_mse_sp < row_mse_no_sp * 0.75, f"Expected spike-row MSE drop: {row_mse_sp} vs {row_mse_no_sp}"

    x = torch.randn(4, 128)
    y_mod = mod_sp(x)
    w_deq = mod_sp.dequantize_weight()
    y_ref = torch.nn.functional.linear(x, w_deq, lin.bias.data)
    assert float((y_mod - y_ref).abs().max().item()) < 1e-5
