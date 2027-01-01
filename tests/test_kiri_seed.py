"""KIRI-Seed Verification Matrix (S1-S8): E8 Voronoi Ladder & Seed-VQ Invariants."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.allocator import (
    QuantStructChoice,
    SiteOptionCurve,
    allocate_hardware_budget,
)
from kiri.quant import (
    QuantSpec,
    apply_factorized_gauge,
    weight_bytes,
)
from kiri.seed_vq import (
    C99_DECODE_REFERENCE,
    C_J,
    C_P,
    C_S,
    E8VQLinear,
    E8VQSpec,
    U32_MASK,
    M1,
    M2,
    M3,
    SEED_VQ_PRESETS,
    SeedVQLinear,
    SeedVQSpec,
    cvp_e8,
    decode_e8_codes,
    encode_e8_codes,
    encode_seed_vq_block_obq,
    fwht_transform,
    generate_seed_atoms,
    get_e8_ladder_info,
    hash32_safe,
    pack_block_codes,
    quantize_linear_seed_vq,
    seed_vq_bytes,
    unpack_block_codes,
)
from kiri.solvers import _safe_cholesky


def _make_spd(n: int, seed: int, cond: float = 30.0, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=g, dtype=dtype)
    q, _ = torch.linalg.qr(a)
    eigs = torch.logspace(0.0, math.log10(cond), n, dtype=dtype)
    m = (q * eigs.unsqueeze(0)) @ q.T
    return 0.5 * (m + m.T)


def _exact_quad(H: torch.Tensor, D: torch.Tensor, G: torch.Tensor) -> float:
    return 0.5 * float(torch.trace(H @ D @ G @ D.T).item())


def _py_hash32_safe(s: int, p: int, j: int, salt: int = 0) -> int:
    h = (s ^ salt) & U32_MASK
    h = (h * C_S) & U32_MASK
    h = (h + ((p * C_P) & U32_MASK)) & U32_MASK
    h = (h + ((j * C_J) & U32_MASK)) & U32_MASK
    h = ((h ^ (h >> 16)) * M1) & U32_MASK
    h = ((h ^ (h >> 15)) * M2) & U32_MASK
    h = ((h ^ (h >> 16)) * M3) & U32_MASK
    h = (h ^ (h >> 16)) & U32_MASK
    return h


def _scalar_int2_rtn(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, int]:
    """Groupwise symmetric 2-bit scalar uniform quantizer {-1.5, -0.5, +0.5, +1.5} * s (2.125 bpw w/ g128)."""
    n_out, n_in = w.shape
    ng = math.ceil(n_in / group_size)
    w_hat = torch.empty_like(w)
    levels = torch.tensor([-1.5, -0.5, 0.5, 1.5], dtype=w.dtype, device=w.device)
    for gi in range(ng):
        c0 = gi * group_size
        c1 = min(n_in, c0 + group_size)
        wg = w[:, c0:c1]
        max_abs = wg.abs().amax(dim=1).clamp_min(1e-12)
        base_s = max_abs / 1.5
        best_s = base_s.clone()
        best_err = torch.full((n_out,), float("inf"), dtype=w.dtype, device=w.device)
        for r in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
            sc = (base_s * r).to(torch.float16).to(w.dtype).clamp_min(1e-12)
            z = wg / sc.unsqueeze(1)
            q = levels[(z.unsqueeze(-1) - levels).abs().argmin(dim=-1)]
            err = (q * sc.unsqueeze(1) - wg).square().sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sc, best_s)
        z = wg / best_s.unsqueeze(1)
        q = levels[(z.unsqueeze(-1) - levels).abs().argmin(dim=-1)]
        w_hat[:, c0:c1] = q * best_s.unsqueeze(1)
    total_bytes = n_out * math.ceil(n_in * 2 / 8) + n_out * ng * 2
    return w_hat, total_bytes


# ---------------------------------------------------------------------------
# S1: Theorem 5 — Block-Wise Reverse-Cholesky OBQ Exact Identity (m=29, dense H)
# ---------------------------------------------------------------------------
def test_s1_theorem5_block_obq_exact_identity_non_divisible():
    torch.manual_seed(1101)
    n_out, m = 16, 29  # non-divisible by block_dim=8! (blocks: 8, 8, 8, 5)
    lam = 0.08
    G_raw = _make_spd(m, seed=1102, cond=60.0, dtype=torch.float64)
    G_reg = G_raw + lam * torch.eye(m, dtype=torch.float64)
    L = _safe_cholesky(G_reg, base_rel=1e-12)
    W = torch.randn(n_out, m, dtype=torch.float64)
    H_diag = torch.rand(n_out, dtype=torch.float64) + 0.1
    H_full = _make_spd(n_out, seed=1103, cond=15.0, dtype=torch.float64)

    # 1. Exact pure Theorem 5 sweep with DENSE non-diagonal SPD H and arbitrary block perturbations
    K = torch.linalg.solve_triangular(L, torch.eye(m, dtype=torch.float64), upper=False)
    blocks = [(0, 8), (8, 16), (16, 24), (24, 29)]
    W_work = W.clone()
    W_hat_arb = torch.zeros_like(W)
    sum_id = 0.0
    for j0, j1 in reversed(blocks):
        delta_j = torch.randn(n_out, j1 - j0, dtype=torch.float64) * 0.07
        W_hat_arb[:, j0:j1] = W_work[:, j0:j1] + delta_j
        L_jj = L[j0:j1, j0:j1]
        E_j = delta_j @ L_jj
        sum_id += 0.5 * float(torch.trace(H_full @ E_j @ E_j.T).item())
        if j0 > 0:
            W_work[:, :j0] += E_j @ K[j0:j1, :j0]
    direct_full = _exact_quad(H_full, W_hat_arb - W, G_reg)
    rel_err_full = abs(sum_id - direct_full) / max(1.0, direct_full)
    assert rel_err_full < 1e-10, f"Theorem 5 dense-H non-divisible rel error: {rel_err_full:.3e}"

    # 2. Macro-block invariance & exact distortion accounting in encode_seed_vq_block_obq
    spec = SeedVQSpec(mode="e8_2p0", group_size=16, refine_240=True, act_order=False)
    r1 = encode_seed_vq_block_obq(W, spec, L_gram=L, pullback_diag=H_diag, gram_raw=G_raw, macro_blocks=1)
    r2 = encode_seed_vq_block_obq(W, spec, L_gram=L, pullback_diag=H_diag, gram_raw=G_raw, macro_blocks=2)
    r8 = encode_seed_vq_block_obq(W, spec, L_gram=L, pullback_diag=H_diag, gram_raw=G_raw, macro_blocks=8)

    assert torch.allclose(r1.weight_hat, r2.weight_hat, atol=1e-12)
    assert torch.allclose(r2.weight_hat, r8.weight_hat, atol=1e-12)
    assert torch.equal(r1.codes, r8.codes)

    direct_reg = _exact_quad(torch.diag(H_diag), r8.weight_hat - W, G_reg)
    direct_data = _exact_quad(torch.diag(H_diag), r8.weight_hat - W, G_raw)
    assert abs(r8.reg_distortion - direct_reg) < 1e-10 * max(1.0, direct_reg)
    assert abs(r8.data_distortion - direct_data) < 1e-10 * max(1.0, direct_data)


# ---------------------------------------------------------------------------
# S2: Overflow-Free Bit-Exact PRNG Parity vs Pure Python uint32
# ---------------------------------------------------------------------------
def test_s2_prng_bit_exact_parity_and_ih4_moments():
    assert "kiri_hash32_safe" in C99_DECODE_REFERENCE
    assert "e8_2p0" in C99_DECODE_REFERENCE

    edge_seeds = [0, 1, 42, 4095, 65535, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF]
    seeds_t = torch.tensor(edge_seeds, dtype=torch.int64)
    for salt in (0, 1234567, 0xDEADBEEF):
        for p in (0, 1, 3):
            for j in range(8):
                got = hash32_safe(seeds_t, p=p, j=j, salt=salt).tolist()
                exp = [_py_hash32_safe(s, p, j, salt) for s in edge_seeds]
                assert got == exp, f"PRNG mismatch for salt={salt:#x}, p={p}, j={j}: {got} != {exp}"

    # Verify IH4 moments over 8192 seeds x 8 dims (65536 samples)
    big_seeds = torch.arange(8192, dtype=torch.int64)
    atoms = generate_seed_atoms(big_seeds, block_dim=8, p=0, salt=7, dtype=torch.float64)
    assert atoms.shape == (8192, 8)
    mean = float(atoms.mean().item())
    var = float(atoms.var(unbiased=False).item())
    kurt = float(((atoms - mean) ** 4).mean().item() / (var ** 2) - 3.0)
    assert abs(mean) < 0.02, f"IH4 mean too large: {mean}"
    assert abs(var - 1.0) < 0.03, f"IH4 variance far from 1.0: {var}"
    assert abs(kurt - (-0.30)) < 0.08, f"IH4 excess kurtosis far from -0.30: {kurt}"


# ---------------------------------------------------------------------------
# S3: Exhaustive E8 Bijection (4,096 e8_1p5 + e8_2p0..3p0) & 0-Byte Footprint
# ---------------------------------------------------------------------------
def test_s3_e8_bijection_packing_and_zero_byte_footprint():
    # Check SNF bases & unimodular determinants across all 4 ladder levels
    expected_radices = {
        3: (2, 2, 2, 2, 4, 4, 4, 4),
        4: (4, 4, 4, 4, 4, 4, 4, 4),
        5: (4, 4, 4, 4, 8, 8, 8, 8),
        6: (8, 8, 8, 8, 8, 8, 8, 8),
    }
    for k, exp_r in expected_radices.items():
        info = get_e8_ladder_info(k)
        assert abs(abs(info["det_b_tilde"]) - 1.0) < 1e-9, f"det(B_tilde) != +-1 for k={k}: {info['det_b_tilde']}"
        assert info["radices"] == exp_r, f"Unexpected radices for k={k}: {info['radices']} != {exp_r}"
        assert sum(info["bit_widths"]) == 4 * k

    # Exhaustive bijection over ALL 4,096 codes of e8_1p5 (k=3)
    all_codes_3 = torch.arange(4096, dtype=torch.int64)
    u3 = decode_e8_codes(all_codes_3, k=3, dtype=torch.float64)
    assert u3.shape == (4096, 8)
    # Check all 4096 points are distinct!
    rounded_u3 = torch.round(u3 * 4.0).to(torch.int64)  # E8 + 0.25 lives in (1/4) Z^8
    assert torch.unique(rounded_u3, dim=0).shape[0] == 4096, "e8_1p5 decoded points are not all distinct!"
    # Re-encode decoded lattice points and verify 0.0 error round-trip
    alpha_ones = torch.ones(4096, dtype=torch.float64)
    re_codes_3, re_u3 = encode_e8_codes(u3, alpha_ones, k=3, refine_240=False)
    assert torch.equal(re_codes_3, all_codes_3), "e8_1p5 exhaustive encode(decode(c)) != c!"
    assert float((re_u3 - u3).abs().max().item()) == 0.0

    # Sampled + boundary bijection across e8_2p0 (k=4, 8192 codes), e8_2p5 (k=5), e8_3p0 (k=6)
    g = torch.Generator().manual_seed(1301)
    for k in (4, 5, 6):
        n_total = 1 << (4 * k)
        sample_c = torch.randint(0, n_total, (2048,), generator=g, dtype=torch.int64)
        sample_c[:4] = torch.tensor([0, 1, n_total - 2, n_total - 1], dtype=torch.int64)
        u_dec = decode_e8_codes(sample_c, k=k, dtype=torch.float64)
        re_c, re_u = encode_e8_codes(u_dec, torch.ones(sample_c.numel(), dtype=torch.float64), k=k, refine_240=False)
        assert torch.equal(re_c, sample_c), f"e8 k={k} bijection failed!"
        assert float((re_u - u_dec).abs().max().item()) == 0.0

    # Exact bit packing/unpacking round-trip across 12/16/20/24 bits for odd & even block counts
    for bits in (12, 16, 20, 24):
        max_c = (1 << bits) - 1
        for b_cnt in (1, 2, 3, 4, 5, 17):
            c = torch.randint(0, max_c + 1, (7, b_cnt), generator=g, dtype=torch.int64)
            c[0, 0] = 0
            c[0, -1] = max_c
            packed = pack_block_codes(c, bits)
            assert packed.dtype == torch.uint8
            assert packed.shape == (7, math.ceil(b_cnt * bits / 8))
            unpacked = unpack_block_codes(packed, b_cnt, bits)
            assert torch.equal(unpacked, c), f"Pack/unpack failed for bits={bits}, B={b_cnt}"

    # Exact 0-byte footprint match on n_in in {1, 7, 13, 29, 129} across ALL 6 presets + ZERO codebook buffers
    assert E8VQSpec is SeedVQSpec
    assert E8VQLinear is SeedVQLinear
    for mode_name, spec in SEED_VQ_PRESETS.items():
        for n_in in (1, 7, 13, 29, 129):
            for n_out in (1, 11):
                mod = SeedVQLinear(in_features=n_in, out_features=n_out, spec=spec, bias=torch.zeros(n_out))
                expected_no_bias = seed_vq_bytes(n_out, n_in, spec)
                actual_no_bias = mod.physical_bytes() - n_out * 4
                assert actual_no_bias == expected_no_bias, (
                    f"Byte mismatch for {mode_name} ({n_out}x{n_in}): {actual_no_bias} != {expected_no_bias}"
                )
                buf_names = {n for n, _ in mod.named_buffers()}
                assert buf_names == {"codes", "scales"}, f"Unexpected buffers (codebook leak?): {buf_names}"
                assert mod.codes.dtype == torch.uint8


# ---------------------------------------------------------------------------
# S4: L_JJ 240-Root OBQ Beats RTN by > 3.5 dB + Monotonicity Guard + act_order
# ---------------------------------------------------------------------------
def test_s4_l_jj_240_root_obq_beats_rtn_and_guard():
    torch.manual_seed(1401)
    n_out, n_in = 64, 64
    # Strongly correlated input covariance so OBQ error propagation excels
    G_raw = _make_spd(n_in, seed=1402, cond=1000.0, dtype=torch.float64)
    lam = 1e-3 * float(torch.diagonal(G_raw).mean().item())
    G_reg = G_raw + lam * torch.eye(n_in, dtype=torch.float64)
    L = _safe_cholesky(G_reg, base_rel=1e-12)
    W = torch.randn(n_out, n_in, dtype=torch.float64)

    spec_rtn = SeedVQSpec(mode="e8_2p0", group_size=64, refine_240=False, act_order=False)
    spec_obq_no240 = SeedVQSpec(mode="e8_2p0", group_size=64, refine_240=False, act_order=True)
    spec_obq_240 = SeedVQSpec(mode="e8_2p0", group_size=64, refine_240=True, act_order=True)

    res_rtn = encode_seed_vq_block_obq(W, spec_rtn, L_gram=None, gram_raw=G_raw)
    res_no240 = encode_seed_vq_block_obq(W, spec_obq_no240, L_gram=L, gram_raw=G_raw)
    res_240 = encode_seed_vq_block_obq(W, spec_obq_240, L_gram=L, gram_raw=G_raw)

    gain_db = 10.0 * math.log10(res_rtn.data_distortion / max(res_240.data_distortion, 1e-30))
    assert gain_db > 3.5, f"Expected OBQ 240-root gain > 3.5 dB over RTN, got {gain_db:.2f} dB"
    assert res_240.data_distortion <= res_no240.data_distortion + 1e-12

    # Per-row monotonicity guard vs RTN
    rtn_row = (((res_rtn.weight_hat - W) @ G_raw) * (res_rtn.weight_hat - W)).sum(dim=1)
    obq_row = (((res_240.weight_hat - W) @ G_raw) * (res_240.weight_hat - W)).sum(dim=1)
    assert bool((obq_row <= rtn_row + 1e-12).all().item())

    # Verify act_order unpermutation produces exact decoded weights with ZERO g_idx
    spec_ao = SeedVQSpec(mode="e8_2p0", group_size=16, refine_240=True, act_order=True)
    lin_ao = quantize_linear_seed_vq(nn.Linear(n_in, n_out, bias=False).double(), spec_ao, gram=G_raw, damping_alpha=1e-3)
    assert not hasattr(lin_ao, "g_idx")
    w_deq = lin_ao.dequantize_weight(dtype=torch.float64)
    res_ao = encode_seed_vq_block_obq(lin_ao.dequantize_weight(dtype=torch.float64), spec_ao, L_gram=None)
    assert torch.isfinite(w_deq).all()
    assert torch.allclose(w_deq, lin_ao.materialize_cache(dtype=torch.float64), atol=1e-12)


# ---------------------------------------------------------------------------
# S5: e8_2p0 & seed_sub_2p0 Beat Scalar INT2 at 2.125 bpw + FWHT Heavy-Tailed Gain
# ---------------------------------------------------------------------------
def test_s5_beats_scalar_int2_and_fwht_heavy_tailed_gain():
    torch.manual_seed(1501)
    n_out, n_in = 64, 128  # exact 1 group of 128 => 2.125 bpw!
    W = torch.randn(n_out, n_in, dtype=torch.float64)

    w_int2, b_int2 = _scalar_int2_rtn(W, group_size=128)
    mse_int2 = float((w_int2 - W).square().mean().item())

    for mode in ("e8_2p0", "seed_sub_2p0", "seed_omp_2p0"):
        spec = SeedVQSpec(mode=mode, group_size=128, scale_bits=16, act_order=False)
        b_vq = seed_vq_bytes(n_out, n_in, spec)
        assert b_vq == b_int2, f"{mode} byte count {b_vq} != INT2 {b_int2}"
        res = encode_seed_vq_block_obq(W, spec, L_gram=None)
        mse_vq = float((res.weight_hat - W).square().mean().item())
        if mode in ("e8_2p0", "seed_sub_2p0"):
            assert mse_vq < mse_int2, f"{mode} MSE ({mse_vq:.5f}) did not beat INT2 ({mse_int2:.5f})"
        else:
            assert math.isfinite(mse_vq) and mse_vq < float(W.square().mean().item())

        # Check decode matches weight_hat cleanly
        mod = SeedVQLinear.from_encode_result(res, n_in, n_out, spec)
        assert torch.allclose(mod.dequantize_weight(dtype=torch.float64), res.weight_hat, atol=1e-5)

    # Heavy-tailed weight matrix (Student-t df=2.5 approximation via Laplace + spikes)
    W_ht = torch.distributions.Laplace(0.0, 1.0).sample((64, 128)).to(torch.float64)
    # Inject sparse outlier channels
    W_ht[:, 5] *= 8.0
    W_ht[:, 42] *= 10.0
    spec_no_fwht = SeedVQSpec(mode="e8_2p0", group_size=128, use_fwht=False, act_order=False)
    spec_fwht = SeedVQSpec(mode="e8_2p0", group_size=128, use_fwht=True, fwht_seed=17, act_order=False)
    assert seed_vq_bytes(64, 128, spec_fwht) == seed_vq_bytes(64, 128, spec_no_fwht)

    r_no = encode_seed_vq_block_obq(W_ht, spec_no_fwht, L_gram=None)
    r_fw = encode_seed_vq_block_obq(W_ht, spec_fwht, L_gram=None)
    assert r_fw.data_distortion < r_no.data_distortion, (
        f"FWHT ({r_fw.data_distortion:.4f}) should beat no-FWHT ({r_no.data_distortion:.4f}) on heavy-tailed weights"
    )
    # Verify non-power-of-2 FWHT DCT-sign fallback is exact orthogonal
    x_np2 = torch.randn(4, 29, dtype=torch.float64)
    x_rt = fwht_transform(fwht_transform(x_np2, seed=9, inverse=False), seed=9, inverse=True)
    assert torch.allclose(x_rt, x_np2, atol=1e-12)
    # Verify SeedVQLinear round-trips FWHT weight identically
    mod_fw = SeedVQLinear.from_encode_result(r_fw, 128, 64, spec_fwht)
    assert torch.allclose(mod_fw.dequantize_weight(dtype=torch.float64), r_fw.weight_hat, atol=1e-5)


# ---------------------------------------------------------------------------
# S6: Frozen-Seed Coeff Polish Mode (Zero Jump, Exact Grad, 0 Re-Quant Err)
# ---------------------------------------------------------------------------
def test_s6_frozen_seed_coeff_polish_and_runtime_modes():
    torch.manual_seed(1601)
    in_f, out_f = 64, 32
    lin = nn.Linear(in_f, out_f, bias=True)
    spec = SeedVQSpec(mode="e8_2p0", group_size=32, scale_bits=16)
    mod = quantize_linear_seed_vq(lin, spec, gram=None)

    x = torch.randn(16, in_f)
    with torch.no_grad():
        y_packed = mod(x)
        mod.materialize_cache()
        assert mod.runtime_mode == "materialized"
        y_mat = mod(x)
        assert torch.allclose(y_packed, y_mat, atol=1e-6)
        assert mod.physical_bytes() == seed_vq_bytes(out_f, in_f, spec) + out_f * 4
        # _apply invalidates stale cache
        mod._apply(lambda t: t)
        assert mod.runtime_mode == "packed"

    codes_before = mod.codes.clone()
    p_scales = mod.enter_coeff_polish_mode()
    # Step-0 zero jump
    y_polish0 = mod(x)
    assert torch.allclose(y_polish0, y_packed, atol=1e-6), "Polish mode step-0 jump detected!"

    # Verify exact finite-difference gradient scaling (hook = 1 / sqrt(g_eff * E[u^2]))
    target = lin(x).detach()
    loss0 = F.mse_loss(y_polish0, target)
    loss0.backward()
    grad_hooked = p_scales.grad.clone()

    # Compute expected unscaled grad via finite difference at (0, 0)
    eps = 1e-3
    with torch.no_grad():
        orig_val = p_scales[0, 0].item()
        p_scales[0, 0] = orig_val + eps
        l_plus = float(F.mse_loss(mod(x), target).item())
        p_scales[0, 0] = orig_val - eps
        l_minus = float(F.mse_loss(mod(x), target).item())
        p_scales[0, 0] = orig_val
    fd_grad = (l_plus - l_minus) / (2.0 * eps)
    g_eff = min(in_f, mod.group_blocks * spec.block_dim)
    e_u2 = float(mod._polish_u_cache.square().mean().item())
    expected_hook_scale = 1.0 / math.sqrt(g_eff * e_u2)
    assert abs(float(grad_hooked[0, 0].item()) - fd_grad * expected_hook_scale) < 1e-3 * max(1.0, abs(fd_grad * expected_hook_scale))

    # Optimize scales only and verify strict loss drop + codes strictly frozen + 0 re-quant error on exit
    opt = torch.optim.Adam([p_scales], lr=5e-3)
    for _ in range(15):
        opt.zero_grad()
        F.mse_loss(mod(x), target).backward()
        opt.step()

    with torch.no_grad():
        loss_after = float(F.mse_loss(mod(x), target).item())
    assert loss_after < float(loss0.item()), f"Polish did not reduce loss: {loss_after} >= {loss0.item()}"
    assert torch.equal(mod.codes, codes_before), "codes buffer mutated during frozen-seed polish!"

    with torch.no_grad():
        saved_scales_fp16 = p_scales.detach().clamp_min(float(torch.finfo(torch.float16).tiny)).to(torch.float16)
    mod.exit_coeff_polish_mode()
    assert torch.equal(mod.scales, saved_scales_fp16), "Exit polish did not cast scales directly!"
    assert torch.equal(mod.codes, codes_before)


# ---------------------------------------------------------------------------
# S7: 2D Rate-Distortion Allocator Mixing FP16 / INT8 / INT4 / E8
# ---------------------------------------------------------------------------
def test_s7_2d_allocator_mixes_fp16_int8_int4_e8():
    torch.manual_seed(1701)
    n_out, n_in = 64, 128
    # 4 sites with very different sensitivity weights (simulating early/late/outlier layers)
    weights = [100.0, 10.0, 1.0, 0.2]
    curves = []
    for idx, w in enumerate(weights):
        c_e8 = seed_vq_bytes(n_out, n_in, SEED_VQ_PRESETS["e8_2p0"])
        c_i4 = weight_bytes(n_out, n_in, QuantSpec(bits=4, group_size=128))
        c_i8 = weight_bytes(n_out, n_in, QuantSpec(bits=8, group_size=128))
        c_f16 = weight_bytes(n_out, n_in, QuantSpec(bits=16))
        choices = [
            QuantStructChoice(structure=128, bits=2, group_size=128),  # E8 2.0
            QuantStructChoice(structure=128, bits=4, group_size=128),  # INT4
            QuantStructChoice(structure=128, bits=8, group_size=128),  # INT8
            QuantStructChoice(structure=128, bits=16, group_size=128), # FP16
        ]
        # Convex decreasing distortion across E8 -> INT4 -> INT8 -> FP16
        dists = [0.12, 0.03, 0.004, 0.0]
        curves.append(SiteOptionCurve(
            name=f"layer.{idx}",
            choices=choices,
            params=[c_e8, c_i4, c_i8, c_f16],
            distortions=dists,
            weight=w,
            cost_unit="bytes",
        ))

    # Budget equal to uniform INT4 bytes
    b_i4 = 4 * weight_bytes(n_out, n_in, QuantSpec(bits=4, group_size=128))
    alloc = allocate_hardware_budget(curves, budget_cost=b_i4, cost_metric="bytes")
    assert alloc.feasible
    assert alloc.total_cost <= b_i4 + 1e-6

    chosen_bits = {k: v.bits for k, v in alloc.choices.items()}
    # High-sensitivity layer 0 gets more bits than low-sensitivity layer 3!
    assert chosen_bits["layer.0"] > chosen_bits["layer.3"], f"Unexpected mixed allocation: {chosen_bits}"
    # Strictly beats uniform INT4 distortion at the same byte budget!
    uniform_i4_dist = sum(w * 0.03 for w in weights)
    assert alloc.predicted_total_distortion < uniform_i4_dist


# ---------------------------------------------------------------------------
# S8: Factorized Theorem 2 + Theorem 5 + In-Loop SCC Healing
# ---------------------------------------------------------------------------
def test_s8_factorized_theorem2_theorem5_and_scc_healing():
    torch.manual_seed(1801)
    # Part A: Factorized Theorem 2 + Theorem 5 (Gauge -> E8-OBQ(A) -> micro-refit B_dag -> E8-OBQ(B))
    d_out, d_in, r = 32, 64, 16
    X = torch.randn(256, d_in, dtype=torch.float64)
    X = X * torch.logspace(-0.8, 0.8, d_in, dtype=torch.float64).unsqueeze(0)
    C = (X.T @ X) / X.shape[0]
    W = torch.randn(d_out, d_in, dtype=torch.float64)

    L_c = _safe_cholesky(C, base_rel=1e-10)
    U, S, Vh = torch.linalg.svd(W @ L_c, full_matrices=False)
    sq_r = S[:r].sqrt()
    B_star = U[:, :r] * sq_r.unsqueeze(0)
    A_star = torch.linalg.solve_triangular(L_c.T, (Vh[:r] * sq_r.unsqueeze(1)).T, upper=True).T

    spec_e8 = SeedVQSpec(mode="e8_2p0", group_size=16, refine_240=True, act_order=False)

    # Independent E8-RTN
    A_ind = encode_seed_vq_block_obq(A_star, spec_e8, L_gram=None).weight_hat
    B_ind = encode_seed_vq_block_obq(B_star, spec_e8, L_gram=None).weight_hat
    err_ind = float(((B_ind @ A_ind - W) @ L_c).square().sum().item())

    # Theorem 2 + Theorem 5 sequential
    Bt, At, _ = apply_factorized_gauge(B_star, A_star, C, use_orthogonal=True, seed=0)
    res_A = encode_seed_vq_block_obq(At, spec_e8, L_gram=L_c, gram_raw=C)
    A_hat = res_A.weight_hat
    G_z = A_hat @ C @ A_hat.T
    T_z = W @ C @ A_hat.T
    B_dag = torch.linalg.solve(G_z + 1e-8 * torch.eye(r, dtype=torch.float64), T_z.T).T
    L_z = _safe_cholesky(G_z + 1e-8 * torch.eye(r, dtype=torch.float64), base_rel=1e-10)
    res_B = encode_seed_vq_block_obq(B_dag, spec_e8, L_gram=L_z, gram_raw=G_z)
    B_hat = res_B.weight_hat
    err_seq = float(((B_hat @ A_hat - W) @ L_c).square().sum().item())
    assert err_seq < err_ind, f"Theorem 2+5 E8 ({err_seq:.4e}) should beat independent E8-RTN ({err_ind:.4e})"

    # Part B: In-loop SCC healing across a 4-layer residual MLP stack
    class ResBlock(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.fc = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.5 * F.gelu(self.fc(x))

    torch.manual_seed(1802)
    d = 32
    blocks_t = nn.ModuleList([ResBlock(d) for _ in range(4)]).eval()
    proj = torch.randn(8, d) * 0.6
    X_cal = torch.randn(128, 8) @ proj
    X_test = torch.randn(128, 8) @ proj

    def _run(blks, x):
        for b in blks:
            x = b(x)
        return x

    with torch.no_grad():
        Y_test_t = _run(blocks_t, X_test)

    spec_s = SeedVQSpec(mode="e8_1p5", bits_per_block=12, group_size=32, refine_240=True, act_order=True)

    # Independent RTN quantization
    blocks_rtn = copy.deepcopy(blocks_t)
    for b in blocks_rtn:
        b.fc = quantize_linear_seed_vq(b.fc, spec_s, gram=None)
    with torch.no_grad():
        mse_rtn = float((_run(blocks_rtn, X_test) - Y_test_t).square().mean().item())

    # In-loop SCC: ridge-refit each layer on perturbed upstream activations -> teacher target, then Theorem 5 E8-OBQ!
    blocks_scc = copy.deepcopy(blocks_t)
    h_t = X_cal
    h_s = X_cal
    with torch.no_grad():
        for i in range(4):
            y_t = blocks_t[i].fc(h_t)  # uncontaminated teacher linear output
            # Ridge refit W_star = (y_t^T h_s) @ (h_s^T h_s + lam I)^{-1}
            G_s = ((h_s.T @ h_s) / h_s.shape[0]).double()
            T_ts = ((y_t.T @ h_s) / h_s.shape[0]).double()
            lam = 1e-3 * max(float(torch.diagonal(G_s).mean().item()), 1e-12)
            W_star = torch.linalg.solve(G_s + lam * torch.eye(d, dtype=torch.float64), (T_ts + lam * blocks_t[i].fc.weight.double()).T).T
            tmp_lin = nn.Linear(d, d, bias=False).double()
            tmp_lin.weight.copy_(W_star)
            blocks_scc[i].fc = quantize_linear_seed_vq(tmp_lin, spec_s, gram=G_s, damping_alpha=1e-3)
            h_t = blocks_t[i](h_t)
            h_s = blocks_scc[i](h_s)
        mse_scc = float((_run(blocks_scc, X_test) - Y_test_t).square().mean().item())

    assert mse_scc < mse_rtn, f"In-loop SCC E8 MSE ({mse_scc:.5f}) should beat independent RTN ({mse_rtn:.5f})"


def test_seed_vq_apply_guards_and_input_validation():
    torch.manual_seed(1901)
    spec = SeedVQSpec(mode="e8_2p0", group_size=32, scale_bits=16)

    # M-2 parity: .float() / .half() / .bfloat16() must preserve codes (uint8), scales (spec.scale_dtype), and physical_bytes()
    lin_nobias = nn.Linear(32, 16, bias=False)
    mod_nb = quantize_linear_seed_vq(lin_nobias, spec)
    base_bytes = mod_nb.physical_bytes()
    for cast_fn in (lambda m: m.float(), lambda m: m.half(), lambda m: m.bfloat16()):
        cast_fn(mod_nb)
        assert mod_nb.codes.dtype == torch.uint8
        assert mod_nb.scales.dtype == spec.scale_dtype
        assert mod_nb.physical_bytes() == base_bytes

    # When bias is present, bias casts normally while packed buffers keep exact spec dtypes
    lin_bias = nn.Linear(32, 16, bias=True).float()
    mod_b = quantize_linear_seed_vq(lin_bias, spec)
    codes_scales_bytes = mod_b.codes.numel() * mod_b.codes.element_size() + mod_b.scales.numel() * mod_b.scales.element_size()
    mod_b.half()
    assert mod_b.bias.dtype == torch.float16
    assert mod_b.codes.dtype == torch.uint8
    assert mod_b.scales.dtype == spec.scale_dtype
    assert mod_b.physical_bytes() - mod_b.bias.numel() * mod_b.bias.element_size() == codes_scales_bytes
    mod_b.float()
    assert mod_b.bias.dtype == torch.float32
    assert mod_b.codes.dtype == torch.uint8
    assert mod_b.scales.dtype == spec.scale_dtype

    # Q-4 parity: 2D pullback_diag must raise ValueError
    w = torch.randn(8, 16, dtype=torch.float64)
    g = _make_spd(16, seed=1902, dtype=torch.float64)
    L = _safe_cholesky(g)
    with pytest.raises(ValueError, match="1D"):
        encode_seed_vq_block_obq(w, spec, L_gram=L, pullback_diag=torch.eye(8, dtype=torch.float64), gram_raw=g)
    with pytest.raises(ValueError, match="1D"):
        quantize_linear_seed_vq(nn.Linear(16, 8, bias=False), spec, gram=g, pullback_diag=torch.ones(8, 2))

    # Q-8 parity: overflowing FP16 scale must raise FloatingPointError
    w_huge = torch.full((4, 16), 1e6, dtype=torch.float32)
    with pytest.raises(FloatingPointError):
        encode_seed_vq_block_obq(w_huge, spec, L_gram=None)
