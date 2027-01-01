"""KIRI-Seed: Zero-Codebook E8 Voronoi Ladder & Seed-VQ Compression (KIRI v4.1).

Implements:
  - Canonical frozen `SeedVQSpec` (`E8VQSpec` alias), `SEED_VQ_PRESETS`, and
    exact 0-byte `seed_vq_bytes()` footprint matching `SeedVQLinear.physical_bytes()`.
  - Overflow-free bit-exact cross-platform PRNG (`hash32_safe` + Irwin-Hall 4x uint8)
    and `C99_DECODE_REFERENCE` (CPU / CUDA / MPS / C99 / Metal bit-identical).
  - Generalized half-bit E8 Voronoi ladder (E8 + 0.25*1_8) / Phi^k(E8) for
    k in {3, 4, 5, 6} (`e8_1p5`, `e8_2p0`, `e8_2p5`, `e8_3p0`) with exact Smith
    Normal Form basis `B_tilde` for odd k, Conway-Sloane O(8) `cvp_e8`,
    tie-free dyadic offset, 7-step radial bisection, and 240-root L_JJ-whitened
    1-ring refinement.
  - Seed-VQ bit-balanced 16-bit modes (`seed_sub_2p0`, `seed_omp_2p0`) with zero
    codebook buffers.
  - Theorem 5: Block-wise Reverse-Cholesky OBQ (`encode_seed_vq_block_obq`) with
    non-divisible tail handling, whole-block/whole-group ascending `act_order`
    (zero `g_idx`), macro-block BLAS-3 error propagation, exact distortion
    accounting, and per-row monotonicity guard vs Block-RTN.
  - Deterministic sign-FWHT (`fwht_transform`, DCT-sign fallback for non-pow2).
  - Drop-in `SeedVQLinear` (`E8VQLinear` alias) with packed/materialized runtime
    modes and frozen-seed FP32 scale polish mode.
"""

from __future__ import annotations

import lzma
import math
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.kernels import fused_e8_linear, fused_fwht_block, fused_fwht_e8_linear
from kiri.quant import _compute_weighted_row_err, dct_sign_orthogonal
from kiri.solvers import _safe_cholesky


from kiri_runtime.layers.seed_vq import (
    C_J,
    C_P,
    C_S,
    E8VQLinear,
    E8VQSpec,
    M1,
    M2,
    M3,
    SEED_VQ_PRESETS,
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    U32_MASK,
    _A_TIE_F64,
    _B_E8_F64,
    _DCT_TAIL_CACHE,
    _E8_MODE_TO_K,
    _E8_SHIFT,
    _FUSED_FWHT_BLOCK_SIZES,
    _FWHT_SIGNS_I8_CACHE,
    _FWHT_SIGNS_TYPED_CACHE,
    _HADAMARD_CACHE,
    _IH4_STD,
    _MODE_TO_BITS,
    _OMP_RHO,
    _PHI_F64,
    _ROOTS_240_F64,
    _SUB_LEVELS,
    _E8LevelParams,
    _build_b_e8_f64,
    _build_e8_roots_240_f64,
    _build_phi_f64,
    _cvp_d8,
    _decode_codes_matrix,
    _decode_e8_1p0_codes,
    _decode_seed_omp_codes,
    _decode_seed_sub_codes,
    _expand_block_scales,
    _fwht_core,
    _fwht_signs,
    _fwht_transform_uncached,
    _get_dct_sign_ortho_cached,
    _get_e8_1p0_lut,
    _get_e8_level_params,
    _get_fwht_signs_i8,
    _get_fwht_tls,
    _get_hadamard_matrix,
    _integer_snf_8x8,
    _invert_unimodular_int,
    _is_power_of_2,
    _unpack_e8_digits,
    clear_shared_fwht_cache,
    clear_vq_caches,
    cvp_e8,
    decode_e8_codes,
    effective_group_blocks,
    fwht_cache_stats,
    fwht_transform,
    generate_seed_atoms,
    get_e8_ladder_info,
    get_fwht_signs_for_graph,
    hash32_safe,
    materialize_vq_caches,
    merge_e8_2p0_nested,
    num_blocks,
    num_groups,
    pack_block_codes,
    pack_row_uint8_scales,
    packed_bytes_per_row,
    reset_fwht_cache_stats,
    seed_vq_bytes,
    set_shared_fwht,
    set_vq_runtime_mode,
    shared_fwht_enabled,
    shared_fwht_scope,
    split_e8_2p0_nested,
    unpack_block_codes,
    unpack_row_uint8_scales,
)

C99_DECODE_REFERENCE = r"""/* KIRI-Seed exact C99 decode reference (0-byte codebook, bit-identical) */
static inline uint32_t kiri_hash32_safe(uint32_t s, uint32_t p, uint32_t j, uint32_t salt) {
    uint32_t h = ((s ^ salt) * 0x61C88647u) + (p * 0x27D4EB2Du) + (j * 0x165667B1u);
    h = (h ^ (h >> 16)) * 0x7FEB352Du;
    h = (h ^ (h >> 15)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 16)) * 0x297A2D39u;
    return h ^ (h >> 16);
}
static inline float kiri_ih4(uint32_t s, uint32_t p, uint32_t j, uint32_t salt) {
    uint32_t h = kiri_hash32_safe(s, p, j, salt);
    int sum = (int)(h & 0xFFu) + (int)((h >> 8) & 0xFFu) +
              (int)((h >> 16) & 0xFFu) + (int)((h >> 24) & 0xFFu) - 510;
    return (float)sum * (1.0f / 147.80054127099807f); /* 1 / sqrt(21845.0) */
}
/* e8_2p0 (k=4, Phi^4 = -4*I): u = x - 4*cvp_e8((x - a_tie) * -0.25) */
/* where x = c_0..7 @ B_E8 + 0.25 (each c_i = (code >> (2*i)) & 3). */
"""


@dataclass
class VQEncodeResult:
    """Result container from block-wise Reverse-Cholesky OBQ or Block-RTN Seed-VQ encoding."""

    weight_hat: torch.Tensor
    codes: torch.Tensor            # uint8[n_out, ceil(B * bits_per_block / 8)]
    scales: torch.Tensor           # fp16/fp32[n_out, n_g] (or uint8[n_out, n_g] when scale_quant='uint8_row')
    reg_distortion: float
    data_distortion: float
    fallback_rows: int
    scale_row: Optional[torch.Tensor] = None  # fp16[n_out, 1] when scale_quant='uint8_row'


def _cast_scale(scale: torch.Tensor, spec: SeedVQSpec, *, check_finite: bool = True) -> torch.Tensor:
    s_raw = scale.to(spec.scale_dtype)
    if check_finite and not torch.isfinite(s_raw).all():
        raise FloatingPointError(
            f"Non-finite scale encountered after casting to {spec.scale_dtype} for SeedVQ mode '{spec.mode}'"
        )
    if spec.scale_dtype == torch.float16:
        min_pos = float(torch.finfo(torch.float16).tiny)
        s_raw = torch.where((s_raw > 0) | (~torch.isfinite(s_raw)), s_raw, torch.full_like(s_raw, min_pos))
    else:
        s_raw = torch.where(torch.isfinite(s_raw), s_raw.clamp_min(1e-12), s_raw)
    return s_raw


def _fwht_transform_gram(g: torch.Tensor, seed: int = 0, block_size: int = 0) -> torch.Tensor:
    """Transform Gram matrix G -> R @ G @ R.T where x_rot = fwht_transform(x, seed, block_size=block_size)."""
    g1 = _fwht_transform_uncached(g, seed=seed, inverse=False, block_size=block_size)
    g2 = _fwht_transform_uncached(g1.T, seed=seed, inverse=False, block_size=block_size).T
    return 0.5 * (g2 + g2.T)


# ---------------------------------------------------------------------------
# 5. Generalized Half-Bit E8 Voronoi Ladder (k = 3, 4, 5, 6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _E8LevelDevTensors:
    b_tilde: torch.Tensor
    b_tilde_inv: torch.Tensor
    b_tilde_inv_f64: Optional[torch.Tensor]
    phi_k: torch.Tensor
    phi_inv_k: torch.Tensor


_E8_LEVEL_DEV_CACHE: Dict[Tuple[int, str, str], _E8LevelDevTensors] = {}
_E8_ROOTS_240_DEV_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}
_E8_A_TIE_DEV_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}
_E8_RATIOS_DEV_CACHE: Dict[Tuple[Tuple[float, ...], str, str], torch.Tensor] = {}

_USE_CUDA_E8_ENCODE: bool = True
_CUDA_E8_BACKEND_UNSET = object()
_CUDA_E8_BACKEND: Any = _CUDA_E8_BACKEND_UNSET

_USE_CPU_E8_ENCODE: bool = True
_CPU_E8_BACKEND_UNSET = object()
_CPU_E8_BACKEND: Any = _CPU_E8_BACKEND_UNSET


def _get_cuda_e8_backend() -> Optional[Any]:
    """Return cached `kiri.kernels.cuda_backend` if fused CUDA E8 encode kernels are enabled & available."""
    global _CUDA_E8_BACKEND
    if not _USE_CUDA_E8_ENCODE:
        return None
    from kiri.kernels import fused_kernels_enabled

    if not fused_kernels_enabled():
        return None
    if _CUDA_E8_BACKEND is _CUDA_E8_BACKEND_UNSET:
        try:
            from kiri.kernels import cuda_backend

            if cuda_backend.is_available() and hasattr(cuda_backend, "e8_encode_block_f32"):
                _CUDA_E8_BACKEND = cuda_backend
            else:
                _CUDA_E8_BACKEND = None
        except Exception:
            _CUDA_E8_BACKEND = None
    return _CUDA_E8_BACKEND


def _get_cpu_e8_backend() -> Optional[Any]:
    """Return cached `kiri.kernels.cpu_backend` if C++20 CPU E8 quant kernels are enabled & available."""
    global _CPU_E8_BACKEND
    if not _USE_CPU_E8_ENCODE:
        return None
    import os
    if os.environ.get("KIRI_DISABLE_CPU_QUANT", "0") == "1":
        return None
    from kiri.kernels import fused_kernels_enabled

    if not fused_kernels_enabled():
        return None
    if _CPU_E8_BACKEND is _CPU_E8_BACKEND_UNSET:
        try:
            from kiri.kernels import cpu_backend

            if cpu_backend.is_quant_available() and hasattr(cpu_backend, "e8_encode_block_f64"):
                _CPU_E8_BACKEND = cpu_backend
            else:
                _CPU_E8_BACKEND = None
        except Exception:
            _CPU_E8_BACKEND = None
    return _CPU_E8_BACKEND


def _get_e8_level_dev(k: int, device: torch.device, dtype: torch.dtype) -> _E8LevelDevTensors:
    key = (int(k), str(device), str(dtype))
    cached = _E8_LEVEL_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    p = _get_e8_level_params(k)
    with torch.inference_mode(False), torch.no_grad():
        entry = _E8LevelDevTensors(
            b_tilde=p.b_tilde.to(device=device, dtype=dtype).contiguous(),
            b_tilde_inv=p.b_tilde_inv.to(device=device, dtype=dtype).contiguous(),
            b_tilde_inv_f64=(
                None
                if device.type == "mps"
                else p.b_tilde_inv.to(device=device, dtype=torch.float64).contiguous()
            ),
            phi_k=p.phi_k.to(device=device, dtype=dtype).contiguous(),
            phi_inv_k=p.phi_inv_k.to(device=device, dtype=dtype).contiguous(),
        )
    _E8_LEVEL_DEV_CACHE[key] = entry
    return entry


def _get_e8_roots_240(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    cached = _E8_ROOTS_240_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        t = _ROOTS_240_F64.to(device=device, dtype=dtype).contiguous()
    _E8_ROOTS_240_DEV_CACHE[key] = t
    return t


def _get_e8_a_tie(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    cached = _E8_A_TIE_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        t = _A_TIE_F64.to(device=device, dtype=dtype).contiguous()
    _E8_A_TIE_DEV_CACHE[key] = t
    return t


def _get_e8_ratios_tensor(ratios: Sequence[float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    r_tup = tuple(float(r) for r in ratios)
    key = (r_tup, str(device), str(dtype))
    cached = _E8_RATIOS_DEV_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        t = torch.tensor(r_tup, dtype=dtype, device=device).contiguous()
    if len(_E8_RATIOS_DEV_CACHE) >= 256:
        _E8_RATIOS_DEV_CACHE.clear()
    _E8_RATIOS_DEV_CACHE[key] = t
    return t


def _pack_e8_digits(digits: torch.Tensor, p: _E8LevelParams) -> torch.Tensor:
    """Pack mixed-radix digits `(..., 8)` into integer code `(...,)` in `[0, 2^(4k) - 1]`."""
    c = torch.zeros(digits.shape[:-1], dtype=torch.int64, device=digits.device)
    for i in range(8):
        c = c | ((digits[..., i].to(torch.int64) & (p.radices[i] - 1)) << p.bit_shifts[i])
    return c


def _in_e8_voronoi_cell(u: torch.Tensor, phi_inv_k: torch.Tensor, a_tie: torch.Tensor) -> torch.Tensor:
    """Return bool mask `(...,)` True iff `u` lies inside tie-free `a_tie + V(Phi^k(E_8))`."""
    q = cvp_e8((u - a_tie) @ phi_inv_k)
    return q.abs().amax(dim=-1) < 1e-6


def _encode_e8_points_to_codes(u: torch.Tensor, k: int) -> torch.Tensor:
    """Exact mod-radix coordinate extraction for `u in (E_8 + 0.25) intersect (a_tie + V(Phi^k(E_8)))`."""
    p = _get_e8_level_params(k)
    dev = u.device
    if dev.type == "mps":
        # Exact FP64 rounding on CPU (offline quantization only; MPS lacks FP64).
        # Copy to CPU FIRST so PyTorch does not try to cast to Double on MPS.
        u64 = u.detach().cpu().to(dtype=torch.float64)
        coords = torch.round((u64 - _E8_SHIFT) @ p.b_tilde_inv).to(torch.int64)
        digits = torch.empty_like(coords)
        for i in range(8):
            digits[..., i] = torch.remainder(coords[..., i], p.radices[i])
        return _pack_e8_digits(digits, p).to(device=dev)
    amp_dev = dev.type if dev.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=amp_dev, enabled=False):
        u64 = u.to(torch.float64)
        b_inv = _get_e8_level_dev(k, dev, torch.float32).b_tilde_inv_f64
        assert b_inv is not None
        coords = torch.round((u64 - _E8_SHIFT) @ b_inv).to(torch.int64)
        digits = torch.empty_like(coords)
        for i in range(8):
            digits[..., i] = torch.remainder(coords[..., i], p.radices[i])
        return _pack_e8_digits(digits, p)


def _build_e8_code_rate_table(
    codes_int: torch.Tensor,
    k: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build empirical smoothed code rate table `R(c) = -log2 p(c) - min(R)` for E8 levels `k in {3, 4}`.

    Uses CPU `float64` when running on MPS so zero `torch.float64` tensors are ever allocated on MPS.
    """
    if k not in (3, 4):
        raise ValueError(f"_build_e8_code_rate_table only supports k in (3, 4), got k={k}")
    v = 1 << (4 * k)
    dev = codes_int.device
    calc_dev = torch.device("cpu") if dev.type == "mps" else dev
    flat = codes_int.detach().to(device=calc_dev, dtype=torch.int64).reshape(-1)
    counts = torch.bincount(flat, minlength=v).to(torch.float64)
    p = (counts + 0.5) / (counts.sum() + 0.5 * float(v))
    rate = -torch.log2(p)
    rate = rate - rate.min()
    return rate.to(device=dev, dtype=dtype)


def _compute_e8_row_rate_penalty(
    codes_int: torch.Tensor,
    scales: torch.Tensor,
    spec: SeedVQSpec,
    g_eval_space: torch.Tensor,
    code_rate_table: Optional[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute per-row scale-normalized ECVQ rate penalty matching `encode_e8_codes` objective."""
    dev = codes_int.device
    n_out, b_tot = codes_int.shape
    m = g_eval_space.shape[0]
    d = spec.block_dim
    g_blk = effective_group_blocks(m, spec)
    s_blk = _expand_block_scales(scales, b_tot, g_blk, dtype)
    g_diag = torch.diagonal(g_eval_space).to(device=dev, dtype=dtype).clamp_min(0.0)
    m_pad = b_tot * d
    if m_pad > m:
        g_diag = F.pad(g_diag, (0, m_pad - m), value=0.0)
    l_blk_norm = (g_diag.reshape(b_tot, d).sum(dim=1) / 8.0).clamp_min(1e-30)
    if code_rate_table is not None:
        r_blk = code_rate_table.to(device=dev, dtype=dtype)[codes_int]
    else:
        u_dec = _decode_codes_matrix(codes_int, spec, dtype)
        r_blk = (u_dec - _E8_SHIFT).square().sum(dim=-1)
    return (s_blk.square() * l_blk_norm.unsqueeze(0) * r_blk).sum(dim=1)


def encode_e8_codes(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    k: int,
    L_jj: Optional[torch.Tensor] = None,
    refine_240: bool = True,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode block vectors `(n_out, 8)` at scale `alpha: (n_out,)` on E8 ladder level `k`.

    Uses exact Conway-Sloane `cvp_e8`, optional 240-root `L_JJ`-whitened 1-ring refinement,
    and 7-step radial bisection fallback to guarantee every output lies inside the tie-free
    Voronoi cell `a_tie + V(Phi^k(E_8))` (`decode(encode(u)) == u`).

    Returns `(codes: int64[n_out], u_hat: float64[n_out, 8])` (or `out_dtype` if specified).
    """
    dev = w_blk.device
    dt = torch.float64 if ((w_blk.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32
    ret_dt = out_dtype if out_dtype is not None else (torch.float32 if dev.type == "mps" else torch.float64)

    # Fused single-kernel CUDA fast path (zero global-memory 240-root traffic, zero GPU syncs!)
    if dev.type == "cuda" and dt == torch.float32 and k in (2, 3, 4, 5, 6):
        cuda_be = _get_cuda_e8_backend()
        if cuda_be is not None:
            codes_c, u_c = cuda_be.e8_encode_block_f32(
                w_blk,
                alpha,
                int(k),
                L_jj=L_jj,
                refine_240=bool(refine_240),
                active_dim=int(active_dim),
                ecvq_lambda=float(ecvq_lambda),
                code_rate_table=code_rate_table,
            )
            return codes_c, (u_c if ret_dt == torch.float32 else u_c.to(ret_dt))

    # Multithreaded C++20 CPU fast path (exact FP64 parity + early-pruned 240-root refinement!)
    if dev.type == "cpu" and dt == torch.float64 and k in (3, 4, 5, 6):
        cpu_be = _get_cpu_e8_backend()
        if cpu_be is not None:
            codes_c, u_c = cpu_be.e8_encode_block_f64(
                w_blk,
                alpha,
                int(k),
                L_jj=L_jj,
                refine_240=bool(refine_240),
                active_dim=int(active_dim),
                ecvq_lambda=float(ecvq_lambda),
                code_rate_table=code_rate_table,
            )
            return codes_c, (u_c if ret_dt == torch.float64 else u_c.to(ret_dt))

    ldev = _get_e8_level_dev(k, dev, dt)
    w = w_blk.to(device=dev, dtype=dt)
    n_out = w.shape[0]
    if active_dim < 8:
        w = w.clone()
        w[:, active_dim:] = 0.0
    a = alpha.to(device=dev, dtype=dt).clamp_min(1e-30)
    z = w / a.unsqueeze(1)

    phi_inv_k = ldev.phi_inv_k
    a_tie = _get_e8_a_tie(dev, dt)

    # Initial Conway-Sloane nearest point in E_8 + 0.25*1_8
    u0 = cvp_e8(z - _E8_SHIFT) + _E8_SHIFT
    in0 = _in_e8_voronoi_cell(u0, phi_inv_k, a_tie)

    if refine_240:
        roots = _get_e8_roots_240(dev, dt)  # (240, 8)
        if L_jj is not None:
            l_mat = L_jj.to(device=dev, dtype=dt)
            if l_mat.shape != (8, 8):
                l_pad = torch.zeros((8, 8), dtype=dt, device=dev)
                r = l_mat.shape[0]
                l_pad[:r, :r] = l_mat
                l_mat = l_pad
        elif active_dim < 8:
            l_mat = torch.zeros((8, 8), dtype=dt, device=dev)
            l_mat[:active_dim, :active_dim] = torch.eye(active_dim, dtype=dt, device=dev)
        else:
            l_mat = torch.eye(8, dtype=dt, device=dev)

        R_L = roots @ l_mat                              # (240, 8)
        r_n2 = R_L.square().sum(dim=-1)                  # (240,)
        lam_f = float(ecvq_lambda)
        use_ecvq = lam_f > 0.0
        rate_tbl: Optional[torch.Tensor] = None
        r_raw_n2: Optional[torch.Tensor] = None
        l_mean_sq = 0.0
        if use_ecvq:
            l_mean_sq = max(float((l_mat.square().sum() / 8.0).item()), 1e-30)
            if code_rate_table is not None:
                rate_tbl = code_rate_table.to(device=dev, dtype=dt)
            else:
                r_raw_n2 = roots.square().sum(dim=-1)

        best_u = u0.clone()
        has_valid = in0.clone()
        if use_ecvq:
            chunk = 512 if dt == torch.float64 else 2048
        else:
            chunk = 4096 if dt == torch.float32 else 256
        for i0 in range(0, n_out, chunk):
            i1 = min(n_out, i0 + chunk)
            u0_c = u0[i0:i1]
            w_c = w[i0:i1]
            a_c = a[i0:i1]
            in0_c = in0[i0:i1]

            # Whitened error of u0 and all 240 neighbors via single BLAS GEMM:
            # ||(a*(u0+r) - w) @ L||^2 = ||res0||^2 + a^2 * ||r @ L||^2 + 2 * a * <res0, r @ L>
            res0 = (a_c.unsqueeze(1) * u0_c - w_c) @ l_mat
            e0 = res0.square().sum(dim=-1)               # (c,)
            cross = res0 @ R_L.T                         # (c, 240)
            a_sq = a_c.square().unsqueeze(1)
            e_cand = e0.unsqueeze(1) + a_sq * r_n2.unsqueeze(0) + 2.0 * a_c.unsqueeze(1) * cross

            inf_val = torch.full_like(e_cand, float("inf"))
            if use_ecvq:
                l_scale = a_sq * l_mean_sq  # (c, 1)
                if rate_tbl is not None:
                    r0 = torch.zeros_like(e0)
                    if bool(in0_c.any().item()):
                        c0 = _encode_e8_points_to_codes(u0_c[in0_c], k)
                        r0[in0_c] = rate_tbl[c0]
                    j0_masked = torch.where(in0_c, e0 + lam_f * l_scale.squeeze(1) * r0, torch.full_like(e0, float("inf")))
                    min_r = rate_tbl.min()
                    # Exact lower bound prune: only check Voronoi + encode when e_cand + lam*l_scale*min_r < j0_masked
                    cand_mask = (e_cand + lam_f * l_scale * min_r) < j0_masked.unsqueeze(1)
                    j_masked = inf_val
                    if bool(cand_mask.any().item()):
                        rc_idx = torch.nonzero(cand_mask, as_tuple=False)
                        r_rows = rc_idx[:, 0]
                        r_cols = rc_idx[:, 1]
                        u_sub = u0_c[r_rows] + roots[r_cols]
                        in_sub = _in_e8_voronoi_cell(u_sub, phi_inv_k, a_tie)
                        if bool(in_sub.any().item()):
                            vr_rows = r_rows[in_sub]
                            vr_cols = r_cols[in_sub]
                            cc = _encode_e8_points_to_codes(u_sub[in_sub], k)
                            j_sub = e_cand[vr_rows, vr_cols] + lam_f * l_scale[vr_rows, 0] * rate_tbl[cc]
                            j_masked = inf_val.clone()
                            j_masked[vr_rows, vr_cols] = j_sub
                    best_r_err, best_r_idx = j_masked.min(dim=1)
                    pick_r = best_r_err < j0_masked
                else:
                    du0 = u0_c - _E8_SHIFT
                    r0 = du0.square().sum(dim=-1)
                    assert r_raw_n2 is not None
                    r_cand = r0.unsqueeze(1) + r_raw_n2.unsqueeze(0) + 2.0 * (du0 @ roots.T)
                    j_cand = e_cand + lam_f * l_scale * r_cand
                    j0 = e0 + lam_f * l_scale.squeeze(1) * r0
                    j0_masked = torch.where(in0_c, j0, torch.full_like(e0, float("inf")))
                    cand_mask = j_cand < j0_masked.unsqueeze(1)
                    j_masked = inf_val
                    if bool(cand_mask.any().item()):
                        rc_idx = torch.nonzero(cand_mask, as_tuple=False)
                        r_rows = rc_idx[:, 0]
                        r_cols = rc_idx[:, 1]
                        u_sub = u0_c[r_rows] + roots[r_cols]
                        in_sub = _in_e8_voronoi_cell(u_sub, phi_inv_k, a_tie)
                        if bool(in_sub.any().item()):
                            vr_rows = r_rows[in_sub]
                            vr_cols = r_cols[in_sub]
                            j_masked = inf_val.clone()
                            j_masked[vr_rows, vr_cols] = j_cand[vr_rows, vr_cols]
                    best_r_err, best_r_idx = j_masked.min(dim=1)
                    pick_r = best_r_err < j0_masked
            else:
                e0_masked = torch.where(in0_c, e0, torch.full_like(e0, float("inf")))
                # Exact lower bound prune: skips 95%+ of Voronoi cell checks!
                cand_mask = e_cand < e0_masked.unsqueeze(1)
                e_masked = inf_val
                if bool(cand_mask.any().item()):
                    rc_idx = torch.nonzero(cand_mask, as_tuple=False)
                    r_rows = rc_idx[:, 0]
                    r_cols = rc_idx[:, 1]
                    u_sub = u0_c[r_rows] + roots[r_cols]
                    in_sub = _in_e8_voronoi_cell(u_sub, phi_inv_k, a_tie)
                    if bool(in_sub.any().item()):
                        vr_rows = r_rows[in_sub]
                        vr_cols = r_cols[in_sub]
                        e_masked = inf_val.clone()
                        e_masked[vr_rows, vr_cols] = e_cand[vr_rows, vr_cols]
                best_r_err, best_r_idx = e_masked.min(dim=1)  # (c,)
                pick_r = best_r_err < e0_masked
            chosen_r = roots[best_r_idx]
            u_new = torch.where(pick_r.unsqueeze(1), u0_c + chosen_r, u0_c)
            best_u[i0:i1] = u_new
            has_valid[i0:i1] = in0_c | torch.isfinite(best_r_err)

        need_bisect = ~has_valid
        u_final = best_u
    else:
        need_bisect = ~in0
        u_final = u0.clone()

    # 7-step radial bisection fallback for any vector still outside the Voronoi cell
    if bool(need_bisect.any().item()):
        idx = torch.nonzero(need_bisect, as_tuple=False).squeeze(-1)
        z_sub = z[idx]
        lo = torch.zeros(idx.numel(), dtype=dt, device=dev)
        hi = torch.ones(idx.numel(), dtype=dt, device=dev)
        u_best = torch.full_like(z_sub, _E8_SHIFT)  # strictly inside Voronoi cell for all k >= 3
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            u_mid = cvp_e8(mid.unsqueeze(1) * z_sub - _E8_SHIFT) + _E8_SHIFT
            ok = _in_e8_voronoi_cell(u_mid, phi_inv_k, a_tie)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
            u_best = torch.where(ok.unsqueeze(1), u_mid, u_best)
        u_final[idx] = u_best

    codes = _encode_e8_points_to_codes(u_final, k)
    return codes, u_final.to(ret_dt)


def _prepare_g_diag_grp(
    g_diag_grp: Optional[torch.Tensor],
    g_blk: int,
    d: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if g_diag_grp is None:
        return None
    g_flat = g_diag_grp.detach().to(device=device, dtype=dtype).clamp_min(0.0).reshape(-1)
    need = g_blk * d
    if g_flat.numel() < need:
        g_flat = F.pad(g_flat, (0, need - g_flat.numel()), value=0.0)
    elif g_flat.numel() > need:
        g_flat = g_flat[:need]
    return g_flat.reshape(1, g_blk, d)


def _compute_e8_group_scale(
    w_grp: torch.Tensor,
    k: int,
    spec: SeedVQSpec,
    active_dim_last: int = 8,
    ratios: Sequence[float] = (1.45, 1.30, 1.18, 1.05, 0.92, 0.80, 0.70, 0.62, 0.55, 0.48),
    g_diag_grp: Optional[torch.Tensor] = None,
    *,
    check_finite: bool = True,
) -> torch.Tensor:
    """1D MSE clip-ratio search for E8 group scale (n_out,)."""
    dev = w_grp.device
    dt = torch.float64 if ((w_grp.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32
    n_out, g_blk, _ = w_grp.shape

    if g_blk == 0:
        return _cast_scale(torch.ones((n_out,), dtype=dt, device=dev), spec, check_finite=check_finite)

    # Fused single-kernel CUDA fast path (zero intermediate allocations, zero GPU syncs!)
    if dev.type == "cuda" and dt == torch.float32 and 1 <= len(ratios) <= 16 and k in (3, 4, 5, 6):
        cuda_be = _get_cuda_e8_backend()
        if cuda_be is not None:
            ratios_t = _get_e8_ratios_tensor(ratios, dev, torch.float32)
            out = cuda_be.e8_group_scale_f32(
                w_grp,
                int(k),
                ratios_t,
                active_dim_last=int(active_dim_last),
                g_diag_grp=g_diag_grp,
                scale_is_fp16=(spec.scale_dtype == torch.float16),
            )
            if check_finite and not torch.isfinite(out).all():
                raise FloatingPointError(
                    f"Non-finite scale encountered after casting to {spec.scale_dtype} for SeedVQ mode '{spec.mode}'"
                )
            return out

    # Multithreaded C++20 CPU fast path
    if dev.type == "cpu" and dt == torch.float64 and 1 <= len(ratios) <= 32 and k in (3, 4, 5, 6):
        cpu_be = _get_cpu_e8_backend()
        if cpu_be is not None:
            ratios_t = _get_e8_ratios_tensor(ratios, dev, torch.float64)
            out = cpu_be.e8_group_scale_f64(
                w_grp,
                int(k),
                ratios_t,
                active_dim_last=int(active_dim_last),
                g_diag_grp=g_diag_grp,
                scale_dtype=spec.scale_dtype,
            )
            if check_finite and not torch.isfinite(out).all():
                raise FloatingPointError(
                    f"Non-finite scale encountered after casting to {spec.scale_dtype} for SeedVQ mode '{spec.mode}'"
                )
            return out

    w = w_grp.to(device=dev, dtype=dt)

    # Mask padded coordinates of the last block if partial
    mask = torch.ones((1, g_blk, 8), dtype=dt, device=dev)
    if active_dim_last < 8:
        mask[0, -1, active_dim_last:] = 0.0
    w_m = w * mask
    g_w = _prepare_g_diag_grp(g_diag_grp, g_blk, 8, dev, dt)

    # Covering radius of Phi^k(E_8) is 2^(k/2) since R_cov(E_8) = 1.0
    r_cov = float(2.0 ** (0.5 * k))
    blk_norm = w_m.square().sum(dim=-1).sqrt()           # (n_out, g_blk)
    max_norm = blk_norm.amax(dim=1)                      # (n_out,)
    base_scale = max_norm / r_cov
    safe_scale = torch.where(base_scale > 0.0, base_scale, torch.ones_like(base_scale))

    ldev = _get_e8_level_dev(k, dev, dt)
    phi_inv_k = ldev.phi_inv_k
    a_tie = _get_e8_a_tie(dev, dt)
    safe_bn = blk_norm.clamp_min(1e-30)

    # Q-8 parity: validate base scale is representable in spec.scale_dtype when check_finite=True
    if check_finite:
        _cast_scale(safe_scale, spec, check_finite=True)

    fp16_max = float(torch.finfo(torch.float16).max) if spec.scale_dtype == torch.float16 else None
    n_ratios = len(ratios)
    u_rad = (w_m / safe_bn.unsqueeze(-1)) * (0.70 * r_cov)  # (n_out, g_blk, 8)
    w_mask = mask if g_w is None else (mask * g_w)          # (1, g_blk, 8)

    # Vectorize across all ratios in parallel with ZERO GPU syncs when memory footprint is modest
    if n_out * g_blk * n_ratios <= 2_000_000:
        ratios_t = _get_e8_ratios_tensor(ratios, dev, dt)           # (R,)
        s_raw_all = safe_scale.unsqueeze(1) * ratios_t.unsqueeze(0) # (n_out, R)
        if fp16_max is not None:
            valid = s_raw_all <= fp16_max
            s_for_cast = torch.where(valid, s_raw_all, torch.ones_like(s_raw_all))
        else:
            valid = torch.isfinite(s_raw_all)
            s_for_cast = s_raw_all
        s_cand_all = _cast_scale(s_for_cast, spec, check_finite=False).to(dt)  # (n_out, R)
        s_eff = s_cand_all.clamp_min(1e-30).view(n_out, n_ratios, 1, 1)
        w_exp = w_m.unsqueeze(1)                                               # (n_out, 1, g_blk, 8)
        u0 = cvp_e8(w_exp / s_eff - _E8_SHIFT) + _E8_SHIFT                     # (n_out, R, g_blk, 8)
        in_c = _in_e8_voronoi_cell(u0, phi_inv_k, a_tie)                       # (n_out, R, g_blk)
        u_eff = torch.where(in_c.unsqueeze(-1), u0, u_rad.unsqueeze(1))
        sq_err = (s_eff * u_eff - w_exp).square() * w_mask.unsqueeze(1)
        errs = sq_err.sum(dim=(2, 3))                                          # (n_out, R)
        errs = torch.where(valid, errs, torch.full_like(errs, float("inf")))
        best_err, best_ri = errs.min(dim=1)
        best_cand = s_cand_all.gather(1, best_ri.unsqueeze(1)).squeeze(1)
        best_scale = torch.where(torch.isfinite(best_err), best_cand, safe_scale)
        return _cast_scale(best_scale, spec, check_finite=check_finite)

    best_scale = safe_scale.clone()
    best_err = torch.full((n_out,), float("inf"), dtype=dt, device=dev)
    for r in ratios:
        s_raw_cand = safe_scale * float(r)
        if fp16_max is not None:
            valid = s_raw_cand <= fp16_max
            s_for_cast = torch.where(valid, s_raw_cand, torch.ones_like(s_raw_cand))
        else:
            valid = torch.isfinite(s_raw_cand)
            s_for_cast = s_raw_cand
        s_cand = _cast_scale(s_for_cast, spec, check_finite=False).to(dt)
        s_eff = s_cand.clamp_min(1e-30).view(n_out, 1, 1)
        u0 = cvp_e8(w_m / s_eff - _E8_SHIFT) + _E8_SHIFT
        in_c = _in_e8_voronoi_cell(u0, phi_inv_k, a_tie)
        u_eff = torch.where(in_c.unsqueeze(-1), u0, u_rad)
        sq_err = (s_eff * u_eff - w_m).square() * w_mask
        err = sq_err.sum(dim=(1, 2))
        better = valid & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s_cand, best_scale)
    return _cast_scale(best_scale, spec, check_finite=check_finite)


# ---------------------------------------------------------------------------
# 6. Seed-VQ Bit-Balanced Modes: `seed_sub_2p0` & `seed_omp_2p0` (16 bits/blk)
# ---------------------------------------------------------------------------

_SUB_N_SEEDS = 4096   # b_s = 12 bits
_SUB_LEVELS = (-1.5, -0.5, 0.5, 1.5)  # b_c = 2 bits symmetric mid-riser
_SUB_TOP_K = 16
_OMP_K = 128          # b_atom = 7 bits (+ 1 sign bit per stage = 16 bits total)
_OMP_RHO = 0.65

_SUB_ATOM_CACHE: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_OMP_DICT_CACHE: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_sub_atoms(salt: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (int(salt) & U32_MASK, str(device), str(dtype))
    if key in _SUB_ATOM_CACHE:
        return _SUB_ATOM_CACHE[key]
    seeds = torch.arange(_SUB_N_SEEDS, dtype=torch.int64, device=device)
    a0 = generate_seed_atoms(seeds, block_dim=8, p=0, salt=salt, dtype=dtype)  # (4096, 8)
    a1 = generate_seed_atoms(seeds, block_dim=8, p=1, salt=salt, dtype=dtype)  # (4096, 8)
    _SUB_ATOM_CACHE[key] = (a0, a1)
    return a0, a1


def _get_omp_dicts(salt: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (int(salt) & U32_MASK, str(device), str(dtype))
    if key in _OMP_DICT_CACHE:
        return _OMP_DICT_CACHE[key]
    seeds = torch.arange(_OMP_K, dtype=torch.int64, device=device)
    d0 = generate_seed_atoms(seeds, block_dim=8, p=0, salt=salt, dtype=dtype)  # (128, 8)
    d1 = generate_seed_atoms(seeds, block_dim=8, p=1, salt=salt, dtype=dtype)  # (128, 8)
    d0 = d0 / d0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    d1 = d1 / d1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    _OMP_DICT_CACHE[key] = (d0, d1)
    return d0, d1


def _batched_thin_qr_2(v0: torch.Tensor, v1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast branch-free batched 2-column Gram-Schmidt QR for `(S, 8)` vectors.

    Returns `(q0, q1, r00, r01, r11)` such that:
        v0 = r00 * q0
        v1 = r01 * q0 + r11 * q1
    """
    r00 = v0.norm(dim=-1).clamp_min(1e-12)
    q0 = v0 / r00.unsqueeze(-1)
    r01 = (q0 * v1).sum(dim=-1)
    v1_perp = v1 - r01.unsqueeze(-1) * q0
    r11 = v1_perp.norm(dim=-1)
    safe_r11 = r11.clamp_min(1e-12)
    q1 = torch.where((r11 > 1e-12).unsqueeze(-1), v1_perp / safe_r11.unsqueeze(-1), torch.zeros_like(v1_perp))
    return q0, q1, r00, r01, r11


def _encode_seed_sub_block(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    salt: int,
    L_jj: Optional[torch.Tensor] = None,
    active_dim: int = 8,
    top_k: int = _SUB_TOP_K,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Amortized batched thin-QR + Stage-1 GEMM screening + Stage-2 Pythagorean exact refinement."""
    dev = w_blk.device
    # Use FP32 for blazing fast batched screening/QR unless FP64 explicitly requested (never on MPS)
    dt = torch.float64 if (w_blk.dtype == torch.float64 and dev.type != "mps") else torch.float32
    w = w_blk.to(device=dev, dtype=dt)
    n_out = w.shape[0]
    a = alpha.to(device=dev, dtype=dt).clamp_min(1e-30)

    if L_jj is not None:
        l_mat = L_jj.to(device=dev, dtype=dt)
        if l_mat.shape != (8, 8):
            l_pad = torch.zeros((8, 8), dtype=dt, device=dev)
            r = l_mat.shape[0]
            l_pad[:r, :r] = l_mat
            l_mat = l_pad
    elif active_dim < 8:
        l_mat = torch.zeros((8, 8), dtype=dt, device=dev)
        l_mat[:active_dim, :active_dim] = torch.eye(active_dim, dtype=dt, device=dev)
    else:
        l_mat = torch.eye(8, dtype=dt, device=dev)

    a0, a1 = _get_sub_atoms(salt, dev, dt)     # (4096, 8)
    v0 = a0 @ l_mat                            # (4096, 8)
    v1 = a1 @ l_mat                            # (4096, 8)
    q0, q1, r00, r01, r11 = _batched_thin_qr_2(v0, v1)

    w_L = w @ l_mat                            # (n_out, 8)
    # Stage 1: BLAS-3 GEMM screening over all 4096 subspaces
    p0 = w_L @ q0.T                            # (n_out, 4096)
    p1 = w_L @ q1.T                            # (n_out, 4096)
    proj_e = p0.square() + p1.square()
    tk = min(int(top_k), _SUB_N_SEEDS)
    top_idx = torch.topk(proj_e, k=tk, dim=1).indices  # (n_out, tk)

    # Stage 2: Pythagorean exact quantized-coeff refinement over 16 level pairs per candidate
    # ||alpha * R @ c - p||^2 + ||w_L||^2 - ||p||^2  => minimize ||alpha * R @ c - p||^2 - ||p||^2
    levels = torch.tensor(_SUB_LEVELS, dtype=dt, device=dev)
    g0, g1 = torch.meshgrid(levels, levels, indexing="ij")
    c0_grid = g0.reshape(1, 1, 16)             # (1, 1, 16)
    c1_grid = g1.reshape(1, 1, 16)             # (1, 1, 16)

    p0_t = p0.gather(1, top_idx).unsqueeze(-1) # (n_out, tk, 1)
    p1_t = p1.gather(1, top_idx).unsqueeze(-1) # (n_out, tk, 1)
    r00_t = r00[top_idx].unsqueeze(-1)         # (n_out, tk, 1)
    r01_t = r01[top_idx].unsqueeze(-1)         # (n_out, tk, 1)
    r11_t = r11[top_idx].unsqueeze(-1)         # (n_out, tk, 1)
    a_t = a.view(n_out, 1, 1)

    t0 = a_t * (r00_t * c0_grid + r01_t * c1_grid) - p0_t
    t1 = a_t * (r11_t * c1_grid) - p1_t
    score = t0.square() + t1.square() - (p0_t.square() + p1_t.square())  # (n_out, tk, 16)

    flat_idx = score.reshape(n_out, tk * 16).argmin(dim=1)
    best_k = flat_idx // 16
    best_pair = flat_idx % 16
    best_seed = top_idx.gather(1, best_k.unsqueeze(1)).squeeze(1)
    q0_idx = best_pair // 4
    q1_idx = best_pair % 4

    codes = best_seed | (q0_idx << 12) | (q1_idx << 14)
    c0_val = levels[q0_idx].unsqueeze(-1)
    c1_val = levels[q1_idx].unsqueeze(-1)
    u_hat = (c0_val * a0[best_seed] + c1_val * a1[best_seed]).to(torch.float32 if dev.type == "mps" else torch.float64)
    return codes, u_hat


def _encode_seed_omp_block(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    salt: int,
    L_jj: Optional[torch.Tensor] = None,
    active_dim: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized 2-stage whitened OMP with fixed geometric ratio `rho=0.65`."""
    dev = w_blk.device
    dt = torch.float64 if (w_blk.dtype == torch.float64 and dev.type != "mps") else torch.float32
    w = w_blk.to(device=dev, dtype=dt)
    n_out = w.shape[0]
    a = alpha.to(device=dev, dtype=dt).clamp_min(1e-30)

    if L_jj is not None:
        l_mat = L_jj.to(device=dev, dtype=dt)
        if l_mat.shape != (8, 8):
            l_pad = torch.zeros((8, 8), dtype=dt, device=dev)
            r = l_mat.shape[0]
            l_pad[:r, :r] = l_mat
            l_mat = l_pad
    elif active_dim < 8:
        l_mat = torch.zeros((8, 8), dtype=dt, device=dev)
        l_mat[:active_dim, :active_dim] = torch.eye(active_dim, dtype=dt, device=dev)
    else:
        l_mat = torch.eye(8, dtype=dt, device=dev)

    d0, d1 = _get_omp_dicts(salt, dev, dt)     # (128, 8)
    d0_L = d0 @ l_mat                          # (128, 8)
    d1_L = d1 @ l_mat                          # (128, 8)
    d0_n2 = d0_L.square().sum(dim=-1)          # (128,)
    d1_n2 = d1_L.square().sum(dim=-1)          # (128,)

    w_L = w @ l_mat                            # (n_out, 8)

    # Stage 0: argmax_{i, s in +-1} (2*a*s*<w_L, d0_L[i]> - a^2*||d0_L[i]||^2)
    ip0 = w_L @ d0_L.T                         # (n_out, 128)
    s0_pos = ip0 >= 0
    score0 = 2.0 * a.unsqueeze(1) * ip0.abs() - a.square().unsqueeze(1) * d0_n2.unsqueeze(0)
    idx0 = score0.argmax(dim=1)                # (n_out,)
    pos0 = s0_pos.gather(1, idx0.unsqueeze(1)).squeeze(1)
    s0 = torch.where(pos0, 1.0, -1.0).to(dt)
    s0_bit = torch.where(pos0, torch.zeros_like(idx0), torch.ones_like(idx0))

    r1_L = w_L - (a * s0).unsqueeze(1) * d0_L[idx0]

    # Stage 1
    a1 = a * _OMP_RHO
    ip1 = r1_L @ d1_L.T                        # (n_out, 128)
    s1_pos = ip1 >= 0
    score1 = 2.0 * a1.unsqueeze(1) * ip1.abs() - a1.square().unsqueeze(1) * d1_n2.unsqueeze(0)
    idx1 = score1.argmax(dim=1)
    pos1 = s1_pos.gather(1, idx1.unsqueeze(1)).squeeze(1)
    s1 = torch.where(pos1, 1.0, -1.0).to(dt)
    s1_bit = torch.where(pos1, torch.zeros_like(idx1), torch.ones_like(idx1))

    codes = idx0 | (s0_bit << 7) | (idx1 << 8) | (s1_bit << 15)
    u_hat = (s0.unsqueeze(1) * d0[idx0] + (_OMP_RHO * s1).unsqueeze(1) * d1[idx1]).to(torch.float32 if dev.type == "mps" else torch.float64)
    return codes, u_hat


def _compute_seed_group_scale(
    w_grp: torch.Tensor,
    spec: SeedVQSpec,
    active_dim_last: int = 8,
    g_diag_grp: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast group scale estimation for `seed_sub_2p0` / `seed_omp_2p0` with small 1D ratio search."""
    dev = w_grp.device
    dt = torch.float32 if dev.type == "mps" else torch.float64
    n_out, g_blk, _ = w_grp.shape
    w = w_grp.to(device=dev, dtype=dt)
    mask = torch.ones((1, g_blk, 8), dtype=dt, device=dev)
    if active_dim_last < 8:
        mask[0, -1, active_dim_last:] = 0.0
    w_m = w * mask
    g_w = _prepare_g_diag_grp(g_diag_grp, g_blk, 8, dev, dt)
    n_act = max(1.0, float(mask.sum().item()))
    rms = (w_m.square().sum(dim=(1, 2)) / n_act).sqrt()

    if spec.mode == "seed_sub_2p0":
        # u = c0*a0 + c1*a1, E[c^2] = 1.25, E[a_j^2] = 1.0 => E[u_j^2] = 2.5
        base = rms / math.sqrt(2.5)
        ratios = (0.65, 0.80, 0.95, 1.15)
    else:
        # u = s0*d0 + 0.65*s1*d1 with unit-norm d0, d1 => E[||u||^2] = 1 + 0.65^2 = 1.4225
        base = rms * math.sqrt(8.0 / (1.0 + _OMP_RHO ** 2))
        ratios = (0.75, 0.90, 1.05, 1.20)

    safe = torch.where(base > 0.0, base, torch.ones_like(base))
    if g_blk == 1 and active_dim_last == 8 and spec.mode == "seed_omp_2p0":
        # Single block exact least-squares scale check
        return _cast_scale(safe, spec)

    # Evaluate ratios on a small representative subset of blocks for speed (up to 4 blocks)
    eval_b = min(g_blk, 4)
    best_s = safe.clone()
    best_err = torch.full((n_out,), float("inf"), dtype=dt, device=dev)
    for r in ratios:
        s_cand = _cast_scale(safe * float(r), spec).to(dt)
        err = torch.zeros(n_out, dtype=dt, device=dev)
        for bi in range(eval_b):
            ad = active_dim_last if (bi == g_blk - 1) else 8
            wb = w_m[:, bi, :]
            if spec.mode == "seed_sub_2p0":
                _, u = _encode_seed_sub_block(wb, s_cand, spec.layer_salt, L_jj=None, active_dim=ad, top_k=8)
            else:
                _, u = _encode_seed_omp_block(wb, s_cand, spec.layer_salt, L_jj=None, active_dim=ad)
            m_b = mask[0, bi, :].unsqueeze(0)
            sq_err = (s_cand.unsqueeze(1) * u - wb).square() * m_b
            if g_w is not None:
                sq_err = sq_err * g_w[:, bi, :]
            err = err + sq_err.sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s_cand, best_s)
    return _cast_scale(best_s, spec)


# ---------------------------------------------------------------------------
# 6b. 1.0 bpw E8 Root-Shell LUT (`e8_1p0`, 1 uint8 / 8 weights) & Nested Coset
# ---------------------------------------------------------------------------

_E8_1P0_LUT_CACHE: Dict[Tuple[str, str], torch.Tensor] = {}


def _encode_e8_1p0_block(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    L_jj: Optional[torch.Tensor] = None,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact global Hessian-weighted optimum over all 256 E8-1.0 codewords in one GEMM."""
    dev = w_blk.device
    dt = torch.float64 if ((w_blk.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32

    # Fused single-kernel CUDA fast path (shared-memory 256-entry LUT, ~15 us!)
    if dev.type == "cuda" and dt == torch.float32:
        cuda_be = _get_cuda_e8_backend()
        if cuda_be is not None:
            return cuda_be.e8_1p0_encode_block_f32(
                w_blk,
                alpha,
                L_jj=L_jj,
                active_dim=int(active_dim),
                ecvq_lambda=float(ecvq_lambda),
                code_rate_table=code_rate_table,
            )

    # Multithreaded C++20 CPU fast path
    if dev.type == "cpu" and dt == torch.float64:
        cpu_be = _get_cpu_e8_backend()
        if cpu_be is not None:
            return cpu_be.e8_1p0_encode_block_f64(
                w_blk,
                alpha,
                L_jj=L_jj,
                active_dim=int(active_dim),
                ecvq_lambda=float(ecvq_lambda),
                code_rate_table=code_rate_table,
            )

    w = w_blk.to(device=dev, dtype=dt)
    if active_dim < 8:
        w = w.clone()
        w[:, active_dim:] = 0.0
    a = alpha.to(device=dev, dtype=dt).clamp_min(1e-30)
    z = w / a.unsqueeze(1)  # (n_out, 8)
    lut = _get_e8_1p0_lut(dev, dt)  # (256, 8)

    if L_jj is not None:
        l_mat = L_jj.to(device=dev, dtype=dt)
        if l_mat.shape != (8, 8):
            l_pad = torch.zeros((8, 8), dtype=dt, device=dev)
            r = l_mat.shape[0]
            l_pad[:r, :r] = l_mat
            l_mat = l_pad
    elif active_dim < 8:
        l_mat = torch.zeros((8, 8), dtype=dt, device=dev)
        l_mat[:active_dim, :active_dim] = torch.eye(active_dim, dtype=dt, device=dev)
    else:
        l_mat = None

    if l_mat is not None:
        C_L = lut @ l_mat      # (256, 8)
        Z_L = z @ l_mat        # (n_out, 8)
        c_n2 = C_L.square().sum(dim=-1)  # (256,)
        scores = c_n2.unsqueeze(0) - 2.0 * (Z_L @ C_L.T)
        if ecvq_lambda > 0.0 and code_rate_table is not None:
            l_mean_sq = max(float((l_mat.square().sum() / 8.0).item()), 1e-30)
            scores = scores + (float(ecvq_lambda) * l_mean_sq) * code_rate_table.to(device=dev, dtype=dt).unsqueeze(0)
    else:
        c_n2 = lut.square().sum(dim=-1)
        scores = c_n2.unsqueeze(0) - 2.0 * (z @ lut.T)
        if ecvq_lambda > 0.0 and code_rate_table is not None:
            scores = scores + float(ecvq_lambda) * code_rate_table.to(device=dev, dtype=dt).unsqueeze(0)

    codes = scores.argmin(dim=1).to(torch.int64)
    u_hat = lut[codes]
    return codes, u_hat


def _compute_e8_1p0_group_scale(
    w_grp: torch.Tensor,
    spec: SeedVQSpec,
    active_dim_last: int = 8,
    ratios: Sequence[float] = (0.72, 0.82, 0.92, 1.02, 1.12, 1.24),
    g_diag_grp: Optional[torch.Tensor] = None,
    *,
    check_finite: bool = True,
) -> torch.Tensor:
    """1D MSE clip-ratio search for E8 1.0 bpw LUT group scale (n_out,)."""
    dev = w_grp.device
    dt = torch.float64 if ((w_grp.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32
    n_out, g_blk, _ = w_grp.shape

    if g_blk == 0:
        return _cast_scale(torch.ones((n_out,), dtype=dt, device=dev), spec, check_finite=check_finite)

    # Fused single-kernel CUDA fast path (2-shell single-scan, zero GPU syncs!)
    if dev.type == "cuda" and dt == torch.float32 and 1 <= len(ratios) <= 16:
        cuda_be = _get_cuda_e8_backend()
        if cuda_be is not None:
            ratios_t = _get_e8_ratios_tensor(ratios, dev, torch.float32)
            out = cuda_be.e8_group_scale_f32(
                w_grp,
                2,
                ratios_t,
                active_dim_last=int(active_dim_last),
                g_diag_grp=g_diag_grp,
                scale_is_fp16=(spec.scale_dtype == torch.float16),
            )
            if check_finite and not torch.isfinite(out).all():
                raise FloatingPointError(
                    f"Non-finite scale encountered after casting to {spec.scale_dtype} for SeedVQ mode '{spec.mode}'"
                )
            return out

    # Multithreaded C++20 CPU fast path (2-shell single-scan)
    if dev.type == "cpu" and dt == torch.float64 and 1 <= len(ratios) <= 32:
        cpu_be = _get_cpu_e8_backend()
        if cpu_be is not None:
            ratios_t = _get_e8_ratios_tensor(ratios, dev, torch.float64)
            out = cpu_be.e8_group_scale_f64(
                w_grp,
                2,
                ratios_t,
                active_dim_last=int(active_dim_last),
                g_diag_grp=g_diag_grp,
                scale_dtype=spec.scale_dtype,
            )
            if check_finite and not torch.isfinite(out).all():
                raise FloatingPointError(
                    f"Non-finite scale encountered after casting to {spec.scale_dtype} for SeedVQ mode '{spec.mode}'"
                )
            return out

    w = w_grp.to(device=dev, dtype=dt)
    mask = torch.ones((1, g_blk, 8), dtype=dt, device=dev)
    if active_dim_last < 8:
        mask[0, -1, active_dim_last:] = 0.0
    w_m = w * mask
    g_w = _prepare_g_diag_grp(g_diag_grp, g_blk, 8, dev, dt)
    w_mask = mask if g_w is None else (mask * g_w)

    n_active = max(1, (g_blk - 1) * 8 + active_dim_last)
    rms = (w_m.square().sum(dim=(1, 2)) / float(n_active)).sqrt()
    safe_scale = torch.where(rms > 0.0, rms, torch.ones_like(rms))
    if check_finite:
        _cast_scale(safe_scale, spec, check_finite=True)

    lut = _get_e8_1p0_lut(dev, dt)  # (256, 8)
    n2_root = lut[0].square().sum()
    n2_axis = lut[240].square().sum()
    fp16_max = float(torch.finfo(torch.float16).max) if spec.scale_dtype == torch.float16 else None

    # Exact 2-shell single GEMM: compute w @ lut.T ONCE across all ratios!
    w_flat = w_m.reshape(n_out * g_blk, 8)
    dots = w_flat @ lut.T                                     # (n_out * g_blk, 256)
    best_root_dot, best_root_idx = dots[:, :240].max(dim=1)   # (n_out * g_blk,)
    best_axis_dot, best_axis_rel = dots[:, 240:].max(dim=1)
    best_axis_idx = best_axis_rel + 240
    u_root = lut[best_root_idx].reshape(n_out, g_blk, 8)
    u_axis = lut[best_axis_idx].reshape(n_out, g_blk, 8)
    rd_2d = best_root_dot.reshape(n_out, g_blk)
    ad_2d = best_axis_dot.reshape(n_out, g_blk)

    ratios_t = _get_e8_ratios_tensor(ratios, dev, dt)
    s_raw_all = safe_scale.unsqueeze(1) * ratios_t.unsqueeze(0)  # (n_out, R)
    if fp16_max is not None:
        valid_all = s_raw_all <= fp16_max
        s_for_cast = torch.where(valid_all, s_raw_all, torch.ones_like(s_raw_all))
    else:
        valid_all = torch.isfinite(s_raw_all)
        s_for_cast = s_raw_all
    s_cand_all = _cast_scale(s_for_cast, spec, check_finite=False).to(dt)  # (n_out, R)

    best_scale = safe_scale.clone()
    best_err = torch.full((n_out,), float("inf"), dtype=dt, device=dev)
    for ri in range(len(ratios)):
        s_cand = s_cand_all[:, ri]
        valid = valid_all[:, ri]
        inv_s = 1.0 / s_cand.clamp_min(1e-30).unsqueeze(1)
        pick_root = (n2_root - 2.0 * inv_s * rd_2d) <= (n2_axis - 2.0 * inv_s * ad_2d)
        u_eff = torch.where(pick_root.unsqueeze(-1), u_root, u_axis)
        err = ((s_cand.view(n_out, 1, 1) * u_eff - w_m).square() * w_mask).sum(dim=(1, 2))
        better = valid & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s_cand, best_scale)
    return _cast_scale(best_scale, spec, check_finite=check_finite)


def _encode_block(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    spec: SeedVQSpec,
    L_jj: Optional[torch.Tensor] = None,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    out_dt = w_blk.dtype
    if spec.mode == "e8_1p0":
        c, u = _encode_e8_1p0_block(
            w_blk,
            alpha,
            L_jj=L_jj,
            active_dim=active_dim,
            ecvq_lambda=ecvq_lambda,
            code_rate_table=code_rate_table,
        )
        return c, u.to(out_dt)
    if spec.is_e8:
        c, u = encode_e8_codes(
            w_blk,
            alpha,
            k=spec.e8_k,
            L_jj=L_jj,
            refine_240=spec.refine_240,
            active_dim=active_dim,
            ecvq_lambda=ecvq_lambda,
            code_rate_table=code_rate_table,
            out_dtype=out_dt,
        )
        return c, u
    if spec.mode == "seed_sub_2p0":
        c, u = _encode_seed_sub_block(w_blk, alpha, spec.layer_salt, L_jj=L_jj, active_dim=active_dim)
        return c, u.to(out_dt)
    if spec.mode == "seed_omp_2p0":
        c, u = _encode_seed_omp_block(w_blk, alpha, spec.layer_salt, L_jj=L_jj, active_dim=active_dim)
        return c, u.to(out_dt)
    raise ValueError(f"Unsupported mode: {spec.mode}")


def _compute_group_scale(
    w_grp: torch.Tensor,
    spec: SeedVQSpec,
    active_dim_last: int = 8,
    g_diag_grp: Optional[torch.Tensor] = None,
    *,
    check_finite: bool = True,
) -> torch.Tensor:
    if spec.mode == "e8_1p0":
        return _compute_e8_1p0_group_scale(
            w_grp,
            spec=spec,
            active_dim_last=active_dim_last,
            g_diag_grp=g_diag_grp,
            check_finite=check_finite,
        )
    if spec.is_e8:
        return _compute_e8_group_scale(
            w_grp,
            k=spec.e8_k,
            spec=spec,
            active_dim_last=active_dim_last,
            g_diag_grp=g_diag_grp,
            check_finite=check_finite,
        )
    return _compute_seed_group_scale(
        w_grp,
        spec=spec,
        active_dim_last=active_dim_last,
        g_diag_grp=g_diag_grp,
    )


def _pad_to_blocks(w: torch.Tensor, d: int = 8) -> Tuple[torch.Tensor, int]:
    """Pad 2D weight `(n_out, m)` on the right to `(n_out, B * d)`."""
    n_out, m = w.shape
    b_tot = num_blocks(m, d)
    m_pad = b_tot * d
    if m_pad == m:
        return w, b_tot
    return F.pad(w, (0, m_pad - m), value=0.0), b_tot


# ---------------------------------------------------------------------------
# 8. Block-RTN & Theorem 5 Block-Wise Reverse-Cholesky OBQ
# ---------------------------------------------------------------------------

def _refit_seed_vq_group_scales_hessian(
    w_space: torch.Tensor,
    u_mat: torch.Tensor,
    scales_init: torch.Tensor,
    spec: SeedVQSpec,
    g_eval: torch.Tensor,
    n_sweeps: int = 2,
) -> torch.Tensor:
    """Coordinate-descent Hessian-optimal group scale refit with exact per-row monotonicity."""
    if n_sweeps <= 0:
        return scales_init
    dev = w_space.device
    dt = w_space.dtype
    n_out, m = w_space.shape
    d = spec.block_dim
    b_tot = num_blocks(m, d)
    g_blk = effective_group_blocks(m, spec)
    n_g = num_groups(m, spec)
    col_gs = g_blk * d

    g_mat = g_eval.to(device=dev, dtype=dt)
    g_mat = 0.5 * (g_mat + g_mat.T)
    u = u_mat.to(device=dev, dtype=dt)
    scales = scales_init.clone()

    s_blk = _expand_block_scales(scales, b_tot, g_blk, dt)
    s_cols = s_blk.repeat_interleave(d, dim=1)[:, :m]
    w_hat = u * s_cols

    w_g = w_space @ g_mat
    wh_g = w_hat @ g_mat
    fp16_max = float(torch.finfo(torch.float16).max) if spec.scale_dtype == torch.float16 else None

    for _ in range(int(n_sweeps)):
        for gi in range(n_g):
            c0 = gi * col_gs
            c1 = min(m, c0 + col_gs)
            if c1 <= c0:
                continue
            g_gg = g_mat[c0:c1, c0:c1]
            u_g = u[:, c0:c1]
            s_old = scales[:, gi].to(dt)
            u_g_gg = u_g @ g_gg
            res_g = w_g[:, c0:c1] - wh_g[:, c0:c1] + s_old.unsqueeze(1) * u_g_gg
            num = (res_g * u_g).sum(dim=1)
            den = (u_g_gg * u_g).sum(dim=1).clamp_min(1e-24)
            s_raw = (num / den).clamp_min(1e-12)
            s_raw = torch.where(torch.isfinite(s_raw), s_raw, s_old)
            if fp16_max is not None:
                s_raw = s_raw.clamp(max=fp16_max)
            s_cand = _cast_scale(s_raw, spec, check_finite=False).to(dt)
            ds = s_cand - s_old
            delta_e = ds * ds * den - 2.0 * ds * (num - s_old * den)
            s_new = torch.where((num > 0) & (delta_e <= 0.0), s_cand, s_old)
            s_new_cast = _cast_scale(s_new, spec, check_finite=False)
            scales[:, gi] = s_new_cast
            ds_eff = s_new_cast.to(dt) - s_old
            wh_g.addmm_(ds_eff.unsqueeze(1) * u_g, g_mat[c0:c1, :])
    return scales


def _quantize_seed_vq_rtn_internal(
    w: torch.Tensor,
    spec: SeedVQSpec,
    g_diag: Optional[torch.Tensor] = None,
    code_rate_table: Optional[torch.Tensor] = None,
    *,
    return_u: bool = False,
) -> Tuple[Any, ...]:
    """Block-RTN in the given coordinate frame (no FWHT, returns `(w_hat, codes_int, scales)`)."""
    dev = w.device
    dt = torch.float64 if ((w.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32
    n_out, m = w.shape
    d = spec.block_dim
    w_pad, b_tot = _pad_to_blocks(w.to(dt), d)
    w_blk_all = w_pad.reshape(n_out, b_tot, d)
    g_blk = effective_group_blocks(m, spec)
    n_g = num_groups(m, spec)
    tail_dim = m - (b_tot - 1) * d

    g_diag_flat = g_diag.detach().to(device=dev, dtype=dt).clamp_min(0.0).reshape(-1) if g_diag is not None else None

    if (
        spec.is_e8
        and spec.ecvq_lambda > 0.0
        and spec.refine_240
        and spec.e8_k in (3, 4)
        and code_rate_table is None
    ):
        spec_p1 = SeedVQSpec(
            mode=spec.mode,
            block_dim=spec.block_dim,
            bits_per_block=spec.bits_per_block,
            group_size=spec.group_size,
            scale_bits=spec.scale_bits,
            use_fwht=spec.use_fwht,
            fwht_seed=spec.fwht_seed,
            layer_salt=spec.layer_salt,
            refine_240=False,
            act_order=False,
            prng_id=spec.prng_id,
            fwht_block_size=spec.fwht_block_size,
            scale_quant=spec.scale_quant,
            ecvq_lambda=0.0,
        )
        _, codes_p1, _ = _quantize_seed_vq_rtn_internal(w, spec_p1, g_diag=g_diag)
        code_rate_table = _build_e8_code_rate_table(codes_p1, spec.e8_k, dt)

    codes_int = torch.empty((n_out, b_tot), dtype=torch.int64, device=dev)
    scales = torch.empty((n_out, n_g), dtype=spec.scale_dtype, device=dev)

    for gi in range(n_g):
        b0 = gi * g_blk
        b1 = min(b_tot, b0 + g_blk)
        wg = w_blk_all[:, b0:b1, :]
        ad_last = tail_dim if (b1 == b_tot) else d
        g_diag_grp = g_diag_flat[b0 * d:min(m, b1 * d)] if g_diag_flat is not None else None
        scales[:, gi] = _compute_group_scale(
            wg, spec, active_dim_last=ad_last, g_diag_grp=g_diag_grp, check_finite=False
        )

    # Single Q-8 finiteness check for all groups (zero per-group GPU syncs!)
    if not torch.isfinite(scales).all():
        raise FloatingPointError(
            f"Non-finite scale encountered after casting to {spec.scale_dtype} for SeedVQ mode '{spec.mode}'"
        )

    u_all_blk: Optional[torch.Tensor] = torch.empty_like(w_blk_all) if return_u else None
    if spec.is_e8 and b_tot > 0:
        # Batch ALL full blocks into a single kernel call!
        s_blk = _expand_block_scales(scales, b_tot, g_blk, dt)  # (n_out, b_tot)
        b_full = m // d
        w_hat_blk = torch.empty_like(w_blk_all)
        if b_full > 0:
            w_full = w_blk_all[:, :b_full, :].reshape(n_out * b_full, d)
            s_full = s_blk[:, :b_full].reshape(n_out * b_full)
            c_full, u_full = _encode_block(
                w_full,
                s_full,
                spec,
                L_jj=None,
                active_dim=d,
                ecvq_lambda=spec.ecvq_lambda,
                code_rate_table=code_rate_table,
            )
            u_full_3d = u_full.reshape(n_out, b_full, d)
            codes_int[:, :b_full] = c_full.reshape(n_out, b_full)
            w_hat_blk[:, :b_full, :] = s_blk[:, :b_full].unsqueeze(-1) * u_full_3d
            if u_all_blk is not None:
                u_all_blk[:, :b_full, :] = u_full_3d
        if b_full < b_tot:
            c_t, u_t = _encode_block(
                w_blk_all[:, -1, :],
                s_blk[:, -1],
                spec,
                L_jj=None,
                active_dim=tail_dim,
                ecvq_lambda=spec.ecvq_lambda,
                code_rate_table=code_rate_table,
            )
            codes_int[:, -1] = c_t
            w_hat_blk[:, -1, :] = s_blk[:, -1].unsqueeze(-1) * u_t
            if u_all_blk is not None:
                u_all_blk[:, -1, :] = u_t
    else:
        w_hat_blk = torch.empty_like(w_blk_all)
        for gi in range(n_g):
            b0 = gi * g_blk
            b1 = min(b_tot, b0 + g_blk)
            s_eff = scales[:, gi].to(dt)
            for bi in range(b0, b1):
                ad = tail_dim if (bi == b_tot - 1) else d
                c_b, u_b = _encode_block(
                    w_blk_all[:, bi, :],
                    s_eff,
                    spec,
                    L_jj=None,
                    active_dim=ad,
                    ecvq_lambda=spec.ecvq_lambda,
                    code_rate_table=code_rate_table,
                )
                codes_int[:, bi] = c_b
                w_hat_blk[:, bi, :] = s_eff.unsqueeze(1) * u_b
                if u_all_blk is not None:
                    u_all_blk[:, bi, :] = u_b

    w_hat = w_hat_blk.reshape(n_out, b_tot * d)[:, :m]
    if return_u:
        assert u_all_blk is not None
        return w_hat, codes_int, scales, u_all_blk.reshape(n_out, b_tot * d)[:, :m]
    return w_hat, codes_int, scales


def _build_act_order_perm(
    g_diag: torch.Tensor,
    m: int,
    d: int,
    g_blk: int,
    n_g: int,
) -> Tuple[List[int], List[int], List[int], bool]:
    """Compute whole-block / whole-group ascending `max_diag` permutation (zero `g_idx`!).

    Returns `(col_perm, blk_perm, grp_perm, perm_applied)`.
    Keeps a partial tail block (`m % d != 0`) at the end so block widths and group
    alignments stay exact when unpermuting codes and scales.
    """
    b_tot = num_blocks(m, d)
    b_full = m // d
    has_tail = (b_full < b_tot)

    if b_full <= 1:
        return list(range(m)), list(range(b_tot)), list(range(n_g)), False

    g_diag_cpu = g_diag.detach().cpu().tolist()

    def _blk_salience(bi: int) -> float:
        c0 = bi * d
        c1 = min(m, c0 + d)
        return float(max(g_diag_cpu[c0:c1]))

    if n_g == 1 or g_blk == 1:
        # Every block either has its own scale or shares a single row scale: permute all full blocks
        full_order = sorted(range(b_full), key=_blk_salience)
        blk_perm = full_order + ([b_full] if has_tail else [])
        if g_blk == 1:
            grp_perm = list(blk_perm)
        else:
            grp_perm = [0]
    else:
        # Whole groups stay intact (zero g_idx!), sorted ascending by max_diag;
        # full groups also sort their internal blocks ascending by max_diag.
        n_full_g = b_full // g_blk
        grp_sals = []
        for gi in range(n_full_g):
            b0 = gi * g_blk
            b1 = b0 + g_blk
            grp_sals.append(max(_blk_salience(bi) for bi in range(b0, b1)))
        full_grp_order = sorted(range(n_full_g), key=lambda gi: grp_sals[gi])
        tail_grps = list(range(n_full_g, n_g))
        grp_perm = full_grp_order + tail_grps

        blk_perm = []
        for gi in full_grp_order:
            b0 = gi * g_blk
            b1 = b0 + g_blk
            blk_perm.extend(sorted(range(b0, b1), key=_blk_salience))
        for gi in tail_grps:
            b0 = gi * g_blk
            b1 = min(b_tot, b0 + g_blk)
            full_in_grp = [bi for bi in range(b0, b1) if bi < b_full]
            blk_perm.extend(sorted(full_in_grp, key=_blk_salience))
            if b_full in range(b0, b1):
                blk_perm.append(b_full)

    col_perm: List[int] = []
    for bi in blk_perm:
        c0 = bi * d
        c1 = min(m, c0 + d)
        col_perm.extend(range(c0, c1))

    changed = any(col_perm[i] != i for i in range(m))
    return col_perm, blk_perm, grp_perm, changed


def encode_seed_vq_block_obq(
    weight: torch.Tensor,
    spec: SeedVQSpec,
    L_gram: Optional[torch.Tensor] = None,
    pullback_diag: Optional[torch.Tensor] = None,
    gram_raw: Optional[torch.Tensor] = None,
    macro_blocks: int = 16,
    scale_refit_sweeps: int = 2,
) -> VQEncodeResult:
    """Theorem 5: Exact Block-Wise Reverse-Cholesky OBQ for Seed-VQ / E8 Voronoi Ladder.

    Given lower-triangular `L_gram` (`L_gram @ L_gram.T = G_reg`), sweeps d-wide blocks
    right-to-left using:
        E_J = (W_hat_J - W_J_work) @ L_JJ
        W_work[:, :j0] += E_J @ K[j0:j1, :j0]
    where `K = solve_triangular(L_gram, I, upper=False)`.

    Handles non-divisible tail blocks `r = m % d` cleanly, applies whole-block/whole-group
    ascending `act_order` (unpermuted back with zero `g_idx`), guards per-row against Block-RTN,
    and optionally applies deterministic sign-FWHT pre-Gaussianization (0 buffer bytes).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
    n_out, m = weight.shape
    dev = weight.device
    dt = torch.float64 if ((weight.dtype == torch.float64 or dev.type == "cpu") and dev.type != "mps") else torch.float32
    d = spec.block_dim
    b_tot = num_blocks(m, d)
    g_blk = effective_group_blocks(m, spec)
    n_g = num_groups(m, spec)

    w_orig = weight.detach().to(device=dev, dtype=dt)
    if pullback_diag is not None:
        if pullback_diag.ndim != 1 or pullback_diag.shape[0] != n_out:
            raise ValueError(
                f"pullback_diag must be 1D with shape ({n_out},), got {tuple(pullback_diag.shape)}"
            )
        h = pullback_diag.detach().to(device=dev, dtype=dt).clamp_min(0.0)
    else:
        h = None
    g_raw_orig = 0.5 * (gram_raw.detach().to(device=dev, dtype=dt) + gram_raw.detach().to(device=dev, dtype=dt).T) if gram_raw is not None else None

    # Optional deterministic sign-FWHT pre-Gaussianization (0 buffer bytes)
    if spec.use_fwht:
        w_space = fwht_transform(w_orig, seed=spec.fwht_seed, inverse=False, block_size=spec.fwht_block_size)
        if L_gram is not None:
            l_in = L_gram.detach().to(device=dev, dtype=dt)
            g_reg_rot = _fwht_transform_gram(l_in @ l_in.T, seed=spec.fwht_seed, block_size=spec.fwht_block_size)
            L_space = _safe_cholesky(g_reg_rot, base_rel=1e-12 if dt == torch.float64 else 1e-6)
        else:
            L_space = None
        g_raw_space = (
            _fwht_transform_gram(g_raw_orig, seed=spec.fwht_seed, block_size=spec.fwht_block_size)
            if g_raw_orig is not None
            else None
        )
    else:
        w_space = w_orig
        L_space = L_gram.detach().to(device=dev, dtype=dt) if L_gram is not None else None
        g_raw_space = g_raw_orig

    # Pure Block-RTN path if no Gram factor supplied
    if L_space is None:
        g_diag_rtn = torch.diagonal(g_raw_space).clamp_min(0.0) if g_raw_space is not None else None
        w_hat_space, codes_int, scales = _quantize_seed_vq_rtn_internal(w_space, spec, g_diag=g_diag_rtn)
        if scale_refit_sweeps > 0 and g_raw_space is not None:
            u_rtn = _decode_codes_matrix(codes_int, spec, dt).reshape(n_out, b_tot * d)[:, :m]
            scales = _refit_seed_vq_group_scales_hessian(
                w_space, u_rtn, scales, spec, g_raw_space, n_sweeps=scale_refit_sweeps
            )
            s_cols = _expand_block_scales(scales, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]
            w_hat_space = u_rtn * s_cols
        scale_row_out: Optional[torch.Tensor] = None
        scales_final = scales
        if spec.scale_quant == "uint8_row":
            scale_row_out, scales_final = pack_row_uint8_scales(scales)
            scales_eff = unpack_row_uint8_scales(scale_row_out, scales_final).to(dt)
            u_fin = _decode_codes_matrix(codes_int, spec, dt).reshape(n_out, b_tot * d)[:, :m]
            s_cols_f = _expand_block_scales(scales_eff, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]
            w_hat_space = u_fin * s_cols_f
        codes_packed = pack_block_codes(codes_int, spec.bits_per_block)
        w_hat_out = (
            fwht_transform(w_hat_space, seed=spec.fwht_seed, inverse=True, block_size=spec.fwht_block_size)
            if spec.use_fwht
            else w_hat_space
        )
        if g_raw_orig is not None:
            d_val = 0.5 * float(_compute_weighted_row_err(w_hat_out - w_orig, g_raw_orig, h).sum().item())
        else:
            d_val = 0.5 * float(((w_hat_out - w_orig).square().sum(dim=1) * (h if h is not None else 1.0)).sum().item())
        return VQEncodeResult(
            weight_hat=w_hat_out,
            codes=codes_packed,
            scales=scales_final,
            reg_distortion=d_val,
            data_distortion=d_val,
            fallback_rows=0,
            scale_row=scale_row_out,
        )

    if L_space.shape != (m, m):
        raise ValueError(f"L_gram shape {tuple(L_space.shape)} does not match weight in_dim={m}")

    # Whole-block / whole-group ascending act_order (zero g_idx!)
    g_reg_space = L_space @ L_space.T
    g_reg_space = 0.5 * (g_reg_space + g_reg_space.T)
    if spec.act_order:
        g_eval_diag = torch.diagonal(g_raw_space if g_raw_space is not None else g_reg_space)
        col_perm, blk_perm, grp_perm, perm_applied = _build_act_order_perm(g_eval_diag, m, d, g_blk, n_g)
    else:
        col_perm, blk_perm, grp_perm, perm_applied = list(range(m)), list(range(b_tot)), list(range(n_g)), False

    if perm_applied:
        perm_t = torch.tensor(col_perm, dtype=torch.long, device=dev)
        inv_col_t = torch.argsort(perm_t)
        blk_perm_t = torch.tensor(blk_perm, dtype=torch.long, device=dev)
        inv_blk_t = torch.argsort(blk_perm_t)
        grp_perm_t = torch.tensor(grp_perm, dtype=torch.long, device=dev)
        inv_grp_t = torch.argsort(grp_perm_t)
        w_work = w_space[:, perm_t].clone()
        L_work = _safe_cholesky(g_reg_space[perm_t][:, perm_t], base_rel=1e-12 if dt == torch.float64 else 1e-6)
        g_reg_perm = L_work @ L_work.T
    else:
        inv_col_t = inv_blk_t = inv_grp_t = None
        w_work = w_space.clone()
        L_work = L_space
        g_reg_perm = g_reg_space

    g_diag_perm = torch.diagonal(g_reg_perm).clamp_min(0.0)

    # Block boundaries in working column order
    blk_bounds: List[Tuple[int, int]] = []
    for bi in range(b_tot):
        j0 = bi * d
        j1 = min(m, j0 + d)
        blk_bounds.append((j0, j1))

    eye = torch.eye(m, dtype=dt, device=dev)
    K = torch.linalg.solve_triangular(L_work, eye, upper=False)

    use_ecvq = bool(spec.is_e8 and spec.ecvq_lambda > 0.0 and spec.refine_240)
    code_rate_table: Optional[torch.Tensor] = None
    if use_ecvq and spec.e8_k in (3, 4):
        spec_p1 = SeedVQSpec(
            mode=spec.mode,
            block_dim=spec.block_dim,
            bits_per_block=spec.bits_per_block,
            group_size=spec.group_size,
            scale_bits=spec.scale_bits,
            use_fwht=spec.use_fwht,
            fwht_seed=spec.fwht_seed,
            layer_salt=spec.layer_salt,
            refine_240=False,
            act_order=False,
            prng_id=spec.prng_id,
            fwht_block_size=spec.fwht_block_size,
            scale_quant=spec.scale_quant,
            ecvq_lambda=0.0,
        )
        g_p1_diag = torch.diagonal(g_raw_space if g_raw_space is not None else g_reg_space).clamp_min(0.0)
        _, codes_p1, _ = _quantize_seed_vq_rtn_internal(w_space, spec_p1, g_diag=g_p1_diag)
        code_rate_table = _build_e8_code_rate_table(codes_p1, spec.e8_k, dt)

    codes_perm = torch.empty((n_out, b_tot), dtype=torch.int64, device=dev)
    scales_perm = torch.empty((n_out, n_g), dtype=spec.scale_dtype, device=dev)
    w_hat_perm = torch.empty((n_out, m), dtype=dt, device=dev)
    need_u_perm = (scale_refit_sweeps > 0) or (spec.scale_quant == "uint8_row")
    u_perm = torch.empty((n_out, m), dtype=dt, device=dev) if need_u_perm else None
    group_ready = [False] * n_g
    s_eff_groups: List[Optional[torch.Tensor]] = [None] * n_g

    track_obq_dist = (scale_refit_sweeps <= 0) and (spec.scale_quant != "uint8_row")
    obq_reg_dist = torch.zeros((), dtype=dt, device=dev) if track_obq_dist else None
    mb = max(1, int(macro_blocks))

    # Right-to-left block sweep with macro-block BLAS-3 error propagation (ZERO GPU syncs inside loop!)
    b_hi = b_tot
    while b_hi > 0:
        b_lo = max(0, b_hi - mb)
        m_j0 = blk_bounds[b_lo][0]
        m_j1 = blk_bounds[b_hi - 1][1]
        m_len = m_j1 - m_j0

        W_mb = w_work[:, m_j0:m_j1].clone()
        K_mb = K[m_j0:m_j1, m_j0:m_j1]
        E_mb = torch.zeros((n_out, m_len), dtype=dt, device=dev)

        for bi in range(b_hi - 1, b_lo - 1, -1):
            j0, j1 = blk_bounds[bi]
            ad = j1 - j0
            lj0 = j0 - m_j0
            lj1 = j1 - m_j0

            gi = bi // g_blk
            if not group_ready[gi]:
                gb0 = gi * g_blk
                gb1 = min(b_tot, gb0 + g_blk)
                gc0 = blk_bounds[gb0][0]
                gc1 = blk_bounds[gb1 - 1][1]
                # Gather latest compensated snapshot for the entire group
                if gc0 >= m_j0 and gc1 <= m_j1:
                    wg_flat = W_mb[:, (gc0 - m_j0):(gc1 - m_j0)]
                elif gc1 <= m_j0:
                    wg_flat = w_work[:, gc0:gc1]
                else:
                    parts = []
                    if gc0 < m_j0:
                        parts.append(w_work[:, gc0:m_j0])
                    mid0 = max(gc0, m_j0) - m_j0
                    mid1 = min(gc1, m_j1) - m_j0
                    parts.append(W_mb[:, mid0:mid1])
                    if gc1 > m_j1:
                        parts.append(w_work[:, m_j1:gc1])
                    wg_flat = torch.cat(parts, dim=1)
                n_grp_blks = gb1 - gb0
                pad_len = n_grp_blks * d - wg_flat.shape[1]
                if pad_len > 0:
                    wg_flat = F.pad(wg_flat, (0, pad_len), value=0.0)
                wg_3d = wg_flat.view(n_out, n_grp_blks, d)
                ad_last = (blk_bounds[gb1 - 1][1] - blk_bounds[gb1 - 1][0])
                g_diag_grp = g_diag_perm[gc0:gc1]
                s_g = _compute_group_scale(
                    wg_3d, spec, active_dim_last=ad_last, g_diag_grp=g_diag_grp, check_finite=False
                )
                scales_perm[:, gi] = s_g
                s_eff_groups[gi] = s_g.to(dt)
                group_ready[gi] = True

            s_eff = s_eff_groups[gi]
            assert s_eff is not None
            w_j = W_mb[:, lj0:lj1]
            if ad < d:
                w_j_pad = F.pad(w_j, (0, d - ad), value=0.0)
            else:
                w_j_pad = w_j

            L_jj = L_work[j0:j1, j0:j1]
            c_j, u_j = _encode_block(
                w_j_pad,
                s_eff,
                spec,
                L_jj=L_jj,
                active_dim=ad,
                ecvq_lambda=spec.ecvq_lambda,
                code_rate_table=code_rate_table,
            )
            u_j_act = u_j[:, :ad]
            wh_j = s_eff.unsqueeze(1) * u_j_act

            codes_perm[:, bi] = c_j
            w_hat_perm[:, j0:j1] = wh_j
            if u_perm is not None:
                u_perm[:, j0:j1] = u_j_act

            delta_j = wh_j - w_j
            E_j = delta_j @ L_jj
            E_mb[:, lj0:lj1] = E_j

            if obq_reg_dist is not None:
                e_sq = E_j.square().sum(dim=1)
                if h is not None:
                    obq_reg_dist = obq_reg_dist + 0.5 * (e_sq * h).sum()
                else:
                    obq_reg_dist = obq_reg_dist + 0.5 * e_sq.sum()

            if lj0 > 0:
                W_mb[:, :lj0].addmm_(E_j, K_mb[lj0:lj1, :lj0])

        if m_j0 > 0:
            w_work[:, :m_j0].addmm_(E_mb, K[m_j0:m_j1, :m_j0])
        b_hi = b_lo

    # ONE single post-sweep finiteness & explosion check (replaces per-group GPU syncs!)
    w_orig_max_t = w_space.abs().amax().clamp_min(1.0)
    obq_unstable = bool(
        (
            (~torch.isfinite(w_hat_perm)).any()
            | (~torch.isfinite(scales_perm)).any()
            | (~torch.isfinite(w_work)).any()
            | (w_hat_perm.abs().amax() > 1e3 * w_orig_max_t)
        ).item()
    )
    if obq_unstable:
        import warnings

        warnings.warn(
            f"SeedVQ OBQ instability detected (shape={tuple(weight.shape)}, mode={spec.mode}, "
            f"wh_max={float(w_hat_perm.abs().max().item()):.2e}); falling back to Block-RTN."
        )
        g_eval_space = g_raw_space if g_raw_space is not None else g_reg_space
        g_diag_fb = torch.diagonal(g_eval_space).clamp_min(0.0)
        fb_wh, fb_codes, fb_scales = _quantize_seed_vq_rtn_internal(
            w_space, spec, g_diag=g_diag_fb, code_rate_table=code_rate_table if use_ecvq else None
        )
        if scale_refit_sweeps > 0:
            u_fb = _decode_codes_matrix(fb_codes, spec, dt).reshape(n_out, b_tot * d)[:, :m]
            fb_scales = _refit_seed_vq_group_scales_hessian(
                w_space, u_fb, fb_scales, spec, g_eval_space, n_sweeps=scale_refit_sweeps
            )
            fb_wh = u_fb * _expand_block_scales(fb_scales, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]
        fb_err = ((fb_wh - w_space) @ g_eval_space) * (fb_wh - w_space)
        fb_d_dist = float(0.5 * fb_err.sum().item())
        fb_wh_out = (
            fwht_transform(fb_wh, seed=spec.fwht_seed, inverse=True, block_size=spec.fwht_block_size)
            if spec.use_fwht
            else fb_wh
        )
        fb_codes_packed = pack_block_codes(fb_codes, spec.bits_per_block).contiguous()
        fb_sr = None
        if spec.scale_quant == "uint8_row":
            fb_sr, fb_scales = pack_row_uint8_scales(fb_scales)
        return VQEncodeResult(
            weight_hat=fb_wh_out.to(weight.dtype),
            codes=fb_codes_packed,
            scales=fb_scales.contiguous(),
            reg_distortion=fb_d_dist,
            data_distortion=fb_d_dist,
            fallback_rows=n_out,
            scale_row=fb_sr,
        )

    # Unpermute back to natural column order (zero g_idx!)
    if perm_applied and inv_col_t is not None and inv_blk_t is not None and inv_grp_t is not None:
        w_hat_space = w_hat_perm[:, inv_col_t]
        codes_int = codes_perm[:, inv_blk_t]
        scales_out = scales_perm[:, inv_grp_t]
        u_obq = u_perm[:, inv_col_t] if u_perm is not None else None
    else:
        w_hat_space = w_hat_perm
        codes_int = codes_perm
        scales_out = scales_perm
        u_obq = u_perm

    g_eval_space = g_raw_space if g_raw_space is not None else g_reg_space
    did_refit = False
    if scale_refit_sweeps > 0:
        assert u_obq is not None
        scales_out = _refit_seed_vq_group_scales_hessian(
            w_space, u_obq, scales_out, spec, g_eval_space, n_sweeps=scale_refit_sweeps
        )
        s_cols_o = _expand_block_scales(scales_out, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]
        w_hat_space = u_obq * s_cols_o
        did_refit = True

    # Per-row monotonicity guard vs single fast uncompensated Block-RTN (no 240-root overhead)
    g_eval_diag_space = torch.diagonal(g_eval_space).clamp_min(0.0)
    if use_ecvq:
        spec_rtn = SeedVQSpec(
            mode=spec.mode,
            block_dim=spec.block_dim,
            bits_per_block=spec.bits_per_block,
            group_size=spec.group_size,
            scale_bits=spec.scale_bits,
            use_fwht=spec.use_fwht,
            fwht_seed=spec.fwht_seed,
            layer_salt=spec.layer_salt,
            refine_240=True,
            act_order=False,
            prng_id=spec.prng_id,
            fwht_block_size=spec.fwht_block_size,
            scale_quant=spec.scale_quant,
            ecvq_lambda=spec.ecvq_lambda,
        )
    elif spec.is_e8 and spec.refine_240:
        spec_rtn = SeedVQSpec(
            mode=spec.mode,
            block_dim=spec.block_dim,
            bits_per_block=spec.bits_per_block,
            group_size=spec.group_size,
            scale_bits=spec.scale_bits,
            use_fwht=spec.use_fwht,
            fwht_seed=spec.fwht_seed,
            layer_salt=spec.layer_salt,
            refine_240=False,
            act_order=False,
            prng_id=spec.prng_id,
            fwht_block_size=spec.fwht_block_size,
            scale_quant=spec.scale_quant,
            ecvq_lambda=0.0,
        )
    else:
        spec_rtn = spec
    need_u_rtn = (scale_refit_sweeps > 0) or (spec.scale_quant == "uint8_row")
    if need_u_rtn:
        rtn_wh, rtn_codes, rtn_scales, u_rtn = _quantize_seed_vq_rtn_internal(
            w_space,
            spec_rtn,
            g_diag=g_eval_diag_space,
            code_rate_table=code_rate_table if use_ecvq else None,
            return_u=True,
        )
    else:
        rtn_wh, rtn_codes, rtn_scales = _quantize_seed_vq_rtn_internal(
            w_space,
            spec_rtn,
            g_diag=g_eval_diag_space,
            code_rate_table=code_rate_table if use_ecvq else None,
        )
        u_rtn = None
    if scale_refit_sweeps > 0:
        assert u_rtn is not None
        rtn_scales = _refit_seed_vq_group_scales_hessian(
            w_space, u_rtn, rtn_scales, spec_rtn, g_eval_space, n_sweeps=scale_refit_sweeps
        )
        s_cols_r = _expand_block_scales(rtn_scales, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]
        rtn_wh = u_rtn * s_cols_r

    scale_row_out = None
    if spec.scale_quant == "uint8_row":
        # Pack & unpack BOTH OBQ and RTN scales BEFORE row monotonicity comparison!
        assert u_obq is not None and u_rtn is not None
        obq_sr, obq_sq = pack_row_uint8_scales(scales_out)
        obq_seff = unpack_row_uint8_scales(obq_sr, obq_sq).to(dt)
        w_hat_space = u_obq * _expand_block_scales(obq_seff, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]

        rtn_sr, rtn_sq = pack_row_uint8_scales(rtn_scales)
        rtn_seff = unpack_row_uint8_scales(rtn_sr, rtn_sq).to(dt)
        rtn_wh = u_rtn * _expand_block_scales(rtn_seff, b_tot, g_blk, dt).repeat_interleave(d, dim=1)[:, :m]

        obq_row = _compute_weighted_row_err(w_hat_space - w_space, g_eval_space)
        rtn_row = _compute_weighted_row_err(rtn_wh - w_space, g_eval_space)
        if use_ecvq:
            lam_f = float(spec.ecvq_lambda)
            obq_row = obq_row + lam_f * _compute_e8_row_rate_penalty(
                codes_int, obq_seff, spec, g_eval_space, code_rate_table, dt
            )
            rtn_row = rtn_row + lam_f * _compute_e8_row_rate_penalty(
                rtn_codes, rtn_seff, spec_rtn, g_eval_space, code_rate_table, dt
            )
        bad = obq_row > (rtn_row + 1e-12)
        fallback_rows = int(bad.sum().item())

        scale_row_out = obq_sr
        scales_final = obq_sq
        if fallback_rows > 0:
            w_hat_space = w_hat_space.clone()
            codes_int = codes_int.clone()
            scale_row_out = scale_row_out.clone()
            scales_final = scales_final.clone()
            w_hat_space[bad] = rtn_wh[bad]
            codes_int[bad] = rtn_codes[bad]
            scale_row_out[bad] = rtn_sr[bad]
            scales_final[bad] = rtn_sq[bad]
        did_refit = True
    else:
        obq_row = _compute_weighted_row_err(w_hat_space - w_space, g_eval_space)
        rtn_row = _compute_weighted_row_err(rtn_wh - w_space, g_eval_space)
        if use_ecvq:
            lam_f = float(spec.ecvq_lambda)
            obq_row = obq_row + lam_f * _compute_e8_row_rate_penalty(
                codes_int, scales_out, spec, g_eval_space, code_rate_table, dt
            )
            rtn_row = rtn_row + lam_f * _compute_e8_row_rate_penalty(
                rtn_codes, rtn_scales, spec_rtn, g_eval_space, code_rate_table, dt
            )
        bad = obq_row > (rtn_row + 1e-12)
        fallback_rows = int(bad.sum().item())

        scales_final = scales_out
        if fallback_rows > 0:
            w_hat_space = w_hat_space.clone()
            codes_int = codes_int.clone()
            scales_final = scales_final.clone()
            w_hat_space[bad] = rtn_wh[bad]
            codes_int[bad] = rtn_codes[bad]
            scales_final[bad] = rtn_scales[bad]

    if fallback_rows > 0 or did_refit:
        reg_dist_val = 0.5 * float(_compute_weighted_row_err(w_hat_space - w_space, g_reg_space, h).sum().item())
    else:
        reg_dist_val = float(obq_reg_dist.item())

    codes_packed = pack_block_codes(codes_int, spec.bits_per_block)
    w_hat_out = (
        fwht_transform(w_hat_space, seed=spec.fwht_seed, inverse=True, block_size=spec.fwht_block_size)
        if spec.use_fwht
        else w_hat_space
    )

    if g_raw_orig is not None:
        data_dist_val = 0.5 * float(_compute_weighted_row_err(w_hat_out - w_orig, g_raw_orig, h).sum().item())
    else:
        data_dist_val = reg_dist_val

    return VQEncodeResult(
        weight_hat=w_hat_out,
        codes=codes_packed,
        scales=scales_final,
        reg_distortion=reg_dist_val,
        data_distortion=data_dist_val,
        fallback_rows=fallback_rows,
        scale_row=scale_row_out,
    )


# ---------------------------------------------------------------------------
# 9. Zero-Codebook Module: `SeedVQLinear` (`E8VQLinear` alias)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Attach Optimizer-Only Constructors & Scale-Polish Hooks onto `kiri_runtime` Layers
# (Preserves exact class identity: `kiri.seed_vq.SeedVQLinear is kiri_runtime.SeedVQLinear`)
# ---------------------------------------------------------------------------


def _svq_lin_from_encode_result(
    cls: type[SeedVQLinear],
    res: VQEncodeResult,
    in_features: int,
    out_features: int,
    spec: SeedVQSpec,
    bias: Optional[torch.Tensor] = None,
) -> SeedVQLinear:
    return cls(
        in_features=in_features,
        out_features=out_features,
        spec=spec,
        codes=res.codes,
        scales=res.scales,
        scale_row=res.scale_row,
        bias=bias,
    )


def _svq_conv_from_encode_result(
    cls: type[SeedVQConv1d],
    res: VQEncodeResult,
    in_channels: int,
    out_channels: int,
    spec: SeedVQSpec,
    *,
    kernel_size: int = 1,
    stride: int | Tuple[int, ...] = 1,
    padding: int | Tuple[int, ...] | str = 0,
    dilation: int | Tuple[int, ...] = 1,
    groups: int = 1,
    bias: Optional[torch.Tensor] = None,
    use_fused_kernels: bool = True,
) -> SeedVQConv1d:
    return cls(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        spec=spec,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        codes=res.codes,
        scales=res.scales,
        scale_row=res.scale_row,
        bias=bias,
        use_fused_kernels=use_fused_kernels,
    )


def _fwht_fast_tensor(
    x: torch.Tensor,
    seed: int,
    block_size: int,
    inverse: bool,
) -> torch.Tensor:
    """Apply sign-FWHT using fused C++/CUDA kernel when eligible, else PyTorch fallback."""
    in_f = int(x.shape[-1])
    eff_bs = int(block_size) if int(block_size) > 0 else in_f
    if (
        eff_bs in (16, 32, 64, 128, 256, 512, 1024)
        and in_f % eff_bs == 0
        and x.device.type in ("cpu", "cuda")
    ):
        from kiri_runtime.layers.seed_vq import _get_fwht_signs_i8

        signs = _get_fwht_signs_i8(in_f, seed, x.device)
        if x.device.type == "cpu":
            from kiri.kernels import cpu_backend

            if cpu_backend.is_available():
                out = cpu_backend.fwht_block(x, signs, eff_bs, inverse=inverse)
                if out is not None:
                    return out
        elif x.device.type == "cuda":
            from kiri.kernels import cuda_backend

            if cuda_backend.is_available():
                out = cuda_backend.fwht_block(x, signs, eff_bs, inverse=inverse)
                if out is not None:
                    return out
    return fwht_transform(x, seed=seed, inverse=inverse, block_size=block_size)


class _SeedVQPolishLinearFn(torch.autograd.Function):
    """Fused autograd Function for SeedVQLinear frozen-code scale polish.

    Uses orthogonality of sign-FWHT (`H^T = H^-1`):
      Forward:  x_rot = FWHT(x); W_rot = U * S; y = x_rot @ W_rot^T + b
      Backward: dX = FWHT^-1(dY @ W_rot); dS = sum_group((dY^T @ x_rot) * U)
    Eliminates 100% of weight-side PyTorch FWHT butterfly & repeat_interleave autograd graphs!
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        scales: torch.Tensor,
        bias: Optional[torch.Tensor],
        u_flat: torch.Tensor,
        in_features: int,
        num_blocks_val: int,
        group_blocks_val: int,
        block_dim: int,
        use_fwht: bool,
        fwht_seed: int,
        fwht_block_size: int,
    ) -> torch.Tensor:
        out_dt = x.dtype
        x_rot = _fwht_fast_tensor(x, fwht_seed, fwht_block_size, inverse=False) if use_fwht else x
        out_f = int(u_flat.shape[0])
        g_dim = group_blocks_val * block_dim
        n_g = int(scales.shape[1])
        pad_in = num_blocks_val * block_dim

        if pad_in == in_features and n_g * g_dim == in_features:
            w_rot = (u_flat.view(out_f, n_g, g_dim) * scales.to(u_flat.dtype).unsqueeze(-1)).reshape(out_f, in_features)
        else:
            s_blk = _expand_block_scales(scales, num_blocks_val, group_blocks_val, dtype=u_flat.dtype)
            w_rot = (u_flat.view(out_f, num_blocks_val, block_dim) * s_blk.unsqueeze(-1)).reshape(out_f, pad_in)[:, :in_features]

        w_rot_x = w_rot if w_rot.dtype == out_dt else w_rot.to(out_dt)
        b_x = (bias if bias.dtype == out_dt else bias.to(out_dt)) if bias is not None else None
        y = F.linear(x_rot, w_rot_x, b_x)

        ctx.save_for_backward(x_rot, w_rot_x, u_flat)
        ctx.in_features = in_features
        ctx.num_blocks = num_blocks_val
        ctx.group_blocks = group_blocks_val
        ctx.block_dim = block_dim
        ctx.n_g = n_g
        ctx.scales_dtype = scales.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else out_dt
        ctx.use_fwht = use_fwht
        ctx.fwht_seed = fwht_seed
        ctx.fwht_block_size = fwht_block_size
        return y

    @staticmethod
    def backward(ctx: Any, grad_y: torch.Tensor):
        x_rot, w_rot_x, u_flat = ctx.saved_tensors
        in_f = ctx.in_features
        out_f = int(u_flat.shape[0])
        n_g = ctx.n_g
        g_dim = ctx.group_blocks * ctx.block_dim
        pad_in = ctx.num_blocks * ctx.block_dim

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x_rot = torch.matmul(grad_y, w_rot_x)
            grad_x = (
                _fwht_fast_tensor(grad_x_rot, ctx.fwht_seed, ctx.fwht_block_size, inverse=True)
                if ctx.use_fwht
                else grad_x_rot
            )

        grad_scales = None
        grad_bias = None
        if ctx.needs_input_grad[1] or (ctx.has_bias and ctx.needs_input_grad[2]):
            gy2 = grad_y.reshape(-1, out_f)
            if ctx.needs_input_grad[1]:
                xr2 = x_rot.reshape(-1, in_f)
                dw_rot = torch.matmul(gy2.transpose(0, 1), xr2).to(u_flat.dtype)  # (out_f, in_f)
                if pad_in == in_f and n_g * g_dim == in_f:
                    grad_scales = (dw_rot.view(out_f, n_g, g_dim) * u_flat.view(out_f, n_g, g_dim)).sum(dim=-1)
                else:
                    if pad_in > in_f:
                        dw_rot = F.pad(dw_rot, (0, pad_in - in_f), value=0.0)
                    blk_dot = (dw_rot.view(out_f, ctx.num_blocks, ctx.block_dim) * u_flat.view(out_f, ctx.num_blocks, ctx.block_dim)).sum(dim=-1)
                    if n_g * ctx.group_blocks > ctx.num_blocks:
                        blk_dot = F.pad(blk_dot, (0, n_g * ctx.group_blocks - ctx.num_blocks), value=0.0)
                    grad_scales = blk_dot.view(out_f, n_g, ctx.group_blocks).sum(dim=-1)
                grad_scales = grad_scales.to(ctx.scales_dtype)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_bias = gy2.sum(dim=0).to(ctx.bias_dtype)

        return grad_x, grad_scales, grad_bias, None, None, None, None, None, None, None, None


def _svq_enter_coeff_polish_mode(self: Any) -> nn.Parameter:
    """Freeze `codes` strictly and expose ONLY FP32 `_polish_scales` (zero step-0 jump)."""
    if getattr(self, "_polish_active", False) and getattr(self, "_polish_scales", None) is not None:
        return self._polish_scales
    self.clear_cache()

    dev = self.scales.device
    u_fp32 = self._decode_unit_vectors(dtype=torch.float32).detach().to(dev).contiguous()
    self._polish_u_cache = u_fp32
    self._polish_u_flat = u_fp32.reshape(u_fp32.shape[0], -1).contiguous()

    dim_in = self.in_features if hasattr(self, "in_features") else self.flat_in
    g_eff = min(dim_in, self.group_blocks * self.spec.block_dim)
    e_u2 = max(float(u_fp32.square().mean().item()), 1e-12)
    grad_scale = 1.0 / math.sqrt(float(max(1, g_eff)) * e_u2)

    sc_param = nn.Parameter(self._effective_scales().detach().to(device=dev, dtype=torch.float32).clone())
    self._polish_hook_handle = sc_param.register_hook(lambda grad: grad * grad_scale)
    self._polish_scales = sc_param
    self._polish_active = True
    return sc_param


def _svq_exit_coeff_polish_mode(self: Any) -> None:
    """Cast polished FP32 scales back to persistent `scales.dtype` (zero re-quant error!)."""
    if not getattr(self, "_polish_active", False):
        return
    with torch.no_grad():
        ps = getattr(self, "_polish_scales", None)
        if ps is not None:
            if self.spec.scale_quant == "uint8_row":
                rs, qs = pack_row_uint8_scales(ps.detach())
                self.scale_row.copy_(rs.to(device=self.scale_row.device, dtype=torch.float16))
                self.scales.copy_(qs.to(device=self.scales.device, dtype=torch.uint8))
                self._scales_fp16_cache = None
            else:
                sc_new = _cast_scale(ps.detach(), self.spec)
                self.scales.copy_(sc_new.to(device=self.scales.device, dtype=self.scales.dtype))
    hook = getattr(self, "_polish_hook_handle", None)
    if hook is not None:
        hook.remove()
        self._polish_hook_handle = None
    if hasattr(self, "_polish_scales") and isinstance(self._polish_scales, nn.Parameter):
        del self._polish_scales
    self._polish_scales = None
    self._polish_u_cache = None
    self._polish_u_flat = None
    self._polish_active = False


def _attach_seed_vq_optimizer_hooks() -> None:
    if getattr(SeedVQLinear, "_kiri_seed_vq_patched", False):
        return

    SeedVQLinear._polish_active = False
    SeedVQLinear._polish_u_cache = None
    SeedVQLinear._polish_u_flat = None
    SeedVQLinear._polish_hook_handle = None
    SeedVQLinear.from_encode_result = classmethod(_svq_lin_from_encode_result)  # type: ignore[attr-defined]
    SeedVQLinear.from_seed_vq_result = classmethod(_svq_lin_from_encode_result)  # type: ignore[attr-defined]
    SeedVQLinear.enter_coeff_polish_mode = _svq_enter_coeff_polish_mode  # type: ignore[attr-defined]
    SeedVQLinear.exit_coeff_polish_mode = _svq_exit_coeff_polish_mode  # type: ignore[attr-defined]

    _orig_svq_lin_forward = SeedVQLinear.forward
    _orig_svq_lin_apply = SeedVQLinear._apply

    def _svq_lin_forward_polish_aware(self: SeedVQLinear, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_polish_active", False) and getattr(self, "_polish_scales", None) is not None:
            u_flat = getattr(self, "_polish_u_flat", None)
            if u_flat is None or u_flat.device != self.codes.device:
                u = self._decode_unit_vectors(dtype=torch.float32).detach().contiguous()
                self._polish_u_cache = u
                u_flat = u.reshape(u.shape[0], -1).contiguous()
                self._polish_u_flat = u_flat
            return _SeedVQPolishLinearFn.apply(
                x,
                self._polish_scales,
                self.bias,
                u_flat,
                int(self.in_features),
                int(self.num_blocks),
                int(self.group_blocks),
                int(self.spec.block_dim),
                bool(self.spec.use_fwht),
                int(self.spec.fwht_seed),
                int(self.spec.fwht_block_size),
            )
        return _orig_svq_lin_forward(self, x)

    def _svq_lin_apply_polish_aware(self: SeedVQLinear, fn: Any) -> SeedVQLinear:
        res = _orig_svq_lin_apply(self, fn)
        uc = getattr(self, "_polish_u_cache", None)
        if uc is not None:
            uc_new = uc.to(device=self.codes.device)
            self._polish_u_cache = uc_new
            self._polish_u_flat = uc_new.reshape(uc_new.shape[0], -1).contiguous()
        return res

    SeedVQLinear.forward = _svq_lin_forward_polish_aware  # type: ignore[method-assign]
    SeedVQLinear._apply = _svq_lin_apply_polish_aware  # type: ignore[method-assign]

    SeedVQConv1d._polish_active = False
    SeedVQConv1d._polish_u_cache = None
    SeedVQConv1d._polish_hook_handle = None
    SeedVQConv1d.from_encode_result = classmethod(_svq_conv_from_encode_result)  # type: ignore[attr-defined]
    SeedVQConv1d.from_seed_vq_result = classmethod(_svq_conv_from_encode_result)  # type: ignore[attr-defined]
    SeedVQConv1d.enter_coeff_polish_mode = _svq_enter_coeff_polish_mode  # type: ignore[attr-defined]
    SeedVQConv1d.exit_coeff_polish_mode = _svq_exit_coeff_polish_mode  # type: ignore[attr-defined]

    _orig_svq_conv_forward = SeedVQConv1d.forward
    _orig_svq_conv_apply = SeedVQConv1d._apply

    def _svq_conv_forward_polish_aware(self: SeedVQConv1d, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_polish_active", False) and getattr(self, "_polish_scales", None) is not None:
            u = getattr(self, "_polish_u_cache", None)
            if u is None or u.device != self.codes.device:
                u = self._decode_unit_vectors(dtype=torch.float32).detach()
                self._polish_u_cache = u
            w2d = self._assemble_weight_2d(u, self._polish_scales, dtype=x.dtype)
            w = w2d.reshape(self.out_channels, self.in_channels // max(1, self.groups), self.kernel_size)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.conv1d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
        return _orig_svq_conv_forward(self, x)

    def _svq_conv_apply_polish_aware(self: SeedVQConv1d, fn: Any) -> SeedVQConv1d:
        res = _orig_svq_conv_apply(self, fn)
        uc = getattr(self, "_polish_u_cache", None)
        if uc is not None:
            self._polish_u_cache = uc.to(device=self.codes.device)
        return res

    SeedVQConv1d.forward = _svq_conv_forward_polish_aware  # type: ignore[method-assign]
    SeedVQConv1d._apply = _svq_conv_apply_polish_aware  # type: ignore[method-assign]

    SeedVQLinear._kiri_seed_vq_patched = True


_attach_seed_vq_optimizer_hooks()


def quantize_linear_seed_vq(
    mod: nn.Linear,
    spec: SeedVQSpec,
    gram: Optional[torch.Tensor] = None,
    pullback_diag: Optional[torch.Tensor] = None,
    damping_alpha: float = 1e-2,
) -> SeedVQLinear:
    """Quantize an `nn.Linear` via Theorem 5 Block-Wise Reverse-Cholesky OBQ (or Block-RTN)."""
    w = mod.weight.detach()
    n_out, n_in = w.shape
    if gram is None:
        res = encode_seed_vq_block_obq(w, spec, L_gram=None, pullback_diag=pullback_diag, gram_raw=None)
    else:
        dt = torch.float32 if w.device.type == "mps" else torch.float64
        g = gram.detach().to(device=w.device, dtype=dt)
        g = 0.5 * (g + g.T)
        tr_g = float(torch.diagonal(g).clamp_min(0.0).sum().item())
        lam = max(float(damping_alpha), 0.0) * max(tr_g / float(max(1, n_in)), 1e-12)
        eye = torch.eye(n_in, dtype=dt, device=w.device)
        L = _safe_cholesky(g + lam * eye, base_rel=1e-6)
        res = encode_seed_vq_block_obq(w, spec, L_gram=L, pullback_diag=pullback_diag, gram_raw=g)
    return SeedVQLinear.from_encode_result(res, n_in, n_out, spec, bias=mod.bias)


def enable_vq_coeff_polish(model: nn.Module) -> List[nn.Parameter]:
    """Freeze codes and expose FP32 `_polish_scales` on all `SeedVQLinear`/`SeedVQConv1d` modules in `model`."""
    params: List[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d)):
            params.append(mod.enter_coeff_polish_mode())
    return params


def finalize_vq_coeff_polish(model: nn.Module) -> int:
    """Cast polished FP32 scales back to persistent dtype on all `SeedVQLinear`/`SeedVQConv1d` modules."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, (SeedVQLinear, SeedVQConv1d)):
            mod.exit_coeff_polish_mode()
            count += 1
    return count


def measure_lzma_bytes(obj: Any) -> int:
    """Measure LZMA (preset=6) compressed byte count of packed `codes` buffers.

    Accepts a `torch.Tensor` (raw bytes of `codes`), a `SeedVQLinear` / `SeedVQConv1d`,
    or any `nn.Module` (concatenating all `codes` buffers across submodules).
    """
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
    elif isinstance(obj, nn.Module):
        chunks: List[bytes] = []
        for mod in obj.modules():
            buf = getattr(mod, "codes", None)
            if isinstance(buf, torch.Tensor):
                t = buf.detach().cpu().contiguous()
                chunks.append(t.view(torch.uint8).numpy().tobytes())
        raw = b"".join(chunks)
    else:
        raise TypeError(
            f"Expected torch.Tensor or nn.Module with 'codes' buffers, got {type(obj).__name__}"
        )
    return len(lzma.compress(raw, preset=6))
