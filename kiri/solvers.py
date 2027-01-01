"""Minimal Linear Algebra & Fast RTN Helpers (`kiri.solvers`).

Lean compatibility module retaining ONLY the active helpers used by the preserved
PyTorch quantization/LRQ layers (`kiri.seed_vq`, `kiri.quant`, `kiri.lrq`).
All structural carving, RD allocation, and Graph IR optimization now live in C++23
`kiri/engine/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class DWCSVDResult:
    rank: int
    weight_a: torch.Tensor
    weight_b: torch.Tensor
    singular_values: torch.Tensor
    distortion: float
    norm_distortion: float
    effective_rank: float
    new_bias: Optional[torch.Tensor] = None


def _solve_dtype(dev: torch.device) -> torch.dtype:
    """Use FP32 on CUDA/MPS GPUs and FP64 on CPU."""
    return torch.float32 if dev.type in ("cuda", "mps") else torch.float64


def _ensure_pd(mat: torch.Tensor, rel_jitter: float = 1e-6):
    m = 0.5 * (mat + mat.T)
    d = m.shape[0]
    diag_mean = float(torch.diagonal(m).clamp_min(0.0).mean().item())
    scale = max(diag_mean, 1e-12)
    jitter = max(rel_jitter, 1e-5 if m.dtype == torch.float32 else 1e-7) * scale
    eye = torch.eye(d, dtype=m.dtype, device=m.device)
    return m + jitter * eye, scale


def _safe_cholesky(mat: torch.Tensor, base_rel: float = 1e-6) -> torch.Tensor:
    """Always return a strictly lower-triangular Cholesky factor L with L @ L.T ~= mat."""
    m = 0.5 * (mat + mat.T)
    try:
        return torch.linalg.cholesky(m)
    except RuntimeError:
        pass
    d = m.shape[0]
    diag_mean = max(float(torch.diagonal(m).clamp_min(0.0).mean().item()), 1e-12)
    eye = torch.eye(d, dtype=m.dtype, device=m.device)
    for mult in (1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        try:
            return torch.linalg.cholesky(m + (base_rel * mult * diag_mean) * eye)
        except RuntimeError:
            continue
    evals, evecs = torch.linalg.eigh(m)
    min_ev = max(base_rel, 1e-5 if m.dtype == torch.float32 else 1e-7) * diag_mean
    evals = evals.clamp_min(min_ev)
    m_pd = (evecs * evals.unsqueeze(0)) @ evecs.T
    m_pd = 0.5 * (m_pd + m_pd.T)
    for mult in (1.0, 10.0, 1e2, 1e3):
        try:
            return torch.linalg.cholesky(m_pd + (min_ev * 0.1 * mult) * eye)
        except RuntimeError:
            continue
    return torch.diag(torch.diagonal(m_pd).clamp_min(min_ev).sqrt())


def _compute_effective_cov(
    cov_pos: torch.Tensor,
    cov_neg: Optional[torch.Tensor],
    contrast_gamma: float,
    rel_jitter: float,
) -> torch.Tensor:
    dt = cov_pos.dtype
    if cov_neg is None or contrast_gamma <= 0.0:
        m = 0.5 * (cov_pos + cov_pos.T)
        d = m.shape[0]
        scale_t = torch.diagonal(m).clamp_min(0.0).mean().clamp_min(1e-12)
        jitter = max(rel_jitter, 1e-5 if m.dtype == torch.float32 else 1e-7) * scale_t
        return m + jitter * torch.eye(d, dtype=m.dtype, device=m.device)
    cp, scale = _ensure_pd(cov_pos.to(dt), rel_jitter=rel_jitter)
    cn = cov_neg.to(device=cp.device, dtype=dt)
    cn = 0.5 * (cn + cn.T)
    neg_scale = max(float(torch.diagonal(cn).clamp_min(0.0).mean().item()), 1e-12)
    cn_scaled = cn * (scale / neg_scale)
    lp = _safe_cholesky(cp, base_rel=rel_jitter)
    z = torch.linalg.solve_triangular(lp, cn_scaled, upper=False)
    w = torch.linalg.solve_triangular(lp, z.T, upper=False).T
    w = 0.5 * (w + w.T)
    rho, q = torch.linalg.eigh(w)
    shrink = 1.0 / (1.0 + contrast_gamma * rho.clamp_min(0.0))
    lq = lp @ q
    c_eff = (lq * shrink.unsqueeze(0)) @ lq.T
    return 0.5 * (c_eff + c_eff.T)


def dw_causal_svd(
    weight: torch.Tensor,
    cov_pos: torch.Tensor,
    rank: Optional[int] = None,
    cov_neg: Optional[torch.Tensor] = None,
    pullback_diag: Optional[torch.Tensor] = None,
    contrast_gamma: float = 0.0,
    rel_jitter: float = 1e-5,
) -> DWCSVDResult:
    """Doubly-Whitened Contrastive Causal SVD (DW-C-SVD)."""
    dev = weight.device
    if dev.type == "mps":
        dt = torch.float32
    elif dev.type == "cuda":
        dt = torch.float64 if (weight.dtype == torch.float64 or cov_pos.dtype == torch.float64) else torch.float32
    else:
        dt = torch.float64
    w = weight.to(device=dev, dtype=dt)
    out_dim, in_dim = w.shape
    max_r = min(out_dim, in_dim)
    r = max_r if rank is None else max(1, min(int(rank), max_r))

    c_eff = _compute_effective_cov(
        cov_pos.to(device=dev, dtype=dt),
        cov_neg.to(device=dev, dtype=dt) if cov_neg is not None else None,
        contrast_gamma=contrast_gamma,
        rel_jitter=rel_jitter,
    )
    lx = _safe_cholesky(c_eff, base_rel=max(rel_jitter, 1e-4 if dt == torch.float32 else 1e-6))

    if pullback_diag is not None:
        h = pullback_diag.to(device=dev, dtype=dt).clamp_min(0.0)
        mean_h = h.mean().clamp_min(1e-30)
        h_sqrt = (h + mean_h * 1e-4).sqrt()
        h_inv_sqrt = 1.0 / h_sqrt
        m = (w * h_sqrt.unsqueeze(1)) @ lx
    else:
        h_inv_sqrt = None
        m = w @ lx

    u, s, vh = torch.linalg.svd(m, full_matrices=False)
    s2 = s * s
    tot_energy = float(s2.sum().item())
    if tot_energy > 1e-30:
        probs = (s2 / tot_energy).clamp_min(1e-30)
        eff_rank = float(torch.exp(-(probs * probs.log()).sum()).item())
    else:
        eff_rank = 1.0
    sqrt_sr = s[:r].clamp_min(0.0).sqrt()
    u_r = u[:, :r] * sqrt_sr.unsqueeze(0)
    b = u_r * h_inv_sqrt.unsqueeze(1) if h_inv_sqrt is not None else u_r
    rhs = (vh[:r] * sqrt_sr.unsqueeze(1)).T
    a = torch.linalg.solve_triangular(lx.T, rhs, upper=True).T
    dist = float(s2[r:].sum().item()) if r < max_r else 0.0
    return DWCSVDResult(r, a, b, s, dist, dist / max(tot_energy, 1e-18), eff_rank)


def _eval_e8_rtn_fast_vec(w_r: torch.Tensor, k: int, group_size: int) -> torch.Tensor:
    """Vectorized 0-loop exact-Voronoi E8 lattice RTN across uniform 3-point ratio grid."""
    from kiri.seed_vq import _A_TIE_F64, _E8_SHIFT, _get_e8_level_params, _in_e8_voronoi_cell, cvp_e8

    n_out, m = w_r.shape
    dev = w_r.device
    dt = torch.float32
    w_f = w_r.to(dtype=dt)
    b_tot = (m + 7) // 8
    pad = b_tot * 8 - m
    w_pad = F.pad(w_f, (0, pad)) if pad > 0 else w_f
    wb = w_pad.reshape(n_out, b_tot, 8)
    g_blk = max(1, (group_size if group_size > 0 else m) // 8)
    n_g = (b_tot + g_blk - 1) // g_blk
    r_cov = float(2.0 ** (0.5 * k))
    r_pack = r_cov * 0.7071067811865475
    g_pad = n_g * g_blk - b_tot
    wg = F.pad(wb, (0, 0, 0, g_pad)) if g_pad > 0 else wb
    wg = wg.reshape(n_out, n_g, g_blk, 8)
    blk_norm = wg.square().sum(dim=-1).sqrt()
    max_norm = blk_norm.amax(dim=-1, keepdim=True)
    safe_bn = blk_norm.clamp_min(1e-30).unsqueeze(-1)
    p = _get_e8_level_params(int(k))
    phi_inv_k = p.phi_inv_k.to(device=dev, dtype=dt)
    a_tie = _A_TIE_F64.to(device=dev, dtype=dt)

    best_wh: Optional[torch.Tensor] = None
    best_err: Optional[torch.Tensor] = None
    for ratio in (1.15, 0.90, 0.72):
        s_g = (max_norm * (ratio / r_cov)).clamp_min(1e-8).unsqueeze(-1)
        u0 = cvp_e8(wg / s_g - _E8_SHIFT) + _E8_SHIFT
        in_c = _in_e8_voronoi_cell(u0, phi_inv_k, a_tie)
        u_rad = (wg / safe_bn) * r_pack
        u_eff = torch.where(in_c.unsqueeze(-1), u0, u_rad)
        wh_c = u_eff * s_g
        err_c = (wh_c - wg).square().sum(dim=(2, 3))
        if best_wh is None or best_err is None:
            best_wh, best_err = wh_c, err_c
        else:
            better = err_c < best_err
            best_err = torch.where(better, err_c, best_err)
            best_wh = torch.where(better.unsqueeze(-1).unsqueeze(-1), wh_c, best_wh)
    assert best_wh is not None
    return best_wh.reshape(n_out, n_g * g_blk, 8)[:, :b_tot, :].reshape(n_out, b_tot * 8)[:, :m]


def _eval_scalar_rtn_fast_vec(w_r: torch.Tensor, bits: int, group_size: int, symmetric: bool = True) -> torch.Tensor:
    """Vectorized 0-loop groupwise scalar RTN."""
    if bits >= 16:
        return w_r
    n_out, m = w_r.shape
    gs = m if (group_size <= 0 or group_size >= m) else int(group_size)
    n_g = (m + gs - 1) // gs
    pad = n_g * gs - m
    wp = F.pad(w_r, (0, pad)) if pad > 0 else w_r
    wg = wp.reshape(n_out, n_g, gs)
    if symmetric:
        qmax = 7.0 if bits == 4 else 127.0
        qmin = -8.0 if bits == 4 else -127.0
        clip = 0.88 if bits == 4 else 0.98
        s = (wg.abs().amax(dim=-1, keepdim=True) * (clip / qmax)).clamp_min(1e-8)
        wh = torch.round(wg / s).clamp(qmin, qmax) * s
    else:
        qmax = 15.0 if bits == 4 else 127.0
        qmin = 0.0 if bits == 4 else -128.0
        mn = wg.amin(dim=-1, keepdim=True)
        mx = wg.amax(dim=-1, keepdim=True)
        s = ((mx - mn) / (qmax - qmin)).clamp_min(1e-8)
        z = torch.round(qmin - mn / s).clamp(qmin, qmax)
        wh = (torch.round(wg / s + z).clamp(qmin, qmax) - z) * s
    return wh.reshape(n_out, n_g * gs)[:, :m]


__all__ = [
    "DWCSVDResult",
    "_solve_dtype",
    "_safe_cholesky",
    "dw_causal_svd",
    "_eval_e8_rtn_fast_vec",
    "_eval_scalar_rtn_fast_vec",
]
