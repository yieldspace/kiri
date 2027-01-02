"""KIRI-Trellis: Zero-Codebook Output-Axis Bitshift-Trellis (`Col-Trellis`) Vector Quantization.

Runs the Bitshift-Trellis perpendicular to the Hessian (along output rows N_out in
independent tiles of `tile_n = 256` rows) with exact 1-column Reverse-Cholesky OBQ
along the input axis K and zero-g_idx whole-group/intra-group ascending `act_order`.

Implements:
  - C++20 multithreaded loader (`kiri/kernels/cpu/kiri_cpu_trellis_kernels.cpp`)
  - Canonical frozen `TrellisVQSpec` and `TRELLIS_VQ_PRESETS` (default: L=12, V=2, ih4, tile_n=256)
  - Exact 0-byte procedural codebooks (`ih4` inline ALU default, `gauss_inv` Acklam Phi^{-1})
  - Output-axis tiled LSB-first bitstream packing / decoding + pure-Python parity reference
  - Exact physical byte accounting `trellis_vq_bytes(...)` matching `TrellisVQLinear.physical_bytes()`
  - Optional pre-FWHT Hessian-weighted CSR sparse outlier extraction (`sparse_outlier_frac`)
  - Post-Viterbi Hessian coordinate-descent group-scale refit + `uint8_row` / `f16` scale packing
  - Closed-form Asymmetric / Error-Absorbing OBQ target (`compute_asymmetric_target`)
  - Drop-in `TrellisVQLinear` module
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kiri.quant import _compute_weighted_row_err
from kiri.seed_vq import (
    _fwht_transform_gram,
    fwht_transform,
    pack_row_uint8_scales,
    unpack_row_uint8_scales,
)
from kiri.solvers import _safe_cholesky
from kiri_runtime.kernels import _build


# ---------------------------------------------------------------------------
# 1. C++20 Kernel Compilation & Binding
# ---------------------------------------------------------------------------

_CPP_TRELLIS_PATH = Path(__file__).resolve().parent / "kernels" / "cpu" / "kiri_cpu_trellis_kernels.cpp"

_TRELLIS_LOCK = threading.RLock()
_TRELLIS_LIB: Optional[ctypes.CDLL] = None
_TRELLIS_LIB_PATH: Optional[Path] = None
_TRELLIS_FAIL_MSG: Optional[str] = None

_LUT_CACHE: Dict[Tuple[int, int, int], torch.Tensor] = {}

_SUPPORTED_L = (10, 11, 12, 14)
_CODEBOOK_MODE_TO_ID = {"gauss_inv": 0, "ih4": 1}
_SCALE_MODE_TO_ID = {"f16": 0, "uint8_row": 1}


def _configure_trellis_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.kiri_cpu_trellis_build_lut.argtypes = [
        ctypes.c_int,     # L
        ctypes.c_int,     # mode
        ctypes.c_uint32,  # seed
        ctypes.c_void_p,  # out_lut
    ]
    lib.kiri_cpu_trellis_build_lut.restype = ctypes.c_int

    lib.kiri_cpu_trellis_col_obq_f64.argtypes = [
        ctypes.c_void_p,  # w_in
        ctypes.c_void_p,  # L_diag
        ctypes.c_void_p,  # K_mat
        ctypes.c_void_p,  # g_diag
        ctypes.c_void_p,  # col_perm
        ctypes.c_void_p,  # lut
        ctypes.c_int,     # n_out
        ctypes.c_int,     # K
        ctypes.c_int,     # L
        ctypes.c_int,     # k_bits
        ctypes.c_int,     # tile_n
        ctypes.c_int,     # group_size
        ctypes.c_double,  # rd_scale
        ctypes.c_void_p,  # out_scales
        ctypes.c_void_p,  # out_codes_packed
        ctypes.c_void_p,  # out_u
        ctypes.c_int,     # num_threads
    ]
    lib.kiri_cpu_trellis_col_obq_f64.restype = ctypes.c_int

    lib.kiri_cpu_trellis_col_decode_f32.argtypes = [
        ctypes.c_void_p,  # codes_packed
        ctypes.c_void_p,  # scales
        ctypes.c_void_p,  # scale_row
        ctypes.c_void_p,  # lut
        ctypes.c_int,     # n_out
        ctypes.c_int,     # K
        ctypes.c_int,     # L
        ctypes.c_int,     # k_bits
        ctypes.c_int,     # tile_n
        ctypes.c_int,     # group_size
        ctypes.c_int,     # scale_mode
        ctypes.c_void_p,  # out_w
        ctypes.c_int,     # num_threads
    ]
    lib.kiri_cpu_trellis_col_decode_f32.restype = ctypes.c_int
    return lib


def get_trellis_lib() -> ctypes.CDLL:
    global _TRELLIS_LIB, _TRELLIS_LIB_PATH, _TRELLIS_FAIL_MSG
    if _TRELLIS_LIB is not None:
        return _TRELLIS_LIB
    with _TRELLIS_LOCK:
        if _TRELLIS_LIB is not None:
            return _TRELLIS_LIB
        if _TRELLIS_FAIL_MSG is not None:
            raise RuntimeError(f"KIRI Trellis C++ kernel compilation previously failed: {_TRELLIS_FAIL_MSG}")
        # Prefer pre-built C++23 `libkiri_optimizer` (zero JIT compile overhead).
        try:
            from kiri.optimizer.native_engine import find_native_optimizer_lib

            opt_lib_path = find_native_optimizer_lib()
            if opt_lib_path is not None and opt_lib_path.is_file():
                cand = ctypes.CDLL(str(opt_lib_path))
                if hasattr(cand, "kiri_cpu_trellis_col_obq_f64") and hasattr(cand, "kiri_cpu_trellis_build_lut"):
                    _TRELLIS_LIB = _configure_trellis_lib(cand)
                    _TRELLIS_LIB_PATH = opt_lib_path
                    return _TRELLIS_LIB
        except Exception:
            pass
        if not _CPP_TRELLIS_PATH.is_file():
            _TRELLIS_FAIL_MSG = f"Trellis C++ source not found: {_CPP_TRELLIS_PATH}"
            raise RuntimeError(_TRELLIS_FAIL_MSG)
        cxx = _build.find_cxx()
        if cxx is None:
            _TRELLIS_FAIL_MSG = "No C++ compiler found in PATH"
            raise RuntimeError(_TRELLIS_FAIL_MSG)

        is_mac = platform.system() == "Darwin"
        ext = ".dylib" if is_mac else ".so"
        flags = ["-O3", "-std=c++20", "-fPIC", "-pthread"]
        if is_mac:
            flags.append("-dynamiclib")
        else:
            flags.append("-shared")
        arch = platform.machine().lower()
        if arch in ("x86_64", "amd64"):
            flags.append("-march=native")

        extra = [" ".join(flags), _build.compiler_id(cxx), arch]
        digest = _build.hash_files([_CPP_TRELLIS_PATH], extra)
        cache = Path.home() / ".cache" / "kiri_kernels"
        cache.mkdir(parents=True, exist_ok=True)
        so_path = cache / f"libkiri_cpu_trellis_{digest}{ext}"

        if not so_path.is_file():
            fd, tmp_name = tempfile.mkstemp(prefix=".kiri_cpu_trellis_", suffix=ext, dir=str(cache))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = [cxx, *flags, str(_CPP_TRELLIS_PATH), "-o", str(tmp_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    stderr_tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
                    _TRELLIS_FAIL_MSG = f"{cxx} failed (rc={proc.returncode}): {stderr_tail}"
                    raise RuntimeError(_TRELLIS_FAIL_MSG)
                os.replace(str(tmp_path), str(so_path))
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        lib = _configure_trellis_lib(ctypes.CDLL(str(so_path)))
        _TRELLIS_LIB = lib
        _TRELLIS_LIB_PATH = so_path
        return lib


# ---------------------------------------------------------------------------
# 2. Specification & Exact Physical Byte Accounting (Output-Axis Tiled Layout)
# ---------------------------------------------------------------------------

DEFAULT_TRELLIS_SEED = 0x5452454C  # "TREL"

_MODE_TO_KBITS: Dict[str, int] = {
    "1bit": 2,
    "1.5bit": 3,
    "2bit": 4,
    "2.5bit": 5,
    "3bit": 6,
}


@dataclass(frozen=True)
class TrellisVQSpec:
    mode: str = "2bit"
    L: int = 12
    V: int = 2
    k_bits: int = 4
    codebook_mode: str = "ih4"
    seed: int = DEFAULT_TRELLIS_SEED
    group_size: int = 64
    scale_quant: str = "uint8_row"
    use_fwht: bool = True
    fwht_block_size: int = 128
    fwht_seed: int = 0
    tile_n: int = 256
    act_order: bool = True
    sparse_outlier_frac: float = 0.0

    def __post_init__(self) -> None:
        if self.L not in _SUPPORTED_L:
            raise ValueError(f"Unsupported Trellis window L={self.L}; choose from {_SUPPORTED_L}")
        if self.V != 2:
            raise ValueError(f"Only V=2 is implemented in KIRI-Trellis, got V={self.V}")
        if self.k_bits < 2 or self.k_bits > 6 or self.k_bits >= self.L:
            raise ValueError(f"Invalid k_bits={self.k_bits} for L={self.L}")
        if self.codebook_mode not in _CODEBOOK_MODE_TO_ID:
            raise ValueError(f"Unknown codebook_mode={self.codebook_mode!r}; choose from {sorted(_CODEBOOK_MODE_TO_ID)}")
        if self.scale_quant not in _SCALE_MODE_TO_ID:
            raise ValueError(f"Unknown scale_quant={self.scale_quant!r}; choose from {sorted(_SCALE_MODE_TO_ID)}")
        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}")
        if self.tile_n <= 0:
            raise ValueError(f"tile_n must be positive, got {self.tile_n}")
        if self.sparse_outlier_frac < 0.0 or self.sparse_outlier_frac >= 0.5:
            raise ValueError(f"Invalid sparse_outlier_frac={self.sparse_outlier_frac}")

    @property
    def state_bits(self) -> int:
        return self.L - self.k_bits

    @property
    def nominal_bpw(self) -> float:
        return float(self.k_bits) / float(self.V)


def make_trellis_spec(
    mode: str,
    *,
    L: int = 12,
    codebook_mode: str = "ih4",
    seed: int = DEFAULT_TRELLIS_SEED,
    group_size: int = 64,
    scale_quant: str = "uint8_row",
    use_fwht: bool = True,
    fwht_block_size: int = 128,
    fwht_seed: int = 0,
    tile_n: int = 256,
    act_order: bool = True,
    sparse_outlier_frac: float = 0.0,
) -> TrellisVQSpec:
    canon = str(mode).strip().lower()
    if canon not in _MODE_TO_KBITS:
        raise ValueError(f"Unknown Trellis mode {mode!r}; choose from {sorted(_MODE_TO_KBITS)}")
    return TrellisVQSpec(
        mode=canon,
        L=L,
        V=2,
        k_bits=_MODE_TO_KBITS[canon],
        codebook_mode=codebook_mode,
        seed=seed,
        group_size=group_size,
        scale_quant=scale_quant,
        use_fwht=use_fwht,
        fwht_block_size=fwht_block_size,
        fwht_seed=fwht_seed,
        tile_n=tile_n,
        act_order=act_order,
        sparse_outlier_frac=sparse_outlier_frac,
    )


TRELLIS_VQ_PRESETS: Dict[str, TrellisVQSpec] = {
    m: make_trellis_spec(m) for m in _MODE_TO_KBITS
}


def trellis_tile_bytes(tile_rows: int, L: int, k_bits: int, V: int = 2) -> int:
    n_steps = (int(tile_rows) + int(V) - 1) // int(V)
    bits = (int(L) - int(k_bits)) + n_steps * int(k_bits)
    return (bits + 7) // 8


def trellis_code_bytes(n_out: int, in_features: int, L: int, k_bits: int, tile_n: int = 256, V: int = 2) -> int:
    n_full = int(n_out) // int(tile_n)
    rem = int(n_out) % int(tile_n)
    tb_full = trellis_tile_bytes(tile_n, L, k_bits, V)
    tb_last = trellis_tile_bytes(rem, L, k_bits, V) if rem > 0 else 0
    return (n_full * tb_full + tb_last) * int(in_features) + 4  # +4 zero tail pad for branchless u32 load


def trellis_n_groups(in_features: int, group_size: int) -> int:
    return (int(in_features) + int(group_size) - 1) // int(group_size)


def trellis_vq_bytes(
    n_out: int,
    in_features: int,
    spec: TrellisVQSpec,
    *,
    sparse_nnz: int = 0,
    has_bias: bool = False,
) -> int:
    """Exact physical buffer byte footprint matching `TrellisVQLinear.physical_bytes()`."""
    code_bytes = trellis_code_bytes(n_out, in_features, spec.L, spec.k_bits, spec.tile_n, spec.V)
    ng = trellis_n_groups(in_features, spec.group_size)
    if spec.scale_quant == "f16":
        scale_bytes = int(n_out) * ng * 2
    else:
        scale_bytes = int(n_out) * ng + int(n_out) * 2
    sp_bytes = 0
    if sparse_nnz > 0:
        sp_bytes = (int(n_out) + 1) * 4 + int(sparse_nnz) * 2 + int(sparse_nnz) * 2
    bias_bytes = int(n_out) * 4 if has_bias else 0
    return code_bytes + scale_bytes + sp_bytes + bias_bytes


# ---------------------------------------------------------------------------
# 3. Procedural 0-Byte Codebook (C++ + Pure-Python Parity Reference)
# ---------------------------------------------------------------------------

def _hash32_py(x: int, seed: int) -> int:
    mask = 0xFFFFFFFF
    h = (((x ^ ((seed * 0x9E3779B9) & mask)) * 0x9E3779B1) + 0x85EBCA6B) & mask
    h = ((h ^ (h >> 16)) * 0x7FEB352D) & mask
    h = ((h ^ (h >> 15)) * 0x846CA68B) & mask
    return (h ^ (h >> 16)) & mask


def _norm_ppf_acklam_py(p: float) -> float:
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    p_low = 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q) + 1.0)
    if p <= 1.0 - p_low:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (
            ((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
        ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q) + 1.0)


def build_trellis_lut_py(L: int, codebook_mode: str = "ih4", seed: int = DEFAULT_TRELLIS_SEED) -> torch.Tensor:
    """Pure-Python reference builder for parity checks against C++ `kiri_cpu_trellis_build_lut`."""
    count = 1 << int(L)
    seed_u = int(seed) & 0xFFFFFFFF
    out = np.empty((count, 2), dtype=np.float32)
    if codebook_mode == "gauss_inv":
        inv = 1.0 / 4294967296.0
        seed1 = seed_u ^ 0xA5A55A5A
        for w in range(count):
            u0 = (_hash32_py(w, seed_u) + 0.5) * inv
            u1 = (_hash32_py(w, seed1) + 0.5) * inv
            out[w, 0] = np.float32(_norm_ppf_acklam_py(u0))
            out[w, 1] = np.float32(_norm_ppf_acklam_py(u1))
    elif codebook_mode == "ih4":
        ih_scale = 1.0 / math.sqrt(85.0)
        for w in range(count):
            h = _hash32_py(w, seed_u)
            s0 = ((h >> 0) & 0xF) + ((h >> 4) & 0xF) + ((h >> 8) & 0xF) + ((h >> 12) & 0xF)
            s1 = ((h >> 16) & 0xF) + ((h >> 20) & 0xF) + ((h >> 24) & 0xF) + ((h >> 28) & 0xF)
            out[w, 0] = np.float32((s0 - 30.0) * ih_scale)
            out[w, 1] = np.float32((s1 - 30.0) * ih_scale)
    else:
        raise ValueError(f"Unknown codebook_mode={codebook_mode!r}")
    return torch.from_numpy(out)


def get_trellis_lut(L: int, codebook_mode: str = "ih4", seed: int = DEFAULT_TRELLIS_SEED) -> torch.Tensor:
    mode_id = _CODEBOOK_MODE_TO_ID[codebook_mode]
    key = (int(L), mode_id, int(seed) & 0xFFFFFFFF)
    lut = _LUT_CACHE.get(key)
    if lut is not None:
        return lut
    lib = get_trellis_lib()
    out = torch.empty((1 << int(L), 2), dtype=torch.float32, device="cpu")
    rc = lib.kiri_cpu_trellis_build_lut(
        int(L), mode_id, ctypes.c_uint32(key[2]), ctypes.c_void_p(out.data_ptr())
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_trellis_build_lut failed with rc={rc}")
    _LUT_CACHE[key] = out
    return out


# ---------------------------------------------------------------------------
# 4. Output-Axis Tiled Bitstream Packing & Decoding
# ---------------------------------------------------------------------------

def pack_trellis_col_tiles_py(
    tile_init_states: List[torch.Tensor],
    tile_b_steps: List[torch.Tensor],
    n_out: int,
    in_features: int,
    L: int,
    k_bits: int,
    tile_n: int = 256,
) -> torch.Tensor:
    """Reference packer for output-axis tiled layout (used in parity tests)."""
    n_full = n_out // tile_n
    rem = n_out % tile_n
    n_tiles = n_full + (1 if rem > 0 else 0)
    tb_full = trellis_tile_bytes(tile_n, L, k_bits, 2)
    tb_last = trellis_tile_bytes(rem, L, k_bits, 2) if rem > 0 else 0
    state_bits = L - k_bits
    total = (n_full * tb_full + tb_last) * in_features + 4
    out = np.zeros(total, dtype=np.uint8)
    full_region = n_full * in_features * tb_full
    for p in range(n_tiles):
        r0 = p * tile_n
        tr = min(n_out, r0 + tile_n) - r0
        steps = (tr + 1) // 2
        tb = tb_full if p < n_full else tb_last
        base_p = (p * in_features * tb_full) if p < n_full else full_region
        s0 = tile_init_states[p].detach().cpu().numpy().astype(np.uint64)
        bs = tile_b_steps[p].detach().cpu().numpy().astype(np.uint64)  # [in_features, steps]
        for k in range(in_features):
            dst = out[base_p + k * tb : base_p + (k + 1) * tb]
            for i in range(state_bits):
                dst[i >> 3] |= np.uint8(((s0[k] >> i) & 1) << (i & 7))
            for t in range(steps):
                bp = state_bits + t * k_bits
                val = bs[k, t]
                for i in range(k_bits):
                    pos = bp + i
                    dst[pos >> 3] |= np.uint8(((val >> i) & 1) << (pos & 7))
    return torch.from_numpy(out)


def decode_trellis_packed_py(
    codes_packed: torch.Tensor,
    scales: torch.Tensor,
    scale_row: Optional[torch.Tensor],
    lut: torch.Tensor,
    n_out: int,
    in_features: int,
    L: int,
    k_bits: int,
    group_size: int,
    scale_quant: str = "uint8_row",
    tile_n: int = 256,
) -> torch.Tensor:
    """Pure-Python reference output-axis tiled decoder for parity verification."""
    n_full = n_out // tile_n
    rem = n_out % tile_n
    n_tiles = n_full + (1 if rem > 0 else 0)
    tb_full = trellis_tile_bytes(tile_n, L, k_bits, 2)
    tb_last = trellis_tile_bytes(rem, L, k_bits, 2) if rem > 0 else 0
    full_region = n_full * in_features * tb_full
    w_mask = (1 << int(L)) - 1
    buf = codes_packed.detach().cpu().numpy().reshape(-1)
    lut_np = lut.detach().cpu().numpy()
    if scale_quant == "uint8_row":
        assert scale_row is not None
        sc_eff = unpack_row_uint8_scales(scale_row.cpu(), scales.cpu()).float().numpy()
    else:
        sc_eff = scales.detach().cpu().float().numpy()

    out = np.empty((n_out, in_features), dtype=np.float32)
    for p in range(n_tiles):
        r0 = p * tile_n
        tr = min(n_out, r0 + tile_n) - r0
        steps = (tr + 1) // 2
        tb = tb_full if p < n_full else tb_last
        base_p = (p * in_features * tb_full) if p < n_full else full_region
        for k in range(in_features):
            gi = k // group_size
            pos0 = base_p + k * tb
            for t in range(steps):
                bit_pos = t * k_bits
                bp = pos0 + (bit_pos >> 3)
                word = int.from_bytes(buf[bp : bp + 4].tobytes(), "little")
                w = (word >> (bit_pos & 7)) & w_mask
                i0 = 2 * t
                out[r0 + i0, k] = sc_eff[r0 + i0, gi] * lut_np[w, 0]
                i1 = i0 + 1
                if i1 < tr:
                    out[r0 + i1, k] = sc_eff[r0 + i1, gi] * lut_np[w, 1]
    return torch.from_numpy(out)


def decode_trellis_packed_cpp(
    codes_packed: torch.Tensor,
    scales: torch.Tensor,
    scale_row: Optional[torch.Tensor],
    lut: torch.Tensor,
    n_out: int,
    in_features: int,
    L: int,
    k_bits: int,
    group_size: int,
    scale_quant: str = "uint8_row",
    tile_n: int = 256,
    num_threads: int = 0,
) -> torch.Tensor:
    lib = get_trellis_lib()
    need = trellis_code_bytes(n_out, in_features, L, k_bits, tile_n, 2)
    codes_c = codes_packed.detach().cpu().contiguous()
    if codes_c.numel() < need:
        padded = torch.zeros(need, dtype=torch.uint8)
        padded[: codes_c.numel()] = codes_c.reshape(-1)
        codes_c = padded
    scales_c = scales.detach().cpu().contiguous()
    sr_ptr = 0
    if scale_quant == "uint8_row":
        if scale_row is None:
            raise ValueError("scale_row is required for scale_quant='uint8_row'")
        sr_c = scale_row.detach().cpu().to(torch.float16).contiguous()
        sr_ptr = sr_c.data_ptr()
    lut_c = lut.detach().cpu().to(torch.float32).contiguous()
    out = torch.empty((n_out, in_features), dtype=torch.float32, device="cpu")
    rc = lib.kiri_cpu_trellis_col_decode_f32(
        ctypes.c_void_p(codes_c.data_ptr()),
        ctypes.c_void_p(scales_c.data_ptr()),
        ctypes.c_void_p(sr_ptr),
        ctypes.c_void_p(lut_c.data_ptr()),
        int(n_out),
        int(in_features),
        int(L),
        int(k_bits),
        int(tile_n),
        int(group_size),
        _SCALE_MODE_TO_ID[scale_quant],
        ctypes.c_void_p(out.data_ptr()),
        int(num_threads),
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_trellis_col_decode_f32 failed with rc={rc}")
    return out


# ---------------------------------------------------------------------------
# 5. Sparse Outlier Extraction (CSR, Pre-FWHT Super-Weight Protection)
# ---------------------------------------------------------------------------

def extract_sparse_outliers(
    weight: torch.Tensor,
    frac: float,
    g_diag: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract global top-k Hessian-weighted scalar outliers into CSR (`int32`, `uint16`, `fp16`).

    Subtracts the FP16-rounded sparse values from `weight` BEFORE FWHT so encoder & decoder match.
    """
    n_out, in_features = weight.shape
    if frac <= 0.0:
        return weight, None, None, None
    if in_features > 65535:
        raise ValueError(f"CSR uint16 column index supports in_features <= 65535, got {in_features}")
    k = max(1, int(round(float(frac) * n_out * in_features)))
    k = min(k, n_out * in_features)

    w_abs2 = weight.detach().to(torch.float64).square()
    if g_diag is not None:
        score = w_abs2 * g_diag.detach().to(device=weight.device, dtype=torch.float64).clamp_min(1e-12).unsqueeze(0)
    else:
        score = w_abs2

    flat_idx = torch.topk(score.reshape(-1), k, sorted=False).indices
    rows = torch.div(flat_idx, in_features, rounding_mode="floor")
    cols = flat_idx - rows * in_features

    sort_key = rows * in_features + cols
    order = torch.argsort(sort_key)
    rows = rows[order]
    cols = cols[order]

    fp16_max = float(torch.finfo(torch.float16).max)
    vals_f16 = weight[rows, cols].detach().to(torch.float32).clamp(-fp16_max, fp16_max).to(torch.float16)

    w_res = weight.clone()
    w_res[rows, cols] = w_res[rows, cols] - vals_f16.to(w_res.dtype)

    counts = torch.bincount(rows.cpu(), minlength=n_out).to(torch.int32)
    row_ptr = torch.zeros(n_out + 1, dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(counts, dim=0)
    col_u16 = cols.cpu().to(torch.uint16).contiguous()
    vals_cpu = vals_f16.cpu().contiguous()
    return w_res, row_ptr, col_u16, vals_cpu


def apply_sparse_csr_to_dense(
    w_dense: torch.Tensor,
    sp_row_ptr: Optional[torch.Tensor],
    sp_col_idx: Optional[torch.Tensor],
    sp_vals: Optional[torch.Tensor],
) -> torch.Tensor:
    if sp_row_ptr is None or sp_col_idx is None or sp_vals is None or sp_vals.numel() == 0:
        return w_dense
    out = w_dense.clone()
    n_out = out.shape[0]
    rp = sp_row_ptr.detach().cpu().to(torch.int64)
    rows = torch.repeat_interleave(
        torch.arange(n_out, dtype=torch.int64),
        rp[1:] - rp[:-1],
    ).to(out.device)
    cols = sp_col_idx.to(device=out.device, dtype=torch.int64)
    vals = sp_vals.to(device=out.device, dtype=out.dtype)
    out[rows, cols] = out[rows, cols] + vals
    return out


# ---------------------------------------------------------------------------
# 6. Rate-Distortion Scale Init, Refit, & Asymmetric OBQ Target
# ---------------------------------------------------------------------------

def _rd_scale_factor(k_bits: int, V: int = 2) -> float:
    R = float(k_bits) / float(V)
    return math.sqrt(max(1e-6, 1.0 - (2.0 ** (-2.0 * R))))


def _refit_trellis_group_scales_hessian(
    w_space: torch.Tensor,
    u_mat: torch.Tensor,
    scales_init: torch.Tensor,
    spec: TrellisVQSpec,
    g_eval: Optional[torch.Tensor],
    n_sweeps: int = 2,
) -> torch.Tensor:
    """Coordinate-descent closed-form scale refit under `g_eval` (or identity if None)."""
    if n_sweeps <= 0:
        return scales_init
    dev = w_space.device
    dt = w_space.dtype
    n_out, m = w_space.shape
    gs = spec.group_size
    n_g = trellis_n_groups(m, gs)
    u = u_mat.to(device=dev, dtype=dt)
    scales = scales_init.to(device=dev, dtype=dt).clone()

    if g_eval is None:
        u_f = u.float()
        w_f = w_space.float()
        sc_f = scales.float()
        for gi in range(n_g):
            c0 = gi * gs
            c1 = min(m, c0 + gs)
            ug = u_f[:, c0:c1]
            wg = w_f[:, c0:c1]
            denom = ug.square().sum(dim=1)
            numer = (wg * ug).sum(dim=1)
            valid = denom > 1e-24
            sc_f[:, gi] = torch.where(valid, (numer / denom.clamp_min(1e-24)).clamp_min(1e-8), sc_f[:, gi])
        return sc_f.to(dt)

    # Scales are quantized to FP16 / uint8_row immediately after refit, so FP32 BLAS SGEMM
    # gives identical quantized scales at 3x speed on CPU and ~100x on CUDA GPUs.
    u_f = u.float()
    w_f = w_space.float()
    sc_f = scales.float()
    g_mat = g_eval.to(device=dev, dtype=torch.float32)
    g_mat = 0.5 * (g_mat + g_mat.T)
    col_g = torch.arange(m, device=dev) // gs
    w_hat = u_f * sc_f[:, col_g]
    w_g = w_f @ g_mat
    wh_g = w_hat @ g_mat

    for _ in range(int(n_sweeps)):
        for gi in range(n_g):
            c0 = gi * gs
            c1 = min(m, c0 + gs)
            ug = u_f[:, c0:c1]
            ug_g = ug @ g_mat[c0:c1, c0:c1]
            denom = (ug_g * ug).sum(dim=1)
            cur_s = sc_f[:, gi]
            res_dot = ((w_g[:, c0:c1] - wh_g[:, c0:c1]) * ug).sum(dim=1)
            numer = cur_s * denom + res_dot
            valid = denom > 1e-24
            new_s = torch.where(valid, (numer / denom.clamp_min(1e-24)).clamp_min(1e-8), cur_s)
            delta = new_s - cur_s
            wh_g = wh_g + (ug * delta.unsqueeze(1)) @ g_mat[c0:c1, :]
            sc_f[:, gi] = new_s
    return sc_f.to(dt)


def compute_asymmetric_target(
    weight: torch.Tensor,
    gram_hat: torch.Tensor,
    gram_cross: torch.Tensor,
    *,
    damp_rel: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form Asymmetric / Error-Absorbing OBQ target (GPTAQ / Qronos style).

    Minimizes `||X_hat W_hat^T - X W^T||_F^2 + lambda ||W_hat - W||_F^2`:
        G_hat_reg = 0.5*(G_hat + G_hat^T) + lambda * I
        W_star    = W + W @ ((C - G_hat) @ G_hat_reg^{-1})
    where `G_hat = X_hat^T X_hat`, `C = X^T X_hat`, and `lambda = damp_rel * mean(diag(G_hat))`.
    """
    dev = weight.device
    w_d = weight.detach().to(device=dev, dtype=torch.float64)
    g_h = gram_hat.detach().to(device=dev, dtype=torch.float64)
    g_h = 0.5 * (g_h + g_h.T)
    c_mat = gram_cross.detach().to(device=dev, dtype=torch.float64)
    K = g_h.shape[0]
    mean_diag = max(float(torch.diagonal(g_h).clamp_min(0.0).mean().item()), 1e-12)
    lam = max(float(damp_rel) * mean_diag, 1e-10)
    g_reg = g_h + lam * torch.eye(K, dtype=torch.float64, device=dev)
    delta_t = torch.linalg.solve(g_reg, (c_mat - g_h).T)
    w_star = w_d + w_d @ delta_t.T
    L_hat = _safe_cholesky(g_reg, base_rel=1e-10)
    return w_star.to(dtype=weight.dtype), L_hat


def _build_col_act_order_perm(g_diag: torch.Tensor, K: int, group_size: int) -> List[int]:
    """Whole-group + intra-group ascending `act_order` keeping any partial tail group last."""
    gd = g_diag.detach().cpu().tolist()
    n_full_g = K // group_size
    grp_order = sorted(
        range(n_full_g),
        key=lambda gi: max(gd[gi * group_size : (gi + 1) * group_size]),
    )
    perm: List[int] = []
    for gi in grp_order:
        cols = list(range(gi * group_size, (gi + 1) * group_size))
        cols.sort(key=lambda c: gd[c])
        perm.extend(cols)
    tail_start = n_full_g * group_size
    if tail_start < K:
        tail_cols = list(range(tail_start, K))
        tail_cols.sort(key=lambda c: gd[c])
        perm.extend(tail_cols)
    return perm


# ---------------------------------------------------------------------------
# 7. Output-Axis Col-Trellis OBQ Encoder
# ---------------------------------------------------------------------------

@dataclass
class TrellisEncodeResult:
    weight_hat: torch.Tensor
    codes_packed: torch.Tensor
    scales: torch.Tensor
    scale_row: Optional[torch.Tensor]
    sp_row_ptr: Optional[torch.Tensor]
    sp_col_idx: Optional[torch.Tensor]
    sp_vals: Optional[torch.Tensor]
    data_distortion: float
    fallback_rows: int
    sparse_nnz: int
    u_raw: torch.Tensor


def _finalize_scales_and_decode(
    w_space: torch.Tensor,
    u_full: torch.Tensor,
    scales_raw: torch.Tensor,
    spec: TrellisVQSpec,
    g_raw_space: Optional[torch.Tensor],
    scale_refit_sweeps: int,
    *,
    need_w_hat: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
    dt = w_space.dtype
    _, m = w_space.shape
    scales = _refit_trellis_group_scales_hessian(
        w_space, u_full, scales_raw, spec, g_raw_space, n_sweeps=scale_refit_sweeps
    )
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_min = float(torch.finfo(torch.float16).tiny)
    scales_f16 = scales.float().clamp(fp16_min, fp16_max).to(torch.float16)
    scale_row_out: Optional[torch.Tensor] = None
    if spec.scale_quant == "uint8_row":
        scale_row_out, scales_final = pack_row_uint8_scales(scales_f16)
        if not need_w_hat:
            return None, scales_final, scale_row_out
        scales_eff = unpack_row_uint8_scales(scale_row_out, scales_final).to(dt)
    else:
        scales_final = scales_f16.contiguous()
        if not need_w_hat:
            return None, scales_final, None
        scales_eff = scales_final.to(dt)

    col_g = torch.arange(m, device=w_space.device) // spec.group_size
    w_hat_space = u_full.to(dt) * scales_eff[:, col_g]
    return w_hat_space, scales_final, scale_row_out


def _can_use_cuda_trellis(dev: torch.device, spec: TrellisVQSpec) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if spec.L < 10 or spec.L > 12 or spec.tile_n > 256 or (spec.L - spec.k_bits) > 10:
        return False
    try:
        from kiri.kernels import cuda_trellis_nvrtc
        if cuda_trellis_nvrtc.is_available():
            return True
    except Exception:
        pass
    try:
        from kiri.kernels import cuda_backend
        return bool(cuda_backend.is_available())
    except Exception:
        return False


def encode_trellis_vq_obq(
    weight: torch.Tensor,
    spec: TrellisVQSpec,
    *,
    L_gram: Optional[torch.Tensor] = None,
    gram_raw: Optional[torch.Tensor] = None,
    scale_refit_sweeps: int = 2,
    num_threads: int = 0,
    rtn_guard: bool = False,
    compute_weight_hat: bool = True,
) -> TrellisEncodeResult:
    """Encode a 2D weight matrix `[n_out, K]` with Output-Axis Col-Trellis + 1-col OBQ.

    Automatically dispatches to the fused CUDA shared-memory Viterbi + coalesced FP64 OBQ
    kernel (`kiri_cuda_trellis_col_obq_f64`) when `weight` is on CUDA (`L <= 12, tile_n <= 256`),
    and falls back to the NEON/AVX2 SIMD C++20 kernel on CPU.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
    n_out, m = weight.shape
    dev = weight.device
    dt = torch.float64
    use_cuda = _can_use_cuda_trellis(dev, spec)
    work_dev = dev if use_cuda else torch.device("cpu")

    lut_t = get_trellis_lut(spec.L, spec.codebook_mode, spec.seed)

    w_full_orig = weight.detach().to(device=work_dev, dtype=dt)
    g_raw_orig = (
        0.5 * (gram_raw.detach().to(device=work_dev, dtype=dt) + gram_raw.detach().to(device=work_dev, dtype=dt).T)
        if gram_raw is not None
        else None
    )
    g_diag_orig = (
        torch.diagonal(g_raw_orig).clamp_min(0.0)
        if g_raw_orig is not None
        else (
            torch.diagonal(L_gram.detach().to(device=work_dev, dtype=dt) @ L_gram.detach().to(device=work_dev, dtype=dt).T).clamp_min(0.0)
            if L_gram is not None
            else None
        )
    )

    # 1. Optional pre-FWHT Hessian-weighted sparse outlier extraction
    w_res_orig, sp_row_ptr, sp_col_idx, sp_vals = extract_sparse_outliers(
        w_full_orig, spec.sparse_outlier_frac, g_diag=g_diag_orig
    )
    sparse_nnz = int(sp_vals.numel()) if sp_vals is not None else 0

    # 2. Optional deterministic sign-FWHT pre-Gaussianization (stays on work_dev!)
    if spec.use_fwht:
        w_space = fwht_transform(w_res_orig, seed=spec.fwht_seed, inverse=False, block_size=spec.fwht_block_size)
        if L_gram is not None:
            l_in = L_gram.detach().to(device=work_dev, dtype=dt)
            g_reg_space: Optional[torch.Tensor] = _fwht_transform_gram(
                l_in @ l_in.T, seed=spec.fwht_seed, block_size=spec.fwht_block_size
            )
        else:
            g_reg_space = None
        g_raw_space = (
            _fwht_transform_gram(g_raw_orig, seed=spec.fwht_seed, block_size=spec.fwht_block_size)
            if g_raw_orig is not None
            else None
        )
    else:
        w_space = w_res_orig
        if L_gram is not None:
            l_in = L_gram.detach().to(device=work_dev, dtype=dt)
            g_reg_space = l_in @ l_in.T
        else:
            g_reg_space = None
        g_raw_space = g_raw_orig

    rd_scale = _rd_scale_factor(spec.k_bits, spec.V)
    n_g = trellis_n_groups(m, spec.group_size)
    code_bytes = trellis_code_bytes(n_out, m, spec.L, spec.k_bits, spec.tile_n, spec.V)

    def _run_encoder(use_obq: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_cuda:
            from kiri.kernels.cuda_backend import trellis_col_obq_cuda

            if use_obq and g_reg_space is not None:
                g_eval_d = torch.diagonal(g_raw_space if g_raw_space is not None else g_reg_space).clamp_min(0.0)
                if spec.act_order and m > 1:
                    col_perm_list = _build_col_act_order_perm(g_eval_d, m, spec.group_size)
                    perm_t = torch.tensor(col_perm_list, dtype=torch.long, device=work_dev)
                    w_in_t = w_space[:, perm_t].contiguous()
                    g_perm = g_reg_space[perm_t][:, perm_t]
                    g_diag_t = g_eval_d[perm_t].contiguous()
                    col_perm_t: Optional[torch.Tensor] = perm_t.to(torch.int32)
                else:
                    w_in_t = w_space.contiguous()
                    g_perm = g_reg_space
                    g_diag_t = g_eval_d.contiguous()
                    col_perm_t = None
                L_work = _safe_cholesky(g_perm, base_rel=1e-10)
                L_diag_t: Optional[torch.Tensor] = torch.diagonal(L_work).contiguous()
                K_mat_t: Optional[torch.Tensor] = torch.linalg.solve_triangular(
                    L_work, torch.eye(m, dtype=dt, device=work_dev), upper=False
                ).contiguous()
            else:
                w_in_t = w_space.contiguous()
                L_diag_t = None
                K_mat_t = None
                col_perm_t = None
                g_diag_t = (
                    torch.diagonal(g_raw_space).clamp_min(0.0).contiguous()
                    if g_raw_space is not None
                    else None
                )
            return trellis_col_obq_cuda(
                w_in_t, L_diag_t, K_mat_t, g_diag_t, col_perm_t, lut_t,
                spec.L, spec.k_bits, spec.tile_n, spec.group_size,
                rd_scale, code_bytes, n_g,
            )

        lib = get_trellis_lib()
        lut_np = np.ascontiguousarray(lut_t.numpy(), dtype=np.float32)
        out_codes = np.zeros(code_bytes, dtype=np.uint8)
        out_scales = np.empty((n_out, n_g), dtype=np.float64)
        out_u = np.empty((n_out, m), dtype=np.float64)

        if use_obq and g_reg_space is not None:
            g_eval_d = torch.diagonal(g_raw_space if g_raw_space is not None else g_reg_space).clamp_min(0.0)
            if spec.act_order and m > 1:
                col_perm_list = _build_col_act_order_perm(g_eval_d, m, spec.group_size)
                perm_t = torch.tensor(col_perm_list, dtype=torch.long)
                w_in_np = np.ascontiguousarray(w_space[:, perm_t].numpy(), dtype=np.float64)
                g_perm = g_reg_space[perm_t][:, perm_t]
                g_diag_np = np.ascontiguousarray(g_eval_d[perm_t].numpy(), dtype=np.float64)
                col_perm_np = np.ascontiguousarray(col_perm_list, dtype=np.int32)
                perm_ptr = col_perm_np.ctypes.data
            else:
                w_in_np = np.ascontiguousarray(w_space.numpy(), dtype=np.float64)
                g_perm = g_reg_space
                g_diag_np = np.ascontiguousarray(g_eval_d.numpy(), dtype=np.float64)
                perm_ptr = 0
            L_work = _safe_cholesky(g_perm, base_rel=1e-10)
            L_diag_np = np.ascontiguousarray(torch.diagonal(L_work).numpy(), dtype=np.float64)
            K_mat = torch.linalg.solve_triangular(L_work, torch.eye(m, dtype=dt), upper=False)
            K_np = np.ascontiguousarray(K_mat.numpy(), dtype=np.float64)
            l_ptr = L_diag_np.ctypes.data
            k_ptr = K_np.ctypes.data
            gd_ptr = g_diag_np.ctypes.data
        else:
            w_in_np = np.ascontiguousarray(w_space.numpy(), dtype=np.float64)
            l_ptr = 0
            k_ptr = 0
            perm_ptr = 0
            if g_raw_space is not None:
                g_diag_np = np.ascontiguousarray(torch.diagonal(g_raw_space).clamp_min(0.0).numpy(), dtype=np.float64)
                gd_ptr = g_diag_np.ctypes.data
            else:
                gd_ptr = 0

        rc = lib.kiri_cpu_trellis_col_obq_f64(
            ctypes.c_void_p(w_in_np.ctypes.data),
            ctypes.c_void_p(l_ptr),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(gd_ptr),
            ctypes.c_void_p(perm_ptr),
            ctypes.c_void_p(lut_np.ctypes.data),
            int(n_out),
            int(m),
            int(spec.L),
            int(spec.k_bits),
            int(spec.tile_n),
            int(spec.group_size),
            float(rd_scale),
            ctypes.c_void_p(out_scales.ctypes.data),
            ctypes.c_void_p(out_codes.ctypes.data),
            ctypes.c_void_p(out_u.ctypes.data),
            int(num_threads),
        )
        if rc != 0:
            raise RuntimeError(f"kiri_cpu_trellis_col_obq_f64 failed with rc={rc}")
        return torch.from_numpy(out_codes), torch.from_numpy(out_scales), torch.from_numpy(out_u)

    use_obq = g_reg_space is not None
    need_hat = bool(compute_weight_hat or (use_obq and rtn_guard))
    codes_packed, sc_init_t, u_t = _run_encoder(use_obq)
    w_hat_sp, sc_fin, sc_row = _finalize_scales_and_decode(
        w_space, u_t, sc_init_t, spec, g_raw_space, scale_refit_sweeps, need_w_hat=need_hat
    )
    fallback_rows = 0

    if use_obq and rtn_guard:
        assert w_hat_sp is not None
        g_eval = g_raw_space if g_raw_space is not None else g_reg_space
        assert g_eval is not None
        err_obq = float(_compute_weighted_row_err(w_hat_sp - w_space, g_eval, None).sum().item())
        codes_rtn_t, sc_rtn_init, u_rtn_t = _run_encoder(False)
        w_hat_rtn, sc_rtn_fin, sc_rtn_row = _finalize_scales_and_decode(
            w_space, u_rtn_t, sc_rtn_init, spec, g_raw_space, scale_refit_sweeps, need_w_hat=True
        )
        assert w_hat_rtn is not None
        err_rtn = float(_compute_weighted_row_err(w_hat_rtn - w_space, g_eval, None).sum().item())
        if err_rtn < err_obq:
            codes_packed, u_t = codes_rtn_t, u_rtn_t
            w_hat_sp, sc_fin, sc_row = w_hat_rtn, sc_rtn_fin, sc_rtn_row
            fallback_rows = n_out

    if compute_weight_hat:
        assert w_hat_sp is not None
        w_hat_out = (
            fwht_transform(w_hat_sp, seed=spec.fwht_seed, inverse=True, block_size=spec.fwht_block_size)
            if spec.use_fwht
            else w_hat_sp
        )
        w_hat_out = apply_sparse_csr_to_dense(w_hat_out, sp_row_ptr, sp_col_idx, sp_vals)
        g_eval_orig = g_raw_orig if g_raw_orig is not None else (
            L_gram.detach().to(device=work_dev, dtype=dt) @ L_gram.detach().to(device=work_dev, dtype=dt).T
            if L_gram is not None else None
        )
        if g_eval_orig is not None:
            d_val = 0.5 * float(_compute_weighted_row_err(w_hat_out - w_full_orig, g_eval_orig, None).sum().item())
        else:
            d_val = 0.5 * float((w_hat_out - w_full_orig).square().sum().item())
        w_hat_ret = w_hat_out.to(device=dev, dtype=weight.dtype)
    else:
        d_val = 0.0
        w_hat_ret = torch.empty(0, device=dev, dtype=weight.dtype)

    return TrellisEncodeResult(
        weight_hat=w_hat_ret,
        codes_packed=codes_packed.to(device=dev),
        scales=sc_fin.to(device=dev),
        scale_row=sc_row.to(device=dev) if sc_row is not None else None,
        sp_row_ptr=sp_row_ptr.to(device=dev) if sp_row_ptr is not None else None,
        sp_col_idx=sp_col_idx.to(device=dev) if sp_col_idx is not None else None,
        sp_vals=sp_vals.to(device=dev) if sp_vals is not None else None,
        data_distortion=d_val,
        fallback_rows=fallback_rows,
        sparse_nnz=sparse_nnz,
        u_raw=u_t,
    )


# ---------------------------------------------------------------------------
# 8. Drop-in TrellisVQLinear Module
# ---------------------------------------------------------------------------

class TrellisVQLinear(nn.Module):
    """Drop-in quantized linear layer backed by Output-Axis KIRI-Trellis + optional CSR outliers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        spec: TrellisVQSpec,
        codes_packed: torch.Tensor,
        scales: torch.Tensor,
        scale_row: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        sp_row_ptr: Optional[torch.Tensor] = None,
        sp_col_idx: Optional[torch.Tensor] = None,
        sp_vals: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.spec = spec
        self.register_buffer("codes_packed", codes_packed.detach().cpu().to(torch.uint8).contiguous())
        self.register_buffer("scales", scales.detach().cpu().contiguous())
        if scale_row is not None:
            self.register_buffer("scale_row", scale_row.detach().cpu().to(torch.float16).contiguous())
        else:
            self.register_buffer("scale_row", None)
        if bias is not None:
            self.register_buffer("bias", bias.detach().cpu().to(torch.float32).contiguous())
        else:
            self.register_buffer("bias", None)
        if sp_vals is not None and sp_vals.numel() > 0:
            assert sp_row_ptr is not None and sp_col_idx is not None
            self.register_buffer("sp_row_ptr", sp_row_ptr.detach().cpu().to(torch.int32).contiguous())
            self.register_buffer("sp_col_idx", sp_col_idx.detach().cpu().to(torch.uint16).contiguous())
            self.register_buffer("sp_vals", sp_vals.detach().cpu().to(torch.float16).contiguous())
        else:
            self.register_buffer("sp_row_ptr", None)
            self.register_buffer("sp_col_idx", None)
            self.register_buffer("sp_vals", None)
        self._cached_weight: Optional[torch.Tensor] = None
        self._polish_u: Optional[torch.Tensor] = None
        self._polish_sp_dense: Optional[torch.Tensor] = None
        self._polish_col_g: Optional[torch.Tensor] = None

    def decode_unit_trellis(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Decode the raw unit-scale trellis matrix `u_space [out_features, in_features]`."""
        lut = get_trellis_lut(self.spec.L, self.spec.codebook_mode, self.spec.seed)
        ng = trellis_n_groups(self.in_features, self.spec.group_size)
        ones = torch.ones((self.out_features, ng), dtype=torch.float16, device="cpu")
        u = decode_trellis_packed_cpp(
            self.codes_packed,
            ones,
            None,
            lut,
            self.out_features,
            self.in_features,
            self.spec.L,
            self.spec.k_bits,
            self.spec.group_size,
            "f16",
            tile_n=self.spec.tile_n,
        )
        return u.to(dtype=dtype) if u.dtype != dtype else u

    def _effective_scales_f32(self) -> torch.Tensor:
        if self.spec.scale_quant == "uint8_row":
            assert self.scale_row is not None
            return unpack_row_uint8_scales(self.scale_row.cpu(), self.scales.cpu()).float()
        return self.scales.detach().cpu().float()

    def enter_coeff_polish_mode(self) -> None:
        """Enable zero-jump frozen-code group-scale polish via `self._polish_scales`."""
        self.clear_cache()
        dev = self.scales.device
        self._polish_u = self.decode_unit_trellis(dtype=torch.float32).to(device=dev)
        self._polish_col_g = (torch.arange(self.in_features, device=dev) // self.spec.group_size).long()
        if self.sp_vals is not None and self.sp_vals.numel() > 0:
            zeros = torch.zeros((self.out_features, self.in_features), dtype=torch.float32, device=dev)
            self._polish_sp_dense = apply_sparse_csr_to_dense(
                zeros, self.sp_row_ptr, self.sp_col_idx, self.sp_vals
            )
        else:
            self._polish_sp_dense = None
        sc_init = self._effective_scales_f32().to(device=dev, dtype=torch.float32).clone()
        self._polish_scales = nn.Parameter(sc_init)

    def exit_coeff_polish_mode(self) -> None:
        """Re-pack `self._polish_scales` back into physical `scales` (+ `scale_row`) buffers."""
        sc_param = getattr(self, "_polish_scales", None)
        if isinstance(sc_param, nn.Parameter):
            fp16_max = float(torch.finfo(torch.float16).max)
            fp16_min = float(torch.finfo(torch.float16).tiny)
            sc_f16 = sc_param.detach().cpu().float().clamp(fp16_min, fp16_max).to(torch.float16)
            if self.spec.scale_quant == "uint8_row":
                sr_new, sc_new = pack_row_uint8_scales(sc_f16)
                self.scales.data.copy_(sc_new.to(device=self.scales.device, dtype=self.scales.dtype))
                if self.scale_row is not None:
                    self.scale_row.data.copy_(sr_new.to(device=self.scale_row.device, dtype=self.scale_row.dtype))
            else:
                self.scales.data.copy_(sc_f16.to(device=self.scales.device, dtype=self.scales.dtype))
            delattr(self, "_polish_scales")
        self._polish_u = None
        self._polish_sp_dense = None
        self._polish_col_g = None
        self.clear_cache()

    def enter_ste_weight_mode(self) -> None:
        """Initialize zero-jump continuous weight `self._ste_weight` for PV-Tuning code refinement."""
        self.clear_cache()
        dev = self.scales.device
        w_init = self.dequantize_weight(dtype=torch.float32, device=dev).clone()
        self._ste_weight = nn.Parameter(w_init)

    @torch.no_grad()
    def exit_ste_weight_mode(
        self,
        *,
        reencode: bool = False,
        L_gram: Optional[torch.Tensor] = None,
        gram_raw: Optional[torch.Tensor] = None,
        scale_refit_sweeps: int = 2,
    ) -> Optional[TrellisEncodeResult]:
        """Optionally re-project `self._ste_weight` onto a valid Col-Trellis path and restore buffers."""
        w_param = getattr(self, "_ste_weight", None)
        res: Optional[TrellisEncodeResult] = None
        if isinstance(w_param, nn.Parameter):
            if reencode:
                res = encode_trellis_vq_obq(
                    w_param.detach(),
                    self.spec,
                    L_gram=L_gram,
                    gram_raw=gram_raw,
                    scale_refit_sweeps=scale_refit_sweeps,
                    rtn_guard=False,
                )
                self.codes_packed.copy_(res.codes_packed.to(device=self.codes_packed.device, dtype=torch.uint8))
                self.scales.copy_(res.scales.to(device=self.scales.device, dtype=self.scales.dtype))
                if self.scale_row is not None and res.scale_row is not None:
                    self.scale_row.copy_(res.scale_row.to(device=self.scale_row.device, dtype=self.scale_row.dtype))
                if res.sp_vals is not None and res.sp_vals.numel() > 0:
                    assert res.sp_row_ptr is not None and res.sp_col_idx is not None
                    self.register_buffer("sp_row_ptr", res.sp_row_ptr.detach().cpu().to(torch.int32).contiguous())
                    self.register_buffer("sp_col_idx", res.sp_col_idx.detach().cpu().to(torch.uint16).contiguous())
                    self.register_buffer("sp_vals", res.sp_vals.detach().cpu().to(torch.float16).contiguous())
            delattr(self, "_ste_weight")
        self.clear_cache()
        return res

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        spec: TrellisVQSpec,
        *,
        L_gram: Optional[torch.Tensor] = None,
        gram_raw: Optional[torch.Tensor] = None,
        weight_override: Optional[torch.Tensor] = None,
        scale_refit_sweeps: int = 2,
        num_threads: int = 0,
        rtn_guard: bool = False,
        compute_weight_hat: bool = True,
    ) -> Tuple["TrellisVQLinear", TrellisEncodeResult]:
        w = weight_override if weight_override is not None else linear.weight.data
        res = encode_trellis_vq_obq(
            w,
            spec,
            L_gram=L_gram,
            gram_raw=gram_raw,
            scale_refit_sweeps=scale_refit_sweeps,
            num_threads=num_threads,
            rtn_guard=rtn_guard,
            compute_weight_hat=compute_weight_hat,
        )
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            spec=spec,
            codes_packed=res.codes_packed,
            scales=res.scales,
            scale_row=res.scale_row,
            bias=linear.bias.data if linear.bias is not None else None,
            sp_row_ptr=res.sp_row_ptr,
            sp_col_idx=res.sp_col_idx,
            sp_vals=res.sp_vals,
        )
        return mod, res

    def dequantize_weight(self, dtype: torch.dtype = torch.float32, device: Optional[torch.device] = None) -> torch.Tensor:
        lut = get_trellis_lut(self.spec.L, self.spec.codebook_mode, self.spec.seed)
        w = decode_trellis_packed_cpp(
            self.codes_packed,
            self.scales,
            self.scale_row,
            lut,
            self.out_features,
            self.in_features,
            self.spec.L,
            self.spec.k_bits,
            self.spec.group_size,
            self.spec.scale_quant,
            tile_n=self.spec.tile_n,
        )
        if self.spec.use_fwht:
            w = fwht_transform(w, seed=self.spec.fwht_seed, inverse=True, block_size=self.spec.fwht_block_size)
        w = apply_sparse_csr_to_dense(w, self.sp_row_ptr, self.sp_col_idx, self.sp_vals)
        target_dev = device if device is not None else self.codes_packed.device
        if w.device != target_dev or w.dtype != dtype:
            w = w.to(device=target_dev, dtype=dtype)
        return w

    def physical_bytes(self) -> int:
        total = 0
        for name in ("codes_packed", "scales", "scale_row", "bias", "sp_row_ptr", "sp_col_idx", "sp_vals"):
            buf = self._buffers.get(name)
            if buf is not None:
                total += int(buf.numel()) * int(buf.element_size())
        return total

    def clear_cache(self) -> None:
        self._cached_weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bias.to(device=x.device, dtype=x.dtype) if self.bias is not None else None
        ste_w = getattr(self, "_ste_weight", None)
        if isinstance(ste_w, nn.Parameter):
            return F.linear(x, ste_w.to(device=x.device, dtype=x.dtype), b)
        p_sc = getattr(self, "_polish_scales", None)
        if isinstance(p_sc, nn.Parameter) and self._polish_u is not None and self._polish_col_g is not None:
            u = self._polish_u.to(device=x.device, dtype=torch.float32)
            col_g = self._polish_col_g.to(device=x.device)
            sc = p_sc.to(device=x.device, dtype=torch.float32)
            w_space = u * sc[:, col_g]
            if self.spec.use_fwht:
                x_rot = fwht_transform(
                    x.to(torch.float32),
                    seed=self.spec.fwht_seed,
                    inverse=False,
                    block_size=self.spec.fwht_block_size,
                )
                y = F.linear(x_rot, w_space, b.float() if b is not None else None)
            else:
                y = F.linear(x.to(torch.float32), w_space, b.float() if b is not None else None)
            if self._polish_sp_dense is not None:
                y = y + F.linear(x.to(torch.float32), self._polish_sp_dense.to(device=x.device, dtype=torch.float32), None)
            return y.to(dtype=x.dtype)
        w = self._cached_weight
        if w is None or w.device != x.device or w.dtype != x.dtype:
            w = self.dequantize_weight(dtype=x.dtype, device=x.device)
            if not self.training:
                self._cached_weight = w
        return F.linear(x, w, b)
