"""CPU backend for `kiri`: inference delegated to `kiri_runtime`, offline E8 quantization local.

All inference CPU SIMD kernels (`w4_linear`, `w8_linear`, `e8_linear`, `fwht_e8_linear`,
`fwht_block`, `is_available`, `cpp_std`, `get_library_path`) are delegated directly to
`kiri_runtime.kernels.cpu_backend`.

This module additionally compiles and caches `kiri/kernels/cpu/kiri_cpu_quant_kernels.cpp`
providing multithreaded C++20 offline E8 quantization kernels:
  - `e8_encode_block_f64`
  - `e8_1p0_encode_block_f64`
  - `e8_group_scale_f64`
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

from kiri_runtime.kernels import _build
from kiri_runtime.kernels.cpu_backend import (
    cpp_std,
    e8_linear,
    fwht_block,
    fwht_e8_linear,
    get_library_path,
    is_available,
    w4_linear,
    w8_linear,
)

_SCALE_F32 = 0
_SCALE_F16 = 1
_SCALE_F64 = 2

_CPP_QUANT_PATH = Path(__file__).resolve().parent / "cpu" / "kiri_cpu_quant_kernels.cpp"

_LOCK = threading.RLock()
_QUANT_LIB: Optional[ctypes.CDLL] = None
_QUANT_LIB_PATH: Optional[Path] = None
_QUANT_FAIL_MSG: Optional[str] = None


def _configure_quant_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.kiri_cpu_e8_encode_block_f64.argtypes = [
        ctypes.c_void_p,  # w_blk
        ctypes.c_void_p,  # alpha
        ctypes.c_void_p,  # L_jj
        ctypes.c_int,     # n_out
        ctypes.c_int,     # w_stride
        ctypes.c_int,     # l_stride
        ctypes.c_int,     # l_dim
        ctypes.c_int,     # k_level
        ctypes.c_int,     # refine_240
        ctypes.c_int,     # active_dim
        ctypes.c_double,  # ecvq_lambda
        ctypes.c_void_p,  # code_rate_table
        ctypes.c_int,     # code_rate_len
        ctypes.c_void_p,  # out_codes
        ctypes.c_void_p,  # out_u
    ]
    lib.kiri_cpu_e8_encode_block_f64.restype = ctypes.c_int

    lib.kiri_cpu_e8_1p0_encode_block_f64.argtypes = [
        ctypes.c_void_p,  # w_blk
        ctypes.c_void_p,  # alpha
        ctypes.c_void_p,  # L_jj
        ctypes.c_int,     # n_out
        ctypes.c_int,     # w_stride
        ctypes.c_int,     # l_stride
        ctypes.c_int,     # l_dim
        ctypes.c_int,     # active_dim
        ctypes.c_double,  # ecvq_lambda
        ctypes.c_void_p,  # code_rate_table
        ctypes.c_void_p,  # out_codes
        ctypes.c_void_p,  # out_u
    ]
    lib.kiri_cpu_e8_1p0_encode_block_f64.restype = ctypes.c_int

    lib.kiri_cpu_e8_group_scale_f64.argtypes = [
        ctypes.c_void_p,  # w_grp
        ctypes.c_int,     # n_out
        ctypes.c_int,     # g_blk
        ctypes.c_int,     # w_row_stride
        ctypes.c_int,     # k_level
        ctypes.c_int,     # active_dim_last
        ctypes.c_void_p,  # ratios
        ctypes.c_int,     # n_ratios
        ctypes.c_void_p,  # g_diag_grp
        ctypes.c_int,     # g_diag_len
        ctypes.c_int,     # scale_dtype
        ctypes.c_void_p,  # out_scales
    ]
    lib.kiri_cpu_e8_group_scale_f64.restype = ctypes.c_int
    return lib


def _compile_and_load_quant() -> ctypes.CDLL:
    global _QUANT_LIB, _QUANT_LIB_PATH, _QUANT_FAIL_MSG
    if _QUANT_LIB is not None:
        return _QUANT_LIB
    with _LOCK:
        if _QUANT_LIB is not None:
            return _QUANT_LIB
        if _QUANT_FAIL_MSG is not None:
            raise RuntimeError(f"KIRI CPU quant kernel compilation previously failed: {_QUANT_FAIL_MSG}")
        if not _CPP_QUANT_PATH.is_file():
            _QUANT_FAIL_MSG = f"CPU quant source not found: {_CPP_QUANT_PATH}"
            raise RuntimeError(_QUANT_FAIL_MSG)
        cxx = _build.find_cxx()
        if cxx is None:
            _QUANT_FAIL_MSG = "No C++ compiler found in PATH"
            raise RuntimeError(_QUANT_FAIL_MSG)

        is_mac = platform.system() == "Darwin"
        ext = ".dylib" if is_mac else ".so"
        flags = ["-O3", "-std=c++20", "-fPIC", "-pthread"]
        if is_mac:
            flags.append("-dynamiclib")
        else:
            flags.append("-shared")
        arch = platform.machine().lower()
        if arch in ("x86_64", "amd64"):
            flags.extend(["-march=native"])

        extra = [
            " ".join(flags),
            _build.compiler_id(cxx),
            arch,
        ]
        digest = _build.hash_files([_CPP_QUANT_PATH], extra)
        cache = Path.home() / ".cache" / "kiri_kernels"
        cache.mkdir(parents=True, exist_ok=True)
        so_path = cache / f"libkiri_cpu_quant_{digest}{ext}"

        if not so_path.is_file():
            fd, tmp_name = tempfile.mkstemp(prefix=".kiri_cpu_quant_", suffix=ext, dir=str(cache))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = [cxx, *flags, str(_CPP_QUANT_PATH), "-o", str(tmp_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    stderr_tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
                    _QUANT_FAIL_MSG = f"{cxx} failed (rc={proc.returncode}): {stderr_tail}"
                    raise RuntimeError(_QUANT_FAIL_MSG)
                os.replace(str(tmp_path), str(so_path))
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        lib = ctypes.CDLL(str(so_path))
        _configure_quant_lib(lib)
        _QUANT_LIB = lib
        _QUANT_LIB_PATH = so_path
        return lib


def is_quant_available() -> bool:
    if os.environ.get("KIRI_DISABLE_CPU_QUANT", "0") == "1":
        return False
    try:
        _compile_and_load_quant()
        return True
    except Exception:
        return False


def e8_encode_block_f64(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    k: int,
    L_jj: Optional[torch.Tensor] = None,
    refine_240: bool = True,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lib = _compile_and_load_quant()
    w = w_blk.detach().to(device="cpu", dtype=torch.float64)
    if w.stride(1) != 1:
        w = w.contiguous()
    a = alpha.detach().to(device="cpu", dtype=torch.float64).contiguous()
    n_out = int(w.shape[0])
    w_stride = int(w.stride(0))

    if L_jj is not None:
        l_t = L_jj.detach().to(device="cpu", dtype=torch.float64)
        if l_t.stride(1) != 1:
            l_t = l_t.contiguous()
        l_ptr = int(l_t.data_ptr())
        l_stride = int(l_t.stride(0))
        l_dim = int(l_t.shape[0])
    else:
        l_t = None
        l_ptr = 0
        l_stride = 0
        l_dim = 0

    if code_rate_table is not None and ecvq_lambda > 0.0:
        rt = code_rate_table.detach().to(device="cpu", dtype=torch.float64).contiguous()
        rt_ptr = int(rt.data_ptr())
        rt_len = int(rt.numel())
    else:
        rt = None
        rt_ptr = 0
        rt_len = 0

    out_codes = torch.empty((n_out,), dtype=torch.int64, device="cpu")
    out_u = torch.empty((n_out, 8), dtype=torch.float64, device="cpu")
    rc = lib.kiri_cpu_e8_encode_block_f64(
        int(w.data_ptr()),
        int(a.data_ptr()),
        l_ptr,
        n_out,
        w_stride,
        l_stride,
        l_dim,
        int(k),
        1 if refine_240 else 0,
        int(active_dim),
        float(ecvq_lambda),
        rt_ptr,
        rt_len,
        int(out_codes.data_ptr()),
        int(out_u.data_ptr()),
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_e8_encode_block_f64 failed with code {rc}")
    return out_codes, out_u


def e8_1p0_encode_block_f64(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    L_jj: Optional[torch.Tensor] = None,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lib = _compile_and_load_quant()
    w = w_blk.detach().to(device="cpu", dtype=torch.float64)
    if w.stride(1) != 1:
        w = w.contiguous()
    a = alpha.detach().to(device="cpu", dtype=torch.float64).contiguous()
    n_out = int(w.shape[0])
    w_stride = int(w.stride(0))

    if L_jj is not None:
        l_t = L_jj.detach().to(device="cpu", dtype=torch.float64)
        if l_t.stride(1) != 1:
            l_t = l_t.contiguous()
        l_ptr = int(l_t.data_ptr())
        l_stride = int(l_t.stride(0))
        l_dim = int(l_t.shape[0])
    else:
        l_t = None
        l_ptr = 0
        l_stride = 0
        l_dim = 0

    if code_rate_table is not None and ecvq_lambda > 0.0:
        rt = code_rate_table.detach().to(device="cpu", dtype=torch.float64).contiguous()
        rt_ptr = int(rt.data_ptr())
    else:
        rt = None
        rt_ptr = 0

    out_codes = torch.empty((n_out,), dtype=torch.int64, device="cpu")
    out_u = torch.empty((n_out, 8), dtype=torch.float64, device="cpu")
    rc = lib.kiri_cpu_e8_1p0_encode_block_f64(
        int(w.data_ptr()),
        int(a.data_ptr()),
        l_ptr,
        n_out,
        w_stride,
        l_stride,
        l_dim,
        int(active_dim),
        float(ecvq_lambda),
        rt_ptr,
        int(out_codes.data_ptr()),
        int(out_u.data_ptr()),
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_e8_1p0_encode_block_f64 failed with code {rc}")
    return out_codes, out_u


def e8_group_scale_f64(
    w_grp: torch.Tensor,
    k: int,
    ratios: torch.Tensor,
    active_dim_last: int = 8,
    g_diag_grp: Optional[torch.Tensor] = None,
    scale_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    lib = _compile_and_load_quant()
    w = w_grp.detach().to(device="cpu", dtype=torch.float64).contiguous()
    n_out, g_blk, _ = w.shape
    w_row_stride = g_blk * 8
    r_t = ratios.detach().to(device="cpu", dtype=torch.float64).contiguous()

    if g_diag_grp is not None:
        gd = g_diag_grp.detach().to(device="cpu", dtype=torch.float64).reshape(-1).contiguous()
        gd_ptr = int(gd.data_ptr())
        gd_len = int(gd.numel())
    else:
        gd = None
        gd_ptr = 0
        gd_len = 0

    if scale_dtype == torch.float16:
        sd_code = _SCALE_F16
    elif scale_dtype == torch.float32:
        sd_code = _SCALE_F32
    elif scale_dtype == torch.float64:
        sd_code = _SCALE_F64
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")

    out = torch.empty((n_out,), dtype=scale_dtype, device="cpu")
    rc = lib.kiri_cpu_e8_group_scale_f64(
        int(w.data_ptr()),
        int(n_out),
        int(g_blk),
        int(w_row_stride),
        int(k),
        int(active_dim_last),
        int(r_t.data_ptr()),
        int(r_t.numel()),
        gd_ptr,
        gd_len,
        sd_code,
        int(out.data_ptr()),
    )
    if rc != 0:
        raise RuntimeError(f"kiri_cpu_e8_group_scale_f64 failed with code {rc}")
    return out


__all__ = [
    "is_available",
    "is_quant_available",
    "cpp_std",
    "get_library_path",
    "w4_linear",
    "w8_linear",
    "e8_linear",
    "fwht_e8_linear",
    "fwht_block",
    "e8_encode_block_f64",
    "e8_1p0_encode_block_f64",
    "e8_group_scale_f64",
]
