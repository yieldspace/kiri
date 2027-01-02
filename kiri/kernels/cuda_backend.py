"""CUDA backend for `kiri`: inference delegated to `kiri_runtime`, offline quantization kernels local.

All inference CUDA kernels (`w4_linear`, `w8_linear`, `e8_linear`, `fwht_block`,
`lrq_u_add`, `e8_lrq_linear`, `w4_lrq_linear`, `w8_lrq_linear`, `fwht_e8_linear`,
`fwht_e8_lrq_linear`, `fwht_w4_linear`, `fwht_w8_linear`, `init_e8_tables`,
`is_available`, `cpp_std`, `get_library_path`) are delegated directly to
`kiri_runtime.kernels.cuda_backend`.

This module compiles ONLY `kiri/kernels/cuda/kiri_cuda_kernels.cu` containing
the 6 offline quantization/encoding/scale-refit CUDA kernels:
  - `e8_encode_block_f32`
  - `e8_1p0_encode_block_f32`
  - `e8_group_scale_f32`
  - `obq_scalar_block_f32`
  - `rtn_groupwise_f32`
  - `refit_scales_cd_f32`
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from kiri_runtime.kernels import _build
from kiri_runtime.kernels.cuda_backend import (
    _chunk_m_threshold,
    _compute_chunk_n,
    cpp_std,
    e8_linear,
    e8_lrq_linear,
    fwht_block,
    fwht_e8_linear,
    fwht_e8_lrq_linear,
    fwht_w4_linear,
    fwht_w8_linear,
    get_library_path,
    init_e8_tables,
    is_available,
    lrq_u_add,
    w4_linear,
    w4_lrq_linear,
    w8_linear,
    w8_lrq_linear,
)

_DT_F32 = 0
_DT_F16 = 1
_DT_BF16 = 2
_DT_I8 = 3

_CU_PATH = Path(__file__).resolve().parent / "cuda" / "kiri_cuda_kernels.cu"

_LOCK = threading.RLock()
_LOADED_QUANT_LIBS: Dict[int, ctypes.CDLL] = {}
_QUANT_LIB_PATHS: Dict[int, Path] = {}
_FAILED_QUANT_CCS: Dict[int, str] = {}
_SINGLE_GPU: Optional[bool] = None
_DEFAULT_QUANT_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_QUANT_CC: Optional[int] = None


def _configure_quant_lib_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.kiri_cuda_e8_1p0_encode_block_f32.argtypes = [
        ctypes.c_void_p,  # w_blk
        ctypes.c_void_p,  # alpha
        ctypes.c_void_p,  # L_jj
        ctypes.c_int,     # n_out
        ctypes.c_int,     # w_stride
        ctypes.c_int,     # l_stride
        ctypes.c_int,     # l_dim
        ctypes.c_int,     # active_dim
        ctypes.c_float,   # ecvq_lambda
        ctypes.c_void_p,  # code_rate_table
        ctypes.c_void_p,  # out_codes
        ctypes.c_void_p,  # out_u
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_e8_1p0_encode_block_f32.restype = ctypes.c_int

    lib.kiri_cuda_e8_encode_block_f32.argtypes = [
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
        ctypes.c_float,   # ecvq_lambda
        ctypes.c_void_p,  # code_rate_table
        ctypes.c_void_p,  # out_codes
        ctypes.c_void_p,  # out_u
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_e8_encode_block_f32.restype = ctypes.c_int

    lib.kiri_cuda_e8_group_scale_f32.argtypes = [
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
        ctypes.c_int,     # scale_is_fp16
        ctypes.c_void_p,  # out_scales
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_e8_group_scale_f32.restype = ctypes.c_int

    lib.kiri_cuda_obq_scalar_block_f32.argtypes = [
        ctypes.c_void_p,  # w_blk
        ctypes.c_int,     # w_stride
        ctypes.c_void_p,  # K_blk
        ctypes.c_int,     # k_stride
        ctypes.c_void_p,  # L_diag_blk
        ctypes.c_void_p,  # scales
        ctypes.c_int,     # s_stride
        ctypes.c_void_p,  # zeros
        ctypes.c_int,     # z_stride
        ctypes.c_void_p,  # q_out
        ctypes.c_int,     # q_stride
        ctypes.c_void_p,  # wh_out
        ctypes.c_int,     # wh_stride
        ctypes.c_void_p,  # wc_out
        ctypes.c_int,     # wc_stride
        ctypes.c_void_p,  # E_out
        ctypes.c_int,     # e_stride
        ctypes.c_int,     # n_out
        ctypes.c_int,     # m_total
        ctypes.c_int,     # j0
        ctypes.c_int,     # blk_len
        ctypes.c_int,     # g_size
        ctypes.c_int,     # qmin
        ctypes.c_int,     # qmax
        ctypes.c_int,     # q_pos
        ctypes.c_int,     # symmetric
        ctypes.c_int,     # scale_is_fp16
        ctypes.c_int,     # zp_dtype
        ctypes.c_int,     # mse_scale_search
        ctypes.c_void_p,  # clip_ratios
        ctypes.c_int,     # n_ratios
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_obq_scalar_block_f32.restype = ctypes.c_int

    lib.kiri_cuda_rtn_groupwise_f32.argtypes = [
        ctypes.c_void_p,  # w_in
        ctypes.c_int,     # w_stride
        ctypes.c_void_p,  # scales
        ctypes.c_int,     # s_stride
        ctypes.c_void_p,  # zeros
        ctypes.c_int,     # z_stride
        ctypes.c_void_p,  # q_out
        ctypes.c_int,     # q_stride
        ctypes.c_void_p,  # wh_out
        ctypes.c_int,     # wh_stride
        ctypes.c_int,     # n_out
        ctypes.c_int,     # n_in
        ctypes.c_int,     # g_size
        ctypes.c_int,     # n_groups
        ctypes.c_int,     # qmin
        ctypes.c_int,     # qmax
        ctypes.c_int,     # q_pos
        ctypes.c_int,     # symmetric
        ctypes.c_int,     # scale_is_fp16
        ctypes.c_int,     # zp_dtype
        ctypes.c_int,     # mse_scale_search
        ctypes.c_void_p,  # clip_ratios
        ctypes.c_int,     # n_ratios
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_rtn_groupwise_f32.restype = ctypes.c_int

    lib.kiri_cuda_refit_scales_cd_f32.argtypes = [
        ctypes.c_void_p,  # A
        ctypes.c_void_p,  # B
        ctypes.c_void_p,  # scales
        ctypes.c_int,     # n_out
        ctypes.c_int,     # n_g
        ctypes.c_int,     # n_sweeps
        ctypes.c_int,     # scale_is_fp16
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_refit_scales_cd_f32.restype = ctypes.c_int

    lib.kiri_cuda_trellis_col_obq_f64.argtypes = [
        ctypes.c_void_p,  # w_in
        ctypes.c_void_p,  # L_diag
        ctypes.c_void_p,  # K_mat
        ctypes.c_void_p,  # g_diag
        ctypes.c_void_p,  # col_perm
        ctypes.c_void_p,  # lut
        ctypes.c_void_p,  # w_work
        ctypes.c_void_p,  # backptr_all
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
        ctypes.c_void_p,  # stream
    ]
    lib.kiri_cuda_trellis_col_obq_f64.restype = ctypes.c_int
    return lib


def _device_cc(device: Optional[torch.device | int] = None) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


def _compile_and_load_quant(cc: int) -> ctypes.CDLL:
    lib = _LOADED_QUANT_LIBS.get(cc)
    if lib is not None:
        return lib
    with _LOCK:
        lib = _LOADED_QUANT_LIBS.get(cc)
        if lib is not None:
            return lib
        if cc in _FAILED_QUANT_CCS:
            raise RuntimeError(
                f"KIRI offline quant CUDA kernel compilation previously failed for sm_{cc}: {_FAILED_QUANT_CCS[cc]}"
            )
        if not _CU_PATH.is_file():
            msg = f"CUDA quant source not found: {_CU_PATH}"
            _FAILED_QUANT_CCS[cc] = msg
            raise RuntimeError(msg)
        nvcc = _build.find_nvcc()
        if nvcc is None:
            msg = "nvcc not found in PATH or CUDA_HOME"
            _FAILED_QUANT_CCS[cc] = msg
            raise RuntimeError(msg)

        cxx = _build.find_cxx()
        std = _build.detect_cpp_std(cxx, nvcc)
        flags = [
            "-O3",
            f"-std={std}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            f"-gencode=arch=compute_{cc},code=sm_{cc}",
        ]
        extra = [
            " ".join(flags),
            _build.compiler_id(nvcc),
            f"std={std}",
        ]
        digest = _build.hash_files([_CU_PATH], extra)
        cache = Path.home() / ".cache" / "kiri_kernels"
        cache.mkdir(parents=True, exist_ok=True)
        so_path = cache / f"libkiri_cuda_quant_{digest}_sm{cc}.so"

        if not so_path.is_file():
            fd, tmp_name = tempfile.mkstemp(prefix=f".kiri_cuda_quant_sm{cc}_", suffix=".so", dir=str(cache))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = [nvcc, *flags, str(_CU_PATH), "-o", str(tmp_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    stderr_tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
                    msg = f"nvcc failed (rc={proc.returncode}): {stderr_tail}"
                    _FAILED_QUANT_CCS[cc] = msg
                    raise RuntimeError(msg)
                os.replace(str(tmp_path), str(so_path))
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

        lib = ctypes.CDLL(str(so_path))
        _configure_quant_lib_signatures(lib)
        _LOADED_QUANT_LIBS[cc] = lib
        _QUANT_LIB_PATHS[cc] = so_path
        return lib


def _get_quant_lib_and_single_gpu(dev: torch.device) -> Tuple[ctypes.CDLL, bool]:
    global _SINGLE_GPU, _DEFAULT_QUANT_LIB, _DEFAULT_QUANT_CC
    if _SINGLE_GPU is None:
        _SINGLE_GPU = torch.cuda.device_count() == 1
    if _SINGLE_GPU:
        if _DEFAULT_QUANT_LIB is None:
            _DEFAULT_QUANT_CC = _device_cc(dev)
            _DEFAULT_QUANT_LIB = _compile_and_load_quant(_DEFAULT_QUANT_CC)
        return _DEFAULT_QUANT_LIB, True
    cc = _device_cc(dev)
    return _compile_and_load_quant(cc), False


def _check_err(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{op} failed with CUDA/error code {rc}")


def e8_encode_block_f32(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    k: int,
    L_jj: Optional[torch.Tensor] = None,
    refine_240: bool = True,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused single-kernel CUDA FP32 E8 block encoder (`k in {2, 3, 4, 5, 6}`)."""
    dev = w_blk.device
    if w_blk.ndim != 2 or w_blk.shape[1] != 8:
        raise ValueError(f"Expected w_blk shape (n_out, 8), got {tuple(w_blk.shape)}")
    n_out = int(w_blk.shape[0])
    if w_blk.dtype == torch.float32 and w_blk.stride(1) == 1:
        w = w_blk
    else:
        w = w_blk.to(device=dev, dtype=torch.float32).contiguous()
    w_stride = int(w.stride(0))

    a = alpha if (alpha.device == dev and alpha.dtype == torch.float32 and alpha.is_contiguous()) else alpha.to(device=dev, dtype=torch.float32).contiguous()

    if L_jj is not None:
        if L_jj.device == dev and L_jj.dtype == torch.float32 and L_jj.ndim == 2 and L_jj.stride(1) == 1:
            l_mat = L_jj
        else:
            l_mat = L_jj.to(device=dev, dtype=torch.float32).contiguous()
        l_ptr = l_mat.data_ptr()
        l_stride = int(l_mat.stride(0))
        l_dim = int(l_mat.shape[0])
    else:
        l_mat = None
        l_ptr = 0
        l_stride = 0
        l_dim = 0

    if code_rate_table is not None:
        rt = code_rate_table if (code_rate_table.device == dev and code_rate_table.dtype == torch.float32 and code_rate_table.is_contiguous()) else code_rate_table.to(device=dev, dtype=torch.float32).contiguous()
        rt_ptr = rt.data_ptr()
    else:
        rt = None
        rt_ptr = 0

    out_codes = torch.empty((n_out,), dtype=torch.int64, device=dev)
    out_u = torch.empty((n_out, 8), dtype=torch.float32, device=dev)
    if n_out == 0:
        return out_codes, out_u

    lib, single_gpu = _get_quant_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_cuda_e8_encode_block_f32(
            w.data_ptr(), a.data_ptr(), l_ptr, n_out, w_stride, l_stride, l_dim,
            int(k), 1 if refine_240 else 0, int(active_dim), float(ecvq_lambda), rt_ptr,
            out_codes.data_ptr(), out_u.data_ptr(), stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_e8_encode_block_f32(
                w.data_ptr(), a.data_ptr(), l_ptr, n_out, w_stride, l_stride, l_dim,
                int(k), 1 if refine_240 else 0, int(active_dim), float(ecvq_lambda), rt_ptr,
                out_codes.data_ptr(), out_u.data_ptr(), stream,
            )
    _check_err(rc, "kiri_cuda_e8_encode_block_f32")
    return out_codes, out_u


def e8_1p0_encode_block_f32(
    w_blk: torch.Tensor,
    alpha: torch.Tensor,
    L_jj: Optional[torch.Tensor] = None,
    active_dim: int = 8,
    ecvq_lambda: float = 0.0,
    code_rate_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused single-kernel CUDA FP32 `e8_1p0` (256-entry LUT) block encoder."""
    dev = w_blk.device
    if w_blk.ndim != 2 or w_blk.shape[1] != 8:
        raise ValueError(f"Expected w_blk shape (n_out, 8), got {tuple(w_blk.shape)}")
    n_out = int(w_blk.shape[0])
    if w_blk.dtype == torch.float32 and w_blk.stride(1) == 1:
        w = w_blk
    else:
        w = w_blk.to(device=dev, dtype=torch.float32).contiguous()
    w_stride = int(w.stride(0))

    a = alpha if (alpha.device == dev and alpha.dtype == torch.float32 and alpha.is_contiguous()) else alpha.to(device=dev, dtype=torch.float32).contiguous()

    if L_jj is not None:
        if L_jj.device == dev and L_jj.dtype == torch.float32 and L_jj.ndim == 2 and L_jj.stride(1) == 1:
            l_mat = L_jj
        else:
            l_mat = L_jj.to(device=dev, dtype=torch.float32).contiguous()
        l_ptr = l_mat.data_ptr()
        l_stride = int(l_mat.stride(0))
        l_dim = int(l_mat.shape[0])
    else:
        l_mat = None
        l_ptr = 0
        l_stride = 0
        l_dim = 0

    if code_rate_table is not None:
        rt = code_rate_table if (code_rate_table.device == dev and code_rate_table.dtype == torch.float32 and code_rate_table.is_contiguous()) else code_rate_table.to(device=dev, dtype=torch.float32).contiguous()
        rt_ptr = rt.data_ptr()
    else:
        rt = None
        rt_ptr = 0

    out_codes = torch.empty((n_out,), dtype=torch.int64, device=dev)
    out_u = torch.empty((n_out, 8), dtype=torch.float32, device=dev)
    if n_out == 0:
        return out_codes, out_u

    lib, single_gpu = _get_quant_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_cuda_e8_1p0_encode_block_f32(
            w.data_ptr(), a.data_ptr(), l_ptr, n_out, w_stride, l_stride, l_dim,
            int(active_dim), float(ecvq_lambda), rt_ptr,
            out_codes.data_ptr(), out_u.data_ptr(), stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_e8_1p0_encode_block_f32(
                w.data_ptr(), a.data_ptr(), l_ptr, n_out, w_stride, l_stride, l_dim,
                int(active_dim), float(ecvq_lambda), rt_ptr,
                out_codes.data_ptr(), out_u.data_ptr(), stream,
            )
    _check_err(rc, "kiri_cuda_e8_1p0_encode_block_f32")
    return out_codes, out_u


def e8_group_scale_f32(
    w_grp: torch.Tensor,
    k: int,
    ratios_t: torch.Tensor,
    active_dim_last: int = 8,
    g_diag_grp: Optional[torch.Tensor] = None,
    scale_is_fp16: bool = True,
) -> torch.Tensor:
    """Fused single-kernel CUDA FP32 E8 group scale 1D clip-ratio search (`k in {2,3,4,5,6}`)."""
    dev = w_grp.device
    if w_grp.ndim != 3 or w_grp.shape[2] != 8:
        raise ValueError(f"Expected w_grp shape (n_out, g_blk, 8), got {tuple(w_grp.shape)}")
    n_out, g_blk, _ = w_grp.shape
    if (
        w_grp.dtype == torch.float32
        and w_grp.stride(2) == 1
        and (g_blk <= 1 or w_grp.stride(1) == 8)
    ):
        w = w_grp
    else:
        w = w_grp.to(device=dev, dtype=torch.float32).contiguous()
    w_row_stride = int(w.stride(0))

    rt = ratios_t if (ratios_t.device == dev and ratios_t.dtype == torch.float32 and ratios_t.is_contiguous()) else ratios_t.to(device=dev, dtype=torch.float32).contiguous()
    n_ratios = int(rt.numel())

    if g_diag_grp is not None:
        gd = g_diag_grp.reshape(-1)
        if gd.device != dev or gd.dtype != torch.float32 or not gd.is_contiguous():
            gd = gd.to(device=dev, dtype=torch.float32).contiguous()
        gd_ptr = gd.data_ptr()
        gd_len = int(gd.numel())
    else:
        gd = None
        gd_ptr = 0
        gd_len = 0

    out_dtype = torch.float16 if scale_is_fp16 else torch.float32
    out_scales = torch.empty((n_out,), dtype=out_dtype, device=dev)
    if n_out == 0:
        return out_scales

    lib, single_gpu = _get_quant_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_cuda_e8_group_scale_f32(
            w.data_ptr(), int(n_out), int(g_blk), w_row_stride, int(k), int(active_dim_last),
            rt.data_ptr(), n_ratios, gd_ptr, gd_len, 1 if scale_is_fp16 else 0,
            out_scales.data_ptr(), stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_e8_group_scale_f32(
                w.data_ptr(), int(n_out), int(g_blk), w_row_stride, int(k), int(active_dim_last),
                rt.data_ptr(), n_ratios, gd_ptr, gd_len, 1 if scale_is_fp16 else 0,
                out_scales.data_ptr(), stream,
            )
    _check_err(rc, "kiri_cuda_e8_group_scale_f32")
    return out_scales


def obq_scalar_block_f32(
    w_blk: torch.Tensor,
    K_blk: torch.Tensor,
    L_diag_blk: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    q_out: torch.Tensor,
    wh_out: torch.Tensor,
    wc_out: Optional[torch.Tensor],
    E_out: torch.Tensor,
    m_total: int,
    j0: int,
    g_size: int,
    qmin: int,
    qmax: int,
    q_pos: int,
    symmetric: bool,
    scale_is_fp16: bool,
    zp_bits: int,
    mse_scale_search: bool,
    clip_ratios_t: Optional[torch.Tensor],
) -> None:
    """Fused single-kernel CUDA FP32 scalar OBQ right-to-left block sweep (`blk_len <= 256`)."""
    dev = w_blk.device
    n_out, blk_len = int(w_blk.shape[0]), int(w_blk.shape[1])
    if n_out <= 0 or blk_len <= 0:
        return
    if blk_len > 256:
        raise ValueError(f"obq_scalar_block_f32 supports blk_len <= 256, got {blk_len}")
    if (
        w_blk.dtype != torch.float32
        or w_blk.stride(1) != 1
        or q_out.dtype != torch.int8
        or q_out.stride(1) != 1
        or wh_out.dtype != torch.float32
        or wh_out.stride(1) != 1
        or E_out.dtype != torch.float32
        or E_out.stride(1) != 1
    ):
        raise ValueError("obq_scalar_block_f32 requires row-major (stride(1)==1) FP32/INT8 CUDA tensors")
    K_b = K_blk if (K_blk.device == dev and K_blk.dtype == torch.float32 and K_blk.stride(1) == 1) else K_blk.to(device=dev, dtype=torch.float32).contiguous()

    ldiag = L_diag_blk if (L_diag_blk.device == dev and L_diag_blk.dtype == torch.float32 and L_diag_blk.is_contiguous()) else L_diag_blk.to(device=dev, dtype=torch.float32).contiguous()
    if clip_ratios_t is not None and clip_ratios_t.numel() > 0:
        rt = clip_ratios_t if (clip_ratios_t.device == dev and clip_ratios_t.dtype == torch.float32 and clip_ratios_t.is_contiguous()) else clip_ratios_t.to(device=dev, dtype=torch.float32).contiguous()
        rt_ptr = rt.data_ptr()
        n_ratios = int(rt.numel())
    else:
        rt = None
        rt_ptr = 0
        n_ratios = 0

    sym = bool(symmetric) or (zeros is None)
    z_ptr = 0 if sym else zeros.data_ptr()
    z_stride = 0 if sym else int(zeros.stride(0))
    if zp_bits == 8:
        zp_dt = _DT_I8
    elif zp_bits == 16:
        zp_dt = _DT_F16
    else:
        zp_dt = _DT_F32

    wc_ptr = wc_out.data_ptr() if wc_out is not None else 0
    wc_stride = int(wc_out.stride(0)) if wc_out is not None else 0

    lib, single_gpu = _get_quant_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_cuda_obq_scalar_block_f32(
            w_blk.data_ptr(), int(w_blk.stride(0)),
            K_b.data_ptr(), int(K_b.stride(0)),
            ldiag.data_ptr(),
            scales.data_ptr(), int(scales.stride(0)),
            z_ptr, z_stride,
            q_out.data_ptr(), int(q_out.stride(0)),
            wh_out.data_ptr(), int(wh_out.stride(0)),
            wc_ptr, wc_stride,
            E_out.data_ptr(), int(E_out.stride(0)),
            n_out, int(m_total), int(j0), blk_len, int(g_size),
            int(qmin), int(qmax), int(q_pos),
            1 if sym else 0, 1 if scale_is_fp16 else 0, zp_dt,
            1 if mse_scale_search else 0, rt_ptr, n_ratios, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_obq_scalar_block_f32(
                w_blk.data_ptr(), int(w_blk.stride(0)),
                K_b.data_ptr(), int(K_b.stride(0)),
                ldiag.data_ptr(),
                scales.data_ptr(), int(scales.stride(0)),
                z_ptr, z_stride,
                q_out.data_ptr(), int(q_out.stride(0)),
                wh_out.data_ptr(), int(wh_out.stride(0)),
                wc_ptr, wc_stride,
                E_out.data_ptr(), int(E_out.stride(0)),
                n_out, int(m_total), int(j0), blk_len, int(g_size),
                int(qmin), int(qmax), int(q_pos),
                1 if sym else 0, 1 if scale_is_fp16 else 0, zp_dt,
                1 if mse_scale_search else 0, rt_ptr, n_ratios, stream,
            )
    _check_err(rc, "kiri_cuda_obq_scalar_block_f32")


def rtn_groupwise_f32(
    w_in: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    q_out: torch.Tensor,
    wh_out: torch.Tensor,
    g_size: int,
    qmin: int,
    qmax: int,
    q_pos: int,
    symmetric: bool,
    scale_is_fp16: bool,
    zp_bits: int,
    mse_scale_search: bool,
    clip_ratios_t: Optional[torch.Tensor],
) -> None:
    """Fused single-kernel CUDA FP32 groupwise RTN quantization with 1D MSE clip search."""
    dev = w_in.device
    n_out, n_in = int(w_in.shape[0]), int(w_in.shape[1])
    n_groups = int(scales.shape[1])
    if n_out <= 0 or n_in <= 0 or n_groups <= 0:
        return
    w = w_in if (w_in.dtype == torch.float32 and w_in.stride(1) == 1) else w_in.to(device=dev, dtype=torch.float32).contiguous()
    if clip_ratios_t is not None and clip_ratios_t.numel() > 0:
        rt = clip_ratios_t if (clip_ratios_t.device == dev and clip_ratios_t.dtype == torch.float32 and clip_ratios_t.is_contiguous()) else clip_ratios_t.to(device=dev, dtype=torch.float32).contiguous()
        rt_ptr = rt.data_ptr()
        n_ratios = int(rt.numel())
    else:
        rt = None
        rt_ptr = 0
        n_ratios = 0

    sym = bool(symmetric) or (zeros is None)
    z_ptr = 0 if sym else zeros.data_ptr()
    z_stride = 0 if sym else int(zeros.stride(0))
    if zp_bits == 8:
        zp_dt = _DT_I8
    elif zp_bits == 16:
        zp_dt = _DT_F16
    else:
        zp_dt = _DT_F32

    lib, single_gpu = _get_quant_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_cuda_rtn_groupwise_f32(
            w.data_ptr(), int(w.stride(0)),
            scales.data_ptr(), int(scales.stride(0)),
            z_ptr, z_stride,
            q_out.data_ptr(), int(q_out.stride(0)),
            wh_out.data_ptr(), int(wh_out.stride(0)),
            n_out, n_in, int(g_size), n_groups,
            int(qmin), int(qmax), int(q_pos),
            1 if sym else 0, 1 if scale_is_fp16 else 0, zp_dt,
            1 if mse_scale_search else 0, rt_ptr, n_ratios, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_rtn_groupwise_f32(
                w.data_ptr(), int(w.stride(0)),
                scales.data_ptr(), int(scales.stride(0)),
                z_ptr, z_stride,
                q_out.data_ptr(), int(q_out.stride(0)),
                wh_out.data_ptr(), int(wh_out.stride(0)),
                n_out, n_in, int(g_size), n_groups,
                int(qmin), int(qmax), int(q_pos),
                1 if sym else 0, 1 if scale_is_fp16 else 0, zp_dt,
                1 if mse_scale_search else 0, rt_ptr, n_ratios, stream,
            )
    _check_err(rc, "kiri_cuda_rtn_groupwise_f32")


def refit_scales_cd_f32(
    A: torch.Tensor,
    B: torch.Tensor,
    scales: torch.Tensor,
    n_sweeps: int,
    scale_is_fp16: bool,
) -> None:
    """Fused single-kernel CUDA FP32 coordinate-descent Hessian group scale refit (`n_g <= 64`)."""
    dev = A.device
    n_out, n_g = int(B.shape[0]), int(B.shape[1])
    if n_out <= 0 or n_g <= 0 or n_sweeps <= 0:
        return
    A_c = A if (A.device == dev and A.dtype == torch.float32 and A.is_contiguous()) else A.to(device=dev, dtype=torch.float32).contiguous()
    B_c = B if (B.device == dev and B.dtype == torch.float32 and B.is_contiguous()) else B.to(device=dev, dtype=torch.float32).contiguous()
    if not scales.is_contiguous():
        raise ValueError("refit_scales_cd_f32 requires contiguous scales tensor")

    lib, single_gpu = _get_quant_lib_and_single_gpu(dev)
    if single_gpu:
        stream = torch.cuda.current_stream().cuda_stream
        rc = lib.kiri_cuda_refit_scales_cd_f32(
            A_c.data_ptr(), B_c.data_ptr(), scales.data_ptr(),
            n_out, n_g, int(n_sweeps), 1 if scale_is_fp16 else 0, stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_refit_scales_cd_f32(
                A_c.data_ptr(), B_c.data_ptr(), scales.data_ptr(),
                n_out, n_g, int(n_sweeps), 1 if scale_is_fp16 else 0, stream,
            )
    _check_err(rc, "kiri_cuda_refit_scales_cd_f32")


def trellis_col_obq_cuda(
    w_in: torch.Tensor,
    L_diag: Optional[torch.Tensor],
    K_mat: Optional[torch.Tensor],
    g_diag: Optional[torch.Tensor],
    col_perm: Optional[torch.Tensor],
    lut: torch.Tensor,
    L: int,
    k_bits: int,
    tile_n: int,
    group_size: int,
    rd_scale: float,
    code_bytes: int,
    n_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused CUDA Col-Trellis Viterbi + 1-col Reverse-Cholesky OBQ on GPU.

    Uses NVRTC (`kiri_nvrtc_trellis_col_obq_f64`, zero-nvcc, 1-thread-per-state warp-shuffle
    ping-pong kernel) when available, falling back to nvcc-compiled `kiri_cuda_trellis_col_obq_f64`.
    """
    try:
        from kiri.kernels import cuda_trellis_nvrtc

        if cuda_trellis_nvrtc.is_available():
            return cuda_trellis_nvrtc.trellis_col_obq_nvrtc(
                w_in, L_diag, K_mat, g_diag, col_perm, lut,
                L, k_bits, tile_n, group_size, rd_scale, code_bytes, n_groups,
            )
    except Exception:
        pass

    dev = w_in.device
    n_out, K = int(w_in.shape[0]), int(w_in.shape[1])
    w_c = w_in.to(device=dev, dtype=torch.float64).contiguous()
    lut_c = lut.to(device=dev, dtype=torch.float32).contiguous()
    ld_c = L_diag.to(device=dev, dtype=torch.float64).contiguous() if L_diag is not None else None
    km_c = K_mat.to(device=dev, dtype=torch.float64).contiguous() if K_mat is not None else None
    gd_c = g_diag.to(device=dev, dtype=torch.float64).contiguous() if g_diag is not None else None
    cp_c = col_perm.to(device=dev, dtype=torch.int32).contiguous() if col_perm is not None else None

    n_tiles = (n_out + tile_n - 1) // tile_n
    max_tile_steps = (tile_n + 1) // 2
    num_states = 1 << (L - k_bits)

    w_work = torch.empty((n_tiles, K, tile_n), dtype=torch.float64, device=dev)
    backptr_all = torch.empty((n_tiles, max_tile_steps, num_states), dtype=torch.uint8, device=dev)
    out_scales = torch.empty((n_out, n_groups), dtype=torch.float64, device=dev)
    out_codes = torch.zeros(code_bytes, dtype=torch.uint8, device=dev)
    out_u = torch.empty((n_out, K), dtype=torch.float64, device=dev)

    lib = _get_quant_lib(dev)
    if _SINGLE_GPU:
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = lib.kiri_cuda_trellis_col_obq_f64(
            w_c.data_ptr(),
            ld_c.data_ptr() if ld_c is not None else 0,
            km_c.data_ptr() if km_c is not None else 0,
            gd_c.data_ptr() if gd_c is not None else 0,
            cp_c.data_ptr() if cp_c is not None else 0,
            lut_c.data_ptr(),
            w_work.data_ptr(),
            backptr_all.data_ptr(),
            n_out, K, int(L), int(k_bits), int(tile_n), int(group_size),
            float(rd_scale),
            out_scales.data_ptr(),
            out_codes.data_ptr(),
            out_u.data_ptr(),
            stream,
        )
    else:
        with torch.cuda.device(dev):
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.kiri_cuda_trellis_col_obq_f64(
                w_c.data_ptr(),
                ld_c.data_ptr() if ld_c is not None else 0,
                km_c.data_ptr() if km_c is not None else 0,
                gd_c.data_ptr() if gd_c is not None else 0,
                cp_c.data_ptr() if cp_c is not None else 0,
                lut_c.data_ptr(),
                w_work.data_ptr(),
                backptr_all.data_ptr(),
                n_out, K, int(L), int(k_bits), int(tile_n), int(group_size),
                float(rd_scale),
                out_scales.data_ptr(),
                out_codes.data_ptr(),
                out_u.data_ptr(),
                stream,
            )
    _check_err(rc, "kiri_cuda_trellis_col_obq_f64")
    return out_codes, out_scales, out_u


__all__ = [
    "is_available",
    "cpp_std",
    "get_library_path",
    "init_e8_tables",
    "w4_linear",
    "w8_linear",
    "e8_linear",
    "fwht_block",
    "lrq_u_add",
    "e8_lrq_linear",
    "w4_lrq_linear",
    "w8_lrq_linear",
    "fwht_e8_linear",
    "fwht_e8_lrq_linear",
    "fwht_w4_linear",
    "fwht_w8_linear",
    "_chunk_m_threshold",
    "_compute_chunk_n",
    "e8_encode_block_f32",
    "e8_1p0_encode_block_f32",
    "e8_group_scale_f32",
    "obq_scalar_block_f32",
    "rtn_groupwise_f32",
    "refit_scales_cd_f32",
    "trellis_col_obq_cuda",
]
