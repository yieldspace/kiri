"""Zero-nvcc NVRTC + CUDA Driver API backend for fused GPU Col-Trellis OBQ.

Implements Blocked Group-Size TensorCore OBQ (mathematically identical to 1-col Reverse-
Cholesky OBQ):
  - Each NVRTC kernel processes one group `[c0, c1)` (default 64 cols) with bank-conflict-
    free transposed-LUT/state SMEM Viterbi, bit-packed SMEM backpointers, and intra-group
    only OBQ updates (w_grp fits in L1 cache!).
  - Between groups, a single cuBLAS TensorCore SGEMM applies the exact accumulated error
    update `W[:, :c0] += E_grp @ K_mat[c0:c1, :c0]` across all GPU SMs simultaneously.
  - For RTN (`L_diag is None`), all `(n_tiles, n_groups)` blocks launch in parallel in a
    single 2D grid across all SMs.
"""

from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

_KERNEL_SRC = r"""
__device__ __forceinline__ int dev_trellis_tile_bytes(int tile_rows, int L, int k_bits) {
    const int tile_steps = (tile_rows + 1) >> 1;
    const int state_bits = L - k_bits;
    const int total_bits = state_bits + tile_steps * k_bits;
    return (total_bits + 7) >> 3;
}

__device__ __forceinline__ void dev_pack_bits_lsb(
    unsigned char* dst, int bit_pos, unsigned int val, int n_bits
) {
    const int byte_idx = bit_pos >> 3;
    const int bit_off = bit_pos & 7;
    const unsigned int v = val << bit_off;
    dst[byte_idx] |= (unsigned char)(v & 0xFFu);
    if (bit_off + n_bits > 8) {
        dst[byte_idx + 1] |= (unsigned char)((v >> 8) & 0xFFu);
    }
    if (bit_off + n_bits > 16) {
        dst[byte_idx + 2] |= (unsigned char)((v >> 16) & 0xFFu);
    }
}

// Processes a single group `gi` = [c0, c1) for tile `p = blockIdx.x`.
// When launched with gridDim.y == 1 (OBQ mode), gi = gi_start and intra-group OBQ updates
// columns [c0, k) while emitting E_grp[r, k - c0] for the inter-group cuBLAS GEMM update.
// When launched with gridDim.y == n_groups (RTN mode), gi = blockIdx.y runs all groups in parallel!
template <int L_BITS, int K_BITS>
__device__ __forceinline__ void trellis_col_group_f32_impl(
    const float* __restrict__ w_in,
    const float* __restrict__ L_diag,
    const float* __restrict__ K_mat,
    const float* __restrict__ g_diag,
    const int* __restrict__ col_perm,
    const float* __restrict__ lut,
    float* __restrict__ w_grp_buf,
    float* __restrict__ E_grp_out,
    int n_out,
    int K,
    int tile_n,
    int group_size,
    int gi_base,
    float rd_scale,
    float* __restrict__ out_scales,
    unsigned char* __restrict__ out_codes_packed,
    float* __restrict__ out_u
) {
    constexpr int STATE_BITS = L_BITS - K_BITS;
    constexpr int NUM_STATES = 1 << STATE_BITS;
    constexpr int STATE_MASK = NUM_STATES - 1;
    constexpr int BRANCH = 1 << K_BITS;
    constexpr int LUT_SIZE = 1 << L_BITS;
    constexpr int G = (STATE_BITS >= K_BITS) ? (NUM_STATES >> K_BITS) : 1;
    constexpr int G_MASK = G - 1;
    constexpr int G_STRIDE = G + 1;
    constexpr int BUF_LEN = BRANCH * G_STRIDE;

    const int p = blockIdx.x;
    const int gi = gi_base + blockIdx.y;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int r0 = p * tile_n;
    if (r0 >= n_out) return;

    const int c0 = gi * group_size;
    if (c0 >= K) return;
    const int c1 = (c0 + group_size < K) ? (c0 + group_size) : K;
    const int g_len = c1 - c0;

    const int tile_rows = (r0 + tile_n <= n_out) ? tile_n : (n_out - r0);
    const int full_steps = tile_rows >> 1;
    const int tile_steps = (tile_rows + 1) >> 1;
    const bool has_odd = (tile_rows & 1) != 0;
    const int n_full = n_out / tile_n;
    const int rem = n_out % tile_n;
    const int tb_full = dev_trellis_tile_bytes(tile_n, L_BITS, K_BITS);
    const int tb_last = (rem > 0) ? dev_trellis_tile_bytes(rem, L_BITS, K_BITS) : 0;
    const int tb = (p < n_full) ? tb_full : tb_last;
    const unsigned long long full_region_bytes =
        (unsigned long long)n_full * (unsigned long long)K * (unsigned long long)tb_full;
    const unsigned long long tile_base = (p < n_full)
        ? ((unsigned long long)p * (unsigned long long)K * (unsigned long long)tb_full)
        : full_region_bytes;
    const int n_groups = (K + group_size - 1) / group_size;
    const bool use_obq = (L_diag != nullptr && K_mat != nullptr);

    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int n_warps = bdim >> 5;

    __shared__ float sh_lut0_t[LUT_SIZE];
    __shared__ float sh_lut1_t[LUT_SIZE];
    __shared__ float sh_buf0[BUF_LEN];
    __shared__ float sh_buf1[BUF_LEN];
    __shared__ float sh_srow[256];
    __shared__ float sh_wcol[256];
    __shared__ float sh_ucol[256];
    __shared__ float sh_erow[256];
    __shared__ unsigned char sh_bsteps[128];
    __shared__ unsigned char sh_pack[128];
    __shared__ float sh_warp_val[32];
    __shared__ int sh_warp_idx[32];
    extern __shared__ unsigned char sh_bp[];

    // 1. Load LUT transposed into sh_lut{0,1}_t[low * NUM_STATES + s_next] (0 bank conflicts!)
    for (int w = tid; w < LUT_SIZE; w += bdim) {
        const int s_next = w >> K_BITS;
        const int low = w & (BRANCH - 1);
        const int dst_idx = low * NUM_STATES + s_next;
        sh_lut0_t[dst_idx] = lut[2 * w + 0];
        sh_lut1_t[dst_idx] = lut[2 * w + 1];
    }

    // 2. Load ONLY this group's `[g_len, tile_rows]` slice into column-major w_tile (64 KB -> L1!)
    //    In RTN mode (gridDim.y > 1), each block reads w_in directly with zero scratch buffer needed.
    float* w_tile = use_obq
        ? (w_grp_buf + (unsigned long long)p * (unsigned long long)group_size * (unsigned long long)tile_n)
        : nullptr;
    const int row_id = tid & 255;
    const int col_grp = tid >> 8;
    const int n_col_grps = bdim >> 8;
    if (use_obq && row_id < tile_rows) {
        const float* src_row = w_in + (unsigned long long)(r0 + row_id) * (unsigned long long)K + c0;
        for (int lj = col_grp; lj < g_len; lj += n_col_grps) {
            w_tile[(unsigned long long)lj * (unsigned long long)tile_rows + row_id] = src_row[lj];
        }
    }
    __syncthreads();

    // 3. Compute group scale ONCE per group
    const int orig_k_first = col_perm ? col_perm[c1 - 1] : (c1 - 1);
    const int orig_gi = orig_k_first / group_size;
    if (tid < tile_rows) {
        float a = 1e-8f;
        const float* src_row = w_in + (unsigned long long)(r0 + tid) * (unsigned long long)K + c0;
        if (g_diag != nullptr) {
            float denom = 0.0f;
            float acc = 0.0f;
            for (int lj = 0; lj < g_len; ++lj) {
                float gd = g_diag[c0 + lj];
                if (gd > 0.0f) {
                    denom += gd;
                    float wv = use_obq
                        ? w_tile[(unsigned long long)lj * (unsigned long long)tile_rows + tid]
                        : src_row[lj];
                    acc = fmaf(wv * wv, gd, acc);
                }
            }
            denom = (denom > 1e-30f) ? denom : 1e-30f;
            a = rd_scale * sqrtf(acc / denom);
        } else {
            float acc = 0.0f;
            for (int lj = 0; lj < g_len; ++lj) {
                float wv = use_obq
                    ? w_tile[(unsigned long long)lj * (unsigned long long)tile_rows + tid]
                    : src_row[lj];
                acc = fmaf(wv, wv, acc);
            }
            a = rd_scale * sqrtf(acc / (float)g_len);
        }
        if (!(a > 1e-8f)) a = 1e-8f;
        sh_srow[tid] = a;
        out_scales[(unsigned long long)(r0 + tid) * (unsigned long long)n_groups + (unsigned long long)orig_gi] = a;
    }

    const int my_out_idx = (STATE_BITS >= K_BITS)
        ? ((tid & (BRANCH - 1)) * G_STRIDE + (tid >> K_BITS))
        : tid;
    const int my_prev_hi = (STATE_BITS >= K_BITS) ? (tid & G_MASK) : 0;

    // 4. Reverse column sweep within group [c0, c1)
    for (int lk = g_len - 1; lk >= 0; --lk) {
        const int k = c0 + lk;
        const int orig_k = col_perm ? col_perm[k] : k;

        if (tid < tile_rows) {
            sh_wcol[tid] = use_obq
                ? w_tile[(unsigned long long)lk * (unsigned long long)tile_rows + tid]
                : w_in[(unsigned long long)(r0 + tid) * (unsigned long long)K + k];
        }
        if (tid < NUM_STATES) {
            sh_buf0[my_out_idx] = 0.0f;
        }
        __syncthreads();

        // Viterbi DP
        unsigned int bp_pack = 0u;
        for (int t = 0; t < full_steps; ++t) {
            const float* prev_buf = (t & 1) ? sh_buf1 : sh_buf0;
            float* cur_buf = (t & 1) ? sh_buf0 : sh_buf1;
            const int i0 = 2 * t;
            const float a0 = sh_srow[i0];
            const float nw0 = -sh_wcol[i0];
            const float a1 = sh_srow[i0 + 1];
            const float nw1 = -sh_wcol[i0 + 1];

            float best_c = 1e38f;
            if (tid < NUM_STATES) {
                int best_low = 0;
                #pragma unroll
                for (int low = 0; low < BRANCH; ++low) {
                    const int lidx = low * NUM_STATES + tid;
                    const int pidx = (STATE_BITS >= K_BITS)
                        ? (low * G_STRIDE + my_prev_hi)
                        : (((tid << K_BITS) | low) & STATE_MASK);
                    const float e0 = fmaf(a0, sh_lut0_t[lidx], nw0);
                    const float e1 = fmaf(a1, sh_lut1_t[lidx], nw1);
                    const float c = fmaf(e1, e1, fmaf(e0, e0, prev_buf[pidx]));
                    if (c < best_c) {
                        best_c = c;
                        best_low = low;
                    }
                }
                cur_buf[my_out_idx] = best_c;

                if constexpr (K_BITS == 2) {
                    const int slot = t & 3;
                    bp_pack |= ((unsigned int)best_low) << (slot * 2);
                    if (slot == 3 || t + 1 == tile_steps) {
                        sh_bp[(t >> 2) * NUM_STATES + tid] = (unsigned char)bp_pack;
                        bp_pack = 0u;
                    }
                } else if constexpr (K_BITS <= 4) {
                    const int slot = t & 1;
                    bp_pack |= ((unsigned int)best_low) << (slot * 4);
                    if (slot == 1 || t + 1 == tile_steps) {
                        sh_bp[(t >> 1) * NUM_STATES + tid] = (unsigned char)bp_pack;
                        bp_pack = 0u;
                    }
                } else {
                    sh_bp[t * NUM_STATES + tid] = (unsigned char)best_low;
                }
            }

            if ((t & 31) == 31) {
                float v = (tid < NUM_STATES) ? best_c : 1e38f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v = fminf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
                }
                if (lane == 0) sh_warp_val[warp_id] = v;
                __syncthreads();
                if (warp_id == 0) {
                    float wv = (lane < n_warps) ? sh_warp_val[lane] : 1e38f;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        wv = fminf(wv, __shfl_down_sync(0xFFFFFFFFu, wv, off));
                    }
                    if (lane == 0) sh_warp_val[0] = (wv > 0.0f && wv < 1e30f) ? wv : 0.0f;
                }
                __syncthreads();
                if (tid < NUM_STATES) {
                    cur_buf[my_out_idx] = best_c - sh_warp_val[0];
                }
            }
            __syncthreads();
        }

        if (has_odd) {
            const int t = full_steps;
            const float* prev_buf = (t & 1) ? sh_buf1 : sh_buf0;
            float* cur_buf = (t & 1) ? sh_buf0 : sh_buf1;
            const int i0 = 2 * t;
            const float a0 = sh_srow[i0];
            const float nw0 = -sh_wcol[i0];
            if (tid < NUM_STATES) {
                float best_c = 1e38f;
                int best_low = 0;
                #pragma unroll
                for (int low = 0; low < BRANCH; ++low) {
                    const int lidx = low * NUM_STATES + tid;
                    const int pidx = (STATE_BITS >= K_BITS)
                        ? (low * G_STRIDE + my_prev_hi)
                        : (((tid << K_BITS) | low) & STATE_MASK);
                    const float e0 = fmaf(a0, sh_lut0_t[lidx], nw0);
                    const float c = fmaf(e0, e0, prev_buf[pidx]);
                    if (c < best_c) {
                        best_c = c;
                        best_low = low;
                    }
                }
                cur_buf[my_out_idx] = best_c;
                if constexpr (K_BITS == 2) {
                    const int slot = t & 3;
                    bp_pack |= ((unsigned int)best_low) << (slot * 2);
                    sh_bp[(t >> 2) * NUM_STATES + tid] = (unsigned char)bp_pack;
                } else if constexpr (K_BITS <= 4) {
                    const int slot = t & 1;
                    bp_pack |= ((unsigned int)best_low) << (slot * 4);
                    sh_bp[(t >> 1) * NUM_STATES + tid] = (unsigned char)bp_pack;
                } else {
                    sh_bp[t * NUM_STATES + tid] = (unsigned char)best_low;
                }
            }
            __syncthreads();
        }

        // Argmin terminal state
        const float* final_buf = (tile_steps & 1) ? sh_buf1 : sh_buf0;
        float best_end = (tid < NUM_STATES) ? final_buf[my_out_idx] : 1e38f;
        int best_s = (tid < NUM_STATES) ? tid : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float v2 = __shfl_down_sync(0xFFFFFFFFu, best_end, off);
            int s2 = __shfl_down_sync(0xFFFFFFFFu, best_s, off);
            if (v2 < best_end || (v2 == best_end && s2 < best_s)) {
                best_end = v2;
                best_s = s2;
            }
        }
        if (lane == 0) {
            sh_warp_val[warp_id] = best_end;
            sh_warp_idx[warp_id] = best_s;
        }
        __syncthreads();
        if (warp_id == 0) {
            float wv = (lane < n_warps) ? sh_warp_val[lane] : 1e38f;
            int ws = (lane < n_warps) ? sh_warp_idx[lane] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float v2 = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                int s2 = __shfl_down_sync(0xFFFFFFFFu, ws, off);
                if (v2 < wv || (v2 == wv && s2 < ws)) {
                    wv = v2;
                    ws = s2;
                }
            }
            if (lane == 0) sh_warp_idx[0] = ws;
        }
        __syncthreads();

        // All-SMEM backtrack + pack
        if (tid < tb) sh_pack[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            int s = sh_warp_idx[0];
            for (int t = tile_steps - 1; t >= 0; --t) {
                int low;
                if constexpr (K_BITS == 2) {
                    unsigned char byte_v = sh_bp[(t >> 2) * NUM_STATES + s];
                    low = (byte_v >> ((t & 3) * 2)) & 3;
                } else if constexpr (K_BITS <= 4) {
                    unsigned char byte_v = sh_bp[(t >> 1) * NUM_STATES + s];
                    low = (byte_v >> ((t & 1) * 4)) & 15;
                } else {
                    low = (int)sh_bp[t * NUM_STATES + s];
                }
                const int w = (s << K_BITS) | low;
                const int lidx = low * NUM_STATES + s;
                sh_bsteps[t] = (unsigned char)(w >> STATE_BITS);
                const int i0 = 2 * t;
                sh_ucol[i0] = sh_lut0_t[lidx];
                if (i0 + 1 < tile_rows) sh_ucol[i0 + 1] = sh_lut1_t[lidx];
                s = w & STATE_MASK;
            }
            dev_pack_bits_lsb(sh_pack, 0, (unsigned int)s, STATE_BITS);
            for (int t = 0; t < tile_steps; ++t) {
                dev_pack_bits_lsb(sh_pack, STATE_BITS + t * K_BITS, (unsigned int)sh_bsteps[t], K_BITS);
            }
        }
        __syncthreads();

        // Coalesced write of packed codes, out_u, and E_grp_out[r0 + tid, lk]
        if (tid < tb) {
            out_codes_packed[tile_base + (unsigned long long)orig_k * (unsigned long long)tb + tid] = sh_pack[tid];
        }
        if (tid < tile_rows) {
            const float u_val = sh_ucol[tid];
            out_u[(unsigned long long)(r0 + tid) * (unsigned long long)K + (unsigned long long)orig_k] = u_val;
            if (use_obq) {
                const float er = fmaf(u_val, sh_srow[tid], -sh_wcol[tid]) * L_diag[k];
                sh_erow[tid] = er;
                if (E_grp_out != nullptr) {
                    E_grp_out[(unsigned long long)(r0 + tid) * (unsigned long long)g_len + lk] = er;
                }
            }
        }
        __syncthreads();

        // Intra-group ONLY OBQ update: j in [0, lk) (at most 63 cols -> L1 resident, <0.5ms total!)
        if (use_obq && lk > 0 && row_id < tile_rows) {
            const float er = sh_erow[row_id];
            const float* k_row = K_mat + (unsigned long long)k * (unsigned long long)K + c0;
            const unsigned long long tr = (unsigned long long)tile_rows;
            float* w_col = w_tile + row_id;
            for (int lj = col_grp; lj < lk; lj += n_col_grps) {
                w_col[(unsigned long long)lj * tr] = fmaf(er, k_row[lj], w_col[(unsigned long long)lj * tr]);
            }
        }
        __syncthreads();
    }
}

#define DEFINE_TRELLIS_GROUP_KERNEL(L_VAL, K_VAL) \
extern "C" __global__ void kiri_nvrtc_trellis_grp_L##L_VAL##_K##K_VAL( \
    const float* __restrict__ w_in, \
    const float* __restrict__ L_diag, \
    const float* __restrict__ K_mat, \
    const float* __restrict__ g_diag, \
    const int* __restrict__ col_perm, \
    const float* __restrict__ lut, \
    float* __restrict__ w_grp_buf, \
    float* __restrict__ E_grp_out, \
    int n_out, int K, int tile_n, int group_size, int gi_base, float rd_scale, \
    float* __restrict__ out_scales, \
    unsigned char* __restrict__ out_codes_packed, \
    float* __restrict__ out_u \
) { \
    trellis_col_group_f32_impl<L_VAL, K_VAL>( \
        w_in, L_diag, K_mat, g_diag, col_perm, lut, w_grp_buf, E_grp_out, \
        n_out, K, tile_n, group_size, gi_base, rd_scale, out_scales, out_codes_packed, out_u \
    ); \
}

DEFINE_TRELLIS_GROUP_KERNEL(12, 2)
DEFINE_TRELLIS_GROUP_KERNEL(12, 3)
DEFINE_TRELLIS_GROUP_KERNEL(12, 4)
DEFINE_TRELLIS_GROUP_KERNEL(12, 5)
DEFINE_TRELLIS_GROUP_KERNEL(12, 6)
DEFINE_TRELLIS_GROUP_KERNEL(11, 2)
DEFINE_TRELLIS_GROUP_KERNEL(11, 3)
DEFINE_TRELLIS_GROUP_KERNEL(11, 4)
DEFINE_TRELLIS_GROUP_KERNEL(10, 2)
DEFINE_TRELLIS_GROUP_KERNEL(10, 3)
DEFINE_TRELLIS_GROUP_KERNEL(10, 4)
"""

_SUPPORTED_PAIRS = {
    (12, 2), (12, 3), (12, 4), (12, 5), (12, 6),
    (11, 2), (11, 3), (11, 4),
    (10, 2), (10, 3), (10, 4),
}

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

_LOCK = threading.RLock()
_LIBCUDA: Optional[ctypes.CDLL] = None
_LIBNVRTC: Optional[ctypes.CDLL] = None
_NVRTC_VER: Tuple[int, int] = (0, 0)
_INIT_CHECKED = False
_INIT_ERROR: Optional[str] = None
_LOADED_MODS: Dict[Tuple[int, int], Tuple[ctypes.c_void_p, Dict[Tuple[int, int], ctypes.c_void_p]]] = {}


def _find_nvrtc_lib() -> Optional[str]:
    candidates = []
    cuda_ver = getattr(torch.version, "cuda", None) or ""
    major = cuda_ver.split(".")[0] if cuda_ver else ""
    for sp in sys.path:
        if not sp or not os.path.isdir(sp):
            continue
        nv_root = os.path.join(sp, "nvidia")
        if os.path.isdir(nv_root):
            if major:
                candidates.extend(sorted(glob.glob(os.path.join(nv_root, f"cu{major}", "lib", "libnvrtc.so*"))))
                candidates.extend(sorted(glob.glob(os.path.join(nv_root, "**", f"libnvrtc.so.{major}*"), recursive=True)))
            candidates.extend(sorted(glob.glob(os.path.join(nv_root, "**", "libnvrtc.so*"), recursive=True)))
    filtered = [p for p in candidates if "builtins" not in os.path.basename(p) and ".alt." not in os.path.basename(p)]
    if filtered:
        return filtered[0]
    for name in ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"):
        try:
            ctypes.CDLL(name)
            return name
        except OSError:
            continue
    return None


def _ensure_driver_and_nvrtc() -> bool:
    global _LIBCUDA, _LIBNVRTC, _NVRTC_VER, _INIT_CHECKED, _INIT_ERROR
    if _INIT_CHECKED:
        return _LIBCUDA is not None and _LIBNVRTC is not None
    with _LOCK:
        if _INIT_CHECKED:
            return _LIBCUDA is not None and _LIBNVRTC is not None
        _INIT_CHECKED = True
        if not torch.cuda.is_available():
            _INIT_ERROR = "CUDA not available"
            return False
        try:
            libcuda = ctypes.CDLL("libcuda.so.1")
            libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
            libcuda.cuModuleLoadData.restype = ctypes.c_int
            libcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
            libcuda.cuModuleGetFunction.restype = ctypes.c_int
            libcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            libcuda.cuFuncSetAttribute.restype = ctypes.c_int
            libcuda.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            libcuda.cuLaunchKernel.restype = ctypes.c_int
        except Exception as exc:
            _INIT_ERROR = f"libcuda.so.1 load failed: {exc}"
            return False

        nvrtc_path = _find_nvrtc_lib()
        if nvrtc_path is None:
            _INIT_ERROR = "libnvrtc.so not found"
            return False
        try:
            libnvrtc = ctypes.CDLL(nvrtc_path)
            libnvrtc.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
            libnvrtc.nvrtcVersion.restype = ctypes.c_int
            libnvrtc.nvrtcCreateProgram.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_char_p),
            ]
            libnvrtc.nvrtcCreateProgram.restype = ctypes.c_int
            libnvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            libnvrtc.nvrtcCompileProgram.restype = ctypes.c_int
            libnvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            libnvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
            libnvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            libnvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
            libnvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            libnvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
            libnvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            libnvrtc.nvrtcGetPTX.restype = ctypes.c_int
            libnvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
            libnvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

            maj, minv = ctypes.c_int(0), ctypes.c_int(0)
            libnvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(minv))
            _NVRTC_VER = (int(maj.value), int(minv.value))
            _LIBCUDA = libcuda
            _LIBNVRTC = libnvrtc
            return True
        except Exception as exc:
            _INIT_ERROR = f"libnvrtc load failed ({nvrtc_path}): {exc}"
            return False


def is_available() -> bool:
    return _ensure_driver_and_nvrtc()


def supports_spec(L: int, k_bits: int, tile_n: int) -> bool:
    return (int(L), int(k_bits)) in _SUPPORTED_PAIRS and 0 < int(tile_n) <= 256


def _compile_ptx(cc: int) -> bytes:
    assert _LIBNVRTC is not None
    arch_cc = cc
    if _NVRTC_VER[0] < 13 and arch_cc >= 120:
        arch_cc = 90
    digest = hashlib.sha256(f"{_KERNEL_SRC}|compute_{arch_cc}|nvrtc{_NVRTC_VER}".encode("utf-8")).hexdigest()[:16]
    cache_dir = Path.home() / ".cache" / "kiri_kernels"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ptx_path = cache_dir / f"kiri_trellis_obq_v4_{digest}_compute{arch_cc}.ptx"
    if ptx_path.is_file():
        return ptx_path.read_bytes()

    prog = ctypes.c_void_p()
    src_bytes = _KERNEL_SRC.encode("utf-8")
    rc = _LIBNVRTC.nvrtcCreateProgram(
        ctypes.byref(prog), src_bytes, b"kiri_trellis_obq.cu", 0, None, None
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed with rc={rc}")
    try:
        opts_list = [f"--gpu-architecture=compute_{arch_cc}".encode("utf-8"), b"-std=c++17"]
        opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
        rc = _LIBNVRTC.nvrtcCompileProgram(prog, len(opts_list), opts)
        if rc != 0:
            log_sz = ctypes.c_size_t(0)
            _LIBNVRTC.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, log_sz.value))
            _LIBNVRTC.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(f"nvrtcCompileProgram failed (rc={rc}):\n{buf.value.decode('utf-8', 'replace')}")
        ptx_sz = ctypes.c_size_t(0)
        rc = _LIBNVRTC.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
        if rc != 0:
            raise RuntimeError(f"nvrtcGetPTXSize failed (rc={rc})")
        ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
        rc = _LIBNVRTC.nvrtcGetPTX(prog, ptx_buf)
        if rc != 0:
            raise RuntimeError(f"nvrtcGetPTX failed (rc={rc})")
        ptx_bytes = bytes(ptx_buf.raw)
        try:
            tmp = ptx_path.with_suffix(".ptx.tmp")
            tmp.write_bytes(ptx_bytes)
            os.replace(str(tmp), str(ptx_path))
        except OSError:
            pass
        return ptx_bytes
    finally:
        _LIBNVRTC.nvrtcDestroyProgram(ctypes.byref(prog))


def _get_func(dev: torch.device, L: int, k_bits: int) -> ctypes.c_void_p:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    maj, minv = torch.cuda.get_device_capability(dev_idx)
    cc = maj * 10 + minv
    key = (dev_idx, cc)
    cached = _LOADED_MODS.get(key)
    if cached is not None:
        return cached[1][(L, k_bits)]
    with _LOCK:
        cached = _LOADED_MODS.get(key)
        if cached is not None:
            return cached[1][(L, k_bits)]
        if not _ensure_driver_and_nvrtc():
            raise RuntimeError(f"NVRTC backend unavailable: {_INIT_ERROR}")
        assert _LIBCUDA is not None
        ptx = _compile_ptx(cc)
        with torch.cuda.device(dev_idx):
            _ = torch.cuda.current_stream(dev_idx)
            mod = ctypes.c_void_p()
            ptx_buf = ctypes.create_string_buffer(ptx)
            rc = _LIBCUDA.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(ptx_buf, ctypes.c_void_p))
            if rc != 0:
                raise RuntimeError(f"cuModuleLoadData failed with CUDA error {rc}")
            funcs: Dict[Tuple[int, int], ctypes.c_void_p] = {}
            for lv, kv in _SUPPORTED_PAIRS:
                fn = ctypes.c_void_p()
                sym = f"kiri_nvrtc_trellis_grp_L{lv}_K{kv}".encode("utf-8")
                rc = _LIBCUDA.cuModuleGetFunction(ctypes.byref(fn), mod, sym)
                if rc != 0:
                    raise RuntimeError(f"cuModuleGetFunction({sym!r}) failed with CUDA error {rc}")
                _LIBCUDA.cuFuncSetAttribute(fn, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 49152)
                funcs[(lv, kv)] = fn
            _LOADED_MODS[key] = (mod, funcs)
            return funcs[(L, k_bits)]


def _dynamic_bp_bytes(L: int, k_bits: int, tile_n: int) -> int:
    num_states = 1 << (L - k_bits)
    tile_steps = (tile_n + 1) // 2
    if k_bits == 2:
        rows = (tile_steps + 3) // 4
    elif k_bits <= 4:
        rows = (tile_steps + 1) // 2
    else:
        rows = tile_steps
    return rows * num_states


def trellis_col_obq_nvrtc(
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
    """Launch Blocked Group-Size TensorCore OBQ (or 2D-grid parallel RTN) on `w_in.device`."""
    dev = w_in.device
    n_out, K = int(w_in.shape[0]), int(w_in.shape[1])
    use_obq = L_diag is not None and K_mat is not None

    # In OBQ mode, clone `w_c` because inter-group cuBLAS GEMM updates `w_c[:, :c0]` in-place.
    w_c = w_in.to(device=dev, dtype=torch.float32).contiguous()
    if use_obq:
        w_c = w_c.clone()
    lut_c = lut.to(device=dev, dtype=torch.float32).contiguous()
    ld_c = L_diag.to(device=dev, dtype=torch.float32).contiguous() if L_diag is not None else None
    km_c = K_mat.to(device=dev, dtype=torch.float32).contiguous() if K_mat is not None else None
    gd_c = g_diag.to(device=dev, dtype=torch.float32).contiguous() if g_diag is not None else None
    cp_c = col_perm.to(device=dev, dtype=torch.int32).contiguous() if col_perm is not None else None

    n_tiles = (n_out + tile_n - 1) // tile_n
    num_states = 1 << (L - k_bits)
    block_threads = max(256, num_states)
    dyn_smem = _dynamic_bp_bytes(L, k_bits, tile_n)

    out_scales = torch.empty((n_out, n_groups), dtype=torch.float32, device=dev)
    out_codes = torch.zeros(code_bytes, dtype=torch.uint8, device=dev)
    out_u = torch.empty((n_out, K), dtype=torch.float32, device=dev)

    fn = _get_func(dev, int(L), int(k_bits))
    assert _LIBCUDA is not None

    a_w = ctypes.c_void_p(w_c.data_ptr())
    a_ld = ctypes.c_void_p(ld_c.data_ptr() if ld_c is not None else 0)
    a_km = ctypes.c_void_p(km_c.data_ptr() if km_c is not None else 0)
    a_gd = ctypes.c_void_p(gd_c.data_ptr() if gd_c is not None else 0)
    a_cp = ctypes.c_void_p(cp_c.data_ptr() if cp_c is not None else 0)
    a_lut = ctypes.c_void_p(lut_c.data_ptr())
    a_nout = ctypes.c_int(n_out)
    a_K = ctypes.c_int(K)
    a_tn = ctypes.c_int(int(tile_n))
    a_gs = ctypes.c_int(int(group_size))
    a_rd = ctypes.c_float(float(rd_scale))
    a_sc = ctypes.c_void_p(out_scales.data_ptr())
    a_cd = ctypes.c_void_p(out_codes.data_ptr())
    a_u = ctypes.c_void_p(out_u.data_ptr())

    with torch.cuda.device(dev):
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if not use_obq:
            # RTN mode: launch ALL (n_tiles x n_groups) blocks in parallel across all SMs!
            a_wg = ctypes.c_void_p(0)
            a_eg = ctypes.c_void_p(0)
            a_gi = ctypes.c_int(0)
            params = (ctypes.c_void_p * 17)(
                ctypes.addressof(a_w), ctypes.addressof(a_ld), ctypes.addressof(a_km),
                ctypes.addressof(a_gd), ctypes.addressof(a_cp), ctypes.addressof(a_lut),
                ctypes.addressof(a_wg), ctypes.addressof(a_eg),
                ctypes.addressof(a_nout), ctypes.addressof(a_K), ctypes.addressof(a_tn),
                ctypes.addressof(a_gs), ctypes.addressof(a_gi), ctypes.addressof(a_rd),
                ctypes.addressof(a_sc), ctypes.addressof(a_cd), ctypes.addressof(a_u),
            )
            rc = _LIBCUDA.cuLaunchKernel(
                fn, int(n_tiles), int(n_groups), 1,
                int(block_threads), 1, 1, int(dyn_smem),
                stream, params, None,
            )
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel(RTN L{L}_K{k_bits}) failed with CUDA error {rc}")
        else:
            # Blocked Group-Size TensorCore OBQ:
            #   1. Intra-group Viterbi + intra-group OBQ (only <=64 cols, L1 resident)
            #   2. Single cuBLAS TensorCore SGEMM: w_c[:, :c0] += E_grp @ K_mat[c0:c1, :c0]
            assert km_c is not None
            w_grp_buf = torch.empty((n_tiles, group_size, tile_n), dtype=torch.float32, device=dev)
            E_grp_full = torch.empty((n_out, group_size), dtype=torch.float32, device=dev)
            a_wg = ctypes.c_void_p(w_grp_buf.data_ptr())

            for gi in range(n_groups - 1, -1, -1):
                c0 = gi * group_size
                c1 = min(K, c0 + group_size)
                g_len = c1 - c0
                e_buf = E_grp_full[:, :g_len] if g_len == group_size else torch.empty((n_out, g_len), dtype=torch.float32, device=dev)
                a_eg = ctypes.c_void_p(e_buf.data_ptr() if c0 > 0 else 0)
                a_gi = ctypes.c_int(gi)
                params = (ctypes.c_void_p * 17)(
                    ctypes.addressof(a_w), ctypes.addressof(a_ld), ctypes.addressof(a_km),
                    ctypes.addressof(a_gd), ctypes.addressof(a_cp), ctypes.addressof(a_lut),
                    ctypes.addressof(a_wg), ctypes.addressof(a_eg),
                    ctypes.addressof(a_nout), ctypes.addressof(a_K), ctypes.addressof(a_tn),
                    ctypes.addressof(a_gs), ctypes.addressof(a_gi), ctypes.addressof(a_rd),
                    ctypes.addressof(a_sc), ctypes.addressof(a_cd), ctypes.addressof(a_u),
                )
                rc = _LIBCUDA.cuLaunchKernel(
                    fn, int(n_tiles), 1, 1,
                    int(block_threads), 1, 1, int(dyn_smem),
                    stream, params, None,
                )
                if rc != 0:
                    raise RuntimeError(f"cuLaunchKernel(OBQ L{L}_K{k_bits} gi={gi}) failed with CUDA error {rc}")
                if c0 > 0:
                    # Exact algebraic equivalence to 1-col Reverse-Cholesky OBQ via cuBLAS GEMM!
                    w_c[:, :c0].addmm_(e_buf, km_c[c0:c1, :c0])

    return out_codes, out_scales.double(), out_u.double()
