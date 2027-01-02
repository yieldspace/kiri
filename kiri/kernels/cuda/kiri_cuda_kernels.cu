// KIRI Offline Quantization CUDA Kernels (RTX 5090 Hardware-Limit Edition)
// Contains ONLY the 6 offline quantization / encoding / scale-refit CUDA kernels:
//   - kiri_cuda_e8_encode_block_f32
//   - kiri_cuda_e8_1p0_encode_block_f32
//   - kiri_cuda_e8_group_scale_f32
//   - kiri_cuda_obq_scalar_block_f32
//   - kiri_cuda_rtn_groupwise_f32
//   - kiri_cuda_refit_scales_cd_f32
//
// All inference runtime CUDA kernels live in `kiri-runtime` (`kiri_runtime.kernels.cuda_backend`).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace {

static constexpr int KIRI_DT_F32 = 0;
static constexpr int KIRI_DT_F16 = 1;
static constexpr int KIRI_DT_BF16 = 2;
static constexpr int KIRI_DT_I8 = 3;

__device__ __forceinline__ bool is_aligned(const void* ptr, size_t align) {
    return (reinterpret_cast<uintptr_t>(ptr) & (align - 1)) == 0;
}

__device__ __forceinline__ float ld_scale_rt(const void* ptr, int64_t idx, int s_dtype) {
    if (s_dtype == KIRI_DT_F16) return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    return __ldg(static_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ float ld_zero_rt(const void* ptr, int64_t idx, int z_dtype) {
    if (ptr == nullptr) return 0.0f;
    if (z_dtype == KIRI_DT_F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    } else if (z_dtype == KIRI_DT_F32) {
        return static_cast<const float*>(ptr)[idx];
    } else {
        return static_cast<float>(static_cast<const int8_t*>(ptr)[idx]);
    }
}

// Index 0 -> k=3, 1 -> k=4, 2 -> k=5, 3 -> k=6
__constant__ int KIRI_E8_RADICES[4][8] = {
    {2, 2, 2, 2, 4, 4, 4, 4}, // k=3
    {4, 4, 4, 4, 4, 4, 4, 4}, // k=4
    {4, 4, 4, 4, 8, 8, 8, 8}, // k=5
    {8, 8, 8, 8, 8, 8, 8, 8}  // k=6
};

__constant__ int KIRI_E8_BIT_SHIFTS[4][8] = {
    {0, 1, 2, 3, 4, 6, 8, 10},    // k=3
    {0, 2, 4, 6, 8, 10, 12, 14},  // k=4
    {0, 2, 4, 6, 8, 11, 14, 17},  // k=5
    {0, 3, 6, 9, 12, 15, 18, 21}  // k=6
};

// ============================================================================
// 8b. Fused Offline E8 Quantization Kernels (RTX 5090 Hardware-Limit Edition)
//     - kiri_cuda_e8_encode_block_f32: single-kernel CVP_E8 + 240-root whitened
//       refinement + ECVQ + 7-step bisection + exact FP64 mod-radix bit-packing
//     - kiri_cuda_e8_1p0_encode_block_f32: single-kernel 256-entry L_jj-whitened
//       argmin in shared memory
//     - kiri_cuda_e8_group_scale_f32: single-kernel 1D MSE clip-ratio scale
//       search for both k in {3,4,5,6} and k=2 (e8_1p0 2-shell single-scan)
// ============================================================================

// Exact inverse SNF/E8 basis matrices (verified bit-exact against kiri.seed_vq)
// Index 0 -> k=3, 1 -> k=4, 2 -> k=5, 3 -> k=6
__constant__ double KIRI_E8_B_TILDE_INV[4][8][8] = {
    // k=3
    {
        { 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0, -1.0,  0.0, -1.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0, -1.0,  1.0, -1.0,  0.0,  1.0,  0.0},
        { 0.5,  1.0,  0.0, -1.0,  0.0,  0.0, -1.0,  0.0},
        { 0.5,  1.0,  0.0, -1.0,  0.0,  1.0,  0.0,  0.0},
        { 0.5,  1.0,  0.0, -1.0,  1.0, -1.0, -2.0,  0.0},
        { 0.5,  1.0,  0.0, -1.0,  1.0, -1.0, -1.0,  2.0},
        {-3.5, -6.0,  2.0,  3.0,  0.0,  1.0,  3.0,  0.0}
    },
    // k=4
    {
        { 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0},
        {-3.5, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,  2.0}
    },
    // k=5
    {
        { 0.5, -1.0, -1.0,  2.0,  1.0,  0.0,  0.0,  0.0},
        { 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  0.0,  0.0,  1.0,  0.0, -1.0,  0.0,  1.0},
        { 0.5,  0.0,  1.0, -1.0, -1.0, -1.0,  0.0,  1.0},
        { 0.5,  0.0,  1.0, -1.0, -1.0, -1.0,  0.0,  2.0},
        { 0.5,  0.0,  1.0, -1.0,  0.0,  1.0,  0.0,  0.0},
        { 0.5,  0.0,  1.0, -1.0,  0.0,  2.0,  0.0, -3.0},
        {-3.5,  1.0, -3.0,  1.0,  1.0,  0.0,  2.0, -5.0}
    },
    // k=6
    {
        { 0.5,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0,  0.0},
        { 0.5,  1.0,  1.0,  1.0,  1.0,  1.0,  1.0,  0.0},
        {-3.5, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0,  2.0}
    }
};

// Exact rotated tie-breaker vectors: a_tie @ phi_inv_k (exact multiples of 2^-22)
__constant__ float KIRI_E8_A_TIE_ROT_ALL[4][8] = {
    {  -8.0f / 4194304.0f,   -4.0f / 4194304.0f,   -72.0f / 4194304.0f,   -36.0f / 4194304.0f,
     -648.0f / 4194304.0f, -324.0f / 4194304.0f, -5832.0f / 4194304.0f, -2916.0f / 4194304.0f}, // k=3
    {  -2.0f / 4194304.0f,   -6.0f / 4194304.0f,   -18.0f / 4194304.0f,   -54.0f / 4194304.0f,
     -162.0f / 4194304.0f, -486.0f / 4194304.0f, -1458.0f / 4194304.0f, -4374.0f / 4194304.0f}, // k=4
    {   2.0f / 4194304.0f,   -4.0f / 4194304.0f,    18.0f / 4194304.0f,   -36.0f / 4194304.0f,
      162.0f / 4194304.0f, -324.0f / 4194304.0f,  1458.0f / 4194304.0f, -2916.0f / 4194304.0f}, // k=5
    {   3.0f / 4194304.0f,   -1.0f / 4194304.0f,    27.0f / 4194304.0f,    -9.0f / 4194304.0f,
      243.0f / 4194304.0f,  -81.0f / 4194304.0f,  2187.0f / 4194304.0f,  -729.0f / 4194304.0f}  // k=6
};

// Device-cached E8 minimal roots (240 x 8, squared norm == 2.0) and unit-RMS e8_1p0 LUT (256 x 8)
__device__ alignas(16) float g_e8_roots_240[240 * 8];
__device__ alignas(16) float g_e8_k2_lut[256 * 8];

static std::atomic<uint64_t> g_e8_enc_dev_mask{0};
static std::mutex g_e8_enc_init_mu;

static int ensure_e8_encode_tables() {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
        if ((g_e8_enc_dev_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
            return 0;
        }
    }
    std::lock_guard<std::mutex> lock(g_e8_enc_init_mu);
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
        if ((g_e8_enc_dev_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
            return 0;
        }
    }
    const double inv_rms = 1.0 / std::sqrt(490.24 / 2048.0);
    float host_roots[240 * 8];
    float host_lut[256 * 8];
    int idx = 0;
    // 1. 112 integer roots: exact order matching _build_e8_roots_240_f64()
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            const double signs[2] = {-1.0, 1.0};
            for (int si = 0; si < 2; ++si) {
                for (int sj = 0; sj < 2; ++sj) {
                    float* rr = host_roots + idx * 8;
                    float* lr = host_lut + idx * 8;
                    for (int d = 0; d < 8; ++d) { rr[d] = 0.0f; lr[d] = 0.0f; }
                    rr[i] = static_cast<float>(signs[si]);
                    rr[j] = static_cast<float>(signs[sj]);
                    lr[i] = static_cast<float>(signs[si] * inv_rms);
                    lr[j] = static_cast<float>(signs[sj] * inv_rms);
                    ++idx;
                }
            }
        }
    }
    // 2. 128 half-integer roots
    for (int mask = 0; mask < 256; ++mask) {
        int pop = 0;
        for (int b = 0; b < 8; ++b) pop += (mask >> b) & 1;
        if ((pop & 1) == 0) {
            float* rr = host_roots + idx * 8;
            float* lr = host_lut + idx * 8;
            for (int d = 0; d < 8; ++d) {
                double val = ((mask >> d) & 1) ? -0.5 : 0.5;
                rr[d] = static_cast<float>(val);
                lr[d] = static_cast<float>(val * inv_rms);
            }
            ++idx;
        }
    }
    // 3. 16 inner-shell axes for e8_1p0 LUT
    for (int i = 0; i < 8; ++i) {
        const double signs[2] = {1.0, -1.0};
        for (int s = 0; s < 2; ++s) {
            float* lr = host_lut + idx * 8;
            for (int d = 0; d < 8; ++d) lr[d] = 0.0f;
            lr[i] = static_cast<float>(0.8 * signs[s] * inv_rms);
            ++idx;
        }
    }
    err = cudaMemcpyToSymbol(g_e8_roots_240, host_roots, sizeof(host_roots), 0, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemcpyToSymbol(g_e8_k2_lut, host_lut, sizeof(host_lut), 0, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
        g_e8_enc_dev_mask.fetch_or(bit, std::memory_order_release);
    }
    return 0;
}

__device__ __forceinline__ void cvp_d8_f32(const float x[8], float out[8]) {
    float r[8];
    float r_sum = 0.0f;
    int best_idx = 0;
    float best_abs = -1.0f;
    float best_step = 1.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        float ri = rintf(x[d]);
        r[d] = ri;
        r_sum += ri;
        float diff = x[d] - ri;
        float ad = fabsf(diff);
        if (ad > best_abs) {
            best_abs = ad;
            best_idx = d;
            best_step = (diff >= 0.0f) ? 1.0f : -1.0f;
        }
    }
    bool odd = (r_sum - 2.0f * floorf(r_sum * 0.5f)) > 0.5f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        out[d] = r[d] + ((odd && d == best_idx) ? best_step : 0.0f);
    }
}

__device__ __forceinline__ void cvp_e8_f32(const float x[8], float out[8]) {
    float z0[8], xm[8], z1[8];
    cvp_d8_f32(x, z0);
    #pragma unroll
    for (int d = 0; d < 8; ++d) xm[d] = x[d] - 0.5f;
    cvp_d8_f32(xm, z1);
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        z1[d] += 0.5f;
        float e0 = x[d] - z0[d];
        float e1 = x[d] - z1[d];
        d0 = fmaf(e0, e0, d0);
        d1 = fmaf(e1, e1, d1);
    }
    bool pick0 = (d0 <= d1);
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        out[d] = pick0 ? z0[d] : z1[d];
    }
}

// Exact Voronoi cell membership test: cvp_e8((u - a_tie) @ phi_inv_k) == 0.
// Uses split base_diff / tie_diff to guarantee 0-mismatch parity with FP64 decode!
template <int K_LEVEL>
__device__ __forceinline__ bool in_e8_voronoi_cell_k(const float u[8]) {
    float y_exact[8];
    if constexpr (K_LEVEL == 3) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = u[2 * p], b = u[2 * p + 1];
            y_exact[2 * p]     = -0.25f * (a + b);
            y_exact[2 * p + 1] =  0.25f * (a - b);
        }
    } else if constexpr (K_LEVEL == 4) {
        #pragma unroll
        for (int d = 0; d < 8; ++d) y_exact[d] = -0.25f * u[d];
    } else if constexpr (K_LEVEL == 5) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = u[2 * p], b = u[2 * p + 1];
            y_exact[2 * p]     =  0.125f * (b - a);
            y_exact[2 * p + 1] = -0.125f * (a + b);
        }
    } else { // K_LEVEL == 6
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = u[2 * p], b = u[2 * p + 1];
            y_exact[2 * p]     =  0.125f * b;
            y_exact[2 * p + 1] = -0.125f * a;
        }
    }

    // Covering radius of E8 is exactly 1.0 -> fast necessary reject
    float n2 = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) n2 = fmaf(y_exact[d], y_exact[d], n2);
    if (n2 > 1.02f) return false;

    constexpr int K_IDX = K_LEVEL - 3;
    float y[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) y[d] = y_exact[d] - KIRI_E8_A_TIE_ROT_ALL[K_IDX][d];

    // Check z0 = cvp_d8(y) == 0 first; since z1 in D8+0.5 can never be 0, z0 != 0 => false
    float z0[8];
    cvp_d8_f32(y, z0);
    float z0_abs = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) z0_abs += fabsf(z0[d]);
    if (z0_abs > 0.5f) return false;

    float ym[8], z1[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) ym[d] = y[d] - 0.5f;
    cvp_d8_f32(ym, z1);

    float base_diff = 0.0f;
    float tie_diff = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        float z1d = z1[d] + 0.5f;
        base_diff = fmaf(z1d, 2.0f * y_exact[d] - z1d, base_diff);
        tie_diff  = fmaf(z1d, -2.0f * KIRI_E8_A_TIE_ROT_ALL[K_IDX][d], tie_diff);
    }
    return (base_diff < 0.0f) || (base_diff == 0.0f && tie_diff <= 0.0f);
}

// Exact FP64 coordinate extraction & bit-packing (0-mismatch parity with _encode_e8_points_to_codes)
template <int K_LEVEL>
__device__ __forceinline__ int64_t encode_e8_point_to_code_k(const float u[8]) {
    constexpr int K_IDX = K_LEVEL - 3;
    int64_t code = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        double acc = 0.0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += (static_cast<double>(u[i]) - 0.25) * KIRI_E8_B_TILDE_INV[K_IDX][i][j];
        }
        long long c = llrint(acc);
        unsigned long long mask = static_cast<unsigned long long>(KIRI_E8_RADICES[K_IDX][j] - 1);
        int64_t digit = static_cast<int64_t>(static_cast<unsigned long long>(c) & mask);
        code |= (digit << KIRI_E8_BIT_SHIFTS[K_IDX][j]);
    }
    return code;
}

template <int K_LEVEL, bool REFINE_240, bool USE_ECVQ>
__global__ void e8_encode_block_f32_kernel(
    const float* __restrict__ w_blk,
    const float* __restrict__ alpha,
    const float* __restrict__ L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int active_dim,
    float ecvq_lambda,
    const float* __restrict__ code_rate_table,
    int64_t* __restrict__ out_codes,
    float* __restrict__ out_u
) {
    __shared__ float s_L[8][8];
    __shared__ float s_roots[REFINE_240 ? 240 : 1][8];
    __shared__ float s_R_L[REFINE_240 ? 240 : 1][8];
    __shared__ float s_r_n2[REFINE_240 ? 240 : 1];
    __shared__ float s_l_mean_sq;

    if constexpr (REFINE_240) {
        for (int idx = threadIdx.x; idx < 64; idx += blockDim.x) {
            int r = idx >> 3;
            int c = idx & 7;
            float val = 0.0f;
            if (L_jj != nullptr) {
                if (r < l_dim && c < l_dim) val = __ldg(L_jj + r * l_stride + c);
            } else {
                val = (r == c && r < active_dim) ? 1.0f : 0.0f;
            }
            s_L[r][c] = val;
        }
        __syncthreads();

        if constexpr (USE_ECVQ) {
            if (threadIdx.x == 0) {
                float ssq = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) ssq = fmaf(s_L[r][c], s_L[r][c], ssq);
                }
                s_l_mean_sq = fmaxf(ssq * 0.125f, 1e-30f);
            }
        }

        for (int r = threadIdx.x; r < 240; r += blockDim.x) {
            const float4* rp = reinterpret_cast<const float4*>(g_e8_roots_240 + (r << 3));
            float4 r0 = __ldg(rp);
            float4 r1 = __ldg(rp + 1);
            float rv[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            #pragma unroll
            for (int d = 0; d < 8; ++d) s_roots[r][d] = rv[d];
            float n2 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float acc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) acc = fmaf(rv[d], s_L[d][c], acc);
                s_R_L[r][c] = acc;
                n2 = fmaf(acc, acc, n2);
            }
            s_r_n2[r] = n2;
        }
        __syncthreads();
    }

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;

    float w[8];
    const float* w_row = w_blk + static_cast<int64_t>(i) * w_stride;
    if (active_dim == 8 && is_aligned(w_row, 16)) {
        float4 a4 = __ldg(reinterpret_cast<const float4*>(w_row));
        float4 b4 = __ldg(reinterpret_cast<const float4*>(w_row + 4));
        w[0] = a4.x; w[1] = a4.y; w[2] = a4.z; w[3] = a4.w;
        w[4] = b4.x; w[5] = b4.y; w[6] = b4.z; w[7] = b4.w;
    } else {
        #pragma unroll
        for (int d = 0; d < 8; ++d) w[d] = (d < active_dim) ? __ldg(w_row + d) : 0.0f;
    }

    const float a = fmaxf(__ldg(alpha + i), 1e-30f);
    const float inv_a = 1.0f / a;
    float z[8], z_shift[8], u0[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        z[d] = w[d] * inv_a;
        z_shift[d] = z[d] - 0.25f;
    }
    cvp_e8_f32(z_shift, u0);
    #pragma unroll
    for (int d = 0; d < 8; ++d) u0[d] += 0.25f;

    const bool in0 = in_e8_voronoi_cell_k<K_LEVEL>(u0);
    float best_u[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) best_u[d] = u0[d];
    bool has_valid = in0;

    if constexpr (REFINE_240) {
        float diff0[8];
        #pragma unroll
        for (int d = 0; d < 8; ++d) diff0[d] = fmaf(a, u0[d], -w[d]);

        float res0[8];
        float e0 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float acc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc = fmaf(diff0[d], s_L[d][c], acc);
            res0[c] = acc;
            e0 = fmaf(acc, acc, e0);
        }

        const float a_sq = a * a;
        const float two_a = 2.0f * a;
        float best_err = INFINITY;
        float l_scale = 0.0f;
        float du0[8];
        float r0_raw = 0.0f;

        if constexpr (USE_ECVQ) {
            l_scale = ecvq_lambda * a_sq * s_l_mean_sq;
            if (code_rate_table != nullptr) {
                if (in0) {
                    int64_t c0 = encode_e8_point_to_code_k<K_LEVEL>(u0);
                    best_err = e0 + l_scale * __ldg(code_rate_table + c0);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    du0[d] = u0[d] - 0.25f;
                    r0_raw = fmaf(du0[d], du0[d], r0_raw);
                }
                if (in0) best_err = e0 + l_scale * r0_raw;
            }
        } else {
            if (in0) best_err = e0;
        }

        int best_r = -1;
        for (int r = 0; r < 240; ++r) {
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) dot = fmaf(res0[c], s_R_L[r][c], dot);
            float e_cand = fmaf(two_a, dot, fmaf(a_sq, s_r_n2[r], e0));

            if constexpr (!USE_ECVQ) {
                // Early exact prune: skips 96%+ of Voronoi checks!
                if (e_cand >= best_err) continue;
                float u_cand[8];
                #pragma unroll
                for (int d = 0; d < 8; ++d) u_cand[d] = u0[d] + s_roots[r][d];
                if (in_e8_voronoi_cell_k<K_LEVEL>(u_cand)) {
                    best_err = e_cand;
                    best_r = r;
                    has_valid = true;
                }
            } else {
                if (code_rate_table != nullptr) {
                    // code_rate_table >= 0 (shifted by min rate) => e_cand is exact lower bound
                    if (e_cand >= best_err) continue;
                    float u_cand[8];
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) u_cand[d] = u0[d] + s_roots[r][d];
                    if (!in_e8_voronoi_cell_k<K_LEVEL>(u_cand)) continue;
                    int64_t cc = encode_e8_point_to_code_k<K_LEVEL>(u_cand);
                    float j_cand = e_cand + l_scale * __ldg(code_rate_table + cc);
                    if (j_cand < best_err) {
                        best_err = j_cand;
                        best_r = r;
                        has_valid = true;
                    }
                } else {
                    float rdot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) rdot = fmaf(du0[d], s_roots[r][d], rdot);
                    float r_cand = r0_raw + 2.0f + 2.0f * rdot;
                    float j_cand = e_cand + l_scale * r_cand;
                    if (j_cand >= best_err) continue;
                    float u_cand[8];
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) u_cand[d] = u0[d] + s_roots[r][d];
                    if (in_e8_voronoi_cell_k<K_LEVEL>(u_cand)) {
                        best_err = j_cand;
                        best_r = r;
                        has_valid = true;
                    }
                }
            }
        }
        if (best_r >= 0) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) best_u[d] = u0[d] + s_roots[best_r][d];
        }
    }

    // Exact 7-step radial bisection fallback if outside Voronoi cell
    if (!has_valid) {
        float lo = 0.0f, hi = 1.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) best_u[d] = 0.25f;
        for (int step = 0; step < 7; ++step) {
            float mid = 0.5f * (lo + hi);
            float zm[8], u_mid[8];
            #pragma unroll
            for (int d = 0; d < 8; ++d) zm[d] = fmaf(mid, z[d], -0.25f);
            cvp_e8_f32(zm, u_mid);
            #pragma unroll
            for (int d = 0; d < 8; ++d) u_mid[d] += 0.25f;
            if (in_e8_voronoi_cell_k<K_LEVEL>(u_mid)) {
                lo = mid;
                #pragma unroll
                for (int d = 0; d < 8; ++d) best_u[d] = u_mid[d];
            } else {
                hi = mid;
            }
        }
    }

    out_codes[i] = encode_e8_point_to_code_k<K_LEVEL>(best_u);
    float* u_dst = out_u + static_cast<int64_t>(i) * 8;
    *reinterpret_cast<float4*>(u_dst)     = make_float4(best_u[0], best_u[1], best_u[2], best_u[3]);
    *reinterpret_cast<float4*>(u_dst + 4) = make_float4(best_u[4], best_u[5], best_u[6], best_u[7]);
}

__global__ void e8_1p0_encode_block_f32_kernel(
    const float* __restrict__ w_blk,
    const float* __restrict__ alpha,
    const float* __restrict__ L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int active_dim,
    float ecvq_lambda,
    const float* __restrict__ code_rate_table,
    int64_t* __restrict__ out_codes,
    float* __restrict__ out_u
) {
    __shared__ float s_L[8][8];
    __shared__ float s_lut[256][8];
    __shared__ float s_C_L[256][8];
    __shared__ float s_c_n2[256];
    __shared__ float s_l_mean_sq;

    const bool has_L = (L_jj != nullptr) || (active_dim < 8);
    if (has_L) {
        for (int idx = threadIdx.x; idx < 64; idx += blockDim.x) {
            int r = idx >> 3;
            int c = idx & 7;
            float val = 0.0f;
            if (L_jj != nullptr) {
                if (r < l_dim && c < l_dim) val = __ldg(L_jj + r * l_stride + c);
            } else {
                val = (r == c && r < active_dim) ? 1.0f : 0.0f;
            }
            s_L[r][c] = val;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float ssq = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) ssq = fmaf(s_L[r][c], s_L[r][c], ssq);
            }
            s_l_mean_sq = fmaxf(ssq * 0.125f, 1e-30f);
        }
        __syncthreads();
    } else if (threadIdx.x == 0) {
        s_l_mean_sq = 1.0f;
    }

    const bool use_rate = (ecvq_lambda > 0.0f) && (code_rate_table != nullptr);
    if (!has_L) __syncthreads();
    const float rate_mul = use_rate ? (ecvq_lambda * s_l_mean_sq) : 0.0f;

    for (int c = threadIdx.x; c < 256; c += blockDim.x) {
        const float4* lp = reinterpret_cast<const float4*>(g_e8_k2_lut + (c << 3));
        float4 a4 = __ldg(lp);
        float4 b4 = __ldg(lp + 1);
        float lv[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
        #pragma unroll
        for (int d = 0; d < 8; ++d) s_lut[c][d] = lv[d];

        float n2 = 0.0f;
        if (has_L) {
            #pragma unroll
            for (int col = 0; col < 8; ++col) {
                float acc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) acc = fmaf(lv[d], s_L[d][col], acc);
                s_C_L[c][col] = acc;
                n2 = fmaf(acc, acc, n2);
            }
        } else {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                s_C_L[c][d] = lv[d];
                n2 = fmaf(lv[d], lv[d], n2);
            }
        }
        if (use_rate) n2 += rate_mul * __ldg(code_rate_table + c);
        s_c_n2[c] = n2;
    }
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;

    float w[8];
    const float* w_row = w_blk + static_cast<int64_t>(i) * w_stride;
    if (active_dim == 8 && is_aligned(w_row, 16)) {
        float4 a4 = __ldg(reinterpret_cast<const float4*>(w_row));
        float4 b4 = __ldg(reinterpret_cast<const float4*>(w_row + 4));
        w[0] = a4.x; w[1] = a4.y; w[2] = a4.z; w[3] = a4.w;
        w[4] = b4.x; w[5] = b4.y; w[6] = b4.z; w[7] = b4.w;
    } else {
        #pragma unroll
        for (int d = 0; d < 8; ++d) w[d] = (d < active_dim) ? __ldg(w_row + d) : 0.0f;
    }

    const float inv_a = 1.0f / fmaxf(__ldg(alpha + i), 1e-30f);
    float z[8], z_L[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) z[d] = w[d] * inv_a;

    if (has_L) {
        #pragma unroll
        for (int col = 0; col < 8; ++col) {
            float acc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) acc = fmaf(z[d], s_L[d][col], acc);
            z_L[col] = acc;
        }
    } else {
        #pragma unroll
        for (int d = 0; d < 8; ++d) z_L[d] = z[d];
    }

    float best_score = INFINITY;
    int best_c = 0;
    for (int c = 0; c < 256; ++c) {
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) dot = fmaf(z_L[d], s_C_L[c][d], dot);
        float score = fmaf(-2.0f, dot, s_c_n2[c]);
        if (score < best_score) {
            best_score = score;
            best_c = c;
        }
    }

    out_codes[i] = static_cast<int64_t>(best_c);
    float* u_dst = out_u + static_cast<int64_t>(i) * 8;
    *reinterpret_cast<float4*>(u_dst)     = make_float4(s_lut[best_c][0], s_lut[best_c][1], s_lut[best_c][2], s_lut[best_c][3]);
    *reinterpret_cast<float4*>(u_dst + 4) = make_float4(s_lut[best_c][4], s_lut[best_c][5], s_lut[best_c][6], s_lut[best_c][7]);
}

__device__ __forceinline__ float cast_scale_cand_f32(float s_raw, int scale_is_fp16) {
    if (scale_is_fp16) {
        float s = __half2float(__float2half_rn(s_raw));
        return (s > 0.0f) ? s : 6.103515625e-5f; // torch.finfo(torch.float16).tiny = 2^-14
    }
    return fmaxf(s_raw, 1e-12f);
}

__device__ __forceinline__ void store_scale_out(void* out_scales, int idx, float s_val, int scale_is_fp16) {
    if (scale_is_fp16) {
        __half h = __float2half_rn(s_val);
        float hf = __half2float(h);
        if (isfinite(hf) && !(hf > 0.0f)) h = __float2half_rn(6.103515625e-5f);
        static_cast<__half*>(out_scales)[idx] = h;
    } else {
        float v = isfinite(s_val) ? fmaxf(s_val, 1e-12f) : s_val;
        static_cast<float*>(out_scales)[idx] = v;
    }
}

template <int K_LEVEL>
__global__ void e8_group_scale_f32_kernel(
    const float* __restrict__ w_grp,
    int n_out,
    int g_blk,
    int w_row_stride,
    int active_dim_last,
    const float* __restrict__ ratios,
    int n_ratios,
    const float* __restrict__ g_diag_grp,
    int g_diag_len,
    int scale_is_fp16,
    void* __restrict__ out_scales
) {
    constexpr int MAX_R = 16;
    __shared__ float s_ratios[MAX_R];
    __shared__ float s_g_diag[512];
    __shared__ float s_lut[K_LEVEL == 2 ? 256 : 1][8];
    __shared__ float s_n2_root;
    __shared__ float s_n2_axis;

    if (threadIdx.x < n_ratios) {
        s_ratios[threadIdx.x] = __ldg(ratios + threadIdx.x);
    }
    const int n_cols = g_blk * 8;
    const bool use_smem_g = (g_diag_grp != nullptr) && (n_cols <= 512);
    if (use_smem_g) {
        for (int idx = threadIdx.x; idx < n_cols; idx += blockDim.x) {
            float gv = (idx < g_diag_len) ? fmaxf(__ldg(g_diag_grp + idx), 0.0f) : 0.0f;
            s_g_diag[idx] = gv;
        }
    }
    if constexpr (K_LEVEL == 2) {
        for (int c = threadIdx.x; c < 256; c += blockDim.x) {
            const float4* lp = reinterpret_cast<const float4*>(g_e8_k2_lut + (c << 3));
            float4 a4 = __ldg(lp);
            float4 b4 = __ldg(lp + 1);
            s_lut[c][0] = a4.x; s_lut[c][1] = a4.y; s_lut[c][2] = a4.z; s_lut[c][3] = a4.w;
            s_lut[c][4] = b4.x; s_lut[c][5] = b4.y; s_lut[c][6] = b4.z; s_lut[c][7] = b4.w;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float nr = 0.0f, na = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                nr = fmaf(s_lut[0][d], s_lut[0][d], nr);
                na = fmaf(s_lut[240][d], s_lut[240][d], na);
            }
            s_n2_root = nr;
            s_n2_axis = na;
        }
    }
    __syncthreads();

    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;

    if (g_blk <= 0) {
        store_scale_out(out_scales, i, 1.0f, scale_is_fp16);
        return;
    }

    const float* row_base = w_grp + static_cast<int64_t>(i) * w_row_stride;

    if constexpr (K_LEVEL == 2) {
        // Compute RMS over active coordinates
        float sum_sq = 0.0f;
        for (int b = 0; b < g_blk; ++b) {
            const float* wb = row_base + b * 8;
            const int ad = (b == g_blk - 1) ? active_dim_last : 8;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                float v = (d < ad) ? __ldg(wb + d) : 0.0f;
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        const int n_active = max(1, (g_blk - 1) * 8 + active_dim_last);
        const float rms = sqrtf(sum_sq / static_cast<float>(n_active));
        const float safe_scale = (rms > 0.0f) ? rms : 1.0f;

        if (scale_is_fp16 && safe_scale > 65504.0f) {
            store_scale_out(out_scales, i, safe_scale, scale_is_fp16);
            return;
        }

        float s_cands[MAX_R];
        float inv_s[MAX_R];
        float errs[MAX_R];
        bool valid[MAX_R];
        for (int ri = 0; ri < n_ratios; ++ri) {
            float sr = safe_scale * s_ratios[ri];
            if (scale_is_fp16 && sr > 65504.0f) {
                valid[ri] = false;
                s_cands[ri] = safe_scale;
                inv_s[ri] = 1.0f;
                errs[ri] = INFINITY;
            } else {
                valid[ri] = true;
                float sc = cast_scale_cand_f32(sr, scale_is_fp16);
                s_cands[ri] = sc;
                inv_s[ri] = 1.0f / fmaxf(sc, 1e-30f);
                errs[ri] = 0.0f;
            }
        }

        // Exact 2-shell single-scan optimization: scan 240 roots + 16 axes ONCE per block!
        for (int b = 0; b < g_blk; ++b) {
            const float* wb_ptr = row_base + b * 8;
            const int ad = (b == g_blk - 1) ? active_dim_last : 8;
            float wb[8];
            #pragma unroll
            for (int d = 0; d < 8; ++d) wb[d] = (d < ad) ? __ldg(wb_ptr + d) : 0.0f;

            float gw[8];
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                if (g_diag_grp != nullptr) {
                    int idx = b * 8 + d;
                    gw[d] = use_smem_g ? s_g_diag[idx] : ((idx < g_diag_len) ? fmaxf(__ldg(g_diag_grp + idx), 0.0f) : 0.0f);
                } else {
                    gw[d] = 1.0f;
                }
            }

            float best_root_dot = -INFINITY;
            int best_root_c = 0;
            for (int c = 0; c < 240; ++c) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) dot = fmaf(wb[d], s_lut[c][d], dot);
                if (dot > best_root_dot) {
                    best_root_dot = dot;
                    best_root_c = c;
                }
            }
            float best_axis_dot = -INFINITY;
            int best_axis_c = 240;
            for (int c = 240; c < 256; ++c) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) dot = fmaf(wb[d], s_lut[c][d], dot);
                if (dot > best_axis_dot) {
                    best_axis_dot = dot;
                    best_axis_c = c;
                }
            }

            for (int ri = 0; ri < n_ratios; ++ri) {
                if (!valid[ri]) continue;
                float two_inv_s = 2.0f * inv_s[ri];
                float score_r = fmaf(-two_inv_s, best_root_dot, s_n2_root);
                float score_a = fmaf(-two_inv_s, best_axis_dot, s_n2_axis);
                int c_win = (score_r <= score_a) ? best_root_c : best_axis_c;
                float sc = s_cands[ri];
                float be = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    if (d < ad) {
                        float diff = fmaf(sc, s_lut[c_win][d], -wb[d]);
                        be = fmaf(diff * diff, gw[d], be);
                    }
                }
                errs[ri] += be;
            }
        }

        float best_scale = safe_scale;
        float best_err = INFINITY;
        for (int ri = 0; ri < n_ratios; ++ri) {
            if (valid[ri] && errs[ri] < best_err) {
                best_err = errs[ri];
                best_scale = s_cands[ri];
            }
        }
        store_scale_out(out_scales, i, best_scale, scale_is_fp16);
    } else {
        // E8 Voronoi ladder (k = 3, 4, 5, 6)
        constexpr float R_COV = (K_LEVEL == 3) ? 2.8284271247461903f
                              : (K_LEVEL == 4) ? 4.0f
                              : (K_LEVEL == 5) ? 5.656854249492381f
                              : 8.0f;
        float max_norm = 0.0f;
        for (int b = 0; b < g_blk; ++b) {
            const float* wb_ptr = row_base + b * 8;
            const int ad = (b == g_blk - 1) ? active_dim_last : 8;
            float n2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                float v = (d < ad) ? __ldg(wb_ptr + d) : 0.0f;
                n2 = fmaf(v, v, n2);
            }
            max_norm = fmaxf(max_norm, sqrtf(n2));
        }
        const float base_scale = max_norm / R_COV;
        const float safe_scale = (base_scale > 0.0f) ? base_scale : 1.0f;

        if (scale_is_fp16 && safe_scale > 65504.0f) {
            store_scale_out(out_scales, i, safe_scale, scale_is_fp16);
            return;
        }

        float best_scale = safe_scale;
        float best_err = INFINITY;

        for (int ri = 0; ri < n_ratios; ++ri) {
            float s_raw = safe_scale * s_ratios[ri];
            if (scale_is_fp16 && s_raw > 65504.0f) continue;
            float s_cand = cast_scale_cand_f32(s_raw, scale_is_fp16);
            float s_eff = fmaxf(s_cand, 1e-30f);
            float inv_s = 1.0f / s_eff;
            float err = 0.0f;

            for (int b = 0; b < g_blk; ++b) {
                const float* wb_ptr = row_base + b * 8;
                const int ad = (b == g_blk - 1) ? active_dim_last : 8;
                float wb[8], zs[8], u0[8];
                float bn2 = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    float v = (d < ad) ? __ldg(wb_ptr + d) : 0.0f;
                    wb[d] = v;
                    bn2 = fmaf(v, v, bn2);
                    zs[d] = fmaf(v, inv_s, -0.25f);
                }
                cvp_e8_f32(zs, u0);
                #pragma unroll
                for (int d = 0; d < 8; ++d) u0[d] += 0.25f;

                const bool in_c = in_e8_voronoi_cell_k<K_LEVEL>(u0);
                const float rad_fac = in_c ? 0.0f : ((0.70f * R_COV) / fmaxf(sqrtf(bn2), 1e-30f));

                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    if (d < ad) {
                        float u_eff = in_c ? u0[d] : (wb[d] * rad_fac);
                        float diff = fmaf(s_eff, u_eff, -wb[d]);
                        float gw = 1.0f;
                        if (g_diag_grp != nullptr) {
                            int idx = b * 8 + d;
                            gw = use_smem_g ? s_g_diag[idx] : ((idx < g_diag_len) ? fmaxf(__ldg(g_diag_grp + idx), 0.0f) : 0.0f);
                        }
                        err = fmaf(diff * diff, gw, err);
                    }
                }
            }

            if (err < best_err) {
                best_err = err;
                best_scale = s_cand;
            }
        }
        store_scale_out(out_scales, i, best_scale, scale_is_fp16);
    }
}

// ============================================================================
// 8b. Fused Scalar Reverse-Order Cholesky-OBQ Block & Groupwise RTN Kernels
//     1 warp (32 lanes) per row -> zero register spill, coalesced 128B I/O,
//     warp-shuffle reductions for exact 1D MSE clip-ratio search, zero syncs.
// ============================================================================
static constexpr float KIRI_QUANT_MIN_SCALE_F16 = 5.9604644775390625e-8f; // 2^-24 (FP16 min positive subnormal)
static constexpr float KIRI_QUANT_MIN_SCALE_F32 = 1.0e-12f;

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_min(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float scalar_cast_scale_f32(float s, int scale_is_fp16, bool& bad) {
    if (!isfinite(s)) {
        bad = true;
        return INFINITY;
    }
    if (scale_is_fp16) {
        __half h = __float2half_rn(s);
        float hf = __half2float(h);
        if (!isfinite(hf)) {
            bad = true;
            return INFINITY;
        }
        return (hf > 0.0f) ? hf : KIRI_QUANT_MIN_SCALE_F16;
    }
    return (s > 0.0f) ? s : KIRI_QUANT_MIN_SCALE_F32;
}

__device__ __forceinline__ void scalar_store_scale(void* dst, int64_t idx, float val, int scale_is_fp16, bool bad) {
    if (scale_is_fp16) {
        static_cast<__half*>(dst)[idx] = bad ? __float2half_rn(INFINITY) : __float2half_rn(val);
    } else {
        static_cast<float*>(dst)[idx] = bad ? INFINITY : val;
    }
}

__device__ __forceinline__ float scalar_cast_zero_f32(float z, int zp_dtype) {
    if (zp_dtype == KIRI_DT_I8) {
        return fminf(fmaxf(rintf(z), -128.0f), 127.0f);
    } else if (zp_dtype == KIRI_DT_F16) {
        return __half2float(__float2half_rn(z));
    }
    return z;
}

__device__ __forceinline__ void scalar_store_zero(void* dst, int64_t idx, float val, int zp_dtype) {
    if (dst == nullptr) return;
    if (zp_dtype == KIRI_DT_I8) {
        int zi = static_cast<int>(fminf(fmaxf(rintf(val), -128.0f), 127.0f));
        static_cast<int8_t*>(dst)[idx] = static_cast<int8_t>(zi);
    } else if (zp_dtype == KIRI_DT_F16) {
        static_cast<__half*>(dst)[idx] = __float2half_rn(val);
    } else {
        static_cast<float*>(dst)[idx] = val;
    }
}

__device__ __forceinline__ void scalar_asym_from_range(
    float mn, float mx, float qmin_f, float qmax_f, float q_span,
    int scale_is_fp16, int zp_dtype, bool& bad,
    float& out_s, float& out_z
) {
    mn = fminf(mn, 0.0f);
    mx = fmaxf(mx, 0.0f);
    float s = (mx - mn) / q_span;
    float s_safe = (s > 0.0f) ? s : 1.0f;
    float s_cast = scalar_cast_scale_f32(s_safe, scale_is_fp16, bad);
    float s_eff = fmaxf(s_cast, 1e-30f);
    float z = fminf(fmaxf(rintf(qmin_f - mn / s_eff), qmin_f), qmax_f);
    float z_cast = scalar_cast_zero_f32(z, zp_dtype);
    out_s = s_cast;
    out_z = z_cast;
}

template <int MAX_SLOTS, bool SYMMETRIC>
__global__ void obq_scalar_block_f32_kernel(
    float* __restrict__ w_blk,
    int w_stride,
    const float* __restrict__ K_blk,
    int k_stride,
    const float* __restrict__ L_diag_blk,
    void* __restrict__ scales,
    int s_stride,
    void* __restrict__ zeros,
    int z_stride,
    int8_t* __restrict__ q_out,
    int q_stride,
    float* __restrict__ wh_out,
    int wh_stride,
    float* __restrict__ wc_out,
    int wc_stride,
    float* __restrict__ E_out,
    int e_stride,
    int n_out,
    int m_total,
    int j0,
    int blk_len,
    int g_size,
    int qmin,
    int qmax,
    int q_pos,
    int scale_is_fp16,
    int zp_dtype,
    int mse_scale_search,
    const float* __restrict__ clip_ratios,
    int n_ratios
) {
    __shared__ float s_ratios[16];
    __shared__ float s_Ldiag[MAX_SLOTS * 32];

    if (clip_ratios != nullptr && n_ratios > 0) {
        for (int idx = threadIdx.x; idx < n_ratios; idx += blockDim.x) {
            s_ratios[idx] = __ldg(clip_ratios + idx);
        }
    }
    for (int idx = threadIdx.x; idx < blk_len; idx += blockDim.x) {
        s_Ldiag[idx] = __ldg(L_diag_blk + idx);
    }
    __syncthreads();

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= n_out) return;
    const int i = warp_id;

    float w_reg[MAX_SLOTS];
    float* w_row = w_blk + static_cast<int64_t>(i) * w_stride;
    #pragma unroll
    for (int s = 0; s < MAX_SLOTS; ++s) {
        int c = s * 32 + lane;
        w_reg[s] = (c < blk_len) ? __ldg(w_row + c) : 0.0f;
    }

    int8_t q_reg[MAX_SLOTS];
    float wh_reg[MAX_SLOTS];
    float wc_reg[MAX_SLOTS];
    float e_reg[MAX_SLOTS];

    int cur_gi = -1;
    float cur_s = 1.0f;
    float cur_z = 0.0f;
    const float qmin_f = static_cast<float>(qmin);
    const float qmax_f = static_cast<float>(qmax);
    const float denom_f = static_cast<float>(q_pos);
    const float q_span_f = static_cast<float>(qmax - qmin);
    const int j1 = j0 + blk_len;

    for (int local_j = blk_len - 1; local_j >= 0; --local_j) {
        const int j = j0 + local_j;
        const int gi = j / g_size;
        if (gi != cur_gi) {
            cur_gi = gi;
            const int c0 = gi * g_size;
            const int c1 = (c0 + g_size < m_total) ? (c0 + g_size) : m_total;
            const int64_t s_idx = static_cast<int64_t>(i) * s_stride + gi;
            if (c0 >= j0 && c1 <= j1) {
                const int g0_loc = c0 - j0;
                const int g1_loc = c1 - j0;
                const int g_len = g1_loc - g0_loc;
                bool bad = false;
                unsigned int any_nan_mask = 0u;
                #pragma unroll
                for (int s = 0; s < MAX_SLOTS; ++s) {
                    int c = s * 32 + lane;
                    if (c >= g0_loc && c < g1_loc && !isfinite(w_reg[s])) {
                        bad = true;
                    }
                }
                any_nan_mask = __ballot_sync(0xFFFFFFFFu, bad);
                bad = (any_nan_mask != 0u);

                if constexpr (SYMMETRIC) {
                    float max_abs = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < MAX_SLOTS; ++s) {
                        int c = s * 32 + lane;
                        if (c >= g0_loc && c < g1_loc) {
                            max_abs = fmaxf(max_abs, fabsf(w_reg[s]));
                        }
                    }
                    max_abs = warp_allreduce_max(max_abs);
                    float base_scale = max_abs / denom_f;
                    float safe_scale = (base_scale > 0.0f) ? base_scale : 1.0f;
                    if (!mse_scale_search || g_len <= 1 || n_ratios <= 0) {
                        cur_s = scalar_cast_scale_f32(safe_scale, scale_is_fp16, bad);
                    } else {
                        float best_scale = safe_scale;
                        float best_err = INFINITY;
                        for (int ri = 0; ri < n_ratios; ++ri) {
                            float s_cand = scalar_cast_scale_f32(safe_scale * s_ratios[ri], scale_is_fp16, bad);
                            float s_div = fmaxf(s_cand, 1e-30f);
                            float local_err = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < MAX_SLOTS; ++s) {
                                int c = s * 32 + lane;
                                if (c >= g0_loc && c < g1_loc) {
                                    float qf = fminf(fmaxf(rintf(w_reg[s] / s_div), qmin_f), qmax_f);
                                    float diff = fmaf(qf, s_div, -w_reg[s]);
                                    local_err = fmaf(diff, diff, local_err);
                                }
                            }
                            float err = warp_allreduce_sum(local_err);
                            if (err < best_err) {
                                best_err = err;
                                best_scale = s_cand;
                            }
                        }
                        cur_s = scalar_cast_scale_f32(best_scale, scale_is_fp16, bad);
                    }
                    if (lane == 0) {
                        scalar_store_scale(scales, s_idx, cur_s, scale_is_fp16, bad);
                    }
                } else {
                    float w_min = INFINITY;
                    float w_max = -INFINITY;
                    #pragma unroll
                    for (int s = 0; s < MAX_SLOTS; ++s) {
                        int c = s * 32 + lane;
                        if (c >= g0_loc && c < g1_loc) {
                            w_min = fminf(w_min, w_reg[s]);
                            w_max = fmaxf(w_max, w_reg[s]);
                        }
                    }
                    w_min = warp_allreduce_min(w_min);
                    w_max = warp_allreduce_max(w_max);
                    float best_s = 1.0f, best_z = 0.0f;
                    scalar_asym_from_range(
                        w_min, w_max, qmin_f, qmax_f, q_span_f,
                        scale_is_fp16, zp_dtype, bad, best_s, best_z
                    );
                    if (mse_scale_search && g_len > 1 && n_ratios > 0) {
                        float best_err = INFINITY;
                        float mid = 0.5f * (w_min + w_max);
                        float half = 0.5f * (w_max - w_min);
                        for (int ri = 0; ri < n_ratios; ++ri) {
                            float mn = mid - half * s_ratios[ri];
                            float mx = mid + half * s_ratios[ri];
                            float s_c = 1.0f, z_c = 0.0f;
                            scalar_asym_from_range(
                                mn, mx, qmin_f, qmax_f, q_span_f,
                                scale_is_fp16, zp_dtype, bad, s_c, z_c
                            );
                            float s_eff = fmaxf(s_c, 1e-30f);
                            float local_err = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < MAX_SLOTS; ++s) {
                                int c = s * 32 + lane;
                                if (c >= g0_loc && c < g1_loc) {
                                    float qf = fminf(fmaxf(rintf(w_reg[s] / s_eff + z_c), qmin_f), qmax_f);
                                    float diff = (qf - z_c) * s_eff - w_reg[s];
                                    local_err = fmaf(diff, diff, local_err);
                                }
                            }
                            float err = warp_allreduce_sum(local_err);
                            if (err < best_err) {
                                best_err = err;
                                best_s = s_c;
                                best_z = z_c;
                            }
                        }
                    }
                    cur_s = best_s;
                    cur_z = best_z;
                    if (lane == 0) {
                        scalar_store_scale(scales, s_idx, cur_s, scale_is_fp16, bad);
                        scalar_store_zero(zeros, static_cast<int64_t>(i) * z_stride + gi, cur_z, zp_dtype);
                    }
                }
            } else {
                cur_s = ld_scale_rt(scales, s_idx, scale_is_fp16 ? KIRI_DT_F16 : KIRI_DT_F32);
                if constexpr (!SYMMETRIC) {
                    cur_z = ld_zero_rt(zeros, static_cast<int64_t>(i) * z_stride + gi, zp_dtype);
                }
            }
        }

        const int owner = local_j & 31;
        const int slot = local_j >> 5;
        float my_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < MAX_SLOTS; ++s) {
            if (s == slot) my_val = w_reg[s];
        }
        const float w_col = __shfl_sync(0xFFFFFFFFu, my_val, owner);

        const float s_eff = fmaxf(cur_s, 1e-30f);
        float qf, wh_col;
        if constexpr (SYMMETRIC) {
            qf = fminf(fmaxf(rintf(w_col / s_eff), qmin_f), qmax_f);
            wh_col = qf * s_eff;
        } else {
            qf = fminf(fmaxf(rintf(w_col / s_eff + cur_z), qmin_f), qmax_f);
            wh_col = (qf - cur_z) * s_eff;
        }
        const float delta = wh_col - w_col;
        const float e_col = s_Ldiag[local_j] * delta;

        if (lane == owner) {
            #pragma unroll
            for (int s = 0; s < MAX_SLOTS; ++s) {
                if (s == slot) {
                    q_reg[s]  = static_cast<int8_t>(static_cast<int>(qf));
                    wh_reg[s] = wh_col;
                    wc_reg[s] = w_col;
                    e_reg[s]  = e_col;
                }
            }
        }

        if (local_j > 0) {
            const float* k_row = K_blk + static_cast<int64_t>(local_j) * k_stride;
            #pragma unroll
            for (int s = 0; s < MAX_SLOTS; ++s) {
                int c = s * 32 + lane;
                if (c < local_j) {
                    w_reg[s] = fmaf(e_col, __ldg(k_row + c), w_reg[s]);
                }
            }
        }
    }

    int8_t* q_row  = q_out  + static_cast<int64_t>(i) * q_stride;
    float*  wh_row = wh_out + static_cast<int64_t>(i) * wh_stride;
    float*  e_row  = E_out  + static_cast<int64_t>(i) * e_stride;
    float*  wc_row = (wc_out != nullptr && wc_out != w_blk) ? (wc_out + static_cast<int64_t>(i) * wc_stride) : nullptr;
    #pragma unroll
    for (int s = 0; s < MAX_SLOTS; ++s) {
        int c = s * 32 + lane;
        if (c < blk_len) {
            w_row[c]  = wc_reg[s];
            if (wc_row != nullptr) wc_row[c] = wc_reg[s];
            q_row[c]  = q_reg[s];
            wh_row[c] = wh_reg[s];
            e_row[c]  = e_reg[s];
        }
    }
}

template <bool SYMMETRIC, bool REG_CACHE>
__global__ void rtn_groupwise_f32_kernel(
    const float* __restrict__ w_in,
    int w_stride,
    void* __restrict__ scales,
    int s_stride,
    void* __restrict__ zeros,
    int z_stride,
    int8_t* __restrict__ q_out,
    int q_stride,
    float* __restrict__ wh_out,
    int wh_stride,
    int n_out,
    int n_in,
    int g_size,
    int n_groups,
    int qmin,
    int qmax,
    int q_pos,
    int scale_is_fp16,
    int zp_dtype,
    int mse_scale_search,
    const float* __restrict__ clip_ratios,
    int n_ratios
) {
    __shared__ float s_ratios[16];
    if (clip_ratios != nullptr && n_ratios > 0) {
        for (int idx = threadIdx.x; idx < n_ratios; idx += blockDim.x) {
            s_ratios[idx] = __ldg(clip_ratios + idx);
        }
    }
    __syncthreads();

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_warps = n_out * n_groups;
    if (warp_id >= total_warps) return;

    const int i = warp_id / n_groups;
    const int gi = warp_id - i * n_groups;
    const int c0 = gi * g_size;
    const int c1 = (c0 + g_size < n_in) ? (c0 + g_size) : n_in;
    const int g_len = c1 - c0;
    if (g_len <= 0) return;

    const float* w_ptr = w_in + static_cast<int64_t>(i) * w_stride + c0;
    int8_t* q_ptr = q_out + static_cast<int64_t>(i) * q_stride + c0;
    float* wh_ptr = wh_out + static_cast<int64_t>(i) * wh_stride + c0;
    const int64_t s_idx = static_cast<int64_t>(i) * s_stride + gi;

    const float qmin_f = static_cast<float>(qmin);
    const float qmax_f = static_cast<float>(qmax);
    const float denom_f = static_cast<float>(q_pos);
    const float q_span_f = static_cast<float>(qmax - qmin);

    float w_reg[4];
    bool bad = false;
    float cur_s = 1.0f;
    float cur_z = 0.0f;

    if constexpr (REG_CACHE) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int c = s * 32 + lane;
            float v = (c < g_len) ? __ldg(w_ptr + c) : 0.0f;
            w_reg[s] = v;
            if (c < g_len && !isfinite(v)) bad = true;
        }
    } else {
        for (int c = lane; c < g_len; c += 32) {
            if (!isfinite(__ldg(w_ptr + c))) bad = true;
        }
    }
    bad = (__ballot_sync(0xFFFFFFFFu, bad) != 0u);

    if constexpr (SYMMETRIC) {
        float max_abs = 0.0f;
        if constexpr (REG_CACHE) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int c = s * 32 + lane;
                if (c < g_len) max_abs = fmaxf(max_abs, fabsf(w_reg[s]));
            }
        } else {
            for (int c = lane; c < g_len; c += 32) {
                max_abs = fmaxf(max_abs, fabsf(__ldg(w_ptr + c)));
            }
        }
        max_abs = warp_allreduce_max(max_abs);
        float base_scale = max_abs / denom_f;
        float safe_scale = (base_scale > 0.0f) ? base_scale : 1.0f;
        if (!mse_scale_search || g_len <= 1 || n_ratios <= 0) {
            cur_s = scalar_cast_scale_f32(safe_scale, scale_is_fp16, bad);
        } else {
            float best_scale = safe_scale;
            float best_err = INFINITY;
            for (int ri = 0; ri < n_ratios; ++ri) {
                float s_cand = scalar_cast_scale_f32(safe_scale * s_ratios[ri], scale_is_fp16, bad);
                float s_div = fmaxf(s_cand, 1e-30f);
                float local_err = 0.0f;
                if constexpr (REG_CACHE) {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int c = s * 32 + lane;
                        if (c < g_len) {
                            float qf = fminf(fmaxf(rintf(w_reg[s] / s_div), qmin_f), qmax_f);
                            float diff = fmaf(qf, s_div, -w_reg[s]);
                            local_err = fmaf(diff, diff, local_err);
                        }
                    }
                } else {
                    for (int c = lane; c < g_len; c += 32) {
                        float v = __ldg(w_ptr + c);
                        float qf = fminf(fmaxf(rintf(v / s_div), qmin_f), qmax_f);
                        float diff = fmaf(qf, s_div, -v);
                        local_err = fmaf(diff, diff, local_err);
                    }
                }
                float err = warp_allreduce_sum(local_err);
                if (err < best_err) {
                    best_err = err;
                    best_scale = s_cand;
                }
            }
            cur_s = scalar_cast_scale_f32(best_scale, scale_is_fp16, bad);
        }
        if (lane == 0) {
            scalar_store_scale(scales, s_idx, cur_s, scale_is_fp16, bad);
        }
        const float s_eff = fmaxf(cur_s, 1e-30f);
        if constexpr (REG_CACHE) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int c = s * 32 + lane;
                if (c < g_len) {
                    float qf = fminf(fmaxf(rintf(w_reg[s] / s_eff), qmin_f), qmax_f);
                    q_ptr[c] = static_cast<int8_t>(static_cast<int>(qf));
                    wh_ptr[c] = qf * s_eff;
                }
            }
        } else {
            for (int c = lane; c < g_len; c += 32) {
                float v = __ldg(w_ptr + c);
                float qf = fminf(fmaxf(rintf(v / s_eff), qmin_f), qmax_f);
                q_ptr[c] = static_cast<int8_t>(static_cast<int>(qf));
                wh_ptr[c] = qf * s_eff;
            }
        }
    } else {
        float w_min = INFINITY;
        float w_max = -INFINITY;
        if constexpr (REG_CACHE) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int c = s * 32 + lane;
                if (c < g_len) {
                    w_min = fminf(w_min, w_reg[s]);
                    w_max = fmaxf(w_max, w_reg[s]);
                }
            }
        } else {
            for (int c = lane; c < g_len; c += 32) {
                float v = __ldg(w_ptr + c);
                w_min = fminf(w_min, v);
                w_max = fmaxf(w_max, v);
            }
        }
        w_min = warp_allreduce_min(w_min);
        w_max = warp_allreduce_max(w_max);
        float best_s = 1.0f, best_z = 0.0f;
        scalar_asym_from_range(
            w_min, w_max, qmin_f, qmax_f, q_span_f,
            scale_is_fp16, zp_dtype, bad, best_s, best_z
        );
        if (mse_scale_search && g_len > 1 && n_ratios > 0) {
            float best_err = INFINITY;
            float mid = 0.5f * (w_min + w_max);
            float half = 0.5f * (w_max - w_min);
            for (int ri = 0; ri < n_ratios; ++ri) {
                float mn = mid - half * s_ratios[ri];
                float mx = mid + half * s_ratios[ri];
                float s_c = 1.0f, z_c = 0.0f;
                scalar_asym_from_range(
                    mn, mx, qmin_f, qmax_f, q_span_f,
                    scale_is_fp16, zp_dtype, bad, s_c, z_c
                );
                float s_eff = fmaxf(s_c, 1e-30f);
                float local_err = 0.0f;
                if constexpr (REG_CACHE) {
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int c = s * 32 + lane;
                        if (c < g_len) {
                            float qf = fminf(fmaxf(rintf(w_reg[s] / s_eff + z_c), qmin_f), qmax_f);
                            float diff = (qf - z_c) * s_eff - w_reg[s];
                            local_err = fmaf(diff, diff, local_err);
                        }
                    }
                } else {
                    for (int c = lane; c < g_len; c += 32) {
                        float v = __ldg(w_ptr + c);
                        float qf = fminf(fmaxf(rintf(v / s_eff + z_c), qmin_f), qmax_f);
                        float diff = (qf - z_c) * s_eff - v;
                        local_err = fmaf(diff, diff, local_err);
                    }
                }
                float err = warp_allreduce_sum(local_err);
                if (err < best_err) {
                    best_err = err;
                    best_s = s_c;
                    best_z = z_c;
                }
            }
        }
        cur_s = best_s;
        cur_z = best_z;
        if (lane == 0) {
            scalar_store_scale(scales, s_idx, cur_s, scale_is_fp16, bad);
            scalar_store_zero(zeros, static_cast<int64_t>(i) * z_stride + gi, cur_z, zp_dtype);
        }
        const float s_eff = fmaxf(cur_s, 1e-30f);
        if constexpr (REG_CACHE) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int c = s * 32 + lane;
                if (c < g_len) {
                    float qf = fminf(fmaxf(rintf(w_reg[s] / s_eff + cur_z), qmin_f), qmax_f);
                    q_ptr[c] = static_cast<int8_t>(static_cast<int>(qf));
                    wh_ptr[c] = (qf - cur_z) * s_eff;
                }
            }
        } else {
            for (int c = lane; c < g_len; c += 32) {
                float v = __ldg(w_ptr + c);
                float qf = fminf(fmaxf(rintf(v / s_eff + cur_z), qmin_f), qmax_f);
                q_ptr[c] = static_cast<int8_t>(static_cast<int>(qf));
                wh_ptr[c] = (qf - cur_z) * s_eff;
            }
        }
    }
}

__global__ void refit_scales_cd_f32_kernel(
    const float* __restrict__ A,      // (n_out, n_g, n_g)
    const float* __restrict__ B,      // (n_out, n_g)
    void* __restrict__ scales,        // (n_out, n_g) in-place (fp16 or fp32)
    int n_out,
    int n_g,
    int n_sweeps,
    int scale_is_fp16
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;

    float s[64];
    const int64_t row_off = static_cast<int64_t>(i) * n_g;
    const float* A_row = A + row_off * n_g;
    const float* B_row = B + row_off;
    const float min_s = scale_is_fp16 ? KIRI_QUANT_MIN_SCALE_F16 : KIRI_QUANT_MIN_SCALE_F32;

    for (int g = 0; g < n_g; ++g) {
        s[g] = ld_scale_rt(scales, row_off + g, scale_is_fp16 ? KIRI_DT_F16 : KIRI_DT_F32);
    }

    for (int sw = 0; sw < n_sweeps; ++sw) {
        for (int gi = 0; gi < n_g; ++gi) {
            const float s_old = s[gi];
            const float* A_gi = A_row + gi * n_g;
            float sum_other = 0.0f;
            for (int g2 = 0; g2 < n_g; ++g2) {
                if (g2 != gi) {
                    sum_other = fmaf(A_gi[g2], s[g2], sum_other);
                }
            }
            const float num = B_row[gi] - sum_other;
            const float den = fmaxf(A_gi[gi], 1e-24f);
            float s_raw = fmaxf(num / den, min_s);
            if (!isfinite(s_raw)) s_raw = s_old;
            if (scale_is_fp16 && s_raw > 65504.0f) s_raw = 65504.0f;
            float s_cand = scale_is_fp16 ? __half2float(__float2half_rn(s_raw)) : s_raw;
            if (!(s_cand > 0.0f)) s_cand = min_s;
            const float ds = s_cand - s_old;
            const float delta_e = ds * ds * den - 2.0f * ds * (num - s_old * den);
            if (num > 0.0f && delta_e <= 0.0f) {
                s[gi] = s_cand;
            }
        }
    }

    for (int g = 0; g < n_g; ++g) {
        if (scale_is_fp16) {
            static_cast<__half*>(scales)[row_off + g] = __float2half_rn(s[g]);
        } else {
            static_cast<float*>(scales)[row_off + g] = s[g];
        }
    }
}

} // namespace

extern "C" {

int kiri_cuda_e8_1p0_encode_block_f32(
    const float* w_blk,
    const float* alpha,
    const float* L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int active_dim,
    float ecvq_lambda,
    const float* code_rate_table,
    int64_t* out_codes,
    float* out_u,
    cudaStream_t stream
) {
    if (n_out <= 0) return 0;
    if (w_blk == nullptr || alpha == nullptr || out_codes == nullptr || out_u == nullptr) return -2;
    if (active_dim < 1 || active_dim > 8) return -2;
    int rc_tbl = ensure_e8_encode_tables();
    if (rc_tbl != 0) return rc_tbl;

    const int threads = (n_out <= 8192) ? 32 : 256;
    const int blocks = (n_out + threads - 1) / threads;
    e8_1p0_encode_block_f32_kernel<<<blocks, threads, 0, stream>>>(
        w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, active_dim,
        ecvq_lambda, code_rate_table, out_codes, out_u
    );
    return static_cast<int>(cudaGetLastError());
}

int kiri_cuda_e8_encode_block_f32(
    const float* w_blk,
    const float* alpha,
    const float* L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int k_level,
    int refine_240,
    int active_dim,
    float ecvq_lambda,
    const float* code_rate_table,
    int64_t* out_codes,
    float* out_u,
    cudaStream_t stream
) {
    if (n_out <= 0) return 0;
    if (w_blk == nullptr || alpha == nullptr || out_codes == nullptr || out_u == nullptr) return -2;
    if (active_dim < 1 || active_dim > 8) return -2;
    if (k_level == 2) {
        return kiri_cuda_e8_1p0_encode_block_f32(
            w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, active_dim,
            ecvq_lambda, code_rate_table, out_codes, out_u, stream
        );
    }
    if (k_level < 3 || k_level > 6) return -2;

    if (refine_240 != 0) {
        int rc_tbl = ensure_e8_encode_tables();
        if (rc_tbl != 0) return rc_tbl;
    }

    const bool use_ecvq = (ecvq_lambda > 0.0f);
    const int threads = (refine_240 != 0 && n_out <= 8192) ? 32 : 256;
    const int blocks = (n_out + threads - 1) / threads;

    #define DISPATCH_E8_ENC(KL)                                                                     \
        do {                                                                                        \
            if (refine_240 == 0) {                                                                  \
                e8_encode_block_f32_kernel<KL, false, false><<<blocks, threads, 0, stream>>>(       \
                    w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, active_dim,               \
                    0.0f, nullptr, out_codes, out_u);                                               \
            } else if (!use_ecvq) {                                                                 \
                e8_encode_block_f32_kernel<KL, true, false><<<blocks, threads, 0, stream>>>(        \
                    w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, active_dim,               \
                    0.0f, nullptr, out_codes, out_u);                                               \
            } else {                                                                                \
                e8_encode_block_f32_kernel<KL, true, true><<<blocks, threads, 0, stream>>>(         \
                    w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, active_dim,               \
                    ecvq_lambda, code_rate_table, out_codes, out_u);                                \
            }                                                                                       \
        } while (0)

    if (k_level == 3)      DISPATCH_E8_ENC(3);
    else if (k_level == 4) DISPATCH_E8_ENC(4);
    else if (k_level == 5) DISPATCH_E8_ENC(5);
    else                   DISPATCH_E8_ENC(6);

    #undef DISPATCH_E8_ENC
    return static_cast<int>(cudaGetLastError());
}

int kiri_cuda_e8_group_scale_f32(
    const float* w_grp,
    int n_out,
    int g_blk,
    int w_row_stride,
    int k_level,
    int active_dim_last,
    const float* ratios,
    int n_ratios,
    const float* g_diag_grp,
    int g_diag_len,
    int scale_is_fp16,
    void* out_scales,
    cudaStream_t stream
) {
    if (n_out <= 0) return 0;
    if (w_grp == nullptr || ratios == nullptr || out_scales == nullptr) return -2;
    if (k_level < 2 || k_level > 6) return -2;
    if (n_ratios < 1 || n_ratios > 16) return -2;
    if (active_dim_last < 1 || active_dim_last > 8) return -2;

    if (k_level == 2) {
        int rc_tbl = ensure_e8_encode_tables();
        if (rc_tbl != 0) return rc_tbl;
    }

    const int threads = (n_out <= 8192) ? 32 : 256;
    const int blocks = (n_out + threads - 1) / threads;

    if (k_level == 2) {
        e8_group_scale_f32_kernel<2><<<blocks, threads, 0, stream>>>(
            w_grp, n_out, g_blk, w_row_stride, active_dim_last,
            ratios, n_ratios, g_diag_grp, g_diag_len, scale_is_fp16, out_scales);
    } else if (k_level == 3) {
        e8_group_scale_f32_kernel<3><<<blocks, threads, 0, stream>>>(
            w_grp, n_out, g_blk, w_row_stride, active_dim_last,
            ratios, n_ratios, g_diag_grp, g_diag_len, scale_is_fp16, out_scales);
    } else if (k_level == 4) {
        e8_group_scale_f32_kernel<4><<<blocks, threads, 0, stream>>>(
            w_grp, n_out, g_blk, w_row_stride, active_dim_last,
            ratios, n_ratios, g_diag_grp, g_diag_len, scale_is_fp16, out_scales);
    } else if (k_level == 5) {
        e8_group_scale_f32_kernel<5><<<blocks, threads, 0, stream>>>(
            w_grp, n_out, g_blk, w_row_stride, active_dim_last,
            ratios, n_ratios, g_diag_grp, g_diag_len, scale_is_fp16, out_scales);
    } else {
        e8_group_scale_f32_kernel<6><<<blocks, threads, 0, stream>>>(
            w_grp, n_out, g_blk, w_row_stride, active_dim_last,
            ratios, n_ratios, g_diag_grp, g_diag_len, scale_is_fp16, out_scales);
    }
    return static_cast<int>(cudaGetLastError());
}

int kiri_cuda_obq_scalar_block_f32(
    float* w_blk,
    int w_stride,
    const float* K_blk,
    int k_stride,
    const float* L_diag_blk,
    void* scales,
    int s_stride,
    void* zeros,
    int z_stride,
    int8_t* q_out,
    int q_stride,
    float* wh_out,
    int wh_stride,
    float* wc_out,
    int wc_stride,
    float* E_out,
    int e_stride,
    int n_out,
    int m_total,
    int j0,
    int blk_len,
    int g_size,
    int qmin,
    int qmax,
    int q_pos,
    int symmetric,
    int scale_is_fp16,
    int zp_dtype,
    int mse_scale_search,
    const float* clip_ratios,
    int n_ratios,
    cudaStream_t stream
) {
    if (n_out <= 0 || blk_len <= 0) return 0;
    if (blk_len > 256 || g_size <= 0 || n_ratios > 16) return -2;
    if (w_blk == nullptr || K_blk == nullptr || L_diag_blk == nullptr ||
        scales == nullptr || q_out == nullptr || wh_out == nullptr || E_out == nullptr) {
        return -2;
    }

    const bool sym = (symmetric != 0) || (zeros == nullptr);
    const int warps_per_block = (n_out <= 64) ? 1 : 4;
    const int threads = warps_per_block * 32;
    const int blocks = (n_out + warps_per_block - 1) / warps_per_block;

    #define LAUNCH_OBQ_SCALAR(SLOTS)                                                               \
        do {                                                                                       \
            if (sym) {                                                                             \
                obq_scalar_block_f32_kernel<SLOTS, true><<<blocks, threads, 0, stream>>>(          \
                    w_blk, w_stride, K_blk, k_stride, L_diag_blk, scales, s_stride,                \
                    zeros, z_stride, q_out, q_stride, wh_out, wh_stride, wc_out, wc_stride,        \
                    E_out, e_stride, n_out, m_total, j0, blk_len, g_size, qmin, qmax, q_pos,       \
                    scale_is_fp16, zp_dtype, mse_scale_search, clip_ratios, n_ratios);             \
            } else {                                                                               \
                obq_scalar_block_f32_kernel<SLOTS, false><<<blocks, threads, 0, stream>>>(         \
                    w_blk, w_stride, K_blk, k_stride, L_diag_blk, scales, s_stride,                \
                    zeros, z_stride, q_out, q_stride, wh_out, wh_stride, wc_out, wc_stride,        \
                    E_out, e_stride, n_out, m_total, j0, blk_len, g_size, qmin, qmax, q_pos,       \
                    scale_is_fp16, zp_dtype, mse_scale_search, clip_ratios, n_ratios);             \
            }                                                                                      \
        } while (0)

    if (blk_len <= 32)       LAUNCH_OBQ_SCALAR(1);
    else if (blk_len <= 64)  LAUNCH_OBQ_SCALAR(2);
    else if (blk_len <= 128) LAUNCH_OBQ_SCALAR(4);
    else                     LAUNCH_OBQ_SCALAR(8);

    #undef LAUNCH_OBQ_SCALAR
    return static_cast<int>(cudaGetLastError());
}

int kiri_cuda_rtn_groupwise_f32(
    const float* w_in,
    int w_stride,
    void* scales,
    int s_stride,
    void* zeros,
    int z_stride,
    int8_t* q_out,
    int q_stride,
    float* wh_out,
    int wh_stride,
    int n_out,
    int n_in,
    int g_size,
    int n_groups,
    int qmin,
    int qmax,
    int q_pos,
    int symmetric,
    int scale_is_fp16,
    int zp_dtype,
    int mse_scale_search,
    const float* clip_ratios,
    int n_ratios,
    cudaStream_t stream
) {
    if (n_out <= 0 || n_in <= 0 || n_groups <= 0) return 0;
    if (g_size <= 0 || n_ratios > 16) return -2;
    if (w_in == nullptr || scales == nullptr || q_out == nullptr || wh_out == nullptr) return -2;

    const bool sym = (symmetric != 0) || (zeros == nullptr);
    const int total_warps = n_out * n_groups;
    const int warps_per_block = (total_warps <= 64) ? 1 : 4;
    const int threads = warps_per_block * 32;
    const int blocks = (total_warps + warps_per_block - 1) / warps_per_block;

    if (g_size <= 128) {
        if (sym) {
            rtn_groupwise_f32_kernel<true, true><<<blocks, threads, 0, stream>>>(
                w_in, w_stride, scales, s_stride, zeros, z_stride, q_out, q_stride, wh_out, wh_stride,
                n_out, n_in, g_size, n_groups, qmin, qmax, q_pos, scale_is_fp16, zp_dtype,
                mse_scale_search, clip_ratios, n_ratios);
        } else {
            rtn_groupwise_f32_kernel<false, true><<<blocks, threads, 0, stream>>>(
                w_in, w_stride, scales, s_stride, zeros, z_stride, q_out, q_stride, wh_out, wh_stride,
                n_out, n_in, g_size, n_groups, qmin, qmax, q_pos, scale_is_fp16, zp_dtype,
                mse_scale_search, clip_ratios, n_ratios);
        }
    } else {
        if (sym) {
            rtn_groupwise_f32_kernel<true, false><<<blocks, threads, 0, stream>>>(
                w_in, w_stride, scales, s_stride, zeros, z_stride, q_out, q_stride, wh_out, wh_stride,
                n_out, n_in, g_size, n_groups, qmin, qmax, q_pos, scale_is_fp16, zp_dtype,
                mse_scale_search, clip_ratios, n_ratios);
        } else {
            rtn_groupwise_f32_kernel<false, false><<<blocks, threads, 0, stream>>>(
                w_in, w_stride, scales, s_stride, zeros, z_stride, q_out, q_stride, wh_out, wh_stride,
                n_out, n_in, g_size, n_groups, qmin, qmax, q_pos, scale_is_fp16, zp_dtype,
                mse_scale_search, clip_ratios, n_ratios);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int kiri_cuda_refit_scales_cd_f32(
    const float* A,
    const float* B,
    void* scales,
    int n_out,
    int n_g,
    int n_sweeps,
    int scale_is_fp16,
    cudaStream_t stream
) {
    if (n_out <= 0 || n_g <= 0 || n_sweeps <= 0) return 0;
    if (n_g > 64 || A == nullptr || B == nullptr || scales == nullptr) return -2;
    const int threads = (n_out <= 64) ? 32 : 128;
    const int blocks = (n_out + threads - 1) / threads;
    refit_scales_cd_f32_kernel<<<blocks, threads, 0, stream>>>(
        A, B, scales, n_out, n_g, n_sweeps, scale_is_fp16);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

namespace {

// ---------------------------------------------------------------------------
// 7. Fused Output-Axis Col-Trellis Viterbi + 1-Col Reverse-Cholesky OBQ Kernel
//
// 1 CUDA Block (256 threads) per independent output tile [r0, r1) (tile_n <= 256, L <= 12):
//   - LUT (up to 4096 x 2 float = 32 KB) + prev/cur cost (8 KB) stay 100% in Shared Memory
//   - Working tile matrix `w_work` is stored column-major [n_tiles, K, tile_n] so the FP64
//     rank-1 OBQ update across 256 threads is 100% warp-coalesced with broadcast `K_mat[k, j]`!
//   - Exact mathematical parity with `kiri_cpu_trellis_col_obq_f64`.
// ---------------------------------------------------------------------------

__device__ __forceinline__ int dev_trellis_tile_bytes(int tile_rows, int L, int k_bits) {
    const int steps = (tile_rows + 1) >> 1;
    return ((L - k_bits) + steps * k_bits + 7) >> 3;
}

__device__ __forceinline__ void dev_pack_bits_lsb(uint8_t* dst, int bit_pos, uint32_t val, int n_bits) {
    for (int i = 0; i < n_bits; ++i) {
        const int p = bit_pos + i;
        dst[p >> 3] |= static_cast<uint8_t>(((val >> i) & 1u) << (p & 7));
    }
}

__global__ void trellis_col_obq_f64_kernel(
    const double* __restrict__ w_in,
    const double* __restrict__ L_diag,
    const double* __restrict__ K_mat,
    const double* __restrict__ g_diag,
    const int* __restrict__ col_perm,
    const float* __restrict__ lut,
    double* __restrict__ w_work,       // [n_tiles, K, tile_n] column-major per tile
    uint8_t* __restrict__ backptr_all, // [n_tiles, max_tile_steps, num_states]
    int n_out,
    int K,
    int L,
    int k_bits,
    int tile_n,
    int group_size,
    double rd_scale,
    double* __restrict__ out_scales,
    uint8_t* __restrict__ out_codes_packed,
    double* __restrict__ out_u
) {
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const int r0 = p * tile_n;
    if (r0 >= n_out) return;
    const int tile_rows = (r0 + tile_n <= n_out) ? tile_n : (n_out - r0);
    const int tile_steps = (tile_rows + 1) >> 1;
    const int n_full = n_out / tile_n;
    const int rem = n_out % tile_n;
    const int tb_full = dev_trellis_tile_bytes(tile_n, L, k_bits);
    const int tb_last = (rem > 0) ? dev_trellis_tile_bytes(rem, L, k_bits) : 0;
    const int tb = (p < n_full) ? tb_full : tb_last;
    const size_t full_region_bytes = static_cast<size_t>(n_full) * static_cast<size_t>(K) * static_cast<size_t>(tb_full);
    const size_t tile_base = (p < n_full)
        ? static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tb_full)
        : full_region_bytes;
    const int n_groups = (K + group_size - 1) / group_size;

    const int state_bits = L - k_bits;
    const int num_states = 1 << state_bits;
    const int state_mask = num_states - 1;
    const int branch = 1 << k_bits;
    const int lut_size = 1 << L;
    const bool use_obq = (L_diag != nullptr && K_mat != nullptr);

    // 46 KB Shared Memory fits comfortably in standard 48 KB SMEM for L <= 12, tile_n <= 256
    __shared__ float sh_lut0[4096];
    __shared__ float sh_lut1[4096];
    __shared__ float sh_prev[1024];
    __shared__ float sh_cur[1024];
    __shared__ float sh_srow[256];
    __shared__ float sh_wcol[256];
    __shared__ double sh_ucol[256];
    __shared__ float sh_red_val[256];
    __shared__ int sh_red_idx[256];

    // 1. Load LUT into Shared Memory (SoA)
    for (int w = tid; w < lut_size; w += 256) {
        sh_lut0[w] = lut[2 * w + 0];
        sh_lut1[w] = lut[2 * w + 1];
    }

    // 2. Copy tile weights into column-major working buffer w_tile[j * tile_rows + r]
    double* w_tile = w_work + static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tile_n);
    const int max_tile_steps = (tile_n + 1) >> 1;
    uint8_t* bp_tile = backptr_all + static_cast<size_t>(p) * static_cast<size_t>(max_tile_steps) * static_cast<size_t>(num_states);

    if (tid < tile_rows) {
        const double* src_row = w_in + static_cast<size_t>(r0 + tid) * static_cast<size_t>(K);
        for (int j = 0; j < K; ++j) {
            w_tile[static_cast<size_t>(j) * static_cast<size_t>(tile_rows) + tid] = src_row[j];
        }
    }
    __syncthreads();

    int last_gi = -1;
    for (int k = K - 1; k >= 0; --k) {
        const int orig_k = col_perm ? col_perm[k] : k;
        const int gi = k / group_size;
        const int orig_gi = orig_k / group_size;

        // Refresh group scale when entering a new group from the right
        if (gi != last_gi) {
            const int c0 = gi * group_size;
            const int c1 = (c0 + group_size < K) ? (c0 + group_size) : K;
            if (tid < tile_rows) {
                double a = 1e-8;
                if (g_diag != nullptr) {
                    double denom = 0.0;
                    double acc = 0.0;
                    for (int c = c0; c < c1; ++c) {
                        double gd = g_diag[c];
                        if (gd > 0.0) {
                            denom += gd;
                            double wv = w_tile[static_cast<size_t>(c) * static_cast<size_t>(tile_rows) + tid];
                            acc += wv * wv * gd;
                        }
                    }
                    denom = (denom > 1e-30) ? denom : 1e-30;
                    a = rd_scale * sqrt(acc / denom);
                } else {
                    double acc = 0.0;
                    for (int c = c0; c < c1; ++c) {
                        double wv = w_tile[static_cast<size_t>(c) * static_cast<size_t>(tile_rows) + tid];
                        acc += wv * wv;
                    }
                    a = rd_scale * sqrt(acc / static_cast<double>(c1 - c0));
                }
                if (!(a > 1e-8)) a = 1e-8;
                sh_srow[tid] = static_cast<float>(a);
                out_scales[static_cast<size_t>(r0 + tid) * static_cast<size_t>(n_groups) + static_cast<size_t>(orig_gi)] = a;
            }
            last_gi = gi;
        }

        if (tid < tile_rows) {
            sh_wcol[tid] = static_cast<float>(w_tile[static_cast<size_t>(k) * static_cast<size_t>(tile_rows) + tid]);
        }
        for (int s = tid; s < num_states; s += 256) {
            sh_prev[s] = 0.0f;
        }
        __syncthreads();

        // 3. Unconstrained parallel Viterbi DP along output axis r = 0..tile_rows-1
        for (int t = 0; t < tile_steps; ++t) {
            const int i0 = 2 * t;
            const int i1 = i0 + 1;
            const float a0 = sh_srow[i0];
            const float nw0 = -sh_wcol[i0];
            const bool has1 = (i1 < tile_rows);
            const float a1 = has1 ? sh_srow[i1] : 0.0f;
            const float nw1 = has1 ? -sh_wcol[i1] : 0.0f;
            uint8_t* bp = bp_tile + static_cast<size_t>(t) * static_cast<size_t>(num_states);

            for (int s_next = tid; s_next < num_states; s_next += 256) {
                const int w_base = s_next << k_bits;
                float best_c = 1e38f;
                int best_low = 0;
                if (has1) {
                    #pragma unroll 4
                    for (int low = 0; low < branch; ++low) {
                        const int w = w_base | low;
                        const float e0 = fmaf(a0, sh_lut0[w], nw0);
                        const float e1 = fmaf(a1, sh_lut1[w], nw1);
                        const float c = fmaf(e1, e1, fmaf(e0, e0, sh_prev[w & state_mask]));
                        if (c < best_c) {
                            best_c = c;
                            best_low = low;
                        }
                    }
                } else {
                    #pragma unroll 4
                    for (int low = 0; low < branch; ++low) {
                        const int w = w_base | low;
                        const float e0 = fmaf(a0, sh_lut0[w], nw0);
                        const float c = fmaf(e0, e0, sh_prev[w & state_mask]);
                        if (c < best_c) {
                            best_c = c;
                            best_low = low;
                        }
                    }
                }
                sh_cur[s_next] = best_c;
                bp[s_next] = static_cast<uint8_t>(best_low);
            }
            __syncthreads();

            // Periodically shift by min cost every 16 steps to prevent float drift
            float shift = 0.0f;
            if ((t & 15) == 15) {
                float local_min = 1e38f;
                for (int s = tid; s < num_states; s += 256) {
                    float v = sh_cur[s];
                    if (v < local_min) local_min = v;
                }
                sh_red_val[tid] = local_min;
                __syncthreads();
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid < stride && sh_red_val[tid + stride] < sh_red_val[tid]) {
                        sh_red_val[tid] = sh_red_val[tid + stride];
                    }
                    __syncthreads();
                }
                shift = (sh_red_val[0] > 0.0f && sh_red_val[0] < 1e30f) ? sh_red_val[0] : 0.0f;
            }
            for (int s = tid; s < num_states; s += 256) {
                sh_prev[s] = sh_cur[s] - shift;
            }
            __syncthreads();
        }

        // 4. Parallel argmin terminal state
        float best_end = 1e38f;
        int best_s = 0;
        for (int s = tid; s < num_states; s += 256) {
            float v = sh_prev[s];
            if (v < best_end || (v == best_end && s < best_s)) {
                best_end = v;
                best_s = s;
            }
        }
        sh_red_val[tid] = best_end;
        sh_red_idx[tid] = best_s;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float v2 = sh_red_val[tid + stride];
                int s2 = sh_red_idx[tid + stride];
                if (v2 < sh_red_val[tid] || (v2 == sh_red_val[tid] && s2 < sh_red_idx[tid])) {
                    sh_red_val[tid] = v2;
                    sh_red_idx[tid] = s2;
                }
            }
            __syncthreads();
        }

        // 5. Backtrack & LSB bit-pack directly into canonical (tile, orig_k) slot
        if (tid == 0) {
            int s = sh_red_idx[0];
            uint8_t b_steps[128];
            for (int t = tile_steps - 1; t >= 0; --t) {
                const int low = static_cast<int>(bp_tile[static_cast<size_t>(t) * static_cast<size_t>(num_states) + s]);
                const int w = (s << k_bits) | low;
                b_steps[t] = static_cast<uint8_t>(w >> state_bits);
                const int i0 = 2 * t;
                sh_ucol[i0] = static_cast<double>(sh_lut0[w]);
                if (i0 + 1 < tile_rows) sh_ucol[i0 + 1] = static_cast<double>(sh_lut1[w]);
                s = w & state_mask;
            }
            uint8_t* dst = out_codes_packed + tile_base + static_cast<size_t>(orig_k) * static_cast<size_t>(tb);
            for (int i = 0; i < tb; ++i) dst[i] = 0;
            dev_pack_bits_lsb(dst, 0, static_cast<uint32_t>(s), state_bits);
            for (int t = 0; t < tile_steps; ++t) {
                dev_pack_bits_lsb(dst, state_bits + t * k_bits, static_cast<uint32_t>(b_steps[t]), k_bits);
            }
        }
        __syncthreads();

        // 6. Store canonical out_u + Coalesced FP64 1-col Reverse-Cholesky OBQ update
        if (tid < tile_rows) {
            const double u_val = sh_ucol[tid];
            out_u[static_cast<size_t>(r0 + tid) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)] = u_val;
            if (use_obq && k > 0) {
                const double w_cur = w_tile[static_cast<size_t>(k) * static_cast<size_t>(tile_rows) + tid];
                const double er = (u_val * static_cast<double>(sh_srow[tid]) - w_cur) * L_diag[k];
                const double* k_row = K_mat + static_cast<size_t>(k) * static_cast<size_t>(K);
                for (int j = 0; j < k; ++j) {
                    const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(tile_rows) + tid;
                    w_tile[idx] = fma(er, k_row[j], w_tile[idx]);
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

extern "C" {

int kiri_cuda_trellis_col_obq_f64(
    const double* w_in,
    const double* L_diag,
    const double* K_mat,
    const double* g_diag,
    const int* col_perm,
    const float* lut,
    double* w_work,
    uint8_t* backptr_all,
    int n_out,
    int K,
    int L,
    int k_bits,
    int tile_n,
    int group_size,
    double rd_scale,
    double* out_scales,
    uint8_t* out_codes_packed,
    double* out_u,
    cudaStream_t stream
) {
    if (!w_in || !lut || !w_work || !backptr_all || !out_scales || !out_codes_packed || !out_u) return -1;
    if (L < 10 || L > 12 || k_bits < 2 || k_bits > 6 || k_bits >= L) return -2;
    if (n_out <= 0 || K <= 0 || tile_n <= 0 || tile_n > 256 || group_size <= 0) return -3;
    const int state_bits = L - k_bits;
    if (state_bits > 10) return -4; // num_states <= 1024 in shared memory
    const int n_tiles = (n_out + tile_n - 1) / tile_n;
    trellis_col_obq_f64_kernel<<<n_tiles, 256, 0, stream>>>(
        w_in, L_diag, K_mat, g_diag, col_perm, lut, w_work, backptr_all,
        n_out, K, L, k_bits, tile_n, group_size, rd_scale,
        out_scales, out_codes_packed, out_u
    );
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
