/*
 * kiri_cpu_trellis_kernels.cpp — C++20 Multithreaded Output-Axis Bitshift-Trellis
 * (`Col-Trellis`) Procedural Codebook, Fused Per-Tile 1-Column Reverse-Cholesky OBQ
 * Viterbi Encoder, and Reference Tiled Decoder.
 *
 * Exports (extern "C"):
 *   - kiri_cpu_trellis_build_lut(L, mode, seed, out_lut)
 *   - kiri_cpu_trellis_col_obq_f64(...)
 *   - kiri_cpu_trellis_col_decode_f32(...)
 *
 * Output-Axis Layout (perpendicular to the Hessian):
 *   A weight matrix W of shape [n_out, K] is partitioned along N_out into independent
 *   tiles of `tile_n` rows (default 256):
 *     n_full          = n_out / tile_n
 *     rem             = n_out % tile_n
 *     tile_steps_full = (tile_n + 1) / 2
 *     tile_bytes_full = ((L - k_bits) + tile_steps_full * k_bits + 7) / 8
 *     tile_bytes_last = (rem > 0) ? (((L - k_bits) + ((rem + 1) / 2) * k_bits + 7) / 8) : 0
 *
 *   For each full tile p in [0, n_full) and input column k in [0, K):
 *     offset = (p * K + k) * tile_bytes_full
 *   For the optional tail tile p == n_full (rem > 0) and input column k in [0, K):
 *     offset = n_full * K * tile_bytes_full + k * tile_bytes_last
 *   Buffer has 4 trailing zero padding bytes so branchless uint32 loads are always safe.
 *
 * Bitshift transition convention (LSB-first continuous tile-column bitstream, V=2 rows/step):
 *   bits [0, state_bits)                : initial state s_0
 *   bits [state_bits + t*k_bits, +k)    : emitted symbol b_t for t = 0..tile_steps-1
 *   window w_t = (load_u32_le(ptr + ((t*k_bits) >> 3)) >> ((t*k_bits) & 7)) & ((1u << L) - 1u)
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

inline uint32_t trellis_hash32(uint32_t x, uint32_t seed) noexcept {
    uint32_t h = (x ^ (seed * 0x9E3779B9u)) * 0x9E3779B1u + 0x85EBCA6Bu;
    h = (h ^ (h >> 16)) * 0x7FEB352Du;
    h = (h ^ (h >> 15)) * 0x846CA68Bu;
    return h ^ (h >> 16);
}

// Peter J. Acklam rational approximation of the inverse standard normal CDF Phi^{-1}(p).
// Maximum relative error < 1.15e-9 across (0, 1).
inline double norm_ppf_acklam(double p) noexcept {
    static constexpr double a1 = -3.969683028665376e+01;
    static constexpr double a2 =  2.209460984245205e+02;
    static constexpr double a3 = -2.759285104469687e+02;
    static constexpr double a4 =  1.383577518672690e+02;
    static constexpr double a5 = -3.066479806614716e+01;
    static constexpr double a6 =  2.506628277459239e+00;

    static constexpr double b1 = -5.447609879822406e+01;
    static constexpr double b2 =  1.615858368580409e+02;
    static constexpr double b3 = -1.556989798598866e+02;
    static constexpr double b4 =  6.680131188771972e+01;
    static constexpr double b5 = -1.328068155288572e+01;

    static constexpr double c1 = -7.784894002430293e-03;
    static constexpr double c2 = -3.223964580411365e-01;
    static constexpr double c3 = -2.400758277161838e+00;
    static constexpr double c4 = -2.549732539343734e+00;
    static constexpr double c5 =  4.374664141464968e+00;
    static constexpr double c6 =  2.938163982698783e+00;

    static constexpr double d1 =  7.784695709041462e-03;
    static constexpr double d2 =  3.224671290700398e-01;
    static constexpr double d3 =  2.445134137142996e+00;
    static constexpr double d4 =  3.754408661907416e+00;

    static constexpr double p_low  = 0.02425;
    static constexpr double p_high = 1.0 - p_low;

    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline uint16_t f32_to_f16_rne(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return uint16_t(sign | 0x7E00u);
        return uint16_t(sign | 0x7C00u);
    }
    const int32_t new_exp = int32_t(exp) - 127 + 15;
    if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const uint32_t shift = uint32_t(14 - new_exp);
        uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return uint16_t(sign | sub);
    }
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            if (new_exp + 1 >= 31) return uint16_t(sign | 0x7C00u);
            return uint16_t(sign | (uint32_t(new_exp + 1) << 10));
        }
    }
    return uint16_t(sign | (uint32_t(new_exp) << 10) | hmant);
}

inline int resolve_num_threads(int requested, int work_items) noexcept {
    if (work_items <= 1) return 1;
    int nt = requested;
    if (nt <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        nt = (hc > 0) ? int(hc) : 1;
    }
    return std::max(1, std::min(nt, work_items));
}

inline bool is_supported_L(int L) noexcept {
    return (L == 10 || L == 11 || L == 12 || L == 14);
}

inline int calc_tile_bytes(int tile_rows, int L, int k_bits) noexcept {
    const int n_steps = (tile_rows + 1) / 2;
    const int bits = (L - k_bits) + n_steps * k_bits;
    return (bits + 7) / 8;
}

inline void pack_bits_lsb(uint8_t* dst, int bit_pos, uint32_t val, int n_bits) noexcept {
    for (int i = 0; i < n_bits; ++i) {
        const int p = bit_pos + i;
        dst[p >> 3] |= static_cast<uint8_t>(((val >> i) & 1u) << (p & 7));
    }
}

} // namespace

extern "C" {

/*
 * Build procedural 0-byte codebook LUT of shape [1 << L, 2] (row-major float32).
 *   mode == 0: gauss_inv (exact Acklam Phi^{-1} from two independent hash32 streams)
 *   mode == 1: ih4       (Irwin-Hall 4x uint4 from single hash32, exact Var=1.0)
 */
int kiri_cpu_trellis_build_lut(int L, int mode, uint32_t seed, float* out_lut) {
    if (!out_lut || !is_supported_L(L) || (mode != 0 && mode != 1)) {
        return -1;
    }
    const uint32_t count = 1u << L;
    static constexpr double INV_2P32 = 1.0 / 4294967296.0;
    static constexpr float IH4_SCALE = 0.10846522890932808f; // 1.0 / sqrt(85.0)

    if (mode == 0) {
        const uint32_t seed1 = seed ^ 0xA5A55A5Au;
        for (uint32_t w = 0; w < count; ++w) {
            const uint32_t h0 = trellis_hash32(w, seed);
            const uint32_t h1 = trellis_hash32(w, seed1);
            const double u0 = (double(h0) + 0.5) * INV_2P32;
            const double u1 = (double(h1) + 0.5) * INV_2P32;
            out_lut[2u * w + 0u] = static_cast<float>(norm_ppf_acklam(u0));
            out_lut[2u * w + 1u] = static_cast<float>(norm_ppf_acklam(u1));
        }
    } else {
        for (uint32_t w = 0; w < count; ++w) {
            const uint32_t h = trellis_hash32(w, seed);
            const int s0 = int((h >> 0) & 0xFu) + int((h >> 4) & 0xFu) +
                           int((h >> 8) & 0xFu) + int((h >> 12) & 0xFu);
            const int s1 = int((h >> 16) & 0xFu) + int((h >> 20) & 0xFu) +
                           int((h >> 24) & 0xFu) + int((h >> 28) & 0xFu);
            out_lut[2u * w + 0u] = (float(s0) - 30.0f) * IH4_SCALE;
            out_lut[2u * w + 1u] = (float(s1) - 30.0f) * IH4_SCALE;
        }
    }
    return 0;
}

/*
 * Fused Per-Tile Output-Axis Trellis Viterbi + Exact 1-Column Reverse-Cholesky OBQ.
 *
 * Each thread independently processes one or more output-row tiles [r0, r1) across
 * the ENTIRE column sweep k = K-1 down to 0 (zero barriers inside the OBQ loop!).
 *
 * Writes directly into canonical (unpermuted) column index `orig_k = col_perm[k]`
 * when `col_perm != nullptr`, and canonical group index `orig_gi = orig_k / group_size`.
 *
 * Arguments:
 *   w_in             : [n_out, K] row-major double (already FWHT-rotated & act_order-permuted)
 *   L_diag           : [K] diagonal L[k, k] of lower-tri Cholesky (nullptr => RTN)
 *   K_mat            : [K, K] lower-tri K = L^{-1} row-major (nullptr => RTN)
 *   g_diag           : [K] Gram diagonal for weighted RMS group scale init (nullptr => unweighted)
 *   col_perm         : [K] maps permuted col k -> original col orig_k (nullptr => identity)
 *   lut              : [1 << L, 2] procedural codebook float32
 *   n_out, K         : matrix dimensions
 *   L                : window width (10, 11, 12, 14)
 *   k_bits           : emitted bits per V=2 step (2..6 -> 1.0..3.0 bit/weight)
 *   tile_n           : output rows per independent tile (default 256)
 *   group_size       : columns per scale group along K (default 64)
 *   rd_scale         : Gaussian R-D shrinkage sqrt(1 - 2^{-2R})
 *   out_scales       : [n_out, n_groups] initial double group scales (canonical group order)
 *   out_codes_packed : [(n_full * tb_full + tb_last) * K + 4] zero-initialized uint8 buffer
 *   out_u            : [n_out, K] unscaled decoded codewords (canonical column order)
 *   num_threads      : 0 = auto
 */
int kiri_cpu_trellis_col_obq_f64(
    const double* w_in,
    const double* L_diag,
    const double* K_mat,
    const double* g_diag,
    const int* col_perm,
    const float* lut,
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
    int num_threads
) {
    if (!w_in || !lut || !out_scales || !out_codes_packed || !out_u) return -1;
    if (!is_supported_L(L) || k_bits < 2 || k_bits > 6 || k_bits >= L) return -2;
    if (n_out <= 0 || K <= 0 || tile_n <= 0 || group_size <= 0) return -3;
    if ((L_diag == nullptr) != (K_mat == nullptr)) return -4;

    const bool use_obq = (L_diag != nullptr);
    const int n_full = n_out / tile_n;
    const int rem = n_out % tile_n;
    const int n_tiles = n_full + (rem > 0 ? 1 : 0);
    const int tb_full = calc_tile_bytes(tile_n, L, k_bits);
    const int tb_last = (rem > 0) ? calc_tile_bytes(rem, L, k_bits) : 0;
    const int n_groups = (K + group_size - 1) / group_size;

    const int state_bits = L - k_bits;
    const int num_states = 1 << state_bits;
    const int state_mask = num_states - 1;
    const int branch = 1 << k_bits;
    const int lut_size = 1 << L;

    // SoA LUT copy for sequential SIMD scans inside inner Viterbi loop.
    std::vector<float> lut0(static_cast<size_t>(lut_size));
    std::vector<float> lut1(static_cast<size_t>(lut_size));
    for (int w = 0; w < lut_size; ++w) {
        lut0[static_cast<size_t>(w)] = lut[2 * w + 0];
        lut1[static_cast<size_t>(w)] = lut[2 * w + 1];
    }

    const int nt = resolve_num_threads(num_threads, n_tiles);
    const float inf = std::numeric_limits<float>::infinity();
    const size_t full_region_bytes = static_cast<size_t>(n_full) * static_cast<size_t>(K) * static_cast<size_t>(tb_full);

    auto worker = [&](int p0, int p1) {
        const int max_tile_rows = tile_n;
        const int max_tile_steps = (max_tile_rows + 1) / 2;

        std::vector<double> w_tile;
        std::vector<double> s_row(static_cast<size_t>(max_tile_rows));
        std::vector<double> u_col(static_cast<size_t>(max_tile_rows));
        std::vector<double> e_col(static_cast<size_t>(max_tile_rows));
        std::vector<float> prev_cost(static_cast<size_t>(num_states));
        std::vector<float> cur_cost(static_cast<size_t>(num_states));
        std::vector<uint8_t> backptr(static_cast<size_t>(max_tile_steps) * static_cast<size_t>(num_states));
        std::vector<uint8_t> b_steps(static_cast<size_t>(max_tile_steps));
        std::vector<uint8_t> grp_ready(static_cast<size_t>(n_groups));

        const float* p_u0 = lut0.data();
        const float* p_u1 = lut1.data();

        for (int p = p0; p < p1; ++p) {
            const int r0 = p * tile_n;
            const int r1 = std::min(n_out, r0 + tile_n);
            const int tile_rows = r1 - r0;
            const int tile_steps = (tile_rows + 1) / 2;
            const int tb = (p < n_full) ? tb_full : tb_last;
            const size_t tile_base = (p < n_full)
                ? static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tb_full)
                : full_region_bytes;

            w_tile.resize(static_cast<size_t>(tile_rows) * static_cast<size_t>(K));
            std::memcpy(
                w_tile.data(),
                w_in + static_cast<size_t>(r0) * static_cast<size_t>(K),
                static_cast<size_t>(tile_rows) * static_cast<size_t>(K) * sizeof(double)
            );
            std::fill(grp_ready.begin(), grp_ready.end(), uint8_t(0));

            for (int k = K - 1; k >= 0; --k) {
                const int orig_k = col_perm ? col_perm[k] : k;
                const int gi = k / group_size;
                const int orig_gi = orig_k / group_size;

                // Refresh group scale when entering group `gi` from the right.
                if (!grp_ready[static_cast<size_t>(gi)]) {
                    const int c0 = gi * group_size;
                    const int c1 = std::min(K, c0 + group_size);
                    if (g_diag != nullptr) {
                        double denom = 0.0;
                        for (int c = c0; c < c1; ++c) denom += std::max(g_diag[c], 0.0);
                        denom = std::max(denom, 1e-30);
                        for (int r = 0; r < tile_rows; ++r) {
                            const double* wr = w_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                            double acc = 0.0;
                            for (int c = c0; c < c1; ++c) {
                                acc += wr[c] * wr[c] * std::max(g_diag[c], 0.0);
                            }
                            const double a = std::max(rd_scale * std::sqrt(acc / denom), 1e-8);
                            s_row[static_cast<size_t>(r)] = a;
                            out_scales[static_cast<size_t>(r0 + r) * static_cast<size_t>(n_groups) + static_cast<size_t>(orig_gi)] = a;
                        }
                    } else {
                        const double inv_cnt = 1.0 / double(c1 - c0);
                        for (int r = 0; r < tile_rows; ++r) {
                            const double* wr = w_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                            double acc = 0.0;
                            for (int c = c0; c < c1; ++c) acc += wr[c] * wr[c];
                            const double a = std::max(rd_scale * std::sqrt(acc * inv_cnt), 1e-8);
                            s_row[static_cast<size_t>(r)] = a;
                            out_scales[static_cast<size_t>(r0 + r) * static_cast<size_t>(n_groups) + static_cast<size_t>(orig_gi)] = a;
                        }
                    }
                    grp_ready[static_cast<size_t>(gi)] = uint8_t(1);
                } else {
                    for (int r = 0; r < tile_rows; ++r) {
                        s_row[static_cast<size_t>(r)] =
                            out_scales[static_cast<size_t>(r0 + r) * static_cast<size_t>(n_groups) + static_cast<size_t>(orig_gi)];
                    }
                }

                // Unconstrained Viterbi DP along output axis r = 0..tile_rows-1.
                std::fill(prev_cost.begin(), prev_cost.end(), 0.0f);
                for (int t = 0; t < tile_steps; ++t) {
                    const int i0 = 2 * t;
                    const int i1 = i0 + 1;
                    const float a0 = static_cast<float>(s_row[static_cast<size_t>(i0)]);
                    const float w0 = static_cast<float>(w_tile[static_cast<size_t>(i0) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                    const bool has1 = (i1 < tile_rows);
                    const float a1 = has1 ? static_cast<float>(s_row[static_cast<size_t>(i1)]) : 0.0f;
                    const float w1 = has1 ? static_cast<float>(w_tile[static_cast<size_t>(i1) * static_cast<size_t>(K) + static_cast<size_t>(k)]) : 0.0f;

                    uint8_t* bp = backptr.data() + static_cast<size_t>(t) * static_cast<size_t>(num_states);
                    float step_min = inf;
                    if (has1) {
                        for (int s_next = 0; s_next < num_states; ++s_next) {
                            const int w_base = s_next << k_bits;
                            float best_c = inf;
                            int best_low = 0;
                            for (int low = 0; low < branch; ++low) {
                                const int w = w_base | low;
                                const float e0 = a0 * p_u0[w] - w0;
                                const float e1 = a1 * p_u1[w] - w1;
                                const float c = prev_cost[static_cast<size_t>(w & state_mask)] + e0 * e0 + e1 * e1;
                                if (c < best_c) {
                                    best_c = c;
                                    best_low = low;
                                }
                            }
                            cur_cost[static_cast<size_t>(s_next)] = best_c;
                            bp[s_next] = static_cast<uint8_t>(best_low);
                            if (best_c < step_min) step_min = best_c;
                        }
                    } else {
                        for (int s_next = 0; s_next < num_states; ++s_next) {
                            const int w_base = s_next << k_bits;
                            float best_c = inf;
                            int best_low = 0;
                            for (int low = 0; low < branch; ++low) {
                                const int w = w_base | low;
                                const float e0 = a0 * p_u0[w] - w0;
                                const float c = prev_cost[static_cast<size_t>(w & state_mask)] + e0 * e0;
                                if (c < best_c) {
                                    best_c = c;
                                    best_low = low;
                                }
                            }
                            cur_cost[static_cast<size_t>(s_next)] = best_c;
                            bp[s_next] = static_cast<uint8_t>(best_low);
                            if (best_c < step_min) step_min = best_c;
                        }
                    }

                    if (std::isfinite(step_min) && step_min > 0.0f) {
                        for (int s = 0; s < num_states; ++s) {
                            cur_cost[static_cast<size_t>(s)] -= step_min;
                        }
                    }
                    prev_cost.swap(cur_cost);
                }

                // Backtrack from global minimum terminal state (0 state-steering loss!).
                float best_end = prev_cost[0];
                int s = 0;
                for (int si = 1; si < num_states; ++si) {
                    if (prev_cost[static_cast<size_t>(si)] < best_end) {
                        best_end = prev_cost[static_cast<size_t>(si)];
                        s = si;
                    }
                }
                for (int t = tile_steps - 1; t >= 0; --t) {
                    const int low = int(backptr[static_cast<size_t>(t) * static_cast<size_t>(num_states) + static_cast<size_t>(s)]);
                    const int w = (s << k_bits) | low;
                    b_steps[static_cast<size_t>(t)] = static_cast<uint8_t>(w >> state_bits);
                    const int i0 = 2 * t;
                    u_col[static_cast<size_t>(i0)] = double(p_u0[w]);
                    if (i0 + 1 < tile_rows) {
                        u_col[static_cast<size_t>(i0 + 1)] = double(p_u1[w]);
                    }
                    s = w & state_mask;
                }
                const uint32_t s0 = static_cast<uint32_t>(s);

                // Pack LSB-first directly into canonical (tile, orig_k) slot.
                uint8_t* dst = out_codes_packed + tile_base + static_cast<size_t>(orig_k) * static_cast<size_t>(tb);
                std::memset(dst, 0, static_cast<size_t>(tb));
                pack_bits_lsb(dst, 0, s0, state_bits);
                for (int t = 0; t < tile_steps; ++t) {
                    pack_bits_lsb(dst, state_bits + t * k_bits, uint32_t(b_steps[static_cast<size_t>(t)]), k_bits);
                }

                // Store decoded codewords into canonical [r, orig_k].
                for (int r = 0; r < tile_rows; ++r) {
                    out_u[static_cast<size_t>(r0 + r) * static_cast<size_t>(K) + static_cast<size_t>(orig_k)] =
                        u_col[static_cast<size_t>(r)];
                }

                // Exact 1-column Reverse-Cholesky OBQ compensation to remaining columns j < k.
                if (use_obq && k > 0) {
                    const double l_kk = L_diag[k];
                    const double* k_row = K_mat + static_cast<size_t>(k) * static_cast<size_t>(K);
                    for (int r = 0; r < tile_rows; ++r) {
                        const double w_cur = w_tile[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(k)];
                        const double wh = u_col[static_cast<size_t>(r)] * s_row[static_cast<size_t>(r)];
                        e_col[static_cast<size_t>(r)] = (wh - w_cur) * l_kk;
                    }
                    for (int r = 0; r < tile_rows; ++r) {
                        const double er = e_col[static_cast<size_t>(r)];
                        double* wr = w_tile.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
                        for (int j = 0; j < k; ++j) {
                            wr[j] += er * k_row[j];
                        }
                    }
                }
            }
        }
    };

    if (nt == 1) {
        worker(0, n_tiles);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        const int chunk = (n_tiles + nt - 1) / nt;
        for (int ti = 0; ti < nt; ++ti) {
            const int p0 = ti * chunk;
            const int p1 = std::min(n_tiles, p0 + chunk);
            if (p0 >= p1) break;
            threads.emplace_back(worker, p0, p1);
        }
        for (auto& th : threads) th.join();
    }
    return 0;
}

/*
 * Output-axis tiled reference bitstream decoder (4-op branchless window extract).
 *
 * Arguments:
 *   codes_packed : [(n_full * tb_full + tb_last) * K + 4] byte buffer (+4 zero tail bytes)
 *   scales       : [n_out, n_groups] uint16_t (f16) when scale_mode==0, uint8_t when scale_mode==1
 *   scale_row    : nullptr when scale_mode==0, [n_out] uint16_t (f16) when scale_mode==1
 *   lut          : [1 << L, 2] float32 codebook
 *   n_out, K     : output matrix dimensions
 *   L, k_bits    : Trellis window width & emitted bits per V=2 step
 *   tile_n       : output rows per tile
 *   group_size   : columns per scale group along K
 *   scale_mode   : 0 = f16, 1 = uint8_row
 *   out_w        : [n_out, K] float32 output
 *   num_threads  : 0 = auto
 */
int kiri_cpu_trellis_col_decode_f32(
    const uint8_t* codes_packed,
    const void* scales,
    const uint16_t* scale_row,
    const float* lut,
    int n_out,
    int K,
    int L,
    int k_bits,
    int tile_n,
    int group_size,
    int scale_mode,
    float* out_w,
    int num_threads
) {
    if (!codes_packed || !scales || !lut || !out_w) return -1;
    if (!is_supported_L(L) || k_bits < 2 || k_bits > 6 || k_bits >= L) return -2;
    if (n_out <= 0 || K <= 0 || tile_n <= 0 || group_size <= 0) return -3;
    if (scale_mode != 0 && scale_mode != 1) return -4;
    if (scale_mode == 1 && !scale_row) return -5;

    const int n_full = n_out / tile_n;
    const int rem = n_out % tile_n;
    const int n_tiles = n_full + (rem > 0 ? 1 : 0);
    const int tb_full = calc_tile_bytes(tile_n, L, k_bits);
    const int tb_last = (rem > 0) ? calc_tile_bytes(rem, L, k_bits) : 0;
    const int n_groups = (K + group_size - 1) / group_size;
    const uint32_t w_mask = (1u << L) - 1u;

    const uint16_t* scales_f16 = static_cast<const uint16_t*>(scales);
    const uint8_t* scales_u8 = static_cast<const uint8_t*>(scales);
    const size_t full_region_bytes = static_cast<size_t>(n_full) * static_cast<size_t>(K) * static_cast<size_t>(tb_full);
    const int nt = resolve_num_threads(num_threads, n_tiles);

    auto worker = [&](int p0, int p1) {
        std::vector<float> eff_scales(static_cast<size_t>(tile_n) * static_cast<size_t>(n_groups));
        for (int p = p0; p < p1; ++p) {
            const int r0 = p * tile_n;
            const int r1 = std::min(n_out, r0 + tile_n);
            const int tile_rows = r1 - r0;
            const int tile_steps = (tile_rows + 1) / 2;
            const int tb = (p < n_full) ? tb_full : tb_last;
            const size_t tile_base = (p < n_full)
                ? static_cast<size_t>(p) * static_cast<size_t>(K) * static_cast<size_t>(tb_full)
                : full_region_bytes;

            for (int r = 0; r < tile_rows; ++r) {
                float* dst_s = eff_scales.data() + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
                if (scale_mode == 0) {
                    const uint16_t* sr = scales_f16 + static_cast<size_t>(r0 + r) * static_cast<size_t>(n_groups);
                    for (int g = 0; g < n_groups; ++g) dst_s[g] = f16_to_f32(sr[g]);
                } else {
                    const float rs = f16_to_f32(scale_row[r0 + r]);
                    const uint8_t* sr = scales_u8 + static_cast<size_t>(r0 + r) * static_cast<size_t>(n_groups);
                    for (int g = 0; g < n_groups; ++g) {
                        const float eff = rs * (float(sr[g]) * (1.0f / 255.0f));
                        dst_s[g] = f16_to_f32(f32_to_f16_rne(eff));
                    }
                }
            }

            for (int k = 0; k < K; ++k) {
                const int gi = k / group_size;
                const uint8_t* ptr = codes_packed + tile_base + static_cast<size_t>(k) * static_cast<size_t>(tb);
                for (int t = 0; t < tile_steps; ++t) {
                    const uint32_t bit_pos = uint32_t(t) * uint32_t(k_bits);
                    uint32_t word = 0;
                    std::memcpy(&word, ptr + (bit_pos >> 3), sizeof(uint32_t));
                    const uint32_t w = (word >> (bit_pos & 7u)) & w_mask;

                    const int i0 = 2 * t;
                    const float a0 = eff_scales[static_cast<size_t>(i0) * static_cast<size_t>(n_groups) + static_cast<size_t>(gi)];
                    out_w[static_cast<size_t>(r0 + i0) * static_cast<size_t>(K) + static_cast<size_t>(k)] = a0 * lut[2u * w + 0u];
                    const int i1 = i0 + 1;
                    if (i1 < tile_rows) {
                        const float a1 = eff_scales[static_cast<size_t>(i1) * static_cast<size_t>(n_groups) + static_cast<size_t>(gi)];
                        out_w[static_cast<size_t>(r0 + i1) * static_cast<size_t>(K) + static_cast<size_t>(k)] = a1 * lut[2u * w + 1u];
                    }
                }
            }
        }
    };

    if (nt == 1) {
        worker(0, n_tiles);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt));
        const int chunk = (n_tiles + nt - 1) / nt;
        for (int ti = 0; ti < nt; ++ti) {
            const int p0 = ti * chunk;
            const int p1 = std::min(n_tiles, p0 + chunk);
            if (p0 >= p1) break;
            threads.emplace_back(worker, p0, p1);
        }
        for (auto& th : threads) th.join();
    }
    return 0;
}

} // extern "C"
