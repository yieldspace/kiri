// KIRI Offline Quantization C++20 Multithreaded CPU Kernels
// Mirrors the exact mathematical semantics of `kiri/seed_vq.py` & `kiri/kernels/cuda/kiri_cuda_kernels.cu`:
//   - kiri_cpu_e8_encode_block_f64: exact CVP_E8 + 240-root L_jj-whitened refinement
//     with exact lower-bound early pruning + ECVQ + 7-step radial bisection + FP64 mod-radix bit-packing
//   - kiri_cpu_e8_1p0_encode_block_f64: exact 256-entry L_jj-whitened LUT argmin
//   - kiri_cpu_e8_group_scale_f64: exact 1D MSE clip-ratio scale search for k in {2, 3, 4, 5, 6}

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace {

static constexpr int KIRI_SCALE_F32 = 0;
static constexpr int KIRI_SCALE_F16 = 1;
static constexpr int KIRI_SCALE_F64 = 2;

// ---------------------------------------------------------------------------
// Minimal persistent C++20 worker thread pool (zero spawn overhead per block)
// ---------------------------------------------------------------------------

class QuantThreadPool {
public:
    explicit QuantThreadPool(int n_threads)
        : n_threads_(std::max(1, n_threads)),
          max_threads_(std::max(1, n_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(n_threads_ - 1));
            for (int tid = 1; tid < n_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~QuantThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int num_threads() const { return max_threads_.load(std::memory_order_relaxed); }

    void set_num_threads(int n) {
        int clamped = (n <= 0) ? n_threads_ : std::clamp(n, 1, n_threads_);
        max_threads_.store(clamped, std::memory_order_relaxed);
    }

    void parallel_for(int n_items, int min_per_thread, const std::function<void(int, int)>& fn) {
        const int lim = max_threads_.load(std::memory_order_relaxed);
        if (lim <= 1 || n_items < 2 * min_per_thread) {
            fn(0, n_items);
            return;
        }
        const int active = std::min(lim, std::max(1, n_items / min_per_thread));
        if (active <= 1) {
            fn(0, n_items);
            return;
        }
        // Serialize concurrent callers (rare in offline quant)
        std::lock_guard<std::mutex> call_lk(call_mu_);
        const int chunk = (n_items + active - 1) / active;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            n_items_ = n_items;
            chunk_ = chunk;
            active_ = active;
            pending_.store(active - 1, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();

        // Main thread processes slice 0
        const int s0 = 0;
        const int e0 = std::min(n_items, chunk);
        if (s0 < e0) fn(s0, e0);

        // Wait for active worker slices
        if (pending_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            cv_done_.wait(lk, [this]() { return pending_.load(std::memory_order_acquire) == 0; });
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        for (;;) {
            const std::function<void(int, int)>* fn = nullptr;
            int s = 0, e = 0;
            bool do_work = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [this, my_gen]() { return gen_ != my_gen || stop_; });
                if (stop_) return;
                my_gen = gen_;
                if (tid < active_) {
                    fn = fn_;
                    s = tid * chunk_;
                    e = std::min(n_items_, s + chunk_);
                    do_work = true;
                }
            }
            if (do_work) {
                if (s < e && fn != nullptr) {
                    (*fn)(s, e);
                }
                if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(done_mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int n_threads_;
    std::atomic<int> max_threads_;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::mutex done_mu_;
    std::condition_variable cv_done_;
    const std::function<void(int, int)>* fn_ = nullptr;
    int n_items_ = 0;
    int chunk_ = 0;
    int active_ = 1;
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::atomic<int> pending_{0};
};

static QuantThreadPool& get_pool() {
    static QuantThreadPool pool([]() {
        unsigned hc = std::thread::hardware_concurrency();
        if (hc == 0) hc = 4;
        return static_cast<int>(hc);
    }());
    return pool;
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 float16 round-to-nearest-even helpers (bit-exact with PyTorch)
// ---------------------------------------------------------------------------

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x47800000u) {
        if (abs_x > 0x7F800000u) {
            // NaN
            uint16_t payload = static_cast<uint16_t>((abs_x & 0x007FFFFFu) >> 13);
            if (payload == 0) payload = 1;
            return static_cast<uint16_t>(sign | 0x7C00u | payload);
        }
        // Inf or overflow to Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        // Subnormal or zero in fp16
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t exp = abs_x >> 23;
        const uint32_t mant = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;  // in [14, 24]
        const uint32_t half_lsb = 1u << (shift - 1u);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t rounded = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > half_lsb || (rem == half_lsb && (rounded & 1u))) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t exp = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = abs_x & 0x007FFFFFu;
    uint32_t res = exp | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        ++res;
    }
    return static_cast<uint16_t>(sign | res);
}

static inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

static inline double cast_scale_cand_f64(double s_raw, int scale_dtype) {
    if (scale_dtype == KIRI_SCALE_F16) {
        double s = static_cast<double>(f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(s_raw))));
        return (s > 0.0) ? s : 6.103515625e-5;  // torch.finfo(torch.float16).tiny = 2^-14
    }
    if (scale_dtype == KIRI_SCALE_F32) {
        double s = static_cast<double>(static_cast<float>(s_raw));
        return (s > 1e-12) ? s : 1e-12;
    }
    return (s_raw > 1e-12) ? s_raw : 1e-12;
}

static inline void store_scale_out(void* out_scales, int idx, double s_val, int scale_dtype) {
    if (scale_dtype == KIRI_SCALE_F16) {
        uint16_t h = f32_to_f16_bits(static_cast<float>(s_val));
        float hf = f16_bits_to_f32(h);
        if (std::isfinite(hf) && !(hf > 0.0f)) {
            h = f32_to_f16_bits(6.103515625e-5f);
        }
        static_cast<uint16_t*>(out_scales)[idx] = h;
    } else if (scale_dtype == KIRI_SCALE_F32) {
        float v = std::isfinite(s_val) ? std::max(static_cast<float>(s_val), 1e-12f) : static_cast<float>(s_val);
        static_cast<float*>(out_scales)[idx] = v;
    } else {
        double v = std::isfinite(s_val) ? std::max(s_val, 1e-12) : s_val;
        static_cast<double*>(out_scales)[idx] = v;
    }
}

// ---------------------------------------------------------------------------
// Exact E8 lattice constants & precomputed 240 roots + 256-entry e8_1p0 LUT
// ---------------------------------------------------------------------------

static constexpr int KIRI_E8_RADICES[4][8] = {
    {2, 2, 2, 2, 4, 4, 4, 4}, // k=3
    {4, 4, 4, 4, 4, 4, 4, 4}, // k=4
    {4, 4, 4, 4, 8, 8, 8, 8}, // k=5
    {8, 8, 8, 8, 8, 8, 8, 8}  // k=6
};

static constexpr int KIRI_E8_BIT_SHIFTS[4][8] = {
    {0, 1, 2, 3, 4, 6, 8, 10},    // k=3
    {0, 2, 4, 6, 8, 10, 12, 14},  // k=4
    {0, 2, 4, 6, 8, 11, 14, 17},  // k=5
    {0, 3, 6, 9, 12, 15, 18, 21}  // k=6
};

static constexpr double KIRI_E8_B_TILDE_INV[4][8][8] = {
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
static constexpr double KIRI_E8_A_TIE_ROT_ALL[4][8] = {
    {  -8.0 / 4194304.0,   -4.0 / 4194304.0,   -72.0 / 4194304.0,   -36.0 / 4194304.0,
     -648.0 / 4194304.0, -324.0 / 4194304.0, -5832.0 / 4194304.0, -2916.0 / 4194304.0}, // k=3
    {  -2.0 / 4194304.0,   -6.0 / 4194304.0,   -18.0 / 4194304.0,   -54.0 / 4194304.0,
     -162.0 / 4194304.0, -486.0 / 4194304.0, -1458.0 / 4194304.0, -4374.0 / 4194304.0}, // k=4
    {   2.0 / 4194304.0,   -4.0 / 4194304.0,    18.0 / 4194304.0,   -36.0 / 4194304.0,
      162.0 / 4194304.0, -324.0 / 4194304.0,  1458.0 / 4194304.0, -2916.0 / 4194304.0}, // k=5
    {   3.0 / 4194304.0,   -1.0 / 4194304.0,    27.0 / 4194304.0,    -9.0 / 4194304.0,
      243.0 / 4194304.0,  -81.0 / 4194304.0,  2187.0 / 4194304.0,  -729.0 / 4194304.0}  // k=6
};

struct E8TablesF64 {
    alignas(64) double roots_240[240][8];
    alignas(64) double k2_lut[256][8];
    double n2_root;
    double n2_axis;

    E8TablesF64() {
        const double inv_rms = 1.0 / std::sqrt(490.24 / 2048.0);
        int idx = 0;
        // 1. 112 integer roots (exact order matching _build_e8_roots_240_f64)
        for (int i = 0; i < 8; ++i) {
            for (int j = i + 1; j < 8; ++j) {
                const double signs[2] = {-1.0, 1.0};
                for (int si = 0; si < 2; ++si) {
                    for (int sj = 0; sj < 2; ++sj) {
                        for (int d = 0; d < 8; ++d) {
                            roots_240[idx][d] = 0.0;
                            k2_lut[idx][d] = 0.0;
                        }
                        roots_240[idx][i] = signs[si];
                        roots_240[idx][j] = signs[sj];
                        k2_lut[idx][i] = signs[si] * inv_rms;
                        k2_lut[idx][j] = signs[sj] * inv_rms;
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
                for (int d = 0; d < 8; ++d) {
                    double val = ((mask >> d) & 1) ? -0.5 : 0.5;
                    roots_240[idx][d] = val;
                    k2_lut[idx][d] = val * inv_rms;
                }
                ++idx;
            }
        }
        // 3. 16 inner-shell axes for e8_1p0 LUT
        for (int i = 0; i < 8; ++i) {
            const double signs[2] = {1.0, -1.0};
            for (int s = 0; s < 2; ++s) {
                for (int d = 0; d < 8; ++d) k2_lut[idx][d] = 0.0;
                k2_lut[idx][i] = 0.8 * signs[s] * inv_rms;
                ++idx;
            }
        }
        n2_root = 0.0;
        n2_axis = 0.0;
        for (int d = 0; d < 8; ++d) {
            n2_root += k2_lut[0][d] * k2_lut[0][d];
            n2_axis += k2_lut[240][d] * k2_lut[240][d];
        }
    }
};

static inline const E8TablesF64& get_tables() {
    static const E8TablesF64 tables;
    return tables;
}

// ---------------------------------------------------------------------------
// Exact O(8) Conway-Sloane CVP_E8, Voronoi membership & mod-radix code pack
// ---------------------------------------------------------------------------

static inline void cvp_d8_f64(const double x[8], double out[8]) {
    double r[8];
    double r_sum = 0.0;
    int best_idx = 0;
    double best_abs = -1.0;
    double best_step = 1.0;
    for (int d = 0; d < 8; ++d) {
        double ri = std::rint(x[d]);
        r[d] = ri;
        r_sum += ri;
        double diff = x[d] - ri;
        double ad = std::fabs(diff);
        if (ad > best_abs) {
            best_abs = ad;
            best_idx = d;
            best_step = (diff >= 0.0) ? 1.0 : -1.0;
        }
    }
    const bool odd = (r_sum - 2.0 * std::floor(r_sum * 0.5)) > 0.5;
    for (int d = 0; d < 8; ++d) {
        out[d] = r[d] + ((odd && d == best_idx) ? best_step : 0.0);
    }
}

static inline void cvp_e8_f64(const double x[8], double out[8]) {
    double z0[8], xm[8], z1[8];
    cvp_d8_f64(x, z0);
    for (int d = 0; d < 8; ++d) xm[d] = x[d] - 0.5;
    cvp_d8_f64(xm, z1);
    double d0 = 0.0, d1 = 0.0;
    for (int d = 0; d < 8; ++d) {
        z1[d] += 0.5;
        double e0 = x[d] - z0[d];
        double e1 = x[d] - z1[d];
        d0 = std::fma(e0, e0, d0);
        d1 = std::fma(e1, e1, d1);
    }
    const bool pick0 = (d0 <= d1);
    for (int d = 0; d < 8; ++d) {
        out[d] = pick0 ? z0[d] : z1[d];
    }
}

template <int K_LEVEL>
static inline bool in_e8_voronoi_cell_k_f64(const double u[8]) {
    double y_exact[8];
    if constexpr (K_LEVEL == 3) {
        for (int p = 0; p < 4; ++p) {
            double a = u[2 * p], b = u[2 * p + 1];
            y_exact[2 * p]     = -0.25 * (a + b);
            y_exact[2 * p + 1] =  0.25 * (a - b);
        }
    } else if constexpr (K_LEVEL == 4) {
        for (int d = 0; d < 8; ++d) y_exact[d] = -0.25 * u[d];
    } else if constexpr (K_LEVEL == 5) {
        for (int p = 0; p < 4; ++p) {
            double a = u[2 * p], b = u[2 * p + 1];
            y_exact[2 * p]     =  0.125 * (b - a);
            y_exact[2 * p + 1] = -0.125 * (a + b);
        }
    } else { // K_LEVEL == 6
        for (int p = 0; p < 4; ++p) {
            double a = u[2 * p], b = u[2 * p + 1];
            y_exact[2 * p]     =  0.125 * b;
            y_exact[2 * p + 1] = -0.125 * a;
        }
    }

    // Covering radius of E8 is 1.0 -> fast necessary reject
    double n2 = 0.0;
    for (int d = 0; d < 8; ++d) n2 = std::fma(y_exact[d], y_exact[d], n2);
    if (n2 > 1.02) return false;

    constexpr int K_IDX = K_LEVEL - 3;
    double y[8];
    for (int d = 0; d < 8; ++d) y[d] = y_exact[d] - KIRI_E8_A_TIE_ROT_ALL[K_IDX][d];

    double z0[8];
    cvp_d8_f64(y, z0);
    double z0_abs = 0.0;
    for (int d = 0; d < 8; ++d) z0_abs += std::fabs(z0[d]);
    if (z0_abs > 0.5) return false;

    double ym[8], z1[8];
    for (int d = 0; d < 8; ++d) ym[d] = y[d] - 0.5;
    cvp_d8_f64(ym, z1);

    double d0 = 0.0, d1 = 0.0;
    for (int d = 0; d < 8; ++d) {
        double e1 = y[d] - (z1[d] + 0.5);
        d0 = std::fma(y[d], y[d], d0);
        d1 = std::fma(e1, e1, d1);
    }
    return d0 <= d1;
}

template <int K_LEVEL>
static inline int64_t encode_e8_point_to_code_k_f64(const double u[8]) {
    constexpr int K_IDX = K_LEVEL - 3;
    int64_t code = 0;
    for (int j = 0; j < 8; ++j) {
        double acc = 0.0;
        for (int i = 0; i < 8; ++i) {
            acc = std::fma(u[i] - 0.25, KIRI_E8_B_TILDE_INV[K_IDX][i][j], acc);
        }
        long long c = std::llrint(acc);
        unsigned long long mask = static_cast<unsigned long long>(KIRI_E8_RADICES[K_IDX][j] - 1);
        int64_t digit = static_cast<int64_t>(static_cast<unsigned long long>(c) & mask);
        code |= (digit << KIRI_E8_BIT_SHIFTS[K_IDX][j]);
    }
    return code;
}

// ---------------------------------------------------------------------------
// Kernel 1: kiri_cpu_e8_encode_block_f64 (k in {3, 4, 5, 6})
// ---------------------------------------------------------------------------

template <int K_LEVEL, bool REFINE_240, bool USE_ECVQ>
static void run_e8_encode_block_f64(
    const double* w_blk,
    const double* alpha,
    const double* L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int active_dim,
    double ecvq_lambda,
    const double* code_rate_table,
    int code_rate_len,
    int64_t* out_codes,
    double* out_u
) {
    const auto& tbl = get_tables();
    double L[8][8];
    alignas(64) double R_L[240][8];
    alignas(64) double r_n2[240];
    double l_mean_sq = 1.0;
    double min_rate = 0.0;

    if constexpr (REFINE_240) {
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                double val = 0.0;
                if (L_jj != nullptr) {
                    if (r < l_dim && c < l_dim) val = L_jj[r * l_stride + c];
                } else {
                    val = (r == c && r < active_dim) ? 1.0 : 0.0;
                }
                L[r][c] = val;
            }
        }
        if constexpr (USE_ECVQ) {
            double ssq = 0.0;
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 8; ++c) ssq = std::fma(L[r][c], L[r][c], ssq);
            }
            l_mean_sq = std::max(ssq * 0.125, 1e-30);
            if (code_rate_table != nullptr && code_rate_len > 0) {
                min_rate = code_rate_table[0];
                for (int ci = 1; ci < code_rate_len; ++ci) {
                    if (code_rate_table[ci] < min_rate) min_rate = code_rate_table[ci];
                }
            }
        }
        for (int r = 0; r < 240; ++r) {
            const double* rv = tbl.roots_240[r];
            double n2 = 0.0;
            for (int c = 0; c < 8; ++c) {
                double acc = 0.0;
                for (int d = 0; d < 8; ++d) acc = std::fma(rv[d], L[d][c], acc);
                R_L[r][c] = acc;
                n2 = std::fma(acc, acc, n2);
            }
            r_n2[r] = n2;
        }
    }

    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            double w[8];
            const double* w_row = w_blk + static_cast<int64_t>(i) * w_stride;
            for (int d = 0; d < 8; ++d) w[d] = (d < active_dim) ? w_row[d] : 0.0;

            const double a = std::max(alpha[i], 1e-30);
            const double inv_a = 1.0 / a;
            double z[8], z_shift[8], u0[8];
            for (int d = 0; d < 8; ++d) {
                z[d] = w[d] * inv_a;
                z_shift[d] = z[d] - 0.25;
            }
            cvp_e8_f64(z_shift, u0);
            for (int d = 0; d < 8; ++d) u0[d] += 0.25;

            const bool in0 = in_e8_voronoi_cell_k_f64<K_LEVEL>(u0);
            double best_u[8];
            for (int d = 0; d < 8; ++d) best_u[d] = u0[d];
            bool has_valid = in0;

            // Bit-exact fast path: for isotropic Euclidean distance (L_jj == nullptr, full 8 dims,
            // no ECVQ rate penalty), CVP_E8(z - 0.25) + 0.25 inside V_k is already globally optimal.
            const bool is_iso_exact = (L_jj == nullptr) && (active_dim == 8);
            if constexpr (REFINE_240) {
                if constexpr (!USE_ECVQ) {
                    if (is_iso_exact && in0) {
                        out_codes[i] = encode_e8_point_to_code_k_f64<K_LEVEL>(u0);
                        double* u_dst = out_u + static_cast<int64_t>(i) * 8;
                        for (int d = 0; d < 8; ++d) u_dst[d] = u0[d];
                        continue;
                    }
                }
                double diff0[8];
                for (int d = 0; d < 8; ++d) diff0[d] = std::fma(a, u0[d], -w[d]);

                double res0[8];
                double e0 = 0.0;
                for (int c = 0; c < 8; ++c) {
                    double acc0 = std::fma(diff0[0], L[0][c], std::fma(diff0[1], L[1][c], std::fma(diff0[2], L[2][c], diff0[3] * L[3][c])));
                    double acc1 = std::fma(diff0[4], L[4][c], std::fma(diff0[5], L[5][c], std::fma(diff0[6], L[6][c], diff0[7] * L[7][c])));
                    double acc = acc0 + acc1;
                    res0[c] = acc;
                    e0 = std::fma(acc, acc, e0);
                }

                const double a_sq = a * a;
                const double two_a = 2.0 * a;
                double best_err = std::numeric_limits<double>::infinity();
                double l_scale = 0.0;
                double min_rate_pen = 0.0;
                double du0[8];
                double r0_raw = 0.0;

                if constexpr (USE_ECVQ) {
                    l_scale = ecvq_lambda * a_sq * l_mean_sq;
                    min_rate_pen = l_scale * min_rate;
                    if (code_rate_table != nullptr) {
                        if (in0) {
                            int64_t c0 = encode_e8_point_to_code_k_f64<K_LEVEL>(u0);
                            best_err = e0 + l_scale * code_rate_table[c0];
                        }
                    } else {
                        for (int d = 0; d < 8; ++d) {
                            du0[d] = u0[d] - 0.25;
                            r0_raw = std::fma(du0[d], du0[d], r0_raw);
                        }
                        if (in0) best_err = e0 + l_scale * r0_raw;
                    }
                } else {
                    if (in0) best_err = e0;
                }

                int best_r = -1;
                for (int r = 0; r < 240; ++r) {
                    const double* rl = R_L[r];
                    double d0 = std::fma(res0[0], rl[0], std::fma(res0[1], rl[1], std::fma(res0[2], rl[2], res0[3] * rl[3])));
                    double d1 = std::fma(res0[4], rl[4], std::fma(res0[5], rl[5], std::fma(res0[6], rl[6], res0[7] * rl[7])));
                    double dot = d0 + d1;
                    double e_cand = std::fma(two_a, dot, std::fma(a_sq, r_n2[r], e0));

                    if constexpr (!USE_ECVQ) {
                        if (e_cand >= best_err) continue;
                        double u_cand[8];
                        const double* rv = tbl.roots_240[r];
                        for (int d = 0; d < 8; ++d) u_cand[d] = u0[d] + rv[d];
                        if (in_e8_voronoi_cell_k_f64<K_LEVEL>(u_cand)) {
                            best_err = e_cand;
                            best_r = r;
                            has_valid = true;
                        }
                    } else {
                        if (code_rate_table != nullptr) {
                            if (e_cand + min_rate_pen >= best_err) continue;
                            double u_cand[8];
                            const double* rv = tbl.roots_240[r];
                            for (int d = 0; d < 8; ++d) u_cand[d] = u0[d] + rv[d];
                            if (!in_e8_voronoi_cell_k_f64<K_LEVEL>(u_cand)) continue;
                            int64_t cc = encode_e8_point_to_code_k_f64<K_LEVEL>(u_cand);
                            double j_cand = e_cand + l_scale * code_rate_table[cc];
                            if (j_cand < best_err) {
                                best_err = j_cand;
                                best_r = r;
                                has_valid = true;
                            }
                        } else {
                            const double* rv = tbl.roots_240[r];
                            double rdot = 0.0;
                            for (int d = 0; d < 8; ++d) rdot = std::fma(du0[d], rv[d], rdot);
                            double r_cand = r0_raw + 2.0 + 2.0 * rdot;
                            double j_cand = e_cand + l_scale * r_cand;
                            if (j_cand >= best_err) continue;
                            double u_cand[8];
                            for (int d = 0; d < 8; ++d) u_cand[d] = u0[d] + rv[d];
                            if (in_e8_voronoi_cell_k_f64<K_LEVEL>(u_cand)) {
                                best_err = j_cand;
                                best_r = r;
                                has_valid = true;
                            }
                        }
                    }
                }
                if (best_r >= 0) {
                    const double* rv = tbl.roots_240[best_r];
                    for (int d = 0; d < 8; ++d) best_u[d] = u0[d] + rv[d];
                }
            }

            if (!has_valid) {
                double lo = 0.0, hi = 1.0;
                for (int d = 0; d < 8; ++d) best_u[d] = 0.25;
                for (int step = 0; step < 7; ++step) {
                    double mid = 0.5 * (lo + hi);
                    double zm[8], u_mid[8];
                    for (int d = 0; d < 8; ++d) zm[d] = std::fma(mid, z[d], -0.25);
                    cvp_e8_f64(zm, u_mid);
                    for (int d = 0; d < 8; ++d) u_mid[d] += 0.25;
                    if (in_e8_voronoi_cell_k_f64<K_LEVEL>(u_mid)) {
                        lo = mid;
                        for (int d = 0; d < 8; ++d) best_u[d] = u_mid[d];
                    } else {
                        hi = mid;
                    }
                }
            }

            out_codes[i] = encode_e8_point_to_code_k_f64<K_LEVEL>(best_u);
            double* u_dst = out_u + static_cast<int64_t>(i) * 8;
            for (int d = 0; d < 8; ++d) u_dst[d] = best_u[d];
        }
    };

    get_pool().parallel_for(n_out, REFINE_240 ? 32 : 128, worker);
}

template <int K_LEVEL>
static void run_e8_group_scale_k_f64(
    const double* w_grp,
    int n_out,
    int g_blk,
    int w_row_stride,
    int active_dim_last,
    const double* ratios,
    int n_ratios,
    const double* g_diag_grp,
    int g_diag_len,
    int scale_dtype,
    void* out_scales
) {
    const auto& tbl = get_tables();
    auto worker = [&](int i0, int i1) {
        if constexpr (K_LEVEL == 2) {
            constexpr int MAX_R = 32;
            for (int i = i0; i < i1; ++i) {
                if (g_blk <= 0) {
                    store_scale_out(out_scales, i, 1.0, scale_dtype);
                    continue;
                }
                const double* row_base = w_grp + static_cast<int64_t>(i) * w_row_stride;
                double sum_sq = 0.0;
                for (int b = 0; b < g_blk; ++b) {
                    const double* wb = row_base + b * 8;
                    const int ad = (b == g_blk - 1) ? active_dim_last : 8;
                    for (int d = 0; d < ad; ++d) sum_sq = std::fma(wb[d], wb[d], sum_sq);
                }
                const int n_active = std::max(1, (g_blk - 1) * 8 + active_dim_last);
                const double rms = std::sqrt(sum_sq / static_cast<double>(n_active));
                const double safe_scale = (rms > 0.0) ? rms : 1.0;
                if (scale_dtype == KIRI_SCALE_F16 && safe_scale > 65504.0) {
                    store_scale_out(out_scales, i, safe_scale, scale_dtype);
                    continue;
                }

                double s_cands[MAX_R];
                double inv_s[MAX_R];
                double errs[MAX_R];
                bool valid[MAX_R];
                const int nr = std::min(n_ratios, MAX_R);
                for (int ri = 0; ri < nr; ++ri) {
                    double sr = safe_scale * ratios[ri];
                    if (scale_dtype == KIRI_SCALE_F16 && sr > 65504.0) {
                        valid[ri] = false;
                        s_cands[ri] = safe_scale;
                        inv_s[ri] = 1.0;
                        errs[ri] = std::numeric_limits<double>::infinity();
                    } else {
                        valid[ri] = true;
                        double sc = cast_scale_cand_f64(sr, scale_dtype);
                        s_cands[ri] = sc;
                        inv_s[ri] = 1.0 / std::max(sc, 1e-30);
                        errs[ri] = 0.0;
                    }
                }

                for (int b = 0; b < g_blk; ++b) {
                    const double* wb_ptr = row_base + b * 8;
                    const int ad = (b == g_blk - 1) ? active_dim_last : 8;
                    double wb[8], gw[8];
                    for (int d = 0; d < 8; ++d) {
                        wb[d] = (d < ad) ? wb_ptr[d] : 0.0;
                        if (g_diag_grp != nullptr) {
                            int idx = b * 8 + d;
                            gw[d] = (idx < g_diag_len) ? std::max(g_diag_grp[idx], 0.0) : 0.0;
                        } else {
                            gw[d] = 1.0;
                        }
                    }

                    double best_root_dot = -std::numeric_limits<double>::infinity();
                    int best_root_c = 0;
                    for (int c = 0; c < 240; ++c) {
                        const double* lv = tbl.k2_lut[c];
                        double d0 = std::fma(wb[0], lv[0], std::fma(wb[1], lv[1], std::fma(wb[2], lv[2], wb[3] * lv[3])));
                        double d1 = std::fma(wb[4], lv[4], std::fma(wb[5], lv[5], std::fma(wb[6], lv[6], wb[7] * lv[7])));
                        double dot = d0 + d1;
                        if (dot > best_root_dot) {
                            best_root_dot = dot;
                            best_root_c = c;
                        }
                    }
                    double best_axis_dot = -std::numeric_limits<double>::infinity();
                    int best_axis_c = 240;
                    for (int c = 240; c < 256; ++c) {
                        const double* lv = tbl.k2_lut[c];
                        double d0 = std::fma(wb[0], lv[0], std::fma(wb[1], lv[1], std::fma(wb[2], lv[2], wb[3] * lv[3])));
                        double d1 = std::fma(wb[4], lv[4], std::fma(wb[5], lv[5], std::fma(wb[6], lv[6], wb[7] * lv[7])));
                        double dot = d0 + d1;
                        if (dot > best_axis_dot) {
                            best_axis_dot = dot;
                            best_axis_c = c;
                        }
                    }

                    for (int ri = 0; ri < nr; ++ri) {
                        if (!valid[ri]) continue;
                        double two_inv_s = 2.0 * inv_s[ri];
                        double score_r = std::fma(-two_inv_s, best_root_dot, tbl.n2_root);
                        double score_a = std::fma(-two_inv_s, best_axis_dot, tbl.n2_axis);
                        int c_win = (score_r <= score_a) ? best_root_c : best_axis_c;
                        const double* lv = tbl.k2_lut[c_win];
                        double sc = s_cands[ri];
                        double be = 0.0;
                        for (int d = 0; d < ad; ++d) {
                            double diff = std::fma(sc, lv[d], -wb[d]);
                            be = std::fma(diff * diff, gw[d], be);
                        }
                        errs[ri] += be;
                    }
                }

                double best_scale = safe_scale;
                double best_err = std::numeric_limits<double>::infinity();
                for (int ri = 0; ri < nr; ++ri) {
                    if (valid[ri] && errs[ri] < best_err) {
                        best_err = errs[ri];
                        best_scale = s_cands[ri];
                    }
                }
                store_scale_out(out_scales, i, best_scale, scale_dtype);
            }
        } else {
            constexpr double R_COV = (K_LEVEL == 3) ? 2.8284271247461903
                                   : (K_LEVEL == 4) ? 4.0
                                   : (K_LEVEL == 5) ? 5.656854249492381
                                   : 8.0;
            for (int i = i0; i < i1; ++i) {
                if (g_blk <= 0) {
                    store_scale_out(out_scales, i, 1.0, scale_dtype);
                    continue;
                }
                const double* row_base = w_grp + static_cast<int64_t>(i) * w_row_stride;
                double max_norm = 0.0;
                for (int b = 0; b < g_blk; ++b) {
                    const double* wb_ptr = row_base + b * 8;
                    const int ad = (b == g_blk - 1) ? active_dim_last : 8;
                    double n2 = 0.0;
                    for (int d = 0; d < ad; ++d) n2 = std::fma(wb_ptr[d], wb_ptr[d], n2);
                    max_norm = std::max(max_norm, std::sqrt(n2));
                }
                const double base_scale = max_norm / R_COV;
                const double safe_scale = (base_scale > 0.0) ? base_scale : 1.0;
                if (scale_dtype == KIRI_SCALE_F16 && safe_scale > 65504.0) {
                    store_scale_out(out_scales, i, safe_scale, scale_dtype);
                    continue;
                }

                double best_scale = safe_scale;
                double best_err = std::numeric_limits<double>::infinity();
                for (int ri = 0; ri < n_ratios; ++ri) {
                    double s_raw = safe_scale * ratios[ri];
                    if (scale_dtype == KIRI_SCALE_F16 && s_raw > 65504.0) continue;
                    double s_cand = cast_scale_cand_f64(s_raw, scale_dtype);
                    double s_eff = std::max(s_cand, 1e-30);
                    double inv_s = 1.0 / s_eff;
                    double err = 0.0;

                    for (int b = 0; b < g_blk; ++b) {
                        const double* wb_ptr = row_base + b * 8;
                        const int ad = (b == g_blk - 1) ? active_dim_last : 8;
                        double wb[8], zs[8], u0[8];
                        double bn2 = 0.0;
                        for (int d = 0; d < 8; ++d) {
                            double v = (d < ad) ? wb_ptr[d] : 0.0;
                            wb[d] = v;
                            bn2 = std::fma(v, v, bn2);
                            zs[d] = std::fma(v, inv_s, -0.25);
                        }
                        cvp_e8_f64(zs, u0);
                        for (int d = 0; d < 8; ++d) u0[d] += 0.25;

                        const bool in_c = in_e8_voronoi_cell_k_f64<K_LEVEL>(u0);
                        const double rad_fac = in_c ? 0.0 : ((0.70 * R_COV) / std::max(std::sqrt(bn2), 1e-30));

                        for (int d = 0; d < ad; ++d) {
                            double u_eff = in_c ? u0[d] : (wb[d] * rad_fac);
                            double diff = std::fma(s_eff, u_eff, -wb[d]);
                            double gw = 1.0;
                            if (g_diag_grp != nullptr) {
                                int idx = b * 8 + d;
                                gw = (idx < g_diag_len) ? std::max(g_diag_grp[idx], 0.0) : 0.0;
                            }
                            err = std::fma(diff * diff, gw, err);
                        }
                    }

                    if (err < best_err) {
                        best_err = err;
                        best_scale = s_cand;
                    }
                }
                store_scale_out(out_scales, i, best_scale, scale_dtype);
            }
        }
    };

    get_pool().parallel_for(n_out, 32, worker);
}

} // namespace

extern "C" {

int kiri_cpu_e8_encode_block_f64(
    const double* w_blk,
    const double* alpha,
    const double* L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int k_level,
    int refine_240,
    int active_dim,
    double ecvq_lambda,
    const double* code_rate_table,
    int code_rate_len,
    int64_t* out_codes,
    double* out_u
) {
    if (n_out <= 0) return 0;
    const bool use_ref = (refine_240 != 0);
    const bool use_ecvq = use_ref && (ecvq_lambda > 0.0);

#define DISPATCH_K(KVAL) \
    if (use_ref) { \
        if (use_ecvq) { \
            run_e8_encode_block_f64<KVAL, true, true>( \
                w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, \
                active_dim, ecvq_lambda, code_rate_table, code_rate_len, out_codes, out_u); \
        } else { \
            run_e8_encode_block_f64<KVAL, true, false>( \
                w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, \
                active_dim, 0.0, nullptr, 0, out_codes, out_u); \
        } \
    } else { \
        run_e8_encode_block_f64<KVAL, false, false>( \
            w_blk, alpha, L_jj, n_out, w_stride, l_stride, l_dim, \
            active_dim, 0.0, nullptr, 0, out_codes, out_u); \
    }

    switch (k_level) {
        case 3: DISPATCH_K(3); return 0;
        case 4: DISPATCH_K(4); return 0;
        case 5: DISPATCH_K(5); return 0;
        case 6: DISPATCH_K(6); return 0;
        default: return -1;
    }
#undef DISPATCH_K
}

int kiri_cpu_e8_1p0_encode_block_f64(
    const double* w_blk,
    const double* alpha,
    const double* L_jj,
    int n_out,
    int w_stride,
    int l_stride,
    int l_dim,
    int active_dim,
    double ecvq_lambda,
    const double* code_rate_table,
    int64_t* out_codes,
    double* out_u
) {
    if (n_out <= 0) return 0;
    const auto& tbl = get_tables();
    const bool has_L = (L_jj != nullptr) || (active_dim < 8);
    double L[8][8];
    double l_mean_sq = 1.0;

    if (has_L) {
        double ssq = 0.0;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                double val = 0.0;
                if (L_jj != nullptr) {
                    if (r < l_dim && c < l_dim) val = L_jj[r * l_stride + c];
                } else {
                    val = (r == c && r < active_dim) ? 1.0 : 0.0;
                }
                L[r][c] = val;
                ssq = std::fma(val, val, ssq);
            }
        }
        l_mean_sq = std::max(ssq * 0.125, 1e-30);
    }

    const bool use_rate = (ecvq_lambda > 0.0) && (code_rate_table != nullptr);
    const double rate_mul = use_rate ? (ecvq_lambda * l_mean_sq) : 0.0;

    alignas(64) double C_L[256][8];
    alignas(64) double c_n2[256];
    for (int c = 0; c < 256; ++c) {
        const double* lv = tbl.k2_lut[c];
        double n2 = 0.0;
        if (has_L) {
            for (int col = 0; col < 8; ++col) {
                double acc = 0.0;
                for (int d = 0; d < 8; ++d) acc = std::fma(lv[d], L[d][col], acc);
                C_L[c][col] = acc;
                n2 = std::fma(acc, acc, n2);
            }
        } else {
            for (int d = 0; d < 8; ++d) {
                C_L[c][d] = lv[d];
                n2 = std::fma(lv[d], lv[d], n2);
            }
        }
        if (use_rate) n2 += rate_mul * code_rate_table[c];
        c_n2[c] = n2;
    }

    auto worker = [&](int i0, int i1) {
        for (int i = i0; i < i1; ++i) {
            const double* w_row = w_blk + static_cast<int64_t>(i) * w_stride;
            const double inv_a = 1.0 / std::max(alpha[i], 1e-30);
            double z[8], z_L[8];
            for (int d = 0; d < 8; ++d) z[d] = (d < active_dim) ? (w_row[d] * inv_a) : 0.0;

            if (has_L) {
                for (int col = 0; col < 8; ++col) {
                    double acc = 0.0;
                    for (int d = 0; d < 8; ++d) acc = std::fma(z[d], L[d][col], acc);
                    z_L[col] = acc;
                }
            } else {
                for (int d = 0; d < 8; ++d) z_L[d] = z[d];
            }

            double best_score = std::numeric_limits<double>::infinity();
            int best_c = 0;
            for (int c = 0; c < 256; ++c) {
                const double* cl = C_L[c];
                double d0 = std::fma(z_L[0], cl[0], std::fma(z_L[1], cl[1], std::fma(z_L[2], cl[2], z_L[3] * cl[3])));
                double d1 = std::fma(z_L[4], cl[4], std::fma(z_L[5], cl[5], std::fma(z_L[6], cl[6], z_L[7] * cl[7])));
                double dot = d0 + d1;
                double score = std::fma(-2.0, dot, c_n2[c]);
                if (score < best_score) {
                    best_score = score;
                    best_c = c;
                }
            }
            out_codes[i] = static_cast<int64_t>(best_c);
            double* u_dst = out_u + static_cast<int64_t>(i) * 8;
            for (int d = 0; d < 8; ++d) u_dst[d] = tbl.k2_lut[best_c][d];
        }
    };

    get_pool().parallel_for(n_out, 64, worker);
    return 0;
}

int kiri_cpu_e8_group_scale_f64(
    const double* w_grp,
    int n_out,
    int g_blk,
    int w_row_stride,
    int k_level,
    int active_dim_last,
    const double* ratios,
    int n_ratios,
    const double* g_diag_grp,
    int g_diag_len,
    int scale_dtype,
    void* out_scales
) {
    if (n_out <= 0) return 0;
    if (n_ratios <= 0 || n_ratios > 32) return -2;
    switch (k_level) {
        case 2:
            run_e8_group_scale_k_f64<2>(w_grp, n_out, g_blk, w_row_stride, active_dim_last, ratios, n_ratios, g_diag_grp, g_diag_len, scale_dtype, out_scales);
            return 0;
        case 3:
            run_e8_group_scale_k_f64<3>(w_grp, n_out, g_blk, w_row_stride, active_dim_last, ratios, n_ratios, g_diag_grp, g_diag_len, scale_dtype, out_scales);
            return 0;
        case 4:
            run_e8_group_scale_k_f64<4>(w_grp, n_out, g_blk, w_row_stride, active_dim_last, ratios, n_ratios, g_diag_grp, g_diag_len, scale_dtype, out_scales);
            return 0;
        case 5:
            run_e8_group_scale_k_f64<5>(w_grp, n_out, g_blk, w_row_stride, active_dim_last, ratios, n_ratios, g_diag_grp, g_diag_len, scale_dtype, out_scales);
            return 0;
        case 6:
            run_e8_group_scale_k_f64<6>(w_grp, n_out, g_blk, w_row_stride, active_dim_last, ratios, n_ratios, g_diag_grp, g_diag_len, scale_dtype, out_scales);
            return 0;
        default:
            return -1;
    }
}

void kiri_cpu_quant_set_num_threads(int n) {
    get_pool().set_num_threads(n);
}

int kiri_cpu_quant_get_num_threads() {
    return get_pool().num_threads();
}

} // extern "C"
