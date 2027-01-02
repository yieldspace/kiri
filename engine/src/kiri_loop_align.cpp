#include "kiri_loop_align.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

#if defined(KIRI_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(KIRI_USE_CBLAS)
#include <cblas.h>
#endif

namespace kiri::compiler {

namespace {

// Row-major matrix multiply C += A @ B^T where A is [m, k], B is [n, k], C is [m, n] (double).
// Uses SGEMM (BLAS) or multithreaded 4x4 register-blocked FP32 fallback (inputs are unit-norm).
void gemm_nt_f64(const float* a, const float* b, double* c, int m, int n, int k, bool accumulate) {
#if defined(KIRI_USE_ACCELERATE) || defined(KIRI_USE_CBLAS)
    std::vector<float> cf(static_cast<size_t>(m) * n, 0.0f);
    cblas_sgemm(
        CblasRowMajor, CblasNoTrans, CblasTrans,
        m, n, k,
        1.0f, a, k,
        b, k,
        0.0f, cf.data(), n
    );
    const size_t total = static_cast<size_t>(m) * n;
    if (accumulate) {
        for (size_t i = 0; i < total; ++i) c[i] += static_cast<double>(cf[i]);
    } else {
        for (size_t i = 0; i < total; ++i) c[i] = static_cast<double>(cf[i]);
    }
#else
    if (!accumulate) {
        std::fill(c, c + static_cast<size_t>(m) * n, 0.0);
    }
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int n_threads = (static_cast<int64_t>(m) * n * k >= 1000000LL) ? std::min(hw, std::max(1, m / 16)) : 1;
    auto worker = [&](int i_begin, int i_end) {
        for (int i = i_begin; i < i_end; i += 4) {
            const int i_lim = std::min(i + 4, i_end);
            for (int j = 0; j < n; j += 4) {
                const int j_lim = std::min(j + 4, n);
                if (i_lim - i == 4 && j_lim - j == 4) {
                    const float* a0 = a + static_cast<size_t>(i + 0) * k;
                    const float* a1 = a + static_cast<size_t>(i + 1) * k;
                    const float* a2 = a + static_cast<size_t>(i + 2) * k;
                    const float* a3 = a + static_cast<size_t>(i + 3) * k;
                    const float* b0 = b + static_cast<size_t>(j + 0) * k;
                    const float* b1 = b + static_cast<size_t>(j + 1) * k;
                    const float* b2 = b + static_cast<size_t>(j + 2) * k;
                    const float* b3 = b + static_cast<size_t>(j + 3) * k;
                    float s00 = 0, s01 = 0, s02 = 0, s03 = 0;
                    float s10 = 0, s11 = 0, s12 = 0, s13 = 0;
                    float s20 = 0, s21 = 0, s22 = 0, s23 = 0;
                    float s30 = 0, s31 = 0, s32 = 0, s33 = 0;
                    for (int t = 0; t < k; ++t) {
                        const float x0 = a0[t], x1 = a1[t], x2 = a2[t], x3 = a3[t];
                        const float y0 = b0[t], y1 = b1[t], y2 = b2[t], y3 = b3[t];
                        s00 += x0 * y0; s01 += x0 * y1; s02 += x0 * y2; s03 += x0 * y3;
                        s10 += x1 * y0; s11 += x1 * y1; s12 += x1 * y2; s13 += x1 * y3;
                        s20 += x2 * y0; s21 += x2 * y1; s22 += x2 * y2; s23 += x2 * y3;
                        s30 += x3 * y0; s31 += x3 * y1; s32 += x3 * y2; s33 += x3 * y3;
                    }
                    double* c0 = c + static_cast<size_t>(i + 0) * n + j;
                    double* c1 = c + static_cast<size_t>(i + 1) * n + j;
                    double* c2 = c + static_cast<size_t>(i + 2) * n + j;
                    double* c3 = c + static_cast<size_t>(i + 3) * n + j;
                    c0[0] += s00; c0[1] += s01; c0[2] += s02; c0[3] += s03;
                    c1[0] += s10; c1[1] += s11; c1[2] += s12; c1[3] += s13;
                    c2[0] += s20; c2[1] += s21; c2[2] += s22; c2[3] += s23;
                    c3[0] += s30; c3[1] += s31; c3[2] += s32; c3[3] += s33;
                } else {
                    for (int ii = i; ii < i_lim; ++ii) {
                        const float* ai = a + static_cast<size_t>(ii) * k;
                        double* ci = c + static_cast<size_t>(ii) * n;
                        for (int jj = j; jj < j_lim; ++jj) {
                            const float* bj = b + static_cast<size_t>(jj) * k;
                            float sum = 0.0f;
                            for (int t = 0; t < k; ++t) sum += ai[t] * bj[t];
                            ci[jj] += static_cast<double>(sum);
                        }
                    }
                }
            }
        }
    };
    if (n_threads <= 1) {
        worker(0, m);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(n_threads));
        const int chunk = ((m + n_threads - 1) / n_threads + 3) & ~3;
        for (int t = 0; t < n_threads; ++t) {
            int s = t * chunk;
            if (s >= m) break;
            int e = std::min(m, s + chunk);
            pool.emplace_back(worker, s, e);
        }
        for (auto& th : pool) th.join();
    }
#endif
}

std::vector<float> normalize_rows(const float* w, int rows, int cols, std::vector<double>* out_norms = nullptr) {
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    if (out_norms) out_norms->assign(static_cast<size_t>(rows), 0.0);
    for (int r = 0; r < rows; ++r) {
        const float* src = w + static_cast<size_t>(r) * cols;
        float* dst = out.data() + static_cast<size_t>(r) * cols;
        double sq = 0.0;
        for (int c = 0; c < cols; ++c) {
            double v = static_cast<double>(src[c]);
            sq += v * v;
        }
        double nrm = std::sqrt(sq);
        if (out_norms) (*out_norms)[r] = nrm;
        float inv = (nrm > 1e-12) ? static_cast<float>(1.0 / nrm) : 0.0f;
        for (int c = 0; c < cols; ++c) dst[c] = src[c] * inv;
    }
    return out;
}

// Transpose [rows, cols] -> [cols, rows] and normalize each new row (= original column)
std::vector<float> normalize_cols_transposed(const float* w, int rows, int cols, std::vector<double>* out_norms = nullptr) {
    std::vector<float> out(static_cast<size_t>(cols) * rows);
    if (out_norms) out_norms->assign(static_cast<size_t>(cols), 0.0);
    for (int c = 0; c < cols; ++c) {
        double sq = 0.0;
        for (int r = 0; r < rows; ++r) {
            double v = static_cast<double>(w[static_cast<size_t>(r) * cols + c]);
            sq += v * v;
        }
        double nrm = std::sqrt(sq);
        if (out_norms) (*out_norms)[c] = nrm;
        float inv = (nrm > 1e-12) ? static_cast<float>(1.0 / nrm) : 0.0f;
        float* dst = out.data() + static_cast<size_t>(c) * rows;
        for (int r = 0; r < rows; ++r) {
            dst[r] = w[static_cast<size_t>(r) * cols + c] * inv;
        }
    }
    return out;
}

double flat_cosine(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = static_cast<double>(a[i]);
        double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    double den = std::sqrt(na * nb);
    return (den > 1e-12) ? (dot / den) : 0.0;
}

} // namespace

std::vector<int32_t> hungarian_max_assign_f64(const double* score_nxn, int n) {
    if (!score_nxn || n <= 0) return {};
    // Classic 1-indexed Kuhn-Munkres / Jonker-Volgenant O(n^3) shortest-augmenting-path
    // algorithm minimizing cost = -score (shifted non-negative for numerical stability).
    double max_s = -std::numeric_limits<double>::infinity();
    const size_t total = static_cast<size_t>(n) * static_cast<size_t>(n);
    for (size_t i = 0; i < total; ++i) {
        if (std::isfinite(score_nxn[i]) && score_nxn[i] > max_s) {
            max_s = score_nxn[i];
        }
    }
    if (!std::isfinite(max_s)) max_s = 0.0;

    std::vector<double> u(static_cast<size_t>(n) + 1, 0.0);
    std::vector<double> v(static_cast<size_t>(n) + 1, 0.0);
    std::vector<int> p(static_cast<size_t>(n) + 1, 0);
    std::vector<int> way(static_cast<size_t>(n) + 1, 0);
    std::vector<double> minv(static_cast<size_t>(n) + 1);
    std::vector<uint8_t> used(static_cast<size_t>(n) + 1);

    const double inf = std::numeric_limits<double>::infinity();

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::fill(minv.begin(), minv.end(), inf);
        std::fill(used.begin(), used.end(), uint8_t{0});
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            const double* row = score_nxn + static_cast<size_t>(i0 - 1) * static_cast<size_t>(n);
            double delta = inf;
            int j1 = 0;
            for (int j = 1; j <= n; ++j) {
                if (used[j]) continue;
                const double s = std::isfinite(row[j - 1]) ? row[j - 1] : (max_s - 1e6);
                const double cost = max_s - s;
                const double cur = cost - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (int j = 0; j <= n; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int32_t> perm(static_cast<size_t>(n), 0);
    for (int j = 1; j <= n; ++j) {
        if (p[j] >= 1 && p[j] <= n) {
            perm[static_cast<size_t>(p[j] - 1)] = static_cast<int32_t>(j - 1);
        }
    }
    return perm;
}

GatedMlpAlignResult align_gated_mlp_f32(
    const float* w_act_base,
    const float* w_gate_base,
    const float* wo_base,
    const float* w_act_tgt,
    const float* w_gate_tgt,
    const float* wo_tgt,
    int d_ff,
    int d_model,
    bool allow_signed_scale,
    float scale_min,
    float scale_max
) {
    GatedMlpAlignResult res;
    if (d_ff <= 0 || d_model <= 0) return res;
    const size_t n_elem = static_cast<size_t>(d_ff) * static_cast<size_t>(d_model);

    res.w_cos_before = (
        flat_cosine(w_act_base, w_act_tgt, n_elem)
        + flat_cosine(w_gate_base, w_gate_tgt, n_elem)
        + flat_cosine(wo_base, wo_tgt, n_elem)
    ) / 3.0;

    std::vector<double> wg_b_norm, wg_t_norm, wo_b_norm, wo_t_norm;
    auto wa_b = normalize_rows(w_act_base, d_ff, d_model);
    auto wa_t = normalize_rows(w_act_tgt, d_ff, d_model);
    auto wg_b = normalize_rows(w_gate_base, d_ff, d_model, &wg_b_norm);
    auto wg_t = normalize_rows(w_gate_tgt, d_ff, d_model, &wg_t_norm);
    auto wo_b = normalize_cols_transposed(wo_base, d_model, d_ff, &wo_b_norm);
    auto wo_t = normalize_cols_transposed(wo_tgt, d_model, d_ff, &wo_t_norm);

    const size_t sq = static_cast<size_t>(d_ff) * static_cast<size_t>(d_ff);
    std::vector<double> s_act(sq, 0.0);
    std::vector<double> s_gw(sq, 0.0);
    gemm_nt_f64(wa_b.data(), wa_t.data(), s_act.data(), d_ff, d_ff, d_model, false);
    gemm_nt_f64(wg_b.data(), wg_t.data(), s_gw.data(), d_ff, d_ff, d_model, false);
    gemm_nt_f64(wo_b.data(), wo_t.data(), s_gw.data(), d_ff, d_ff, d_model, true);

    std::vector<double> score(sq);
    if (allow_signed_scale) {
        for (size_t i = 0; i < sq; ++i) score[i] = s_act[i] + std::abs(s_gw[i]);
    } else {
        for (size_t i = 0; i < sq; ++i) score[i] = s_act[i] + s_gw[i];
    }

    res.perm = hungarian_max_assign_f64(score.data(), d_ff);
    res.g_gate.assign(static_cast<size_t>(d_ff), 1.0f);
    res.g_out.assign(static_cast<size_t>(d_ff), 1.0f);

    if (allow_signed_scale) {
        for (int i = 0; i < d_ff; ++i) {
            const int j = res.perm[static_cast<size_t>(i)];
            const double sign = (s_gw[static_cast<size_t>(i) * d_ff + j] >= 0.0) ? 1.0 : -1.0;
            const double num = std::max(wg_b_norm[i] * wo_t_norm[j], 1e-12);
            const double den = std::max(wg_t_norm[j] * wo_b_norm[i], 1e-12);
            double ratio = std::sqrt(num / den);
            ratio = std::clamp(ratio, static_cast<double>(scale_min), static_cast<double>(scale_max));
            res.g_gate[static_cast<size_t>(i)] = static_cast<float>(sign * ratio);
            res.g_out[static_cast<size_t>(i)] = static_cast<float>(sign / ratio);
        }
    }

    // Compute exact post-alignment weight cosine
    double dot_a = 0.0, na_a = 0.0, nb_a = 0.0;
    double dot_g = 0.0, na_g = 0.0, nb_g = 0.0;
    double dot_o = 0.0, na_o = 0.0, nb_o = 0.0;
    for (int i = 0; i < d_ff; ++i) {
        const int j = res.perm[static_cast<size_t>(i)];
        const double gg = static_cast<double>(res.g_gate[static_cast<size_t>(i)]);
        const double go = static_cast<double>(res.g_out[static_cast<size_t>(i)]);
        for (int c = 0; c < d_model; ++c) {
            const size_t ib = static_cast<size_t>(i) * d_model + c;
            const size_t it = static_cast<size_t>(j) * d_model + c;
            double ab = w_act_base[ib], at = w_act_tgt[it];
            dot_a += ab * at; na_a += ab * ab; nb_a += at * at;

            double gb = w_gate_base[ib], gt = w_gate_tgt[it] * gg;
            dot_g += gb * gt; na_g += gb * gb; nb_g += gt * gt;

            const size_t ob_i = static_cast<size_t>(c) * d_ff + i;
            const size_t ot_i = static_cast<size_t>(c) * d_ff + j;
            double ob = wo_base[ob_i], ot = wo_tgt[ot_i] * go;
            dot_o += ob * ot; na_o += ob * ob; nb_o += ot * ot;
        }
    }
    auto safe_cos = [](double d, double x, double y) {
        double den = std::sqrt(x * y);
        return (den > 1e-12) ? (d / den) : 0.0;
    };
    res.w_cos_after = (safe_cos(dot_a, na_a, nb_a) + safe_cos(dot_g, na_g, nb_g) + safe_cos(dot_o, na_o, nb_o)) / 3.0;
    return res;
}

std::vector<int32_t> align_plain_ffn_f32(
    const float* w_up_base,
    const float* w_down_base,
    const float* w_up_tgt,
    const float* w_down_tgt,
    int d_ff,
    int d_model
) {
    if (d_ff <= 0 || d_model <= 0) return {};
    auto wu_b = normalize_rows(w_up_base, d_ff, d_model);
    auto wu_t = normalize_rows(w_up_tgt, d_ff, d_model);
    auto wd_b = normalize_cols_transposed(w_down_base, d_model, d_ff);
    auto wd_t = normalize_cols_transposed(w_down_tgt, d_model, d_ff);

    const size_t sq = static_cast<size_t>(d_ff) * static_cast<size_t>(d_ff);
    std::vector<double> score(sq, 0.0);
    gemm_nt_f64(wu_b.data(), wu_t.data(), score.data(), d_ff, d_ff, d_model, false);
    gemm_nt_f64(wd_b.data(), wd_t.data(), score.data(), d_ff, d_ff, d_model, true);
    return hungarian_max_assign_f64(score.data(), d_ff);
}

AttentionAlignResult align_attention_qkv_o_f32(
    const float* wq_base,
    const float* wk_base,
    const float* wv_base,
    const float* wo_base,
    const float* wq_tgt,
    const float* wk_tgt,
    const float* wv_tgt,
    const float* wo_tgt,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int d_in,
    int d_out
) {
    AttentionAlignResult res;
    if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || d_in <= 0 || d_out <= 0) return res;
    if (num_q_heads % num_kv_heads != 0) return res;

    const int g_sz = num_q_heads / num_kv_heads;
    const size_t q_dim = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t head_in_elems = static_cast<size_t>(head_dim) * d_in;
    const size_t head_out_elems = static_cast<size_t>(head_dim) * d_out;

    res.w_cos_before = (
        flat_cosine(wq_base, wq_tgt, q_dim * d_in) +
        flat_cosine(wk_base, wk_tgt, kv_dim * d_in) +
        flat_cosine(wv_base, wv_tgt, kv_dim * d_in) +
        flat_cosine(wo_base, wo_tgt, static_cast<size_t>(d_out) * q_dim)
    ) / 4.0;

    // Extract per-Q-head O blocks into contiguous [num_q_heads, head_dim * d_out]
    auto extract_o_heads = [&](const float* wo) {
        std::vector<float> out(static_cast<size_t>(num_q_heads) * head_out_elems);
        for (int h = 0; h < num_q_heads; ++h) {
            float* dst = out.data() + static_cast<size_t>(h) * head_out_elems;
            for (int r = 0; r < d_out; ++r) {
                const float* src = wo + static_cast<size_t>(r) * q_dim + static_cast<size_t>(h) * head_dim;
                for (int c = 0; c < head_dim; ++c) {
                    dst[static_cast<size_t>(r) * head_dim + c] = src[c];
                }
            }
        }
        return out;
    };

    auto wob_h = extract_o_heads(wo_base);
    auto wot_h = extract_o_heads(wo_tgt);

    std::vector<double> kv_score(static_cast<size_t>(num_kv_heads) * num_kv_heads, 0.0);
    std::vector<std::vector<int32_t>> inner_perms(static_cast<size_t>(num_kv_heads) * num_kv_heads);

    for (int i = 0; i < num_kv_heads; ++i) {
        const float* kbi = wk_base + static_cast<size_t>(i) * head_in_elems;
        const float* vbi = wv_base + static_cast<size_t>(i) * head_in_elems;
        for (int j = 0; j < num_kv_heads; ++j) {
            const float* ktj = wk_tgt + static_cast<size_t>(j) * head_in_elems;
            const float* vtj = wv_tgt + static_cast<size_t>(j) * head_in_elems;
            double sk = flat_cosine(kbi, ktj, head_in_elems);
            double sv = flat_cosine(vbi, vtj, head_in_elems);
            if (g_sz == 1) {
                const float* qbi = wq_base + static_cast<size_t>(i) * head_in_elems;
                const float* qtj = wq_tgt + static_cast<size_t>(j) * head_in_elems;
                const float* obi = wob_h.data() + static_cast<size_t>(i) * head_out_elems;
                const float* otj = wot_h.data() + static_cast<size_t>(j) * head_out_elems;
                kv_score[static_cast<size_t>(i) * num_kv_heads + j] =
                    sk + sv + flat_cosine(qbi, qtj, head_in_elems) + flat_cosine(obi, otj, head_out_elems);
                inner_perms[static_cast<size_t>(i) * num_kv_heads + j] = {0};
            } else {
                std::vector<double> q_mat(static_cast<size_t>(g_sz) * g_sz, 0.0);
                for (int m = 0; m < g_sz; ++m) {
                    const int hb = i * g_sz + m;
                    const float* qb_m = wq_base + static_cast<size_t>(hb) * head_in_elems;
                    const float* ob_m = wob_h.data() + static_cast<size_t>(hb) * head_out_elems;
                    for (int n = 0; n < g_sz; ++n) {
                        const int ht = j * g_sz + n;
                        const float* qt_n = wq_tgt + static_cast<size_t>(ht) * head_in_elems;
                        const float* ot_n = wot_h.data() + static_cast<size_t>(ht) * head_out_elems;
                        q_mat[static_cast<size_t>(m) * g_sz + n] =
                            flat_cosine(qb_m, qt_n, head_in_elems) + flat_cosine(ob_m, ot_n, head_out_elems);
                    }
                }
                auto p_in = hungarian_max_assign_f64(q_mat.data(), g_sz);
                double q_sum = 0.0;
                for (int m = 0; m < g_sz; ++m) q_sum += q_mat[static_cast<size_t>(m) * g_sz + p_in[static_cast<size_t>(m)]];
                inner_perms[static_cast<size_t>(i) * num_kv_heads + j] = std::move(p_in);
                kv_score[static_cast<size_t>(i) * num_kv_heads + j] = sk + sv + q_sum / static_cast<double>(g_sz);
            }
        }
    }

    res.kv_perm = hungarian_max_assign_f64(kv_score.data(), num_kv_heads);
    res.q_perm.resize(static_cast<size_t>(num_q_heads), 0);
    for (int i = 0; i < num_kv_heads; ++i) {
        const int j = res.kv_perm[static_cast<size_t>(i)];
        const auto& p_in = inner_perms[static_cast<size_t>(i) * num_kv_heads + j];
        for (int m = 0; m < g_sz; ++m) {
            res.q_perm[static_cast<size_t>(i * g_sz + m)] = j * g_sz + p_in[static_cast<size_t>(m)];
        }
    }

    // Compute exact post-alignment weight cosine across Q, K, V, O
    auto safe_cos = [](double d, double x, double y) {
        double den = std::sqrt(x * y);
        return (den > 1e-12) ? (d / den) : 0.0;
    };
    double dq = 0.0, nqb = 0.0, nqt = 0.0;
    double do_ = 0.0, nob = 0.0, not_ = 0.0;
    for (int h = 0; h < num_q_heads; ++h) {
        const int ht = res.q_perm[static_cast<size_t>(h)];
        const float* qb = wq_base + static_cast<size_t>(h) * head_in_elems;
        const float* qt = wq_tgt + static_cast<size_t>(ht) * head_in_elems;
        for (size_t k = 0; k < head_in_elems; ++k) {
            double a = qb[k], b = qt[k];
            dq += a * b; nqb += a * a; nqt += b * b;
        }
        const float* ob = wob_h.data() + static_cast<size_t>(h) * head_out_elems;
        const float* ot = wot_h.data() + static_cast<size_t>(ht) * head_out_elems;
        for (size_t k = 0; k < head_out_elems; ++k) {
            double a = ob[k], b = ot[k];
            do_ += a * b; nob += a * a; not_ += b * b;
        }
    }
    double dk = 0.0, nkb = 0.0, nkt = 0.0;
    double dv = 0.0, nvb = 0.0, nvt = 0.0;
    for (int h = 0; h < num_kv_heads; ++h) {
        const int ht = res.kv_perm[static_cast<size_t>(h)];
        const float* kb = wk_base + static_cast<size_t>(h) * head_in_elems;
        const float* kt = wk_tgt + static_cast<size_t>(ht) * head_in_elems;
        const float* vb = wv_base + static_cast<size_t>(h) * head_in_elems;
        const float* vt = wv_tgt + static_cast<size_t>(ht) * head_in_elems;
        for (size_t k = 0; k < head_in_elems; ++k) {
            double ak = kb[k], bk = kt[k];
            dk += ak * bk; nkb += ak * ak; nkt += bk * bk;
            double av = vb[k], bv = vt[k];
            dv += av * bv; nvb += av * av; nvt += bv * bv;
        }
    }
    res.w_cos_after = (
        safe_cos(dq, nqb, nqt) + safe_cos(dk, nkb, nkt) +
        safe_cos(dv, nvb, nvt) + safe_cos(do_, nob, not_)
    ) / 4.0;
    return res;
}

} // namespace kiri::compiler
