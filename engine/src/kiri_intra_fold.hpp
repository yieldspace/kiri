#pragma once
/*
 * kiri_intra_fold.hpp — C++23 Zero-Distillation Intra-Layer Structural Folding & Gauge Core.
 *
 * Zero-LibTorch, zero-Python numerical compute core for:
 *   1. SwiGLU `up_proj <-> down_proj` lossless gauge smoothing (massive-activation absorption)
 *   2. Tikhonov-anchored closed-form FP64 ridge solver (Cholesky + BLAS/LAPACK)
 *   3. Intra-layer GQA/MHA KV-head merging (Procrustes V/Wo rotation + exact bitmask-DP clustering)
 *   4. Intra-layer SwiGLU/GeGLU neuron folding + anchored ridge `down_proj` refit
 *   5. Gram-weighted Joint `[W_gate; W_up]` SVD bottleneck factorization
 */

#include <cstdint>
#include <vector>

namespace kiri::compiler {

struct SmoothSwiGLUResult {
    std::vector<float> scales; // [d_ff]
    double spike_ratio_before = 1.0;
    double spike_ratio_after = 1.0;
};

struct FoldKVHeadsResult {
    std::vector<int32_t> clusters; // [n_kv], grouped sequentially: cluster c is [c*m .. (c+1)*m-1]
    double mean_pair_similarity = 0.0;
};

struct FoldMLPNeuronsResult {
    std::vector<int32_t> keep_idx; // [keep_k], sorted ascending
    int32_t merged_count = 0;
};

/* 1. Compute optimal lossless SwiGLU diagonal smoothing scales `s[d_ff]`. */
SmoothSwiGLUResult smooth_swiglu_gauge_f32(
    const float* rms_in,      // [d_ff]
    const float* w_down,      // [d_out, d_ff] row-major
    int d_out,
    int d_ff,
    float alpha,
    int group_size,
    float clamp_min,
    float clamp_max
);

/* 2. Solve `min_W ||W X^T - Y^T||_F^2 + lam ||W - W_init||_F^2` via FP64 Cholesky.
 *    xtx: [n_in, n_in], ytx: [n_out, n_in], w_init: [n_out, n_in], out_w: [n_out, n_in]. */
bool anchored_ridge_solve_f64(
    const double* xtx,
    const double* ytx,
    const double* w_init,
    int n_out,
    int n_in,
    double damp_rel,
    double* out_w
);

/* 3. Intra-layer GQA/MHA KV-head merging (`n_kv -> keep_kv`).
 *    Writes permuted `out_w_q[n_q*dh, d_in]`, merged `out_w_k[keep_kv*dh, d_in]`,
 *    Procrustes-aligned merged `out_w_v[keep_kv*dh, d_in]`, and rotated/permuted
 *    `out_w_o[d_out, n_q*dh]`. Optional biases may be nullptr. */
FoldKVHeadsResult fold_kv_heads_f32(
    const float* k_act,       // [T, n_kv, dh]
    const float* v_act,       // [T, n_kv, dh]
    int T,
    const float* w_q,         // [n_q * dh, d_in]
    const float* b_q,         // optional [n_q * dh]
    const float* w_k,         // [n_kv * dh, d_in]
    const float* b_k,         // optional [n_kv * dh]
    const float* w_v,         // [n_kv * dh, d_in]
    const float* b_v,         // optional [n_kv * dh]
    const float* w_o,         // [d_out, n_q * dh]
    int n_q,
    int n_kv,
    int keep_kv,
    int dh,
    int d_in,
    int d_out,
    float k_weight,
    float v_weight,
    bool align_v_procrustes,
    float* out_w_q,           // [n_q * dh, d_in]
    float* out_b_q,           // optional [n_q * dh]
    float* out_w_k,           // [keep_kv * dh, d_in]
    float* out_b_k,           // optional [keep_kv * dh]
    float* out_w_v,           // [keep_kv * dh, d_in]
    float* out_b_v,           // optional [keep_kv * dh]
    float* out_w_o            // [d_out, n_q * dh]
);

/* 4. Intra-layer SwiGLU/GeGLU neuron folding + anchored ridge `down_proj` refit.
 *    Writes compacted `out_w_gate[keep_k, d_in]`, `out_w_up[keep_k, d_in]`,
 *    and folded/refit `out_w_down[d_out, keep_k]` (plus optional biases). */
FoldMLPNeuronsResult fold_mlp_neurons_f32(
    const float* act,         // [T, d_ff]
    int T,
    const float* w_gate,      // [d_ff, d_in]
    const float* b_gate,      // optional [d_ff]
    const float* w_up,        // [d_ff, d_in]
    const float* b_up,        // optional [d_ff]
    const float* w_down,      // [d_out, d_ff]
    int d_in,
    int d_ff,
    int d_out,
    int keep_k,
    bool merge_similar,
    float merge_min_cosine,
    bool refit_down_proj,
    double damp_rel,
    float* out_w_gate,        // [keep_k, d_in]
    float* out_b_gate,        // optional [keep_k]
    float* out_w_up,          // [keep_k, d_in]
    float* out_b_up,          // optional [keep_k]
    float* out_w_down         // [d_out, keep_k]
);

/* 5. Gram-weighted Joint `[W_gate; W_up]` SVD bottleneck factorization.
 *    Decomposes `W_joint[2*d_ff, d_in]` in `G[d_in, d_in]` metric into:
 *      `out_v[rank, d_in]`, `out_u_gate[d_ff, rank]`, `out_u_up[d_ff, rank]`. */
bool factorize_joint_gated_mlp_f32(
    const float* w_gate,      // [d_ff, d_in]
    const float* w_up,        // [d_ff, d_in]
    const double* gram_in,    // [d_in, d_in]
    int d_ff,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,             // [rank, d_in]
    float* out_u_gate,        // [d_ff, rank]
    float* out_u_up           // [d_ff, rank]
);

/* 6. Gram-weighted (or unweighted when `gram_in == nullptr`) low-rank SVD bottleneck
 *    factorization for large-vocab `lm_head` or dense linears `W[d_out, d_in]`:
 *      `W ≈ out_u[d_out, rank] @ out_v[rank, d_in]`. */
bool factorize_linear_gram_svd_f32(
    const float* weight,      // [d_out, d_in]
    const double* gram_in,    // optional [d_in, d_in]; nullptr => identity (unweighted SVD)
    int d_out,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,             // [rank, d_in]
    float* out_u              // [d_out, rank]
);

} // namespace kiri::compiler
