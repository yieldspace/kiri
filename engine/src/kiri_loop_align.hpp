#pragma once

/*
 * kiri_loop_align.hpp — Standalone C++23 Data-Free Exact Gauge Alignment & Hungarian Solver.
 *
 * Zero LibTorch / zero Python dependencies. Used both by:
 *   - Offline C++23 Graph IR `GraphLoopFoldPass` (`engine/src/passes/kiri_vertical_passes.cpp`)
 *   - Python SDK `kiri/loop_fold.py` via C ABI (`kiri_optimizer.h`)
 */

#include <cstdint>
#include <span>
#include <vector>

namespace kiri::compiler {

/**
 * Exact O(n^3) Hungarian / Jonker-Volgenant maximum linear sum assignment:
 *   argmax_{perm} sum_{i=0..n-1} score[i * n + perm[i]]
 *
 * Returns `perm` of length `n` (bijection on `0..n-1`), or empty on invalid input.
 */
std::vector<int32_t> hungarian_max_assign_f64(const double* score_nxn, int n);

struct GatedMlpAlignResult {
    std::vector<int32_t> perm;   // length d_ff: target neuron index mapped to base neuron i
    std::vector<float> g_gate;   // length d_ff: signed continuous multiplier for target gate rows
    std::vector<float> g_out;    // length d_ff: inverse signed multiplier for target out cols
    double w_cos_before = 0.0;
    double w_cos_after = 0.0;
};

/**
 * Data-free exact lossless gauge alignment for gated MLPs (`Wo(act(W_act x) * W_gate x)`):
 *   - `w_act_base`, `w_act_tgt`:   [d_ff, d_model] row-major f32
 *   - `w_gate_base`, `w_gate_tgt`: [d_ff, d_model] row-major f32
 *   - `wo_base`, `wo_tgt`:         [d_model, d_ff] row-major f32
 *
 * Solves exact neuron permutation + signed continuous diagonal gauge (`g_gate * g_out == 1`)
 * so `Wo_aligned(act(W_act_aligned x) * W_gate_aligned x) == Wo_tgt(act(W_act_tgt x) * W_gate_tgt x)`
 * identically for all x.
 */
GatedMlpAlignResult align_gated_mlp_f32(
    const float* w_act_base,
    const float* w_gate_base,
    const float* wo_base,
    const float* w_act_tgt,
    const float* w_gate_tgt,
    const float* wo_tgt,
    int d_ff,
    int d_model,
    bool allow_signed_scale = true,
    float scale_min = 0.1f,
    float scale_max = 10.0f
);

/**
 * Data-free exact lossless neuron permutation for plain 2-linear FFNs (`W_down(act(W_up x))`):
 *   - `w_up_base`, `w_up_tgt`:     [d_ff, d_model] row-major f32
 *   - `w_down_base`, `w_down_tgt`: [d_model, d_ff] row-major f32
 */
std::vector<int32_t> align_plain_ffn_f32(
    const float* w_up_base,
    const float* w_down_base,
    const float* w_up_tgt,
    const float* w_down_tgt,
    int d_ff,
    int d_model
);

struct AttentionAlignResult {
    std::vector<int32_t> kv_perm; // length num_kv_heads
    std::vector<int32_t> q_perm;  // length num_q_heads
    double w_cos_before = 0.0;
    double w_cos_after = 0.0;
};

/**
 * Data-free exact lossless MHA / GQA attention head permutation alignment
 * (`q_proj`, `k_proj`, `v_proj`, `o_proj`):
 *   - `wq_*`: [num_q_heads * head_dim, d_in]
 *   - `wk_*`, `wv_*`: [num_kv_heads * head_dim, d_in]
 *   - `wo_*`: [d_out, num_q_heads * head_dim]
 *
 * Solves exact 2-level Hungarian assignment: outer KV-group permutation `pi_kv`
 * and inner within-group Q-head permutation `pi_g` for each KV group `g`.
 */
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
);

} // namespace kiri::compiler
