/*
 * kiri_optimizer.h — Unified Vertical C11 ABI for the KIRI C++23 Optimizer Engine.
 *
 * ONE engine manages, schedules, caches analyses for, guards (rollback), verifies,
 * and executes ALL KIRI optimizations vertically across:
 *   - Model domain  (PGO cleanup, Depth/SubBlock, AffineBypass, SharedBasis,
 *                    CircuitCarving, Quantization, Aux, Polish, LICM, FP16 + custom)
 *   - Bridge domain (`export_graph` transitions live model -> Graph IR)
 *   - Graph domain  (15 built-in C++23 Graph IR passes + custom C++/Python plugins)
 */

#ifndef KIRI_OPTIMIZER_H
#define KIRI_OPTIMIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(KIRI_OPTIMIZER_BUILD_SHARED)
    #define KIRI_OPT_API __declspec(dllexport)
  #elif defined(KIRI_OPTIMIZER_USE_SHARED)
    #define KIRI_OPT_API __declspec(dllimport)
  #else
    #define KIRI_OPT_API
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define KIRI_OPT_API __attribute__((visibility("default")))
#else
  #define KIRI_OPT_API
#endif

#define KIRI_OPTIMIZER_ABI_VERSION 1

typedef struct KiriOptimizer KiriOptimizer;

/* Model-domain analysis provider callback (returns 0 on success). */
typedef int (*KiriOptAnalysisFn)(
    const char* analysis_name,
    const char* req_json,
    char** out_err,
    void* user_data
);

/* Model/Bridge-domain pass execution callback (returns 0 on success). */
typedef int (*KiriOptModelPassFn)(
    const char* pass_name,
    const char* options_json,
    int* out_changed,
    char** out_metrics_json,
    char** out_invalidated_json,
    char** out_err,
    void* user_data
);

/* Snapshot callback for guarded(...) rollback on model passes.
 * action: 0=capture, 1=restore, 2=drop, 3=measure_current_score */
typedef int (*KiriOptSnapshotFn)(
    int action,
    int64_t* handle_io,
    double* out_metric_score,
    char** out_err,
    void* user_data
);

/* Graph-domain external callback pass (returns 0 on success). */
typedef int (*KiriOptGraphPassFn)(
    const char* ir_json,
    size_t ir_len,
    const char* options_json,
    char** out_ir_json,
    size_t* out_ir_len,
    char** out_err,
    void* user_data
);

KIRI_OPT_API int kiri_opt_abi_version(void);
KIRI_OPT_API KiriOptimizer* kiri_opt_create(void);
KIRI_OPT_API void kiri_opt_destroy(KiriOptimizer* opt);
KIRI_OPT_API void kiri_opt_free_buffer(void* ptr);

/* Introspection & target management */
KIRI_OPT_API char* kiri_opt_list_passes_json(const KiriOptimizer* opt);
KIRI_OPT_API char* kiri_opt_list_targets_json(const KiriOptimizer* opt);
KIRI_OPT_API int kiri_opt_register_target_json(
    KiriOptimizer* opt,
    const char* target_json,
    char** out_err
);
KIRI_OPT_API int kiri_opt_estimate_linear_latency_us(
    const KiriOptimizer* opt,
    const char* target_name,
    int64_t d_out,
    int64_t d_in,
    double bits,
    int64_t batch_tokens,
    int64_t group_size,
    int symmetric,
    int has_bias,
    double* out_latency_us,
    char** out_err
);

/* Dynamic registration of Analyses, Model/Bridge Passes, Snapshot Handler, Graph Passes */
KIRI_OPT_API int kiri_opt_register_analysis(
    KiriOptimizer* opt,
    const char* analysis_name,
    KiriOptAnalysisFn fn,
    void* user_data,
    char** out_err
);
KIRI_OPT_API int kiri_opt_register_model_pass(
    KiriOptimizer* opt,
    const char* spec_json,
    KiriOptModelPassFn fn,
    void* user_data,
    char** out_err
);
KIRI_OPT_API void kiri_opt_set_model_snapshot_handler(
    KiriOptimizer* opt,
    KiriOptSnapshotFn fn,
    void* user_data
);
KIRI_OPT_API int kiri_opt_register_graph_pass(
    KiriOptimizer* opt,
    const char* name,
    const char* phase,
    const char* description,
    int is_module_pass,
    KiriOptGraphPassFn fn,
    void* user_data,
    char** out_err
);

/* Unified vertical planning & execution */
KIRI_OPT_API int kiri_opt_plan_pipeline_json(
    const KiriOptimizer* opt,
    const char* pass_names_json,
    char** out_plan_json,
    char** out_err
);
KIRI_OPT_API int kiri_opt_run_vertical_json(
    KiriOptimizer* opt,
    const char* dsl,
    const char* target_name,
    int64_t batch_tokens,
    int objective,
    int verify_each,
    int reset_analyses,
    const char* graph_json_opt,
    size_t graph_json_len_opt,
    const uint8_t* weights_buf_opt,
    size_t weights_len_opt,
    char** out_report_json,
    char** out_graph_json,
    size_t* out_graph_json_len,
    uint8_t** out_weights_buf,
    size_t* out_weights_len,
    char** out_err
);

/* Direct Graph IR optimization, verification, cost & global RD solver */
KIRI_OPT_API int kiri_opt_optimize_graph_memory(
    KiriOptimizer* opt,
    const char* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    const char* pipeline_or_opt_level,
    const char* target_name,
    int64_t batch_tokens,
    int objective,
    int verify_each,
    char** out_graph_json,
    size_t* out_graph_json_len,
    uint8_t** out_weights_buf,
    size_t* out_weights_len,
    char** out_report_json,
    char** out_err
);
KIRI_OPT_API int kiri_opt_optimize_graph_files(
    KiriOptimizer* opt,
    const char* graph_json_path,
    const char* weights_path,
    const char* out_dir,
    const char* pipeline_or_opt_level,
    const char* target_name,
    int64_t batch_tokens,
    int objective,
    int verify_each,
    char** out_report_json,
    char** out_err
);
KIRI_OPT_API int kiri_opt_verify_graph_memory(
    const KiriOptimizer* opt,
    const char* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    const char* target_name,
    char** out_diags_json
);
KIRI_OPT_API int kiri_opt_analyze_cost_memory(
    const KiriOptimizer* opt,
    const char* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    const char* target_name,
    int64_t batch_tokens,
    char** out_cost_json,
    char** out_err
);
KIRI_OPT_API int kiri_opt_solve_rd_json(
    const char* request_json,
    char** out_solution_json,
    char** out_err
);

/* Exact O(n^3) Hungarian maximum linear sum assignment (argmax sum score[i, perm[i]]). */
KIRI_OPT_API int kiri_opt_hungarian_max_assign_f64(
    const double* score_nxn,
    int n,
    int32_t* out_perm
);

/* Data-free exact lossless gated MLP (GeGLU/SwiGLU) gauge alignment kernel. */
KIRI_OPT_API int kiri_opt_align_gated_mlp_f32(
    const float* w_act_base,
    const float* w_gate_base,
    const float* wo_base,
    const float* w_act_tgt,
    const float* w_gate_tgt,
    const float* wo_tgt,
    int d_ff,
    int d_model,
    int allow_signed_scale,
    float scale_min,
    float scale_max,
    int32_t* out_perm,
    float* out_g_gate,
    float* out_g_out,
    double* out_w_cos_before,
    double* out_w_cos_after
);

/* Zero-distillation intra-layer structural folding & gauge kernels (`kiri_intra_fold.cpp`). */
KIRI_OPT_API int kiri_opt_smooth_swiglu_gauge_f32(
    const float* rms_in,
    const float* w_down,
    int d_out,
    int d_ff,
    float alpha,
    int group_size,
    float clamp_min,
    float clamp_max,
    float* out_scales,
    double* out_spike_before,
    double* out_spike_after
);

KIRI_OPT_API int kiri_opt_anchored_ridge_solve_f64(
    const double* xtx,
    const double* ytx,
    const double* w_init,
    int n_out,
    int n_in,
    double damp_rel,
    double* out_w
);

KIRI_OPT_API int kiri_opt_fold_kv_heads_f32(
    const float* k_act,
    const float* v_act,
    int T,
    const float* w_q,
    const float* b_q,
    const float* w_k,
    const float* b_k,
    const float* w_v,
    const float* b_v,
    const float* w_o,
    int n_q,
    int n_kv,
    int keep_kv,
    int dh,
    int d_in,
    int d_out,
    float k_weight,
    float v_weight,
    int align_v_procrustes,
    float* out_w_q,
    float* out_b_q,
    float* out_w_k,
    float* out_b_k,
    float* out_w_v,
    float* out_b_v,
    float* out_w_o,
    int32_t* out_clusters,
    double* out_mean_sim
);

KIRI_OPT_API int kiri_opt_fold_mlp_neurons_f32(
    const float* act,
    int T,
    const float* w_gate,
    const float* b_gate,
    const float* w_up,
    const float* b_up,
    const float* w_down,
    int d_in,
    int d_ff,
    int d_out,
    int keep_k,
    int merge_similar,
    float merge_min_cosine,
    int refit_down_proj,
    double damp_rel,
    float* out_w_gate,
    float* out_b_gate,
    float* out_w_up,
    float* out_b_up,
    float* out_w_down,
    int32_t* out_keep_idx,
    int32_t* out_merged_count
);

KIRI_OPT_API int kiri_opt_factorize_joint_gated_mlp_f32(
    const float* w_gate,
    const float* w_up,
    const double* gram_in,
    int d_ff,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,
    float* out_u_gate,
    float* out_u_up
);

KIRI_OPT_API int kiri_opt_factorize_linear_gram_svd_f32(
    const float* weight,
    const double* gram_in,
    int d_out,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,
    float* out_u
);

/* Profile-Guided Optimization (PGO) statistics attachment */
KIRI_OPT_API int kiri_opt_load_pgo_file(
    KiriOptimizer* opt,
    const char* pgo_path,
    char** out_err
);
KIRI_OPT_API int kiri_opt_set_pgo_memory(
    KiriOptimizer* opt,
    const uint8_t* pgo_buf,
    size_t pgo_len,
    char** out_err
);
KIRI_OPT_API void kiri_opt_clear_pgo(KiriOptimizer* opt);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KIRI_OPTIMIZER_H */
