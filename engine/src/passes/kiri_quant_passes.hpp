#pragma once

/*
 * kiri_quant_passes.hpp — C++23 PGO-Guided Structure & Native Quantization Passes.
 *
 * Implements the MLIR/LLVM-style Graph IR center of KIRI:
 *   1. `graph-const-fold`   — PGO dead/near-constant channel folding into downstream bias
 *   2. `graph-width-carve`  — PGO/weight-importance RD-guided FFN/MLP width carving (`solve_global_rd`)
 *   3. `graph-quantize`     — Native W8 / W4 / E8 (k=2..6) + Cholesky OBQ + FWHT + auto mixed-precision RD
 *
 * Reuses the existing multithreaded C++20 E8 quantization kernel
 * (`kiri/kernels/cpu/kiri_cpu_quant_kernels.cpp`) with zero duplication.
 */

#include "../kiri_pass_manager.hpp"

#include <cstdint>
#include <expected>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
);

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
);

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
);

void kiri_cpu_quant_set_num_threads(int n);
int kiri_cpu_quant_get_num_threads();

int kiri_cpu_trellis_build_lut(int L, int mode, uint32_t seed, float* out_lut);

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
);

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
);

} // extern "C"

namespace kiri::compiler {

namespace quant_detail {

enum class QuantMode {
    Fp16,
    W8,
    W4,
    E8_1p0, // k=2
    E8_1p5, // k=3
    E8_2p0, // k=4
    E8_2p5, // k=5
    E8_3p0, // k=6
    Trellis_1p0, // k_bits=2
    Trellis_1p5, // k_bits=3
    Trellis_2p0, // k_bits=4
    Trellis_2p5, // k_bits=5
    Trellis_3p0, // k_bits=6
    Auto,
};

struct QuantizedArtifact {
    std::string target_op;
    std::map<std::string, WeightTensor> tensors;
    std::vector<std::pair<std::string, int64_t>> int_attrs;
    std::vector<std::pair<std::string, bool>> bool_attrs;
    std::vector<std::pair<std::string, std::string>> str_attrs;
    double distortion = 0.0;
    size_t weight_bytes = 0;
};

struct QuantRule {
    std::string pattern;
    QuantMode mode = QuantMode::W8;
    int lrq_rank = -1;
    size_t specificity = 0;
};

bool glob_match(std::string_view pat, std::string_view text);
std::vector<std::string> split_list(std::string_view s, char sep = ',');
bool is_protected(std::string_view wkey, const std::vector<std::string>& globs);
std::expected<QuantMode, std::string> parse_quant_mode(std::string_view s);
std::string_view quant_mode_name(QuantMode m);
std::vector<QuantRule> parse_quant_rules(std::string_view raw);
const QuantRule* match_quant_rule(std::string_view wkey, const std::vector<QuantRule>& rules);
bool compute_gptq_hinv_upper(const std::vector<double>& H, int K, double damp_ratio, std::vector<double>& U);
WeightTensor make_f16_tensor_from_f64(const std::vector<double>& vals, std::vector<int64_t> shape);
std::expected<QuantizedArtifact, std::string> quantize_scalar_wn(
    const std::vector<double>& W_orig,
    int N,
    int K,
    int bits,
    int group_size,
    bool use_obq,
    const std::vector<double>* H,
    bool compute_distortion = true
);
std::expected<QuantizedArtifact, std::string> quantize_for_mode(
    QuantMode mode,
    const std::vector<double>& W_orig,
    int N,
    int K,
    int group_size,
    bool use_obq,
    bool use_fwht,
    int fwht_bs,
    uint64_t seed,
    const std::vector<double>* H,
    int lrq_rank = 0,
    int lrq_bits = 8,
    double ecvq_lambda = 0.0,
    std::string_view effort = "balanced",
    bool compute_distortion = true,
    bool use_u8_scales = false
);
std::expected<WeightTensor, std::string> slice_weight_rows_cols(
    const WeightTensor& wt,
    const std::vector<int64_t>* keep_rows,
    const std::vector<int64_t>* keep_cols
);

} // namespace quant_detail

void register_quant_and_pgo_passes(PassRegistry& pass_reg);

} // namespace kiri::compiler
