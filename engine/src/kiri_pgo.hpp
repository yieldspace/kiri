#pragma once

/*
 * kiri_pgo.hpp — PGO (Profile-Guided Optimization) Statistics Schema & Loader.
 *
 * Stores per-op calibration statistics collected by the Python/PyTorch frontend
 * (or any external profiler) in a pure safetensors file so `kiri-opt` and
 * `libkiri_optimizer` can execute constant folding, RD-guided width carving,
 * OBQ Cholesky Hessian quantization (W8/W4/E8), and mixed-precision allocation
 * completely standalone in C++23.
 *
 * Tensor naming convention inside `pgo.safetensors`:
 *   <prefix>.__gram      [K, K]  input Hessian H = (1/N) X^T X
 *   <prefix>.__mean      [K]     input channel mean
 *   <prefix>.__var       [K]     input channel variance
 *   <prefix>.__rms       [K]     input channel RMS sqrt(E[x^2])
 *   <prefix>.__out_mean  [N]     output channel mean
 *   <prefix>.__out_var   [N]     output channel variance
 *   <prefix>.__out_rms   [N]     output channel RMS
 *   <prefix>.__absmax    [1]     input activation max |x|
 *   <prefix>.__out_absmax [1]    output activation max |y|
 *   <prefix>.__token_freq [V]    embedding token frequency distribution
 *   <prefix>.__res_ratio [1]     residual branch delta RMS / input RMS
 *   <prefix>.__count     [1]     sample count N (optional)
 */

#include "kiri_ir.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kiri::compiler {

struct OpPgoStats {
    std::string key;
    int64_t dim = 0;
    int64_t out_dim = 0;
    int64_t num_samples = 0;

    std::vector<double> gram;     // flat dim x dim row-major
    std::vector<double> mean;     // length dim
    std::vector<double> var;      // length dim
    std::vector<double> rms;      // length dim

    std::vector<double> out_mean; // length out_dim
    std::vector<double> out_var;  // length out_dim
    std::vector<double> out_rms;  // length out_dim

    double in_absmax = 0.0;
    double out_absmax = 0.0;
    std::vector<double> token_freq; // length V (for embedding ops)
    double residual_ratio = -1.0;   // < 0 means unset

    bool has_gram() const {
        return dim > 0 && static_cast<int64_t>(gram.size()) == dim * dim;
    }
    bool has_input_stats() const {
        return dim > 0 && (!mean.empty() || !var.empty() || !rms.empty());
    }
    bool has_output_stats() const {
        return out_dim > 0 && (!out_mean.empty() || !out_var.empty() || !out_rms.empty());
    }
    bool has_absmax() const {
        return in_absmax > 0.0 || out_absmax > 0.0;
    }
    bool has_token_freq() const {
        return !token_freq.empty();
    }
};

class PgoProfile {
public:
    std::map<std::string, OpPgoStats> stats;

    static std::expected<PgoProfile, std::string> from_weight_store(const WeightStore& ws);
    static std::expected<PgoProfile, std::string> load_safetensors_file(
        const std::filesystem::path& path
    );
    static std::expected<PgoProfile, std::string> load_safetensors_memory(
        std::span<const uint8_t> buf
    );

    WeightStore to_weight_store(KiriDType dtype = KIRI_DTYPE_F32) const;
    std::expected<std::vector<uint8_t>, std::string> serialize_safetensors(
        KiriDType dtype = KIRI_DTYPE_F32
    ) const;
    std::expected<void, std::string> save_safetensors_file(
        const std::filesystem::path& path,
        KiriDType dtype = KIRI_DTYPE_F32
    ) const;

    const OpPgoStats* find_by_key(std::string_view key) const;
    const OpPgoStats* find_for_op(const OpNode& op, const IRFunction* fn = nullptr) const;
    bool empty() const { return stats.empty(); }
};

} // namespace kiri::compiler
