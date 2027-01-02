#pragma once

/*
 * kiri_target.hpp — Extensible Target Machine & TargetTransformInfo (TTI).
 *
 * Mirrors LLVM's TargetTransformInfo so every optimization pass asks the target
 * whether a rewrite/fusion is legal and genuinely profitable for `(target, M, objective)`.
 */

#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"

#include <expected>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

enum class BackendKind { Cpu, Cuda, Metal, WebGpu, Wasm, Custom };
enum class OptObjective { Latency = 0, Size = 1, Balanced = 2 };

std::string_view backend_kind_name(BackendKind kind);
std::string_view objective_name(OptObjective obj);

struct WorkloadSpec {
    int64_t batch_tokens = 1;
    OptObjective objective = OptObjective::Latency;
    double max_distortion = 0.0;
    size_t max_arena_bytes = 0;
};

struct OpCost {
    double latency_us = 0.0;
    size_t weight_bytes = 0;
    size_t act_bytes = 0;
    double flops = 0.0;
    bool memory_bound = true;
};

struct GraphCost {
    double total_latency_us = 0.0;
    size_t total_weight_bytes = 0;
    double total_flops = 0.0;
    size_t arena_bytes = 0;
    size_t op_count = 0;
};

struct TargetSpec {
    std::string name;
    BackendKind backend = BackendKind::Cpu;
    double peak_flops_fp16 = 1.5e12;
    double peak_flops_int8 = 3.0e12;
    double mem_bandwidth_bps = 100.0e9;
    double launch_overhead_us = 8.0;
    int width_align = 16;
    std::map<int, double> dequant_overhead = {
        {32, 1.0}, {16, 1.0}, {8, 1.15}, {4, 1.35}, {3, 1.50}, {2, 1.60}, {1, 1.70}
    };

    // Target capability flags
    bool supports_fused_act = true;
    bool supports_fused_residual = true;
    bool supports_horizontal_linear_fuse = true;
    bool supports_shared_fwht = true;
    bool supports_f16_arena = true;
    bool supports_fused_elementwise = true;
    double factorize_speedup_guard = 0.92;

    // Empty means all registered runtime ops are legal.
    std::unordered_set<std::string> legal_ops;

    // Optional per-op cost override table (e.g., from live microbenchmarks).
    std::unordered_map<
        std::string,
        std::function<OpCost(const IRFunction&, const OpNode&, const WeightStore*, const WorkloadSpec&)>
    > custom_op_costs;

    double dequant_factor(int bits) const;
    kiri::json::Value to_json_value() const;
};

class TargetTransformInfo {
public:
    TargetTransformInfo(TargetSpec spec, const OpRegistry& op_reg = OpRegistry::global())
        : spec_(std::move(spec)), op_reg_(op_reg) {}

    const TargetSpec& spec() const { return spec_; }
    const OpRegistry& op_registry() const { return op_reg_; }

    OpCost estimate_op_cost(
        const IRFunction& fn,
        const OpNode& op,
        const WeightStore* weights,
        const WorkloadSpec& wl
    ) const;

    GraphCost estimate_function_cost(
        const IRFunction& fn,
        const WeightStore* weights,
        const WorkloadSpec& wl
    ) const;

    bool is_op_legal(const OpNode& op, std::string* reason = nullptr) const;
    bool is_profitable(
        const GraphCost& before,
        const GraphCost& after,
        const WorkloadSpec& wl,
        double min_gain = 0.0
    ) const;

private:
    TargetSpec spec_;
    const OpRegistry& op_reg_;
};

class TargetRegistry {
public:
    TargetRegistry() = default;

    void register_target(TargetSpec spec);
    std::expected<std::string, std::string> register_target_from_json(std::string_view json_src);
    const TargetSpec* find(std::string_view name) const;
    std::vector<std::string> list_targets() const;
    kiri::json::Value to_json_value() const;

    static TargetRegistry make_default();
    static TargetRegistry& global();

private:
    std::map<std::string, TargetSpec> targets_;
};

} // namespace kiri::compiler
