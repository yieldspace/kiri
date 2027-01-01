#pragma once

/*
 * kiri_orchestrator.hpp — Unified Vertical C++23 Optimizer Engine (`kiri::opt`).
 *
 * Manages, schedules, caches analyses for, guards (with snapshot rollback),
 * verifies, and executes ALL KIRI optimizations vertically inside ONE engine:
 *   - Model-domain passes  (PGO cleanup, Depth/SubBlock, AffineBypass, SharedBasis,
 *                           CircuitCarving, Quantization, AuxQuant, Polish, LICM, FP16)
 *   - Bridge pass          (`export_graph` transitions live model -> Graph IR)
 *   - Graph-domain passes  (all 15 C++23 Graph IR passes + custom C++/Python plugins)
 */

#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_pass_manager.hpp"
#include "kiri_pattern.hpp"
#include "kiri_solver.hpp"
#include "kiri_target.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

// =========================================================================
// Unified Pass Domain & Spec (Model | Bridge | Graph)
// =========================================================================

enum class PassDomain { Model, Bridge, Graph };

std::string_view pass_domain_name(PassDomain d);
PassDomain parse_pass_domain(std::string_view s);

struct UnifiedPassSpec {
    std::string name;
    std::vector<std::string> aliases;
    PassDomain domain = PassDomain::Model;
    std::string phase = "custom";
    int canonical_order = 100;
    bool is_lossy = false;
    bool is_module_pass = false;
    std::string description;
    std::vector<std::string> requires_analyses;
    std::vector<std::string> invalidates_analyses; // {"*"} = invalidate all

    kiri::json::Value to_json_value() const;
};

// C-ABI-compatible plugin callback signatures
using AnalysisComputeFn = int (*)(
    const char* analysis_name,
    const char* req_json,
    char** out_err,
    void* user_data
);

using ModelPassExecFn = int (*)(
    const char* pass_name,
    const char* options_json,
    int* out_changed,
    char** out_metrics_json,
    char** out_invalidated_json,
    char** out_err,
    void* user_data
);

// action: 0 = capture (sets *handle_io, *out_metric_score),
//         1 = restore (*handle_io),
//         2 = drop    (*handle_io)
using ModelSnapshotFn = int (*)(
    int action,
    int64_t* handle_io,
    double* out_metric_score,
    char** out_err,
    void* user_data
);

// =========================================================================
// Unified Analysis Cache Tracker
// =========================================================================

class UnifiedAnalysisTracker {
public:
    struct Provider {
        AnalysisComputeFn fn = nullptr;
        void* user_data = nullptr;
        ExternalBufferFreeFn free_fn = nullptr;
    };

    void register_provider(std::string name, AnalysisComputeFn fn, void* ud, ExternalBufferFreeFn free_fn = nullptr);
    bool has_provider(std::string_view name) const;
    bool is_valid(std::string_view name) const;

    std::expected<bool, std::string> ensure(std::string_view name, const std::string& req_json = "{}");
    void invalidate(const std::vector<std::string>& names);
    void invalidate_all();
    void reset_stats();

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    std::vector<std::string> list_providers() const;

private:
    std::map<std::string, Provider> providers_;
    std::unordered_set<std::string> valid_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// =========================================================================
// Unified Step & Run Reports
// =========================================================================

struct UnifiedStepReport {
    std::string name;
    PassDomain domain = PassDomain::Model;
    std::string phase;
    int canonical_order = 100;
    std::string status = "executed"; // "executed" | "skipped" | "noop" | "rolled_back"
    bool changed = false;
    bool rolled_back = false;
    double elapsed_ms = 0.0;
    std::vector<std::string> computed_analyses;
    std::vector<std::string> cached_analyses;
    std::vector<std::string> invalidated_analyses;
    kiri::json::Value metrics = make_json_object();

    kiri::json::Value to_json_value() const;
};

struct UnifiedRunReport {
    std::string target_name;
    std::string pipeline_str;
    int64_t batch_tokens = 1;
    std::string objective = "latency";
    uint64_t analysis_hits = 0;
    uint64_t analysis_misses = 0;
    bool verified = true;
    std::optional<GraphCost> graph_before_cost;
    std::optional<GraphCost> graph_after_cost;
    std::vector<UnifiedStepReport> steps;
    std::vector<PassRemark> remarks;

    kiri::json::Value to_json_value() const;
    std::string to_json(bool pretty = false) const { return json_stringify(to_json_value(), pretty); }
};

// =========================================================================
// Vertical Pipeline AST & Orchestrator
// =========================================================================

struct VerticalStep {
    enum class Kind { Pass, GraphPreset, Fixpoint, Guarded };

    Kind kind = Kind::Pass;
    std::string label;
    std::map<std::string, std::string> options;
    std::vector<VerticalStep> children;
    int max_iters = 4;
    std::string guard_metric = "score"; // "score" (lower-is-better) | "latency"
    double min_gain = 0.0;
};

struct VerticalPlanEntry {
    int step_index = 0;
    std::string name;
    PassDomain domain = PassDomain::Model;
    std::string phase;
    int canonical_order = 100;
    bool is_lossy = false;
    std::vector<std::string> will_compute_analyses;
    std::vector<std::string> will_reuse_analyses;
    std::vector<std::string> invalidates_analyses;

    kiri::json::Value to_json_value() const;
};

class UnifiedOrchestrator {
public:
    OpRegistry op_reg;
    TargetRegistry target_reg;
    PatternRegistry pat_reg;
    PassRegistry graph_pass_reg;
    UnifiedAnalysisTracker analyses;

    UnifiedOrchestrator();

    // Model / Bridge pass registration
    std::expected<void, std::string> register_model_pass(
        UnifiedPassSpec spec,
        ModelPassExecFn exec_fn,
        void* user_data,
        ExternalBufferFreeFn free_fn = nullptr
    );
    std::expected<void, std::string> register_model_pass_from_json(
        std::string_view spec_json,
        ModelPassExecFn exec_fn,
        void* user_data,
        ExternalBufferFreeFn free_fn = nullptr
    );

    // Graph pass registration (automatically visible in unified list & DSL)
    std::expected<void, std::string> register_graph_pass(
        PassMeta meta,
        ExternalPassCallback cb,
        void* user_data,
        ExternalBufferFreeFn free_fn = nullptr
    );

    void set_snapshot_handler(ModelSnapshotFn fn, void* ud, ExternalBufferFreeFn free_fn = nullptr);

    // Lookup & introspection (ALL domains: Model + Bridge + Graph)
    const UnifiedPassSpec* find_pass(std::string_view name_or_alias) const;
    std::string resolve_pass_name(std::string_view name_or_alias) const;
    std::vector<UnifiedPassSpec> list_all_passes() const;
    kiri::json::Value list_all_passes_json() const;

    // Canonical ordering + static analysis schedule planner
    std::expected<std::vector<VerticalPlanEntry>, std::string> plan_canonical(
        const std::vector<std::string>& pass_names
    ) const;

    // Vertical DSL parser (supports Model, Bridge, Graph passes, O0..Oz presets, fixpoint, guarded)
    std::expected<std::vector<VerticalStep>, std::string> parse_vertical_dsl(std::string_view dsl) const;

    // Execute a unified vertical pipeline across Model -> Bridge -> Graph
    std::expected<UnifiedRunReport, std::string> run_vertical(
        std::string_view dsl,
        const std::string& target_name,
        const WorkloadSpec& wl,
        std::optional<IRModule>& active_module,
        bool verify_each = true,
        bool reset_analyses = false
    );

    // Auto-bisect across any vertical pipeline (Model + Graph)
    struct VerticalBisectResult {
        bool found = false;
        int failing_step_index = -1;
        std::string failing_pass_name;
    };

    VerticalBisectResult bisect_vertical(
        const std::vector<VerticalStep>& steps,
        const std::string& target_name,
        const WorkloadSpec& wl,
        const std::function<bool()>& is_good
    );

    // Single-source-of-truth roofline query matching kiri/roofline.py
    std::expected<double, std::string> estimate_linear_latency_us(
        std::string_view target_name,
        int64_t d_out,
        int64_t d_in,
        double bits,
        int64_t batch_tokens = 1,
        int64_t group_size = 128,
        bool symmetric = true,
        bool has_bias = false
    ) const;

private:
    struct ModelPassEntry {
        UnifiedPassSpec spec;
        ModelPassExecFn exec_fn = nullptr;
        void* user_data = nullptr;
        ExternalBufferFreeFn free_fn = nullptr;
    };

    std::map<std::string, ModelPassEntry> model_passes_;
    std::unordered_map<std::string, std::string> model_alias_to_name_;
    mutable std::map<std::string, UnifiedPassSpec> graph_spec_cache_;

    ModelSnapshotFn snap_fn_ = nullptr;
    void* snap_ud_ = nullptr;
    ExternalBufferFreeFn snap_free_ = nullptr;

    void sync_graph_spec_cache() const;
    std::expected<bool, std::string> exec_vertical_step(
        const VerticalStep& step,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl,
        std::optional<IRModule>& active_module,
        UnifiedRunReport& report,
        bool verify_each
    );
};

} // namespace kiri::compiler

namespace kiri::opt {
using namespace kiri::compiler;
} // namespace kiri::opt
