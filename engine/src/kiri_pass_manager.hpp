#pragma once

/*
 * kiri_pass_manager.hpp — Extensible Pass Registry, Combinators, Pipeline DSL,
 * CompileReport Telemetry, External Callback Plugins, and Auto-Bisect.
 */

#include "kiri_analysis.hpp"
#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_pattern.hpp"
#include "kiri_target.hpp"
#include "kiri_verifier.hpp"

#include <concepts>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kiri::compiler {

enum class PassPhase {
    Cleanup,
    Algebraic,
    Structural,
    Fusion,
    Layout,
    Scheduling,
    Legalize,
    MemoryPlan,
    Custom,
};

std::string_view pass_phase_name(PassPhase p);
PassPhase parse_pass_phase(std::string_view s);

struct PassMeta {
    std::string name;
    std::vector<std::string> aliases;
    PassPhase phase = PassPhase::Custom;
    std::string description;
    bool is_module_pass = false;
    int min_opt_level = 0;

    kiri::json::Value to_json_value() const;
};

struct PassContext {
    WeightStore* weights = nullptr;
    const TargetTransformInfo& tti;
    const WorkloadSpec& workload;
    const OpRegistry& op_reg;
    AnalysisManager& am;
    std::vector<PassRemark>& remarks;
    std::map<std::string, std::string> options;
    bool verify_each = false;
    const PgoProfile* pgo = nullptr;

    std::string get_opt(std::string_view key, std::string_view def = "") const {
        if (auto it = options.find(std::string(key)); it != options.end()) return it->second;
        return std::string(def);
    }

    int get_opt_int(std::string_view key, int def) const {
        if (auto it = options.find(std::string(key)); it != options.end()) {
            try { return std::stoi(it->second); } catch (...) {}
        }
        return def;
    }

    double get_opt_double(std::string_view key, double def) const {
        if (auto it = options.find(std::string(key)); it != options.end()) {
            try { return std::stod(it->second); } catch (...) {}
        }
        return def;
    }

    bool get_opt_bool(std::string_view key, bool def) const {
        if (auto it = options.find(std::string(key)); it != options.end()) {
            if (it->second == "1" || it->second == "true" || it->second == "on") return true;
            if (it->second == "0" || it->second == "false" || it->second == "off") return false;
        }
        return def;
    }
};

class FunctionPass {
public:
    virtual ~FunctionPass() = default;
    virtual std::string_view name() const = 0;
    virtual std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) = 0;
};

class ModulePass {
public:
    virtual ~ModulePass() = default;
    virtual std::string_view name() const = 0;
    virtual std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) = 0;
};

template <typename Fn>
class LambdaFunctionPass final : public FunctionPass {
public:
    LambdaFunctionPass(std::string name, Fn fn) : name_(std::move(name)), fn_(std::move(fn)) {}
    std::string_view name() const override { return name_; }
    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        return fn_(fn, ctx);
    }

private:
    std::string name_;
    Fn fn_;
};

template <typename Fn>
inline std::shared_ptr<FunctionPass> make_function_pass(std::string name, Fn fn) {
    return std::make_shared<LambdaFunctionPass<Fn>>(std::move(name), std::move(fn));
}

template <typename Fn>
class LambdaModulePass final : public ModulePass {
public:
    LambdaModulePass(std::string name, Fn fn) : name_(std::move(name)), fn_(std::move(fn)) {}
    std::string_view name() const override { return name_; }
    std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) override {
        return fn_(mod, ctx);
    }

private:
    std::string name_;
    Fn fn_;
};

template <typename Fn>
inline std::shared_ptr<ModulePass> make_module_pass(std::string name, Fn fn) {
    return std::make_shared<LambdaModulePass<Fn>>(std::move(name), std::move(fn));
}

// External C callback pass signature (matches kiri_compiler.h)
using ExternalPassCallback = int (*)(
    const char* ir_json,
    size_t ir_len,
    const char* options_json,
    char** out_ir_json,
    size_t* out_ir_len,
    char** out_err,
    void* user_data
);

using ExternalBufferFreeFn = void (*)(void*);

// =========================================================================
// Telemetry & Reports
// =========================================================================

struct PassExecutionRecord {
    std::string name;
    bool changed = false;
    bool rolled_back = false;
    double elapsed_ms = 0.0;
    size_t ops_before = 0;
    size_t ops_after = 0;
    double latency_before_us = 0.0;
    double latency_after_us = 0.0;
    size_t arena_before_bytes = 0;
    size_t arena_after_bytes = 0;

    kiri::json::Value to_json_value() const;
};

struct CompileReport {
    std::string target_name;
    std::string pipeline_str;
    int64_t batch_tokens = 1;
    std::string objective = "latency";
    GraphCost before_cost;
    GraphCost after_cost;
    uint64_t analysis_hits = 0;
    uint64_t analysis_misses = 0;
    bool verified = false;
    std::vector<PassExecutionRecord> passes;
    std::vector<PassRemark> remarks;

    kiri::json::Value to_json_value() const;
    std::string to_json(bool pretty = false) const { return json_stringify(to_json_value(), pretty); }
};

// =========================================================================
// Pipeline Entries & Combinators
// =========================================================================

struct PipelineStep {
    enum class Kind { Function, Module, Fixpoint, CostGuarded, Conditional };

    Kind kind = Kind::Function;
    std::string label;
    std::map<std::string, std::string> options;
    std::shared_ptr<FunctionPass> fn_pass;
    std::shared_ptr<ModulePass> mod_pass;
    std::vector<PipelineStep> children;
    int max_iters = 8;
    double min_gain = 0.0;
    std::function<bool(const TargetSpec&, const WorkloadSpec&)> predicate;
};

class PassPipeline {
public:
    std::vector<PipelineStep> steps;
    std::string source_dsl;

    void add_function_pass(std::shared_ptr<FunctionPass> p, std::map<std::string, std::string> opts = {});
    void add_module_pass(std::shared_ptr<ModulePass> p, std::map<std::string, std::string> opts = {});
    void add_fixpoint(std::vector<PipelineStep> inner, int max_iters = 8, std::string label = "fixpoint");
    void add_cost_guarded(PipelineStep inner, double min_gain = 0.0);
    void add_conditional(PipelineStep inner, std::function<bool(const TargetSpec&, const WorkloadSpec&)> pred);

    std::expected<CompileReport, std::string> run(
        IRModule& mod,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl,
        bool verify_each = false,
        const OpRegistry& op_reg = OpRegistry::global()
    ) const;
};

// =========================================================================
// Extensible PassRegistry & Pipeline DSL Parser
// =========================================================================

class PassRegistry {
public:
    using PassFactory = std::function<std::expected<PipelineStep, std::string>(
        const std::map<std::string, std::string>& opts
    )>;

    void register_factory(PassMeta meta, PassFactory factory);

    template <typename T>
        requires std::derived_from<T, FunctionPass> && std::default_initializable<T>
    void register_function_pass(PassMeta meta) {
        meta.is_module_pass = false;
        std::string pname = meta.name;
        register_factory(std::move(meta), [pname](const std::map<std::string, std::string>& opts) -> std::expected<PipelineStep, std::string> {
            PipelineStep st;
            st.kind = PipelineStep::Kind::Function;
            st.label = pname;
            st.options = opts;
            st.fn_pass = std::make_shared<T>();
            return st;
        });
    }

    template <typename T>
        requires std::derived_from<T, ModulePass> && std::default_initializable<T>
    void register_module_pass(PassMeta meta) {
        meta.is_module_pass = true;
        std::string pname = meta.name;
        register_factory(std::move(meta), [pname](const std::map<std::string, std::string>& opts) -> std::expected<PipelineStep, std::string> {
            PipelineStep st;
            st.kind = PipelineStep::Kind::Module;
            st.label = pname;
            st.options = opts;
            st.mod_pass = std::make_shared<T>();
            return st;
        });
    }

    std::expected<void, std::string> register_external_pass(
        PassMeta meta,
        ExternalPassCallback cb,
        void* user_data,
        ExternalBufferFreeFn free_fn = nullptr
    );

    const PassMeta* find_meta(std::string_view name_or_alias) const;
    std::vector<PassMeta> list_passes() const;
    kiri::json::Value to_json_value() const;

    std::expected<PipelineStep, std::string> create_step(
        std::string_view name_or_alias,
        const std::map<std::string, std::string>& opts = {}
    ) const;

    std::expected<PassPipeline, std::string> parse_pipeline(std::string_view dsl) const;
    std::expected<std::string, std::string> expand_preset(std::string_view level) const;

    static PassRegistry& global();

private:
    struct Entry {
        PassMeta meta;
        PassFactory factory;
    };
    std::map<std::string, Entry> entries_;
    std::unordered_map<std::string, std::string> alias_to_name_;
};

// =========================================================================
// Auto-Bisect (`opt-bisect`)
// =========================================================================

struct BisectResult {
    bool found = false;
    int failing_step_index = -1;
    std::string failing_pass_name;
    IRModule last_good_module;
    IRModule first_bad_module;
};

BisectResult bisect_pipeline(
    const IRModule& initial,
    const PassPipeline& pipeline,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    const std::function<bool(const IRModule&)>& is_good,
    const OpRegistry& op_reg = OpRegistry::global()
);

} // namespace kiri::compiler
