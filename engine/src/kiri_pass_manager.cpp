#include "kiri_pass_manager.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <sstream>

namespace kiri::compiler {

std::string_view pass_phase_name(PassPhase p) {
    switch (p) {
        case PassPhase::Cleanup:    return "cleanup";
        case PassPhase::Algebraic:  return "algebraic";
        case PassPhase::Structural: return "structural";
        case PassPhase::Fusion:     return "fusion";
        case PassPhase::Layout:     return "layout";
        case PassPhase::Scheduling: return "scheduling";
        case PassPhase::Legalize:   return "legalize";
        case PassPhase::MemoryPlan: return "memory_plan";
        case PassPhase::Custom:     return "custom";
    }
    return "custom";
}

PassPhase parse_pass_phase(std::string_view s) {
    if (s == "cleanup") return PassPhase::Cleanup;
    if (s == "algebraic") return PassPhase::Algebraic;
    if (s == "structural") return PassPhase::Structural;
    if (s == "fusion") return PassPhase::Fusion;
    if (s == "layout") return PassPhase::Layout;
    if (s == "scheduling") return PassPhase::Scheduling;
    if (s == "legalize") return PassPhase::Legalize;
    if (s == "memory_plan") return PassPhase::MemoryPlan;
    return PassPhase::Custom;
}

kiri::json::Value PassMeta::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "name", make_json_string(name));
    kiri::json::Value al;
    al.type = kiri::json::Value::Type::Array;
    for (const auto& a : aliases) al.arr_val.push_back(make_json_string(a));
    json_set(o, "aliases", std::move(al));
    json_set(o, "phase", make_json_string(std::string(pass_phase_name(phase))));
    json_set(o, "description", make_json_string(description));
    json_set(o, "is_module_pass", make_json_bool(is_module_pass));
    json_set(o, "min_opt_level", make_json_int(min_opt_level));
    return o;
}

kiri::json::Value PassExecutionRecord::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "name", make_json_string(name));
    json_set(o, "changed", make_json_bool(changed));
    json_set(o, "rolled_back", make_json_bool(rolled_back));
    json_set(o, "elapsed_ms", make_json_double(elapsed_ms));
    json_set(o, "ops_before", make_json_int(static_cast<int64_t>(ops_before)));
    json_set(o, "ops_after", make_json_int(static_cast<int64_t>(ops_after)));
    json_set(o, "latency_before_us", make_json_double(latency_before_us));
    json_set(o, "latency_after_us", make_json_double(latency_after_us));
    json_set(o, "arena_before_bytes", make_json_int(static_cast<int64_t>(arena_before_bytes)));
    json_set(o, "arena_after_bytes", make_json_int(static_cast<int64_t>(arena_after_bytes)));
    return o;
}

namespace {

kiri::json::Value cost_to_json(const GraphCost& c) {
    kiri::json::Value o = make_json_object();
    json_set(o, "latency_us", make_json_double(c.total_latency_us));
    json_set(o, "weight_bytes", make_json_int(static_cast<int64_t>(c.total_weight_bytes)));
    json_set(o, "flops", make_json_double(c.total_flops));
    json_set(o, "arena_bytes", make_json_int(static_cast<int64_t>(c.arena_bytes)));
    json_set(o, "op_count", make_json_int(static_cast<int64_t>(c.op_count)));
    return o;
}

GraphCost total_module_cost(const IRModule& mod, const TargetTransformInfo& tti, const WorkloadSpec& wl) {
    GraphCost total;
    const WeightStore* w = mod.weights ? &(*mod.weights) : nullptr;
    for (const auto& fn : mod.functions) {
        GraphCost c = tti.estimate_function_cost(fn, w, wl);
        total.total_latency_us += c.total_latency_us;
        total.total_weight_bytes += c.total_weight_bytes;
        total.total_flops += c.total_flops;
        total.arena_bytes = std::max(total.arena_bytes, c.arena_bytes);
        total.op_count += c.op_count;
    }
    return total;
}

std::string options_to_json(const std::map<std::string, std::string>& opts) {
    kiri::json::Value o = make_json_object();
    for (const auto& [k, v] : opts) json_set(o, k, make_json_string(v));
    return json_stringify(o, false);
}

class ExternalFunctionPass final : public FunctionPass {
public:
    ExternalFunctionPass(std::string name, ExternalPassCallback cb, void* ud, ExternalBufferFreeFn free_fn)
        : name_(std::move(name)), cb_(cb), ud_(ud), free_fn_(free_fn) {}

    std::string_view name() const override { return name_; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!cb_) return std::unexpected("external pass '" + name_ + "' has null callback");
        std::string in_json = json_stringify(fn.to_json_value(), false);
        std::string opts_json = options_to_json(ctx.options);
        char* out_json = nullptr;
        size_t out_len = 0;
        char* out_err = nullptr;
        int rc = cb_(in_json.data(), in_json.size(), opts_json.c_str(), &out_json, &out_len, &out_err, ud_);
        auto free_buf = [&](void* p) {
            if (!p) return;
            if (free_fn_) free_fn_(p);
            else std::free(p);
        };
        if (rc != 0) {
            std::string err = out_err ? std::string(out_err) : ("external pass returned code " + std::to_string(rc));
            free_buf(out_json);
            free_buf(out_err);
            return std::unexpected(err);
        }
        if (out_err) free_buf(out_err);
        if (!out_json || out_len == 0) {
            free_buf(out_json);
            return PreservedAnalyses::all();
        }
        std::string_view view(out_json, out_len);
        bool unchanged = (view == in_json);
        kiri::json::Value doc;
        kiri::Str perr;
        if (!kiri::json::parse(view, doc, perr)) {
            free_buf(out_json);
            return std::unexpected("external pass '" + name_ + "' returned invalid JSON: " + perr);
        }
        free_buf(out_json);
        if (unchanged) return PreservedAnalyses::all();

        auto parsed = IRFunction::from_json_value(doc, fn.name);
        if (!parsed) return std::unexpected("external pass '" + name_ + "' returned invalid IR: " + parsed.error());
        fn = std::move(*parsed);
        return PreservedAnalyses::none();
    }

private:
    std::string name_;
    ExternalPassCallback cb_;
    void* ud_;
    ExternalBufferFreeFn free_fn_;
};

class ExternalModulePass final : public ModulePass {
public:
    ExternalModulePass(std::string name, ExternalPassCallback cb, void* ud, ExternalBufferFreeFn free_fn)
        : name_(std::move(name)), cb_(cb), ud_(ud), free_fn_(free_fn) {}

    std::string_view name() const override { return name_; }

    std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) override {
        if (!cb_) return std::unexpected("external module pass '" + name_ + "' has null callback");
        std::string in_json = mod.to_json(false);
        std::string opts_json = options_to_json(ctx.options);
        char* out_json = nullptr;
        size_t out_len = 0;
        char* out_err = nullptr;
        int rc = cb_(in_json.data(), in_json.size(), opts_json.c_str(), &out_json, &out_len, &out_err, ud_);
        auto free_buf = [&](void* p) {
            if (!p) return;
            if (free_fn_) free_fn_(p);
            else std::free(p);
        };
        if (rc != 0) {
            std::string err = out_err ? std::string(out_err) : ("external pass returned code " + std::to_string(rc));
            free_buf(out_json);
            free_buf(out_err);
            return std::unexpected(err);
        }
        if (out_err) free_buf(out_err);
        if (!out_json || out_len == 0) {
            free_buf(out_json);
            return PreservedAnalyses::all();
        }
        std::string_view view(out_json, out_len);
        bool unchanged = (view == in_json);
        auto parsed = IRModule::from_json(view);
        free_buf(out_json);
        if (!parsed) return std::unexpected("external pass '" + name_ + "' invalid module IR: " + parsed.error());
        if (unchanged) return PreservedAnalyses::all();
        parsed->weights = std::move(mod.weights);
        mod = std::move(*parsed);
        return PreservedAnalyses::none();
    }

private:
    std::string name_;
    ExternalPassCallback cb_;
    void* ud_;
    ExternalBufferFreeFn free_fn_;
};

std::expected<PreservedAnalyses, std::string> execute_step(
    const PipelineStep& step,
    IRModule& mod,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    const OpRegistry& op_reg,
    std::vector<AnalysisManager>& fn_ams,
    CompileReport& report,
    bool verify_each
) {
    WeightStore* w = mod.weights ? &(*mod.weights) : nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };

    switch (step.kind) {
        case PipelineStep::Kind::Conditional: {
            if (step.predicate && !step.predicate(tti.spec(), wl)) {
                return PreservedAnalyses::all();
            }
            if (!step.children.empty()) {
                return execute_step(step.children.front(), mod, tti, wl, op_reg, fn_ams, report, verify_each);
            }
            return PreservedAnalyses::all();
        }

        case PipelineStep::Kind::CostGuarded: {
            if (step.children.empty()) return PreservedAnalyses::all();
            const PipelineStep& inner = step.children.front();
            if (inner.kind == PipelineStep::Kind::Module) {
                IRModule backup = mod;
                GraphCost before = total_module_cost(mod, tti, wl);
                auto pa = execute_step(inner, mod, tti, wl, op_reg, fn_ams, report, verify_each);
                if (!pa) return std::unexpected(pa.error());
                GraphCost after = total_module_cost(mod, tti, wl);
                auto ver = verify_module(mod, nullptr, &op_reg);
                if (!ver || !tti.is_profitable(before, after, wl, step.min_gain)) {
                    mod = std::move(backup);
                    for (auto& am : fn_ams) am.clear();
                    if (!report.passes.empty()) report.passes.back().rolled_back = true;
                    report.remarks.push_back(PassRemark{
                        RemarkKind::RolledBack, inner.label, "<module>", INVALID_ID, "",
                        !ver ? "verification failed" : "cost regression detected by target TTI",
                        after.total_latency_us - before.total_latency_us,
                        static_cast<int64_t>(after.total_weight_bytes) - static_cast<int64_t>(before.total_weight_bytes),
                    });
                    return PreservedAnalyses::all();
                }
                return pa;
            }

            PreservedAnalyses overall = PreservedAnalyses::all();
            for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
                IRFunction backup = mod.functions[fi];
                GraphCost before = tti.estimate_function_cost(mod.functions[fi], w, wl);
                auto t0 = now();
                PassContext ctx{w, tti, wl, op_reg, fn_ams[fi], report.remarks, inner.options, verify_each, mod.pgo.get()};
                std::expected<PreservedAnalyses, std::string> pa = PreservedAnalyses::all();
                if (inner.kind == PipelineStep::Kind::Function && inner.fn_pass) {
                    pa = inner.fn_pass->run(mod.functions[fi], ctx);
                } else {
                    IRModule tmp;
                    tmp.functions.push_back(mod.functions[fi]);
                    if (mod.weights) tmp.weights = *mod.weights;
                    tmp.pgo = mod.pgo;
                    std::vector<AnalysisManager> tmp_am(1);
                    pa = execute_step(inner, tmp, tti, wl, op_reg, tmp_am, report, verify_each);
                    if (pa) {
                        mod.functions[fi] = std::move(tmp.functions[0]);
                        if (mod.weights && tmp.weights) mod.weights = std::move(tmp.weights);
                        w = mod.weights ? &(*mod.weights) : nullptr;
                    }
                }
                double ms = std::chrono::duration<double, std::milli>(now() - t0).count();
                if (!pa) return std::unexpected(pa.error());
                GraphCost after = tti.estimate_function_cost(mod.functions[fi], w, wl);
                auto ver = verify_function(mod.functions[fi], w, nullptr, &op_reg);
                bool changed = !pa->are_all_preserved();
                bool rolled_back = false;
                if (changed && (!ver || !tti.is_profitable(before, after, wl, step.min_gain))) {
                    mod.functions[fi] = std::move(backup);
                    fn_ams[fi].clear();
                    after = before;
                    changed = false;
                    rolled_back = true;
                    report.remarks.push_back(PassRemark{
                        RemarkKind::RolledBack, inner.label, mod.functions[fi].name, INVALID_ID, "",
                        !ver ? "verification failed" : "cost regression rolled back",
                        after.total_latency_us - before.total_latency_us, 0,
                    });
                } else if (changed) {
                    fn_ams[fi].invalidate(*pa);
                    overall.intersect(*pa);
                }
                report.passes.push_back(PassExecutionRecord{
                    "guarded(" + inner.label + ")", changed, rolled_back, ms,
                    before.op_count, after.op_count,
                    before.total_latency_us, after.total_latency_us,
                    before.arena_bytes, after.arena_bytes,
                });
            }
            return overall;
        }

        case PipelineStep::Kind::Fixpoint: {
            PreservedAnalyses overall = PreservedAnalyses::all();
            int iters = std::max(1, step.max_iters);
            for (int it = 0; it < iters; ++it) {
                bool any_changed = false;
                for (const auto& child : step.children) {
                    auto pa = execute_step(child, mod, tti, wl, op_reg, fn_ams, report, verify_each);
                    if (!pa) return std::unexpected(pa.error());
                    if (!pa->are_all_preserved()) {
                        any_changed = true;
                        overall.intersect(*pa);
                    }
                }
                if (!any_changed) break;
            }
            return overall;
        }

        case PipelineStep::Kind::Module: {
            if (!step.mod_pass) return std::unexpected("null module pass '" + step.label + "'");
            GraphCost before = total_module_cost(mod, tti, wl);
            AnalysisManager dummy_am;
            PassContext ctx{w, tti, wl, op_reg, dummy_am, report.remarks, step.options, verify_each, mod.pgo.get()};
            auto t0 = now();
            auto pa = step.mod_pass->run(mod, ctx);
            double ms = std::chrono::duration<double, std::milli>(now() - t0).count();
            if (!pa) return std::unexpected("pass '" + step.label + "' failed: " + pa.error());
            for (auto& am : fn_ams) am.invalidate(*pa);
            w = mod.weights ? &(*mod.weights) : nullptr;
            GraphCost after = total_module_cost(mod, tti, wl);
            report.passes.push_back(PassExecutionRecord{
                step.label, !pa->are_all_preserved(), false, ms,
                before.op_count, after.op_count,
                before.total_latency_us, after.total_latency_us,
                before.arena_bytes, after.arena_bytes,
            });
            if (verify_each) {
                auto ver = verify_module(mod, nullptr, &op_reg);
                if (!ver) return std::unexpected("verifier failed after pass '" + step.label + "':\n" + format_diagnostics(ver.error()));
            }
            return pa;
        }

        case PipelineStep::Kind::Function: {
            if (!step.fn_pass) return std::unexpected("null function pass '" + step.label + "'");
            PreservedAnalyses overall = PreservedAnalyses::all();
            for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
                IRFunction& fn = mod.functions[fi];
                GraphCost before = tti.estimate_function_cost(fn, w, wl);
                PassContext ctx{w, tti, wl, op_reg, fn_ams[fi], report.remarks, step.options, verify_each, mod.pgo.get()};
                auto t0 = now();
                auto pa = step.fn_pass->run(fn, ctx);
                double ms = std::chrono::duration<double, std::milli>(now() - t0).count();
                if (!pa) return std::unexpected("pass '" + step.label + "' failed on '" + fn.name + "': " + pa.error());
                fn_ams[fi].invalidate(*pa);
                overall.intersect(*pa);
                GraphCost after = tti.estimate_function_cost(fn, w, wl);
                report.passes.push_back(PassExecutionRecord{
                    step.label, !pa->are_all_preserved(), false, ms,
                    before.op_count, after.op_count,
                    before.total_latency_us, after.total_latency_us,
                    before.arena_bytes, after.arena_bytes,
                });
                if (verify_each) {
                    auto ver = verify_function(fn, w, nullptr, &op_reg);
                    if (!ver) {
                        return std::unexpected("verifier failed after pass '" + step.label + "' on '" +
                                               fn.name + "':\n" + format_diagnostics(ver.error()));
                    }
                }
            }
            return overall;
        }
    }
    return PreservedAnalyses::all();
}

} // namespace

kiri::json::Value CompileReport::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "target", make_json_string(target_name));
    json_set(o, "pipeline", make_json_string(pipeline_str));
    json_set(o, "batch_tokens", make_json_int(batch_tokens));
    json_set(o, "objective", make_json_string(objective));
    json_set(o, "before", cost_to_json(before_cost));
    json_set(o, "after", cost_to_json(after_cost));
    double speedup = (after_cost.total_latency_us > 0.0)
        ? (before_cost.total_latency_us / after_cost.total_latency_us)
        : 1.0;
    json_set(o, "estimated_speedup", make_json_double(speedup));
    json_set(o, "analysis_hits", make_json_int(static_cast<int64_t>(analysis_hits)));
    json_set(o, "analysis_misses", make_json_int(static_cast<int64_t>(analysis_misses)));
    json_set(o, "verified", make_json_bool(verified));

    kiri::json::Value ps;
    ps.type = kiri::json::Value::Type::Array;
    for (const auto& p : passes) ps.arr_val.push_back(p.to_json_value());
    json_set(o, "passes", std::move(ps));

    kiri::json::Value rs;
    rs.type = kiri::json::Value::Type::Array;
    for (const auto& r : remarks) rs.arr_val.push_back(r.to_json_value());
    json_set(o, "remarks", std::move(rs));
    return o;
}

void PassPipeline::add_function_pass(std::shared_ptr<FunctionPass> p, std::map<std::string, std::string> opts) {
    PipelineStep st;
    st.kind = PipelineStep::Kind::Function;
    st.label = std::string(p->name());
    st.options = std::move(opts);
    st.fn_pass = std::move(p);
    steps.push_back(std::move(st));
}

void PassPipeline::add_module_pass(std::shared_ptr<ModulePass> p, std::map<std::string, std::string> opts) {
    PipelineStep st;
    st.kind = PipelineStep::Kind::Module;
    st.label = std::string(p->name());
    st.options = std::move(opts);
    st.mod_pass = std::move(p);
    steps.push_back(std::move(st));
}

void PassPipeline::add_fixpoint(std::vector<PipelineStep> inner, int max_iters, std::string label) {
    PipelineStep st;
    st.kind = PipelineStep::Kind::Fixpoint;
    st.label = std::move(label);
    st.max_iters = max_iters;
    st.children = std::move(inner);
    steps.push_back(std::move(st));
}

void PassPipeline::add_cost_guarded(PipelineStep inner, double min_gain) {
    PipelineStep st;
    st.kind = PipelineStep::Kind::CostGuarded;
    st.label = "guarded(" + inner.label + ")";
    st.min_gain = min_gain;
    st.children.push_back(std::move(inner));
    steps.push_back(std::move(st));
}

void PassPipeline::add_conditional(
    PipelineStep inner,
    std::function<bool(const TargetSpec&, const WorkloadSpec&)> pred
) {
    PipelineStep st;
    st.kind = PipelineStep::Kind::Conditional;
    st.label = "if(" + inner.label + ")";
    st.predicate = std::move(pred);
    st.children.push_back(std::move(inner));
    steps.push_back(std::move(st));
}

std::expected<CompileReport, std::string> PassPipeline::run(
    IRModule& mod,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    bool verify_each,
    const OpRegistry& op_reg
) const {
    CompileReport report;
    report.target_name = tti.spec().name;
    report.pipeline_str = source_dsl;
    report.batch_tokens = wl.batch_tokens;
    report.objective = std::string(objective_name(wl.objective));
    report.before_cost = total_module_cost(mod, tti, wl);

    std::vector<AnalysisManager> fn_ams(mod.functions.size());
    for (const auto& step : steps) {
        auto pa = execute_step(step, mod, tti, wl, op_reg, fn_ams, report, verify_each);
        if (!pa) return std::unexpected(pa.error());
    }

    for (const auto& am : fn_ams) {
        report.analysis_hits += am.hits();
        report.analysis_misses += am.misses();
    }

    auto final_ver = verify_module(mod, &tti, &op_reg);
    if (!final_ver) {
        report.verified = false;
        return std::unexpected("final IR verification failed:\n" + format_diagnostics(final_ver.error()));
    }
    report.verified = true;
    report.after_cost = total_module_cost(mod, tti, wl);
    return report;
}

// =========================================================================
// PassRegistry & Pipeline DSL Parser
// =========================================================================

void PassRegistry::register_factory(PassMeta meta, PassFactory factory) {
    std::string key = meta.name;
    for (const auto& al : meta.aliases) alias_to_name_[al] = key;
    entries_[key] = Entry{std::move(meta), std::move(factory)};
}

std::expected<void, std::string> PassRegistry::register_external_pass(
    PassMeta meta,
    ExternalPassCallback cb,
    void* user_data,
    ExternalBufferFreeFn free_fn
) {
    if (meta.name.empty()) return std::unexpected("external pass name must be non-empty");
    if (!cb) return std::unexpected("external pass callback must be non-null");
    std::string pname = meta.name;
    if (meta.is_module_pass) {
        register_factory(std::move(meta), [pname, cb, user_data, free_fn](const std::map<std::string, std::string>& opts) -> std::expected<PipelineStep, std::string> {
            PipelineStep st;
            st.kind = PipelineStep::Kind::Module;
            st.label = pname;
            st.options = opts;
            st.mod_pass = std::make_shared<ExternalModulePass>(pname, cb, user_data, free_fn);
            return st;
        });
    } else {
        register_factory(std::move(meta), [pname, cb, user_data, free_fn](const std::map<std::string, std::string>& opts) -> std::expected<PipelineStep, std::string> {
            PipelineStep st;
            st.kind = PipelineStep::Kind::Function;
            st.label = pname;
            st.options = opts;
            st.fn_pass = std::make_shared<ExternalFunctionPass>(pname, cb, user_data, free_fn);
            return st;
        });
    }
    return {};
}

const PassMeta* PassRegistry::find_meta(std::string_view name_or_alias) const {
    std::string key(name_or_alias);
    if (auto it = entries_.find(key); it != entries_.end()) return &it->second.meta;
    if (auto ait = alias_to_name_.find(key); ait != alias_to_name_.end()) {
        if (auto it = entries_.find(ait->second); it != entries_.end()) return &it->second.meta;
    }
    return nullptr;
}

std::vector<PassMeta> PassRegistry::list_passes() const {
    std::vector<PassMeta> out;
    out.reserve(entries_.size());
    for (const auto& [_, e] : entries_) out.push_back(e.meta);
    return out;
}

kiri::json::Value PassRegistry::to_json_value() const {
    kiri::json::Value arr;
    arr.type = kiri::json::Value::Type::Array;
    for (const auto& [_, e] : entries_) arr.arr_val.push_back(e.meta.to_json_value());
    return arr;
}

std::expected<PipelineStep, std::string> PassRegistry::create_step(
    std::string_view name_or_alias,
    const std::map<std::string, std::string>& opts
) const {
    std::string key(name_or_alias);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        if (auto ait = alias_to_name_.find(key); ait != alias_to_name_.end()) {
            it = entries_.find(ait->second);
        }
    }
    if (it == entries_.end()) return std::unexpected("unknown pass: '" + key + "'");
    return it->second.factory(opts);
}

std::expected<std::string, std::string> PassRegistry::expand_preset(std::string_view level) const {
    std::string lv(level);
    if (lv.starts_with("default<") && lv.ends_with(">")) {
        lv = lv.substr(8, lv.size() - 9);
    }
    if (lv == "O0" || lv == "0") {
        return "arena-plan";
    }
    if (lv == "O1" || lv == "1") {
        return "fixpoint<max_iters=4>(dce,identity-elim,cse,algebraic-simplify),arena-plan";
    }
    if (lv == "O2" || lv == "2") {
        return "fixpoint<max_iters=6>(dce,identity-elim,cse,algebraic-simplify),"
               "conv-bn-fold,linear-scale-fold,fuse-norm-linear,linear-fusion,"
               "shared-fwht,fuse-linear-act,dce,target-legalize,arena-plan";
    }
    if (lv == "O3" || lv == "3") {
        return "fixpoint<max_iters=8>(dce,identity-elim,cse,algebraic-simplify),"
               "conv-bn-fold,linear-scale-fold,fuse-norm-linear,"
               "egraph-opt<epilogue_fuse=0>,"
               "guarded(linear-fusion),guarded(horizontal-linear-fuse),"
               "shared-fwht,egraph-opt,fuse-linear-act,"
               "demanded-elements,fuse-elementwise,"
               "fixpoint<max_iters=4>(dce,identity-elim,cse),"
               "schedule-min-arena,schedule-locality,weight-dedup,target-legalize,arena-plan";
    }
    if (lv == "Os" || lv == "Oz") {
        return "fixpoint<max_iters=6>(dce,identity-elim,cse,algebraic-simplify),"
               "conv-bn-fold,linear-scale-fold,fuse-norm-linear,"
               "egraph-opt<epilogue_fuse=0>,linear-fusion,"
               "shared-fwht,egraph-opt,fuse-linear-act,demanded-elements,fuse-elementwise,dce,"
               "schedule-min-arena,weight-dedup,target-legalize,arena-plan";
    }
    return std::unexpected("unknown preset: '" + std::string(level) + "'");
}

namespace {

class PipelineParser {
public:
    PipelineParser(const PassRegistry& reg, std::string_view src) : reg_(reg), src_(src) {}

    std::expected<std::vector<PipelineStep>, std::string> parse_list(bool expect_rparen) {
        std::vector<PipelineStep> out;
        skip_ws();
        if (expect_rparen && pos_ < src_.size() && src_[pos_] == ')') {
            ++pos_;
            return out;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            auto step = parse_item();
            if (!step) return std::unexpected(step.error());
            out.push_back(std::move(*step));
            skip_ws();
            if (pos_ >= src_.size()) break;
            if (src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (expect_rparen && src_[pos_] == ')') {
                ++pos_;
                return out;
            }
            return std::unexpected(std::string("unexpected char '") + src_[pos_] + "' in pipeline DSL");
        }
        if (expect_rparen) return std::unexpected("unterminated '(' in pipeline DSL");
        return out;
    }

private:
    void skip_ws() {
        while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) ++pos_;
    }

    std::string parse_ident() {
        size_t start = pos_;
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') ++pos_;
            else break;
        }
        return std::string(src_.substr(start, pos_ - start));
    }

    std::expected<std::map<std::string, std::string>, std::string> parse_angle_opts() {
        std::map<std::string, std::string> opts;
        if (pos_ >= src_.size() || src_[pos_] != '<') return opts;
        ++pos_; // '<'
        size_t start = pos_;
        while (pos_ < src_.size() && src_[pos_] != '>') ++pos_;
        if (pos_ >= src_.size()) return std::unexpected("unterminated '<' in pipeline DSL");
        std::string_view inner = src_.substr(start, pos_ - start);
        ++pos_; // '>'

        // Allow bare preset name like default<O3>
        if (!inner.empty() && inner.find('=') == std::string_view::npos) {
            opts["__value__"] = std::string(inner);
            return opts;
        }

        size_t cur = 0;
        while (cur < inner.size()) {
            size_t sep = inner.find(';', cur);
            if (sep == std::string_view::npos) sep = inner.size();
            std::string_view pair = inner.substr(cur, sep - cur);
            size_t eq = pair.find('=');
            if (eq != std::string_view::npos) {
                std::string k(pair.substr(0, eq));
                std::string v(pair.substr(eq + 1));
                opts[k] = v;
            }
            cur = sep + 1;
        }
        return opts;
    }

    std::expected<PipelineStep, std::string> parse_item() {
        skip_ws();
        std::string name = parse_ident();
        if (name.empty()) return std::unexpected("expected pass name in pipeline DSL");
        auto opts = parse_angle_opts();
        if (!opts) return std::unexpected(opts.error());
        skip_ws();

        if (name == "default" && opts->contains("__value__")) {
            auto expanded = reg_.expand_preset(opts->at("__value__"));
            if (!expanded) return std::unexpected(expanded.error());
            auto inner_pipe = reg_.parse_pipeline(*expanded);
            if (!inner_pipe) return std::unexpected(inner_pipe.error());
            PipelineStep grp;
            grp.kind = PipelineStep::Kind::Fixpoint;
            grp.label = "default<" + opts->at("__value__") + ">";
            grp.max_iters = 1;
            grp.children = std::move(inner_pipe->steps);
            return grp;
        }

        if (pos_ < src_.size() && src_[pos_] == '(') {
            ++pos_; // '('
            auto children = parse_list(true);
            if (!children) return std::unexpected(children.error());

            if (name == "fixpoint") {
                int max_iters = 8;
                if (auto it = opts->find("max_iters"); it != opts->end()) {
                    try { max_iters = std::max(1, std::stoi(it->second)); } catch (...) {}
                }
                PipelineStep st;
                st.kind = PipelineStep::Kind::Fixpoint;
                st.label = "fixpoint";
                st.max_iters = max_iters;
                st.children = std::move(*children);
                return st;
            }
            if (name == "guarded") {
                if (children->size() != 1) {
                    return std::unexpected("guarded(...) expects exactly 1 inner pass");
                }
                double min_gain = 0.0;
                if (auto it = opts->find("min_gain"); it != opts->end()) {
                    try { min_gain = std::stod(it->second); } catch (...) {}
                }
                PipelineStep st;
                st.kind = PipelineStep::Kind::CostGuarded;
                st.label = "guarded(" + children->front().label + ")";
                st.min_gain = min_gain;
                st.children = std::move(*children);
                return st;
            }
            return std::unexpected("unknown combinator '" + name + "(...)'");
        }

        if (name == "O0" || name == "O1" || name == "O2" || name == "O3" || name == "Os" || name == "Oz") {
            auto inner_pipe = reg_.parse_pipeline(name);
            if (!inner_pipe) return std::unexpected(inner_pipe.error());
            PipelineStep grp;
            grp.kind = PipelineStep::Kind::Fixpoint;
            grp.label = name;
            grp.max_iters = 1;
            grp.children = std::move(inner_pipe->steps);
            return grp;
        }

        return reg_.create_step(name, *opts);
    }

    const PassRegistry& reg_;
    std::string_view src_;
    size_t pos_ = 0;
};

} // namespace

std::expected<PassPipeline, std::string> PassRegistry::parse_pipeline(std::string_view dsl) const {
    std::string expanded_buf;
    std::string_view target = dsl;
    if (dsl == "O0" || dsl == "O1" || dsl == "O2" || dsl == "O3" || dsl == "Os" || dsl == "Oz") {
        auto ex = expand_preset(dsl);
        if (!ex) return std::unexpected(ex.error());
        expanded_buf = std::move(*ex);
        target = expanded_buf;
    }

    PipelineParser parser(*this, target);
    auto steps = parser.parse_list(false);
    if (!steps) return std::unexpected(steps.error());
    PassPipeline pipe;
    pipe.steps = std::move(*steps);
    pipe.source_dsl = std::string(dsl);
    return pipe;
}

PassRegistry& PassRegistry::global() {
    static PassRegistry instance;
    return instance;
}

// =========================================================================
// Auto-Bisect (`opt-bisect`)
// =========================================================================

BisectResult bisect_pipeline(
    const IRModule& initial,
    const PassPipeline& pipeline,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    const std::function<bool(const IRModule&)>& is_good,
    const OpRegistry& op_reg
) {
    BisectResult res;
    res.last_good_module = initial;
    if (!is_good(initial)) {
        res.found = true;
        res.failing_step_index = 0;
        res.failing_pass_name = "<initial>";
        res.first_bad_module = initial;
        return res;
    }

    auto run_prefix = [&](size_t k) -> std::pair<bool, IRModule> {
        IRModule copy = initial;
        PassPipeline prefix;
        for (size_t i = 0; i < k && i < pipeline.steps.size(); ++i) {
            prefix.steps.push_back(pipeline.steps[i]);
        }
        auto rep = prefix.run(copy, tti, wl, false, op_reg);
        if (!rep) return {false, copy};
        return {is_good(copy), copy};
    };

    const size_t n = pipeline.steps.size();
    auto [full_ok, full_mod] = run_prefix(n);
    if (full_ok) {
        res.found = false;
        res.last_good_module = std::move(full_mod);
        return res;
    }

    size_t lo = 0;          // known good
    size_t hi = n;          // known bad
    IRModule bad_mod = std::move(full_mod);
    while (hi - lo > 1) {
        size_t mid = lo + (hi - lo) / 2;
        auto [ok, mod] = run_prefix(mid);
        if (ok) {
            lo = mid;
            res.last_good_module = std::move(mod);
        } else {
            hi = mid;
            bad_mod = std::move(mod);
        }
    }

    res.found = true;
    res.failing_step_index = static_cast<int>(lo);
    res.failing_pass_name = pipeline.steps[lo].label;
    res.first_bad_module = std::move(bad_mod);
    return res;
}

} // namespace kiri::compiler
