#include "kiri_orchestrator.hpp"

#include "kiri_verifier.hpp"
#include "passes/kiri_builtin_passes.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>

namespace kiri::compiler {

std::string_view pass_domain_name(PassDomain d) {
    switch (d) {
        case PassDomain::Model:  return "model";
        case PassDomain::Bridge: return "bridge";
        case PassDomain::Graph:  return "graph";
    }
    return "model";
}

PassDomain parse_pass_domain(std::string_view s) {
    if (s == "bridge") return PassDomain::Bridge;
    if (s == "graph") return PassDomain::Graph;
    return PassDomain::Model;
}

kiri::json::Value UnifiedPassSpec::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "name", make_json_string(name));
    kiri::json::Value al;
    al.type = kiri::json::Value::Type::Array;
    for (const auto& a : aliases) al.arr_val.push_back(make_json_string(a));
    json_set(o, "aliases", std::move(al));
    json_set(o, "domain", make_json_string(std::string(pass_domain_name(domain))));
    json_set(o, "phase", make_json_string(phase));
    json_set(o, "order", make_json_int(canonical_order));
    json_set(o, "is_lossy", make_json_bool(is_lossy));
    json_set(o, "is_module_pass", make_json_bool(is_module_pass));
    json_set(o, "description", make_json_string(description));

    kiri::json::Value req;
    req.type = kiri::json::Value::Type::Array;
    for (const auto& r : requires_analyses) req.arr_val.push_back(make_json_string(r));
    json_set(o, "requires_analyses", std::move(req));

    kiri::json::Value inv;
    inv.type = kiri::json::Value::Type::Array;
    for (const auto& iv : invalidates_analyses) inv.arr_val.push_back(make_json_string(iv));
    json_set(o, "invalidates_analyses", std::move(inv));
    return o;
}

kiri::json::Value UnifiedStepReport::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "name", make_json_string(name));
    json_set(o, "domain", make_json_string(std::string(pass_domain_name(domain))));
    json_set(o, "phase", make_json_string(phase));
    json_set(o, "order", make_json_int(canonical_order));
    json_set(o, "status", make_json_string(status));
    json_set(o, "changed", make_json_bool(changed));
    json_set(o, "rolled_back", make_json_bool(rolled_back));
    json_set(o, "elapsed_ms", make_json_double(elapsed_ms));

    auto str_arr = [](const std::vector<std::string>& v) {
        kiri::json::Value a;
        a.type = kiri::json::Value::Type::Array;
        for (const auto& s : v) a.arr_val.push_back(make_json_string(s));
        return a;
    };
    json_set(o, "computed_analyses", str_arr(computed_analyses));
    json_set(o, "cached_analyses", str_arr(cached_analyses));
    json_set(o, "invalidated_analyses", str_arr(invalidated_analyses));
    json_set(o, "metrics", metrics.is_object() ? metrics : make_json_object());
    return o;
}

kiri::json::Value VerticalPlanEntry::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "step_index", make_json_int(step_index));
    json_set(o, "name", make_json_string(name));
    json_set(o, "domain", make_json_string(std::string(pass_domain_name(domain))));
    json_set(o, "phase", make_json_string(phase));
    json_set(o, "order", make_json_int(canonical_order));
    json_set(o, "is_lossy", make_json_bool(is_lossy));
    auto str_arr = [](const std::vector<std::string>& v) {
        kiri::json::Value a;
        a.type = kiri::json::Value::Type::Array;
        for (const auto& s : v) a.arr_val.push_back(make_json_string(s));
        return a;
    };
    json_set(o, "will_compute_analyses", str_arr(will_compute_analyses));
    json_set(o, "will_reuse_analyses", str_arr(will_reuse_analyses));
    json_set(o, "invalidates_analyses", str_arr(invalidates_analyses));
    return o;
}

namespace {

kiri::json::Value graph_cost_json(const GraphCost& c) {
    kiri::json::Value o = make_json_object();
    json_set(o, "latency_us", make_json_double(c.total_latency_us));
    json_set(o, "weight_bytes", make_json_int(static_cast<int64_t>(c.total_weight_bytes)));
    json_set(o, "flops", make_json_double(c.total_flops));
    json_set(o, "arena_bytes", make_json_int(static_cast<int64_t>(c.arena_bytes)));
    json_set(o, "op_count", make_json_int(static_cast<int64_t>(c.op_count)));
    return o;
}

GraphCost sum_module_cost(const IRModule& mod, const TargetTransformInfo& tti, const WorkloadSpec& wl) {
    GraphCost tot;
    const WeightStore* w = mod.weights ? &(*mod.weights) : nullptr;
    for (const auto& fn : mod.functions) {
        GraphCost c = tti.estimate_function_cost(fn, w, wl);
        tot.total_latency_us += c.total_latency_us;
        tot.total_weight_bytes += c.total_weight_bytes;
        tot.total_flops += c.total_flops;
        tot.arena_bytes = std::max(tot.arena_bytes, c.arena_bytes);
        tot.op_count += c.op_count;
    }
    return tot;
}

std::string map_to_json(const std::map<std::string, std::string>& m) {
    kiri::json::Value o = make_json_object();
    for (const auto& [k, v] : m) json_set(o, k, make_json_string(v));
    return json_stringify(o, false);
}

bool is_preset_token(std::string_view s) {
    return s == "O0" || s == "O1" || s == "O2" || s == "O3" || s == "Os" || s == "Oz";
}

} // namespace

kiri::json::Value UnifiedRunReport::to_json_value() const {
    kiri::json::Value o = make_json_object();
    json_set(o, "target", make_json_string(target_name));
    json_set(o, "pipeline", make_json_string(pipeline_str));
    json_set(o, "batch_tokens", make_json_int(batch_tokens));
    json_set(o, "objective", make_json_string(objective));
    json_set(o, "analysis_hits", make_json_int(static_cast<int64_t>(analysis_hits)));
    json_set(o, "analysis_misses", make_json_int(static_cast<int64_t>(analysis_misses)));
    json_set(o, "verified", make_json_bool(verified));
    if (graph_before_cost) json_set(o, "before", graph_cost_json(*graph_before_cost));
    if (graph_after_cost) json_set(o, "after", graph_cost_json(*graph_after_cost));
    if (graph_before_cost && graph_after_cost && graph_after_cost->total_latency_us > 0.0) {
        json_set(o, "estimated_speedup",
                 make_json_double(graph_before_cost->total_latency_us / graph_after_cost->total_latency_us));
    }

    kiri::json::Value st_arr;
    st_arr.type = kiri::json::Value::Type::Array;
    for (const auto& s : steps) st_arr.arr_val.push_back(s.to_json_value());
    json_set(o, "steps", std::move(st_arr));

    kiri::json::Value r_arr;
    r_arr.type = kiri::json::Value::Type::Array;
    for (const auto& r : remarks) r_arr.arr_val.push_back(r.to_json_value());
    json_set(o, "remarks", std::move(r_arr));
    return o;
}

// =========================================================================
// UnifiedAnalysisTracker
// =========================================================================

void UnifiedAnalysisTracker::register_provider(
    std::string name, AnalysisComputeFn fn, void* ud, ExternalBufferFreeFn free_fn
) {
    providers_[std::move(name)] = Provider{fn, ud, free_fn};
}

bool UnifiedAnalysisTracker::has_provider(std::string_view name) const {
    return providers_.contains(std::string(name));
}

bool UnifiedAnalysisTracker::is_valid(std::string_view name) const {
    return valid_.contains(std::string(name));
}

std::expected<bool, std::string> UnifiedAnalysisTracker::ensure(
    std::string_view name, const std::string& req_json
) {
    std::string key(name);
    if (valid_.contains(key)) {
        ++hits_;
        return false; // cache hit (did not recompute)
    }
    auto it = providers_.find(key);
    if (it == providers_.end() || !it->second.fn) {
        return std::unexpected("no provider registered for analysis '" + key + "'");
    }
    ++misses_;
    char* out_err = nullptr;
    int rc = it->second.fn(key.c_str(), req_json.c_str(), &out_err, it->second.user_data);
    if (rc != 0) {
        std::string msg = out_err ? std::string(out_err) : ("analysis '" + key + "' failed with code " + std::to_string(rc));
        if (out_err) {
            if (it->second.free_fn) it->second.free_fn(out_err);
            else std::free(out_err);
        }
        return std::unexpected(msg);
    }
    if (out_err) {
        if (it->second.free_fn) it->second.free_fn(out_err);
        else std::free(out_err);
    }
    valid_.insert(std::move(key));
    return true; // recomputed
}

void UnifiedAnalysisTracker::invalidate(const std::vector<std::string>& names) {
    for (const auto& n : names) {
        if (n == "*" || n == "all") {
            valid_.clear();
            return;
        }
        valid_.erase(n);
    }
}

void UnifiedAnalysisTracker::invalidate_all() { valid_.clear(); }

void UnifiedAnalysisTracker::reset_stats() {
    hits_ = 0;
    misses_ = 0;
}

std::vector<std::string> UnifiedAnalysisTracker::list_providers() const {
    std::vector<std::string> out;
    for (const auto& [k, _] : providers_) out.push_back(k);
    return out;
}

// =========================================================================
// UnifiedOrchestrator
// =========================================================================

UnifiedOrchestrator::UnifiedOrchestrator()
    : op_reg(OpRegistry::make_default()),
      target_reg(TargetRegistry::global()) {
    register_builtin_passes(graph_pass_reg, pat_reg);

    // Declare canonical Model + Bridge pass catalog so C++23 is the Single Source of Truth
    // for discovery (`kiri passes`, `kiri-opt --list-passes`), canonical ordering, and
    // dependency metadata. Live Python executors bind onto these entries at runtime.
    auto declare_stub = [&](UnifiedPassSpec spec) {
        std::string key = spec.name;
        for (const auto& al : spec.aliases) model_alias_to_name_[al] = key;
        model_passes_[key] = ModelPassEntry{std::move(spec), nullptr, nullptr, nullptr};
    };
    declare_stub({
        .name = "constant_folding", .aliases = {"const_fold", "const_folding"},
        .domain = PassDomain::Model, .phase = "graph_cleanup", .canonical_order = 1,
        .is_lossy = false, .is_module_pass = false,
        .description = "Fold dead / near-constant neurons directly into downstream bias (exact)",
        .requires_analyses = {"raw_sites", "pgo_neurons"}, .invalidates_analyses = {"pgo_neurons"},
    });
    declare_stub({
        .name = "trajectory_cse", .aliases = {"cse_merge"},
        .domain = PassDomain::Model, .phase = "graph_cleanup", .canonical_order = 2,
        .is_lossy = true, .is_module_pass = false,
        .description = "Merge high-cosine correlated neuron twins with held-out safety gate",
        .requires_analyses = {"raw_sites", "pgo_neurons_hh"}, .invalidates_analyses = {"pgo_neurons", "pgo_neurons_hh"},
    });
    declare_stub({
        .name = "depth_pruning", .aliases = {"depth"},
        .domain = PassDomain::Model, .phase = "structure", .canonical_order = 3,
        .is_lossy = true, .is_module_pass = false,
        .description = "Drop redundant residual blocks via ResidualBypassBlock",
        .requires_analyses = {}, .invalidates_analyses = {"*"},
    });
    declare_stub({
        .name = "subblock_pruning", .aliases = {"subblock", "sub_block"},
        .domain = PassDomain::Model, .phase = "structure", .canonical_order = 4,
        .is_lossy = true, .is_module_pass = false,
        .description = "Drop redundant sub-blocks via SubBlockBypass",
        .requires_analyses = {}, .invalidates_analyses = {"*"},
    });
    declare_stub({
        .name = "affine_bypass", .aliases = {"affine_strength_reduction", "affine_sr"},
        .domain = PassDomain::Model, .phase = "structure", .canonical_order = 5,
        .is_lossy = true, .is_module_pass = false,
        .description = "Collective Affine Strength Reduction / FFN Linearization",
        .requires_analyses = {"pgo_linear_grams"},
        .invalidates_analyses = {"raw_sites", "adapted_sites", "pgo_neurons", "pgo_neurons_hh"},
    });
    declare_stub({
        .name = "shared_basis", .aliases = {"cross_layer_basis", "cross_layer_shared_basis", "cross_layer"},
        .domain = PassDomain::Model, .phase = "structure", .canonical_order = 6,
        .is_lossy = true, .is_module_pass = false,
        .description = "Cross-Layer Shared Subspace Factorization",
        .requires_analyses = {"pgo_linear_grams"}, .invalidates_analyses = {"raw_sites", "adapted_sites"},
    });
    declare_stub({
        .name = "circuit_carving", .aliases = {"carving", "carve", "width_carving"},
        .domain = PassDomain::Model, .phase = "structure", .canonical_order = 7,
        .is_lossy = true, .is_module_pass = false,
        .description = "Zero-SGD Width/Rank Carving (Schur-RD + Streaming SCC)",
        .requires_analyses = {"raw_sites"},
        .invalidates_analyses = {"adapted_sites", "pgo_neurons", "pgo_neurons_hh", "pgo_linear_grams"},
    });
    declare_stub({
        .name = "quantization", .aliases = {"quant"},
        .domain = PassDomain::Model, .phase = "quantize", .canonical_order = 8,
        .is_lossy = true, .is_module_pass = false,
        .description = "KIRI-Seed E8 / W4 / W8 + OBQ + FWHT + LRQ + ECVQ",
        .requires_analyses = {"raw_sites"}, .invalidates_analyses = {"adapted_sites", "pgo_linear_grams"},
    });
    declare_stub({
        .name = "aux_quantization", .aliases = {"aux", "aux_quant"},
        .domain = PassDomain::Model, .phase = "quantize", .canonical_order = 9,
        .is_lossy = true, .is_module_pass = false,
        .description = "Auxiliary dark-matter module quantization matched by glob",
        .requires_analyses = {}, .invalidates_analyses = {"adapted_sites"},
    });
    declare_stub({
        .name = "frozen_code_polish", .aliases = {"polish", "qat_polish"},
        .domain = PassDomain::Model, .phase = "refine", .canonical_order = 10,
        .is_lossy = false, .is_module_pass = false,
        .description = "Magnitude-normalized Frozen-Code QAT-STE distillation polish",
        .requires_analyses = {}, .invalidates_analyses = {"adapted_sites"},
    });
    declare_stub({
        .name = "licm_peephole", .aliases = {"licm", "peephole"},
        .domain = PassDomain::Model, .phase = "lowering", .canonical_order = 11,
        .is_lossy = false, .is_module_pass = false,
        .description = "0.000%-error RelPos LICM & algebraic peephole fusion",
        .requires_analyses = {}, .invalidates_analyses = {},
    });
    declare_stub({
        .name = "fp16_pack", .aliases = {"fp16", "cast_fp16"},
        .domain = PassDomain::Model, .phase = "lowering", .canonical_order = 12,
        .is_lossy = false, .is_module_pass = false,
        .description = "Cast remaining unquantized FP32 weights to FP16",
        .requires_analyses = {}, .invalidates_analyses = {},
    });
    declare_stub({
        .name = "export_graph", .aliases = {"bridge_export"},
        .domain = PassDomain::Bridge, .phase = "bridge", .canonical_order = 20,
        .is_lossy = false, .is_module_pass = true,
        .description = "Export live PyTorch model into KIRI Graph IR + safetensors",
        .requires_analyses = {}, .invalidates_analyses = {},
    });
}

std::expected<void, std::string> UnifiedOrchestrator::register_model_pass(
    UnifiedPassSpec spec,
    ModelPassExecFn exec_fn,
    void* user_data,
    ExternalBufferFreeFn free_fn
) {
    if (spec.name.empty()) return std::unexpected("model pass name must be non-empty");
    if (!exec_fn) return std::unexpected("model pass exec_fn must be non-null");
    std::string key = spec.name;
    for (const auto& al : spec.aliases) model_alias_to_name_[al] = key;
    model_passes_[key] = ModelPassEntry{std::move(spec), exec_fn, user_data, free_fn};
    return {};
}

std::expected<void, std::string> UnifiedOrchestrator::register_model_pass_from_json(
    std::string_view spec_json,
    ModelPassExecFn exec_fn,
    void* user_data,
    ExternalBufferFreeFn free_fn
) {
    kiri::json::Value root;
    kiri::Str err;
    if (!kiri::json::parse(spec_json, root, err)) {
        return std::unexpected("model pass spec JSON parse error: " + err);
    }
    if (!root.is_object()) return std::unexpected("model pass spec JSON must be an object");

    UnifiedPassSpec spec;
    spec.name = root.get_string("name", "");
    spec.domain = parse_pass_domain(root.get_string("domain", "model"));
    spec.phase = root.get_string("phase", "custom");
    spec.canonical_order = static_cast<int>(root.get_int("order", 100));
    spec.is_lossy = root.get_bool("is_lossy", false);
    spec.description = root.get_string("description", "");

    auto read_str_list = [&](std::string_view k, std::vector<std::string>& dst) {
        if (const auto* arr = root.find(k); arr && arr->is_array()) {
            for (const auto& item : arr->arr_val) {
                if (item.is_string()) dst.push_back(item.str_val);
            }
        }
    };
    read_str_list("aliases", spec.aliases);
    read_str_list("requires_analyses", spec.requires_analyses);
    read_str_list("invalidates_analyses", spec.invalidates_analyses);
    return register_model_pass(std::move(spec), exec_fn, user_data, free_fn);
}

std::expected<void, std::string> UnifiedOrchestrator::register_graph_pass(
    PassMeta meta,
    ExternalPassCallback cb,
    void* user_data,
    ExternalBufferFreeFn free_fn
) {
    auto res = graph_pass_reg.register_external_pass(std::move(meta), cb, user_data, free_fn);
    if (!res) return res;
    sync_graph_spec_cache();
    return {};
}

void UnifiedOrchestrator::set_snapshot_handler(
    ModelSnapshotFn fn, void* ud, ExternalBufferFreeFn free_fn
) {
    snap_fn_ = fn;
    snap_ud_ = ud;
    snap_free_ = free_fn;
}

void UnifiedOrchestrator::sync_graph_spec_cache() const {
    graph_spec_cache_.clear();
    int order = 100;
    for (const auto& m : graph_pass_reg.list_passes()) {
        UnifiedPassSpec s;
        s.name = m.name;
        s.aliases = m.aliases;
        s.domain = PassDomain::Graph;
        s.phase = std::string(pass_phase_name(m.phase));
        s.canonical_order = order++;
        s.is_lossy = false;
        s.is_module_pass = m.is_module_pass;
        s.description = m.description;
        graph_spec_cache_.emplace(s.name, std::move(s));
    }
}

std::string UnifiedOrchestrator::resolve_pass_name(std::string_view name_or_alias) const {
    std::string key(name_or_alias);
    if (model_passes_.contains(key)) return key;
    if (auto it = model_alias_to_name_.find(key); it != model_alias_to_name_.end()) return it->second;
    if (const auto* gm = graph_pass_reg.find_meta(key)) return gm->name;
    return key;
}

const UnifiedPassSpec* UnifiedOrchestrator::find_pass(std::string_view name_or_alias) const {
    std::string resolved = resolve_pass_name(name_or_alias);
    if (auto it = model_passes_.find(resolved); it != model_passes_.end()) return &it->second.spec;
    sync_graph_spec_cache();
    if (auto it = graph_spec_cache_.find(resolved); it != graph_spec_cache_.end()) return &it->second;
    return nullptr;
}

std::vector<UnifiedPassSpec> UnifiedOrchestrator::list_all_passes() const {
    sync_graph_spec_cache();
    std::vector<UnifiedPassSpec> out;
    out.reserve(model_passes_.size() + graph_spec_cache_.size());
    for (const auto& [_, entry] : model_passes_) out.push_back(entry.spec);
    for (const auto& [_, spec] : graph_spec_cache_) out.push_back(spec);
    std::sort(out.begin(), out.end(), [](const UnifiedPassSpec& a, const UnifiedPassSpec& b) {
        if (a.domain != b.domain) return static_cast<int>(a.domain) < static_cast<int>(b.domain);
        if (a.canonical_order != b.canonical_order) return a.canonical_order < b.canonical_order;
        return a.name < b.name;
    });
    return out;
}

kiri::json::Value UnifiedOrchestrator::list_all_passes_json() const {
    kiri::json::Value arr;
    arr.type = kiri::json::Value::Type::Array;
    for (const auto& s : list_all_passes()) arr.arr_val.push_back(s.to_json_value());
    return arr;
}

std::expected<std::vector<VerticalPlanEntry>, std::string> UnifiedOrchestrator::plan_canonical(
    const std::vector<std::string>& pass_names
) const {
    std::unordered_set<std::string> seen;
    std::vector<UnifiedPassSpec> specs;
    for (const auto& raw : pass_names) {
        const auto* spec = find_pass(raw);
        if (!spec) return std::unexpected("unknown pass '" + raw + "'");
        if (seen.insert(spec->name).second) specs.push_back(*spec);
    }
    std::sort(specs.begin(), specs.end(), [](const UnifiedPassSpec& a, const UnifiedPassSpec& b) {
        if (a.domain != b.domain) return static_cast<int>(a.domain) < static_cast<int>(b.domain);
        if (a.canonical_order != b.canonical_order) return a.canonical_order < b.canonical_order;
        return a.name < b.name;
    });

    std::unordered_set<std::string> sim_valid;
    std::vector<VerticalPlanEntry> plan;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        VerticalPlanEntry e;
        e.step_index = static_cast<int>(i);
        e.name = s.name;
        e.domain = s.domain;
        e.phase = s.phase;
        e.canonical_order = s.canonical_order;
        e.is_lossy = s.is_lossy;
        e.invalidates_analyses = s.invalidates_analyses;
        for (const auto& req : s.requires_analyses) {
            if (sim_valid.contains(req)) {
                e.will_reuse_analyses.push_back(req);
            } else {
                e.will_compute_analyses.push_back(req);
                sim_valid.insert(req);
            }
        }
        for (const auto& inv : s.invalidates_analyses) {
            if (inv == "*" || inv == "all") {
                sim_valid.clear();
                break;
            }
            sim_valid.erase(inv);
        }
        plan.push_back(std::move(e));
    }
    return plan;
}

namespace {

class VerticalDslParser {
public:
    VerticalDslParser(const UnifiedOrchestrator& orch, std::string_view src)
        : orch_(orch), src_(src) {}

    std::expected<std::vector<VerticalStep>, std::string> parse_list(bool expect_rparen) {
        std::vector<VerticalStep> out;
        skip_ws();
        if (expect_rparen && pos_ < src_.size() && src_[pos_] == ')') {
            ++pos_;
            return out;
        }
        while (pos_ < src_.size()) {
            skip_ws();
            auto item = parse_item();
            if (!item) return std::unexpected(item.error());
            out.push_back(std::move(*item));
            skip_ws();
            if (pos_ >= src_.size()) break;
            if (src_[pos_] == ',') { ++pos_; continue; }
            if (expect_rparen && src_[pos_] == ')') { ++pos_; return out; }
            return std::unexpected(std::string("unexpected char '") + src_[pos_] + "' in vertical DSL");
        }
        if (expect_rparen) return std::unexpected("unterminated '(' in vertical DSL");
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
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || c == ':') ++pos_;
            else break;
        }
        return std::string(src_.substr(start, pos_ - start));
    }

    std::expected<std::map<std::string, std::string>, std::string> parse_opts() {
        std::map<std::string, std::string> opts;
        if (pos_ >= src_.size() || src_[pos_] != '<') return opts;
        ++pos_;
        size_t start = pos_;
        while (pos_ < src_.size() && src_[pos_] != '>') ++pos_;
        if (pos_ >= src_.size()) return std::unexpected("unterminated '<' in vertical DSL");
        std::string_view inner = src_.substr(start, pos_ - start);
        ++pos_;
        if (!inner.empty() && inner.find('=') == std::string_view::npos) {
            opts["__value__"] = std::string(inner);
            return opts;
        }
        size_t cur = 0;
        while (cur < inner.size()) {
            size_t sep = inner.find(';', cur);
            if (sep == std::string_view::npos) sep = inner.size();
            auto pair = inner.substr(cur, sep - cur);
            size_t eq = pair.find('=');
            if (eq != std::string_view::npos) {
                opts[std::string(pair.substr(0, eq))] = std::string(pair.substr(eq + 1));
            }
            cur = sep + 1;
        }
        return opts;
    }

    std::expected<VerticalStep, std::string> parse_item() {
        skip_ws();
        std::string name = parse_ident();
        if (name.empty()) return std::unexpected("expected pass name in vertical DSL");
        auto opts = parse_opts();
        if (!opts) return std::unexpected(opts.error());
        skip_ws();

        if (name == "default" && opts->contains("__value__")) {
            VerticalStep st;
            st.kind = VerticalStep::Kind::GraphPreset;
            st.label = opts->at("__value__");
            st.options = *opts;
            return st;
        }
        if (is_preset_token(name)) {
            VerticalStep st;
            st.kind = VerticalStep::Kind::GraphPreset;
            st.label = name;
            st.options = *opts;
            return st;
        }

        if (pos_ < src_.size() && src_[pos_] == '(') {
            ++pos_;
            auto children = parse_list(true);
            if (!children) return std::unexpected(children.error());
            if (name == "fixpoint") {
                VerticalStep st;
                st.kind = VerticalStep::Kind::Fixpoint;
                st.label = "fixpoint";
                st.max_iters = 4;
                if (auto it = opts->find("max_iters"); it != opts->end()) {
                    try { st.max_iters = std::max(1, std::stoi(it->second)); } catch (...) {}
                }
                st.children = std::move(*children);
                return st;
            }
            if (name == "guarded") {
                if (children->size() != 1) {
                    return std::unexpected("guarded(...) expects exactly 1 inner pass");
                }
                VerticalStep st;
                st.kind = VerticalStep::Kind::Guarded;
                st.label = "guarded(" + children->front().label + ")";
                st.guard_metric = opts->contains("metric") ? opts->at("metric") : "score";
                if (auto it = opts->find("min_gain"); it != opts->end()) {
                    try { st.min_gain = std::stod(it->second); } catch (...) {}
                }
                st.children = std::move(*children);
                return st;
            }
            return std::unexpected("unknown combinator '" + name + "(...)' in vertical DSL");
        }

        const auto* spec = orch_.find_pass(name);
        if (!spec) return std::unexpected("unknown pass '" + name + "' in vertical DSL");
        VerticalStep st;
        st.kind = VerticalStep::Kind::Pass;
        st.label = spec->name;
        st.options = *opts;
        return st;
    }

    const UnifiedOrchestrator& orch_;
    std::string_view src_;
    size_t pos_ = 0;
};

} // namespace

std::expected<std::vector<VerticalStep>, std::string> UnifiedOrchestrator::parse_vertical_dsl(
    std::string_view dsl
) const {
    VerticalDslParser parser(*this, dsl);
    return parser.parse_list(false);
}

std::expected<bool, std::string> UnifiedOrchestrator::exec_vertical_step(
    const VerticalStep& step,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl,
    std::optional<IRModule>& active_module,
    UnifiedRunReport& report,
    bool verify_each
) {
    auto now = [] { return std::chrono::steady_clock::now(); };

    switch (step.kind) {
        case VerticalStep::Kind::Fixpoint: {
            bool any_changed = false;
            int max_it = std::max(1, step.max_iters);
            for (int it = 0; it < max_it; ++it) {
                bool iter_changed = false;
                for (const auto& child : step.children) {
                    auto ch = exec_vertical_step(child, tti, wl, active_module, report, verify_each);
                    if (!ch) return std::unexpected(ch.error());
                    if (*ch) { iter_changed = true; any_changed = true; }
                }
                if (!iter_changed) break;
            }
            return any_changed;
        }

        case VerticalStep::Kind::Guarded: {
            if (step.children.empty()) return false;
            const VerticalStep& inner = step.children.front();
            const auto* spec = (inner.kind == VerticalStep::Kind::Pass) ? find_pass(inner.label) : nullptr;
            const bool is_graph_only =
                (inner.kind == VerticalStep::Kind::GraphPreset) ||
                (spec != nullptr && spec->domain == PassDomain::Graph);

            if (is_graph_only) {
                if (!active_module) return std::unexpected("no active Graph IR module for guarded graph pass");
                IRModule backup = *active_module;
                GraphCost before = sum_module_cost(*active_module, tti, wl);
                auto ch = exec_vertical_step(inner, tti, wl, active_module, report, verify_each);
                if (!ch) return std::unexpected(ch.error());
                GraphCost after = sum_module_cost(*active_module, tti, wl);
                auto ver = verify_module(*active_module, nullptr, &op_reg);
                if (*ch && (!ver || !tti.is_profitable(before, after, wl, step.min_gain))) {
                    *active_module = std::move(backup);
                    if (!report.steps.empty()) {
                        report.steps.back().rolled_back = true;
                        report.steps.back().changed = false;
                        report.steps.back().status = "rolled_back";
                    }
                    report.remarks.push_back(PassRemark{
                        RemarkKind::RolledBack, inner.label, "<graph>", INVALID_ID, "",
                        !ver ? "graph verification failed" : "cost regression rolled back by TTI",
                        after.total_latency_us - before.total_latency_us,
                        static_cast<int64_t>(after.total_weight_bytes) - static_cast<int64_t>(before.total_weight_bytes),
                    });
                    return false;
                }
                return *ch;
            }

            // Model / Bridge guarded rollback via registered ModelSnapshotFn
            if (!snap_fn_) {
                return std::unexpected("guarded(...) on model pass '" + inner.label +
                                       "' requires a snapshot handler (set_snapshot_handler)");
            }
            int64_t handle = 0;
            double score_before = 0.0;
            char* serr = nullptr;
            if (snap_fn_(0, &handle, &score_before, &serr, snap_ud_) != 0) {
                std::string msg = serr ? std::string(serr) : "snapshot capture failed";
                if (serr) { if (snap_free_) snap_free_(serr); else std::free(serr); }
                return std::unexpected(msg);
            }
            if (serr) { if (snap_free_) snap_free_(serr); else std::free(serr); }

            auto ch = exec_vertical_step(inner, tti, wl, active_module, report, verify_each);
            if (!ch) {
                snap_fn_(1, &handle, nullptr, nullptr, snap_ud_);
                snap_fn_(2, &handle, nullptr, nullptr, snap_ud_);
                return std::unexpected(ch.error());
            }

            double score_after = score_before;
            char* merr = nullptr;
            int mrc = snap_fn_(3 /* measure only */, &handle, &score_after, &merr, snap_ud_);
            if (merr) { if (snap_free_) snap_free_(merr); else std::free(merr); }

            const bool regressed = (*ch) && (mrc == 0) &&
                (score_after > score_before * (1.0 - step.min_gain) + 1e-12);
            if (regressed) {
                snap_fn_(1, &handle, nullptr, nullptr, snap_ud_);
                analyses.invalidate_all();
                if (!report.steps.empty()) {
                    report.steps.back().rolled_back = true;
                    report.steps.back().changed = false;
                    report.steps.back().status = "rolled_back";
                }
                report.remarks.push_back(PassRemark{
                    RemarkKind::RolledBack, inner.label, "<model>", INVALID_ID, "",
                    "model pass rolled back: metric regressed " + std::to_string(score_before) +
                    " -> " + std::to_string(score_after),
                    0.0, 0,
                });
                snap_fn_(2, &handle, nullptr, nullptr, snap_ud_);
                return false;
            }
            snap_fn_(2, &handle, nullptr, nullptr, snap_ud_);
            return *ch;
        }

        case VerticalStep::Kind::GraphPreset: {
            if (!active_module) {
                return std::unexpected("no active Graph IR module when executing preset '" + step.label +
                                       "'; insert 'export_graph' bridge pass first or pass initial graph_json");
            }
            auto pipe = graph_pass_reg.parse_pipeline(step.label);
            if (!pipe) return std::unexpected(pipe.error());
            if (!report.graph_before_cost) {
                report.graph_before_cost = sum_module_cost(*active_module, tti, wl);
            }
            auto rep = pipe->run(*active_module, tti, wl, verify_each, op_reg);
            if (!rep) return std::unexpected(rep.error());
            report.graph_after_cost = rep->after_cost;
            report.verified = report.verified && rep->verified;
            bool any_ch = false;
            for (const auto& pr : rep->passes) {
                UnifiedStepReport sr;
                sr.name = pr.name;
                sr.domain = PassDomain::Graph;
                if (const auto* gs = find_pass(pr.name)) {
                    sr.phase = gs->phase;
                    sr.canonical_order = gs->canonical_order;
                } else {
                    sr.phase = "graph";
                }
                sr.status = pr.rolled_back ? "rolled_back" : (pr.changed ? "executed" : "noop");
                sr.changed = pr.changed;
                sr.rolled_back = pr.rolled_back;
                sr.elapsed_ms = pr.elapsed_ms;
                json_set(sr.metrics, "ops_before", make_json_int(static_cast<int64_t>(pr.ops_before)));
                json_set(sr.metrics, "ops_after", make_json_int(static_cast<int64_t>(pr.ops_after)));
                json_set(sr.metrics, "latency_before_us", make_json_double(pr.latency_before_us));
                json_set(sr.metrics, "latency_after_us", make_json_double(pr.latency_after_us));
                report.steps.push_back(std::move(sr));
                if (pr.changed) any_ch = true;
            }
            report.remarks.insert(report.remarks.end(), rep->remarks.begin(), rep->remarks.end());
            return any_ch;
        }

        case VerticalStep::Kind::Pass: {
            const auto* spec = find_pass(step.label);
            if (!spec) return std::unexpected("unknown pass '" + step.label + "'");

            if (spec->domain == PassDomain::Graph) {
                if (!active_module) {
                    return std::unexpected("no active Graph IR module for graph pass '" + spec->name +
                                           "'; run 'export_graph' bridge pass first");
                }
                auto gst = graph_pass_reg.create_step(spec->name, step.options);
                if (!gst) return std::unexpected(gst.error());
                PassPipeline pipe;
                pipe.steps.push_back(std::move(*gst));
                pipe.source_dsl = spec->name;
                if (!report.graph_before_cost) {
                    report.graph_before_cost = sum_module_cost(*active_module, tti, wl);
                }
                auto rep = pipe.run(*active_module, tti, wl, verify_each, op_reg);
                if (!rep) return std::unexpected(rep.error());
                report.graph_after_cost = rep->after_cost;
                report.verified = report.verified && rep->verified;
                bool ch = false;
                for (const auto& pr : rep->passes) {
                    UnifiedStepReport sr;
                    sr.name = pr.name;
                    sr.domain = PassDomain::Graph;
                    sr.phase = spec->phase;
                    sr.canonical_order = spec->canonical_order;
                    sr.status = pr.changed ? "executed" : "noop";
                    sr.changed = pr.changed;
                    sr.elapsed_ms = pr.elapsed_ms;
                    json_set(sr.metrics, "ops_before", make_json_int(static_cast<int64_t>(pr.ops_before)));
                    json_set(sr.metrics, "ops_after", make_json_int(static_cast<int64_t>(pr.ops_after)));
                    report.steps.push_back(std::move(sr));
                    if (pr.changed) ch = true;
                }
                report.remarks.insert(report.remarks.end(), rep->remarks.begin(), rep->remarks.end());
                return ch;
            }

            // Model or Bridge pass
            auto mit = model_passes_.find(spec->name);
            if (mit == model_passes_.end() || !mit->second.exec_fn) {
                return std::unexpected("model pass '" + spec->name + "' has no registered executor");
            }
            const auto& entry = mit->second;

            UnifiedStepReport sr;
            sr.name = spec->name;
            sr.domain = spec->domain;
            sr.phase = spec->phase;
            sr.canonical_order = spec->canonical_order;

            // Ensure required analyses lazily via UnifiedAnalysisTracker
            std::string opts_json = map_to_json(step.options);
            for (const auto& req : spec->requires_analyses) {
                auto recomputed = analyses.ensure(req, opts_json);
                if (!recomputed) return std::unexpected(recomputed.error());
                if (*recomputed) sr.computed_analyses.push_back(req);
                else sr.cached_analyses.push_back(req);
            }

            int changed_flag = 0;
            char* out_metrics = nullptr;
            char* out_inv = nullptr;
            char* out_err = nullptr;
            auto t0 = now();
            int rc = entry.exec_fn(
                spec->name.c_str(), opts_json.c_str(),
                &changed_flag, &out_metrics, &out_inv, &out_err,
                entry.user_data
            );
            sr.elapsed_ms = std::chrono::duration<double, std::milli>(now() - t0).count();

            auto free_cb = [&](char* p) {
                if (!p) return;
                if (entry.free_fn) entry.free_fn(p);
                else std::free(p);
            };
            if (rc != 0) {
                std::string msg = out_err ? std::string(out_err) : ("model pass '" + spec->name + "' failed");
                free_cb(out_metrics);
                free_cb(out_inv);
                free_cb(out_err);
                return std::unexpected(msg);
            }
            free_cb(out_err);

            if (out_metrics && out_metrics[0] != '\0') {
                kiri::json::Value mj;
                kiri::Str perr;
                if (kiri::json::parse(out_metrics, mj, perr) && mj.is_object()) {
                    // Special bridge hook: if export_graph returns "__graph_path__" or "__graph_json__"
                    if (spec->domain == PassDomain::Bridge) {
                        std::string gpath = mj.get_string("__graph_path__", "");
                        std::string wpath = mj.get_string("__weights_path__", "");
                        if (!gpath.empty()) {
                            std::optional<std::filesystem::path> wp;
                            if (!wpath.empty()) wp = std::filesystem::path(wpath);
                            auto loaded = IRModule::load_from_files(gpath, wp);
                            if (!loaded) {
                                free_cb(out_metrics);
                                free_cb(out_inv);
                                return std::unexpected("bridge '" + spec->name + "' failed loading exported IR: " + loaded.error());
                            }
                            active_module = std::move(*loaded);
                            report.graph_before_cost = sum_module_cost(*active_module, tti, wl);
                            json_erase(mj, "__graph_path__");
                            json_erase(mj, "__weights_path__");
                        }
                    }
                    sr.metrics = std::move(mj);
                }
            }
            free_cb(out_metrics);

            bool changed = (changed_flag != 0);
            sr.changed = changed;
            sr.status = changed ? "executed" : "noop";

            if (changed) {
                if (!spec->invalidates_analyses.empty()) {
                    analyses.invalidate(spec->invalidates_analyses);
                    sr.invalidated_analyses.insert(
                        sr.invalidated_analyses.end(),
                        spec->invalidates_analyses.begin(),
                        spec->invalidates_analyses.end()
                    );
                }
                if (out_inv && out_inv[0] != '\0') {
                    kiri::json::Value iv;
                    kiri::Str perr;
                    if (kiri::json::parse(out_inv, iv, perr) && iv.is_array()) {
                        std::vector<std::string> dyn;
                        for (const auto& item : iv.arr_val) {
                            if (item.is_string()) dyn.push_back(item.str_val);
                        }
                        analyses.invalidate(dyn);
                        sr.invalidated_analyses.insert(sr.invalidated_analyses.end(), dyn.begin(), dyn.end());
                    }
                }
            }
            free_cb(out_inv);

            report.steps.push_back(std::move(sr));
            return changed;
        }
    }
    return false;
}

std::expected<UnifiedRunReport, std::string> UnifiedOrchestrator::run_vertical(
    std::string_view dsl,
    const std::string& target_name,
    const WorkloadSpec& wl,
    std::optional<IRModule>& active_module,
    bool verify_each,
    bool reset_analyses
) {
    const auto* ts = target_reg.find(target_name);
    if (!ts) return std::unexpected("unknown target: '" + target_name + "'");
    TargetTransformInfo tti(*ts, op_reg);

    auto steps = parse_vertical_dsl(dsl);
    if (!steps) return std::unexpected(steps.error());

    if (reset_analyses) {
        analyses.invalidate_all();
        analyses.reset_stats();
    }
    const uint64_t hits0 = analyses.hits();
    const uint64_t misses0 = analyses.misses();

    UnifiedRunReport report;
    report.target_name = target_name;
    report.pipeline_str = std::string(dsl);
    report.batch_tokens = wl.batch_tokens;
    report.objective = std::string(objective_name(wl.objective));
    if (active_module) {
        report.graph_before_cost = sum_module_cost(*active_module, tti, wl);
    }

    for (const auto& st : *steps) {
        auto res = exec_vertical_step(st, tti, wl, active_module, report, verify_each);
        if (!res) return std::unexpected(res.error());
    }

    if (active_module) {
        report.graph_after_cost = sum_module_cost(*active_module, tti, wl);
    }
    report.analysis_hits = analyses.hits() - hits0;
    report.analysis_misses = analyses.misses() - misses0;
    return report;
}

UnifiedOrchestrator::VerticalBisectResult UnifiedOrchestrator::bisect_vertical(
    const std::vector<VerticalStep>& steps,
    const std::string& target_name,
    const WorkloadSpec& wl,
    const std::function<bool()>& is_good
) {
    VerticalBisectResult res;
    if (!is_good()) {
        res.found = true;
        res.failing_step_index = 0;
        res.failing_pass_name = "<initial>";
        return res;
    }
    const auto* ts = target_reg.find(target_name);
    if (!ts) return res;
    TargetTransformInfo tti(*ts, op_reg);

    int lo = 0;
    int hi = static_cast<int>(steps.size());
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (snap_fn_) {
            int64_t h = 0;
            double sc = 0.0;
            snap_fn_(0, &h, &sc, nullptr, snap_ud_);
            std::optional<IRModule> dummy;
            UnifiedRunReport rep;
            bool ok = true;
            for (int i = 0; i <= mid; ++i) {
                auto r = exec_vertical_step(steps[static_cast<size_t>(i)], tti, wl, dummy, rep, false);
                if (!r) { ok = false; break; }
            }
            if (ok) ok = is_good();
            snap_fn_(1, &h, nullptr, nullptr, snap_ud_);
            snap_fn_(2, &h, nullptr, nullptr, snap_ud_);
            if (ok) lo = mid + 1;
            else hi = mid;
        } else {
            break;
        }
    }
    if (lo < static_cast<int>(steps.size())) {
        res.found = true;
        res.failing_step_index = lo;
        res.failing_pass_name = steps[static_cast<size_t>(lo)].label;
    }
    return res;
}

std::expected<double, std::string> UnifiedOrchestrator::estimate_linear_latency_us(
    std::string_view target_name,
    int64_t d_out,
    int64_t d_in,
    double bits,
    int64_t batch_tokens,
    int64_t group_size,
    bool symmetric,
    bool has_bias
) const {
    const auto* ts = target_reg.find(target_name);
    if (!ts) return std::unexpected("unknown target: '" + std::string(target_name) + "'");
    if (d_out <= 0 || d_in <= 0 || batch_tokens <= 0) return 0.0;

    int64_t n_groups = (group_size > 0) ? ((d_in + group_size - 1) / group_size) : 1;
    double bias_bytes = has_bias ? static_cast<double>(d_out) * (bits >= 32.0 ? 4.0 : 2.0) : 0.0;
    double w_bytes = 0.0;
    if (bits >= 32.0) w_bytes = static_cast<double>(d_out * d_in * 4) + bias_bytes;
    else if (bits >= 16.0) w_bytes = static_cast<double>(d_out * d_in * 2) + bias_bytes;
    else {
        double meta = static_cast<double>(d_out * n_groups * 2 * (symmetric ? 1 : 2));
        w_bytes = std::ceil(static_cast<double>(d_out * d_in) * bits / 8.0) + meta + bias_bytes;
    }
    double act_elem = (bits >= 32.0) ? 4.0 : 2.0;
    double act_bytes = static_cast<double>(batch_tokens) * static_cast<double>(d_in + d_out) * act_elem;
    double flops = 2.0 * static_cast<double>(batch_tokens) * static_cast<double>(d_out) * static_cast<double>(d_in);
    double peak = (bits <= 8.0) ? ts->peak_flops_int8 : (bits <= 16.0 ? ts->peak_flops_fp16 : ts->peak_flops_fp16 * 0.5);
    double deq = ts->dequant_factor(static_cast<int>(std::llround(bits)));
    double t_mem = ((w_bytes + act_bytes) / std::max(1.0, ts->mem_bandwidth_bps)) * 1e6;
    double t_cmp = (flops / std::max(1.0, peak)) * 1e6;
    return ts->launch_overhead_us + std::max(t_mem, t_cmp) * deq;
}

} // namespace kiri::compiler
