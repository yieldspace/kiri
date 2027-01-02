#include "kiri_optimizer.h"

#include "kiri_intra_fold.hpp"
#include "kiri_loop_align.hpp"
#include "kiri_orchestrator.hpp"
#include "kiri_pgo.hpp"
#include "kiri_solver.hpp"
#include "kiri_verifier.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

struct KiriOptimizer {
    kiri::opt::UnifiedOrchestrator orch;
    std::shared_ptr<const kiri::opt::PgoProfile> active_pgo;
};

namespace {

char* dup_cstr(const std::string& s) {
    char* buf = static_cast<char*>(std::malloc(s.size() + 1));
    if (!buf) return nullptr;
    std::memcpy(buf, s.data(), s.size());
    buf[s.size()] = '\0';
    return buf;
}

uint8_t* dup_bytes(const std::vector<uint8_t>& v) {
    if (v.empty()) return nullptr;
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(v.size()));
    if (!buf) return nullptr;
    std::memcpy(buf, v.data(), v.size());
    return buf;
}

void set_err(char** out_err, const std::string& msg) {
    if (out_err) *out_err = dup_cstr(msg);
}

kiri::opt::OptObjective to_objective(int obj) {
    if (obj == 1) return kiri::opt::OptObjective::Size;
    if (obj == 2) return kiri::opt::OptObjective::Balanced;
    return kiri::opt::OptObjective::Latency;
}

} // namespace

extern "C" {

int kiri_opt_abi_version(void) {
    return KIRI_OPTIMIZER_ABI_VERSION;
}

KiriOptimizer* kiri_opt_create(void) {
    return new (std::nothrow) KiriOptimizer();
}

void kiri_opt_destroy(KiriOptimizer* opt) {
    delete opt;
}

void kiri_opt_free_buffer(void* ptr) {
    std::free(ptr);
}

char* kiri_opt_list_passes_json(const KiriOptimizer* opt) {
    if (!opt) return dup_cstr("[]");
    return dup_cstr(kiri::opt::json_stringify(opt->orch.list_all_passes_json(), false));
}

char* kiri_opt_list_targets_json(const KiriOptimizer* opt) {
    if (!opt) return dup_cstr("[]");
    return dup_cstr(kiri::opt::json_stringify(opt->orch.target_reg.to_json_value(), false));
}

int kiri_opt_register_target_json(
    KiriOptimizer* opt,
    const char* target_json,
    char** out_err
) {
    if (!target_json) {
        set_err(out_err, "null target_json");
        return -1;
    }
    auto global_res = kiri::opt::TargetRegistry::global().register_target_from_json(target_json);
    if (!global_res) { set_err(out_err, global_res.error()); return -2; }
    if (opt) {
        if (const auto* spec = kiri::opt::TargetRegistry::global().find(*global_res)) {
            opt->orch.target_reg.register_target(*spec);
        }
    }
    return 0;
}

int kiri_opt_estimate_linear_latency_us(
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
) {
    if (!opt || !target_name || !out_latency_us) {
        set_err(out_err, "null argument");
        return -1;
    }
    auto res = opt->orch.estimate_linear_latency_us(
        target_name, d_out, d_in, bits, batch_tokens, group_size, symmetric != 0, has_bias != 0
    );
    if (!res) { set_err(out_err, res.error()); return -2; }
    *out_latency_us = *res;
    return 0;
}

int kiri_opt_register_analysis(
    KiriOptimizer* opt,
    const char* analysis_name,
    KiriOptAnalysisFn fn,
    void* user_data,
    char** out_err
) {
    if (!opt || !analysis_name || !fn) {
        set_err(out_err, "null optimizer, analysis_name, or callback");
        return -1;
    }
    opt->orch.analyses.register_provider(analysis_name, fn, user_data, std::free);
    return 0;
}

int kiri_opt_register_model_pass(
    KiriOptimizer* opt,
    const char* spec_json,
    KiriOptModelPassFn fn,
    void* user_data,
    char** out_err
) {
    if (!opt || !spec_json || !fn) {
        set_err(out_err, "null optimizer, spec_json, or callback");
        return -1;
    }
    auto res = opt->orch.register_model_pass_from_json(spec_json, fn, user_data, std::free);
    if (!res) { set_err(out_err, res.error()); return -2; }
    return 0;
}

void kiri_opt_set_model_snapshot_handler(
    KiriOptimizer* opt,
    KiriOptSnapshotFn fn,
    void* user_data
) {
    if (!opt) return;
    opt->orch.set_snapshot_handler(fn, user_data, std::free);
}

int kiri_opt_register_graph_pass(
    KiriOptimizer* opt,
    const char* name,
    const char* phase,
    const char* description,
    int is_module_pass,
    KiriOptGraphPassFn fn,
    void* user_data,
    char** out_err
) {
    if (!opt || !name || !fn) {
        set_err(out_err, "null optimizer, name, or callback");
        return -1;
    }
    kiri::opt::PassMeta meta;
    meta.name = name;
    meta.phase = kiri::opt::parse_pass_phase(phase ? phase : "custom");
    meta.description = description ? description : "external registered graph pass";
    meta.is_module_pass = (is_module_pass != 0);
    auto res = opt->orch.register_graph_pass(std::move(meta), fn, user_data, std::free);
    if (!res) { set_err(out_err, res.error()); return -2; }
    return 0;
}

int kiri_opt_plan_pipeline_json(
    const KiriOptimizer* opt,
    const char* pass_names_json,
    char** out_plan_json,
    char** out_err
) {
    if (!opt || !pass_names_json || !out_plan_json) {
        set_err(out_err, "null argument");
        return -1;
    }
    kiri::json::Value arr;
    kiri::Str err;
    if (!kiri::json::parse(pass_names_json, arr, err) || !arr.is_array()) {
        set_err(out_err, "pass_names_json must be a JSON string array");
        return -2;
    }
    std::vector<std::string> names;
    for (const auto& item : arr.arr_val) {
        if (item.is_string()) names.push_back(item.str_val);
    }
    auto plan = opt->orch.plan_canonical(names);
    if (!plan) { set_err(out_err, plan.error()); return -3; }
    kiri::json::Value out;
    out.type = kiri::json::Value::Type::Array;
    for (const auto& e : *plan) out.arr_val.push_back(e.to_json_value());
    *out_plan_json = dup_cstr(kiri::opt::json_stringify(out, false));
    return 0;
}

int kiri_opt_run_vertical_json(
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
) {
    if (!opt || !dsl) {
        set_err(out_err, "null optimizer or dsl");
        return -1;
    }
    std::optional<kiri::opt::IRModule> active_mod;
    if (graph_json_opt && graph_json_opt[0] != '\0') {
        size_t len = graph_json_len_opt > 0 ? graph_json_len_opt : std::strlen(graph_json_opt);
        auto parsed = kiri::opt::IRModule::from_json(std::string_view(graph_json_opt, len));
        if (!parsed) { set_err(out_err, parsed.error()); return -2; }
        if (weights_buf_opt && weights_len_opt > 0) {
            auto ws = kiri::opt::WeightStore::load_safetensors_memory(
                std::span<const uint8_t>(weights_buf_opt, weights_len_opt)
            );
            if (!ws) { set_err(out_err, ws.error()); return -3; }
            parsed->weights = std::move(*ws);
        }
        if (opt->active_pgo) parsed->pgo = opt->active_pgo;
        active_mod = std::move(*parsed);
    }

    const std::string tname = (target_name && target_name[0]) ? target_name : "apple_m4_cpu";
    kiri::opt::WorkloadSpec wl;
    wl.batch_tokens = batch_tokens > 0 ? batch_tokens : 1;
    wl.objective = to_objective(objective);
    if (std::string_view(dsl) == "Os" || std::string_view(dsl) == "Oz") {
        wl.objective = kiri::opt::OptObjective::Size;
    }

    auto rep = opt->orch.run_vertical(dsl, tname, wl, active_mod, verify_each != 0, reset_analyses != 0);
    if (!rep) { set_err(out_err, rep.error()); return -4; }

    if (out_report_json) *out_report_json = dup_cstr(rep->to_json(false));
    if (out_graph_json) {
        if (active_mod) {
            std::string gj = active_mod->to_json(false);
            if (out_graph_json_len) *out_graph_json_len = gj.size();
            *out_graph_json = dup_cstr(gj);
        } else {
            *out_graph_json = nullptr;
            if (out_graph_json_len) *out_graph_json_len = 0;
        }
    }
    if (out_weights_buf) {
        if (active_mod && active_mod->weights) {
            auto sb = active_mod->weights->serialize_safetensors();
            if (!sb) { set_err(out_err, sb.error()); return -5; }
            if (out_weights_len) *out_weights_len = sb->size();
            *out_weights_buf = dup_bytes(*sb);
        } else {
            *out_weights_buf = nullptr;
            if (out_weights_len) *out_weights_len = 0;
        }
    }
    return 0;
}

int kiri_opt_optimize_graph_memory(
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
) {
    if (!opt || !graph_json) {
        set_err(out_err, "null optimizer or graph_json");
        return -1;
    }
    size_t len = graph_json_len > 0 ? graph_json_len : std::strlen(graph_json);
    auto mod = kiri::opt::IRModule::from_json(std::string_view(graph_json, len));
    if (!mod) { set_err(out_err, mod.error()); return -2; }
    if (weights_buf && weights_len > 0) {
        auto ws = kiri::opt::WeightStore::load_safetensors_memory(
            std::span<const uint8_t>(weights_buf, weights_len)
        );
        if (!ws) { set_err(out_err, ws.error()); return -3; }
        mod->weights = std::move(*ws);
    }

    if (opt->active_pgo) mod->pgo = opt->active_pgo;
    const std::string tname = (target_name && target_name[0]) ? target_name : "apple_m4_cpu";
    const auto* ts = opt->orch.target_reg.find(tname);
    if (!ts) { set_err(out_err, "unknown target: '" + tname + "'"); return -4; }
    kiri::opt::TargetTransformInfo tti(*ts, opt->orch.op_reg);

    const std::string dsl = (pipeline_or_opt_level && pipeline_or_opt_level[0]) ? pipeline_or_opt_level : "O3";
    auto pipe = opt->orch.graph_pass_reg.parse_pipeline(dsl);
    if (!pipe) { set_err(out_err, pipe.error()); return -5; }

    kiri::opt::WorkloadSpec wl;
    wl.batch_tokens = batch_tokens > 0 ? batch_tokens : 1;
    wl.objective = to_objective(objective);
    if (dsl == "Os" || dsl == "Oz") wl.objective = kiri::opt::OptObjective::Size;

    auto report = pipe->run(*mod, tti, wl, verify_each != 0, opt->orch.op_reg);
    if (!report) { set_err(out_err, report.error()); return -6; }

    if (out_graph_json) {
        std::string out_j = mod->to_json(false);
        if (out_graph_json_len) *out_graph_json_len = out_j.size();
        *out_graph_json = dup_cstr(out_j);
    }
    if (out_weights_buf) {
        if (mod->weights) {
            auto sb = mod->weights->serialize_safetensors();
            if (!sb) { set_err(out_err, sb.error()); return -7; }
            if (out_weights_len) *out_weights_len = sb->size();
            *out_weights_buf = dup_bytes(*sb);
        } else {
            *out_weights_buf = nullptr;
            if (out_weights_len) *out_weights_len = 0;
        }
    }
    if (out_report_json) *out_report_json = dup_cstr(report->to_json(false));
    return 0;
}

int kiri_opt_optimize_graph_files(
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
) {
    if (!opt || !graph_json_path || !out_dir) {
        set_err(out_err, "null optimizer, graph_json_path, or out_dir");
        return -1;
    }
    std::optional<std::filesystem::path> wp;
    if (weights_path && weights_path[0]) wp = std::filesystem::path(weights_path);
    auto mod = kiri::opt::IRModule::load_from_files(graph_json_path, wp);
    if (!mod) { set_err(out_err, mod.error()); return -2; }
    if (opt->active_pgo) mod->pgo = opt->active_pgo;

    const std::string tname = (target_name && target_name[0]) ? target_name : "apple_m4_cpu";
    const auto* ts = opt->orch.target_reg.find(tname);
    if (!ts) { set_err(out_err, "unknown target: '" + tname + "'"); return -4; }
    kiri::opt::TargetTransformInfo tti(*ts, opt->orch.op_reg);

    const std::string dsl = (pipeline_or_opt_level && pipeline_or_opt_level[0]) ? pipeline_or_opt_level : "O3";
    auto pipe = opt->orch.graph_pass_reg.parse_pipeline(dsl);
    if (!pipe) { set_err(out_err, pipe.error()); return -5; }

    kiri::opt::WorkloadSpec wl;
    wl.batch_tokens = batch_tokens > 0 ? batch_tokens : 1;
    wl.objective = to_objective(objective);
    if (dsl == "Os" || dsl == "Oz") wl.objective = kiri::opt::OptObjective::Size;

    auto report = pipe->run(*mod, tti, wl, verify_each != 0, opt->orch.op_reg);
    if (!report) { set_err(out_err, report.error()); return -6; }
    auto saved = mod->save_to_files(out_dir, true);
    if (!saved) { set_err(out_err, saved.error()); return -7; }
    if (out_report_json) *out_report_json = dup_cstr(report->to_json(false));
    return 0;
}

int kiri_opt_verify_graph_memory(
    const KiriOptimizer* opt,
    const char* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    const char* target_name,
    char** out_diags_json
) {
    if (!opt || !graph_json) {
        if (out_diags_json) *out_diags_json = dup_cstr("[{\"message\":\"null argument\"}]");
        return -1;
    }
    size_t len = graph_json_len > 0 ? graph_json_len : std::strlen(graph_json);
    auto mod = kiri::opt::IRModule::from_json(std::string_view(graph_json, len));
    if (!mod) {
        if (out_diags_json) {
            kiri::json::Value arr;
            arr.type = kiri::json::Value::Type::Array;
            auto d = kiri::opt::make_json_object();
            kiri::opt::json_set(d, "message", kiri::opt::make_json_string(mod.error()));
            arr.arr_val.push_back(std::move(d));
            *out_diags_json = dup_cstr(kiri::opt::json_stringify(arr, false));
        }
        return -2;
    }
    if (weights_buf && weights_len > 0) {
        auto ws = kiri::opt::WeightStore::load_safetensors_memory(
            std::span<const uint8_t>(weights_buf, weights_len)
        );
        if (!ws) {
            if (out_diags_json) *out_diags_json = dup_cstr("[{\"message\":\"invalid safetensors\"}]");
            return -3;
        }
        mod->weights = std::move(*ws);
    }

    std::unique_ptr<kiri::opt::TargetTransformInfo> tti;
    if (target_name && target_name[0]) {
        if (const auto* ts = opt->orch.target_reg.find(target_name)) {
            tti = std::make_unique<kiri::opt::TargetTransformInfo>(*ts, opt->orch.op_reg);
        }
    }
    auto res = kiri::opt::verify_module(*mod, tti.get(), &opt->orch.op_reg);
    if (res) {
        if (out_diags_json) *out_diags_json = dup_cstr("[]");
        return 0;
    }

    kiri::json::Value arr;
    arr.type = kiri::json::Value::Type::Array;
    for (const auto& d : res.error()) {
        auto o = kiri::opt::make_json_object();
        kiri::opt::json_set(o, "function", kiri::opt::make_json_string(d.function_name));
        kiri::opt::json_set(o, "op_id", kiri::opt::make_json_int(d.op_id));
        kiri::opt::json_set(o, "tensor_id", kiri::opt::make_json_int(d.tensor_id));
        kiri::opt::json_set(o, "message", kiri::opt::make_json_string(d.message));
        arr.arr_val.push_back(std::move(o));
    }
    if (out_diags_json) *out_diags_json = dup_cstr(kiri::opt::json_stringify(arr, false));
    return 1;
}

int kiri_opt_analyze_cost_memory(
    const KiriOptimizer* opt,
    const char* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    const char* target_name,
    int64_t batch_tokens,
    char** out_cost_json,
    char** out_err
) {
    if (!opt || !graph_json) { set_err(out_err, "null optimizer or graph_json"); return -1; }
    size_t len = graph_json_len > 0 ? graph_json_len : std::strlen(graph_json);
    auto mod = kiri::opt::IRModule::from_json(std::string_view(graph_json, len));
    if (!mod) { set_err(out_err, mod.error()); return -2; }
    if (weights_buf && weights_len > 0) {
        auto ws = kiri::opt::WeightStore::load_safetensors_memory(
            std::span<const uint8_t>(weights_buf, weights_len)
        );
        if (!ws) { set_err(out_err, ws.error()); return -3; }
        mod->weights = std::move(*ws);
    }
    const std::string tname = (target_name && target_name[0]) ? target_name : "apple_m4_cpu";
    const auto* ts = opt->orch.target_reg.find(tname);
    if (!ts) { set_err(out_err, "unknown target: '" + tname + "'"); return -4; }
    kiri::opt::TargetTransformInfo tti(*ts, opt->orch.op_reg);
    kiri::opt::WorkloadSpec wl;
    wl.batch_tokens = batch_tokens > 0 ? batch_tokens : 1;

    const auto* w = mod->weights ? &(*mod->weights) : nullptr;
    auto root = kiri::opt::make_json_object();
    kiri::opt::json_set(root, "target", kiri::opt::make_json_string(tname));
    kiri::opt::json_set(root, "batch_tokens", kiri::opt::make_json_int(wl.batch_tokens));
    auto fns = kiri::opt::make_json_object();
    double total_lat = 0.0, total_flops = 0.0;
    size_t total_ops = 0, total_wb = 0;
    for (const auto& fn : mod->functions) {
        auto gc = tti.estimate_function_cost(fn, w, wl);
        total_lat += gc.total_latency_us;
        total_ops += gc.op_count;
        total_wb += gc.total_weight_bytes;
        total_flops += gc.total_flops;
        auto fo = kiri::opt::make_json_object();
        kiri::opt::json_set(fo, "latency_us", kiri::opt::make_json_double(gc.total_latency_us));
        kiri::opt::json_set(fo, "weight_bytes", kiri::opt::make_json_int(static_cast<int64_t>(gc.total_weight_bytes)));
        kiri::opt::json_set(fo, "flops", kiri::opt::make_json_double(gc.total_flops));
        kiri::opt::json_set(fo, "arena_bytes", kiri::opt::make_json_int(static_cast<int64_t>(gc.arena_bytes)));
        kiri::opt::json_set(fo, "op_count", kiri::opt::make_json_int(static_cast<int64_t>(gc.op_count)));
        kiri::opt::json_set(fns, fn.name, std::move(fo));
    }
    kiri::opt::json_set(root, "total_latency_us", kiri::opt::make_json_double(total_lat));
    kiri::opt::json_set(root, "total_weight_bytes", kiri::opt::make_json_int(static_cast<int64_t>(total_wb)));
    kiri::opt::json_set(root, "total_flops", kiri::opt::make_json_double(total_flops));
    kiri::opt::json_set(root, "total_op_count", kiri::opt::make_json_int(static_cast<int64_t>(total_ops)));
    kiri::opt::json_set(root, "functions", std::move(fns));
    if (out_cost_json) *out_cost_json = dup_cstr(kiri::opt::json_stringify(root, false));
    return 0;
}

int kiri_opt_solve_rd_json(
    const char* request_json,
    char** out_solution_json,
    char** out_err
) {
    if (!request_json) { set_err(out_err, "null request_json"); return -1; }
    auto res = kiri::opt::solve_global_rd_json(request_json, false);
    if (!res) { set_err(out_err, res.error()); return -2; }
    if (out_solution_json) *out_solution_json = dup_cstr(*res);
    return 0;
}

int kiri_opt_hungarian_max_assign_f64(
    const double* score_nxn,
    int n,
    int32_t* out_perm
) {
    if (!score_nxn || !out_perm || n <= 0) return -1;
    auto perm = kiri::compiler::hungarian_max_assign_f64(score_nxn, n);
    if (static_cast<int>(perm.size()) != n) return -2;
    std::memcpy(out_perm, perm.data(), static_cast<size_t>(n) * sizeof(int32_t));
    return 0;
}

int kiri_opt_align_gated_mlp_f32(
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
) {
    if (!w_act_base || !w_gate_base || !wo_base || !w_act_tgt || !w_gate_tgt || !wo_tgt) return -1;
    if (!out_perm || !out_g_gate || !out_g_out || d_ff <= 0 || d_model <= 0) return -1;
    auto r = kiri::compiler::align_gated_mlp_f32(
        w_act_base, w_gate_base, wo_base,
        w_act_tgt, w_gate_tgt, wo_tgt,
        d_ff, d_model,
        allow_signed_scale != 0,
        scale_min, scale_max
    );
    if (static_cast<int>(r.perm.size()) != d_ff) return -2;
    std::memcpy(out_perm, r.perm.data(), static_cast<size_t>(d_ff) * sizeof(int32_t));
    std::memcpy(out_g_gate, r.g_gate.data(), static_cast<size_t>(d_ff) * sizeof(float));
    std::memcpy(out_g_out, r.g_out.data(), static_cast<size_t>(d_ff) * sizeof(float));
    if (out_w_cos_before) *out_w_cos_before = r.w_cos_before;
    if (out_w_cos_after) *out_w_cos_after = r.w_cos_after;
    return 0;
}

int kiri_opt_smooth_swiglu_gauge_f32(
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
) {
    if (!rms_in || !w_down || !out_scales || d_out <= 0 || d_ff <= 0) return -1;
    auto r = kiri::compiler::smooth_swiglu_gauge_f32(
        rms_in, w_down, d_out, d_ff, alpha, group_size, clamp_min, clamp_max
    );
    if (static_cast<int>(r.scales.size()) != d_ff) return -2;
    std::memcpy(out_scales, r.scales.data(), static_cast<size_t>(d_ff) * sizeof(float));
    if (out_spike_before) *out_spike_before = r.spike_ratio_before;
    if (out_spike_after) *out_spike_after = r.spike_ratio_after;
    return 0;
}

int kiri_opt_anchored_ridge_solve_f64(
    const double* xtx,
    const double* ytx,
    const double* w_init,
    int n_out,
    int n_in,
    double damp_rel,
    double* out_w
) {
    if (!xtx || !ytx || !w_init || !out_w || n_out <= 0 || n_in <= 0) return -1;
    return kiri::compiler::anchored_ridge_solve_f64(xtx, ytx, w_init, n_out, n_in, damp_rel, out_w) ? 0 : -2;
}

int kiri_opt_fold_kv_heads_f32(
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
) {
    if (!k_act || !v_act || !w_q || !w_k || !w_v || !w_o || !out_w_q || !out_w_k || !out_w_v || !out_w_o) return -1;
    auto r = kiri::compiler::fold_kv_heads_f32(
        k_act, v_act, T, w_q, b_q, w_k, b_k, w_v, b_v, w_o,
        n_q, n_kv, keep_kv, dh, d_in, d_out, k_weight, v_weight, align_v_procrustes != 0,
        out_w_q, out_b_q, out_w_k, out_b_k, out_w_v, out_b_v, out_w_o
    );
    if (static_cast<int>(r.clusters.size()) != n_kv) return -2;
    if (out_clusters) std::memcpy(out_clusters, r.clusters.data(), static_cast<size_t>(n_kv) * sizeof(int32_t));
    if (out_mean_sim) *out_mean_sim = r.mean_pair_similarity;
    return 0;
}

int kiri_opt_fold_mlp_neurons_f32(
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
) {
    if (!act || !w_gate || !w_up || !w_down || !out_w_gate || !out_w_up || !out_w_down) return -1;
    auto r = kiri::compiler::fold_mlp_neurons_f32(
        act, T, w_gate, b_gate, w_up, b_up, w_down,
        d_in, d_ff, d_out, keep_k,
        merge_similar != 0, merge_min_cosine, refit_down_proj != 0, damp_rel,
        out_w_gate, out_b_gate, out_w_up, out_b_up, out_w_down
    );
    if (static_cast<int>(r.keep_idx.size()) != keep_k) return -2;
    if (out_keep_idx) std::memcpy(out_keep_idx, r.keep_idx.data(), static_cast<size_t>(keep_k) * sizeof(int32_t));
    if (out_merged_count) *out_merged_count = r.merged_count;
    return 0;
}

int kiri_opt_factorize_joint_gated_mlp_f32(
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
) {
    if (!w_gate || !w_up || !gram_in || !out_v || !out_u_gate || !out_u_up) return -1;
    return kiri::compiler::factorize_joint_gated_mlp_f32(
        w_gate, w_up, gram_in, d_ff, d_in, rank, damp_rel, out_v, out_u_gate, out_u_up
    ) ? 0 : -2;
}

int kiri_opt_factorize_linear_gram_svd_f32(
    const float* weight,
    const double* gram_in,
    int d_out,
    int d_in,
    int rank,
    double damp_rel,
    float* out_v,
    float* out_u
) {
    if (!weight || !out_v || !out_u || d_out <= 0 || d_in <= 0 || rank <= 0) return -1;
    return kiri::compiler::factorize_linear_gram_svd_f32(
        weight, gram_in, d_out, d_in, rank, damp_rel, out_v, out_u
    ) ? 0 : -2;
}

int kiri_opt_load_pgo_file(
    KiriOptimizer* opt,
    const char* pgo_path,
    char** out_err
) {
    if (!opt || !pgo_path) { set_err(out_err, "null optimizer or pgo_path"); return -1; }
    auto res = kiri::opt::PgoProfile::load_safetensors_file(pgo_path);
    if (!res) { set_err(out_err, res.error()); return -2; }
    opt->active_pgo = std::make_shared<kiri::opt::PgoProfile>(std::move(*res));
    return 0;
}

int kiri_opt_set_pgo_memory(
    KiriOptimizer* opt,
    const uint8_t* pgo_buf,
    size_t pgo_len,
    char** out_err
) {
    if (!opt || !pgo_buf || pgo_len == 0) { set_err(out_err, "null optimizer or empty pgo buffer"); return -1; }
    auto res = kiri::opt::PgoProfile::load_safetensors_memory(std::span<const uint8_t>(pgo_buf, pgo_len));
    if (!res) { set_err(out_err, res.error()); return -2; }
    opt->active_pgo = std::make_shared<kiri::opt::PgoProfile>(std::move(*res));
    return 0;
}

void kiri_opt_clear_pgo(KiriOptimizer* opt) {
    if (opt) opt->active_pgo.reset();
}

} // extern "C"
