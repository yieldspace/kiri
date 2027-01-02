#include "kiri_target.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace kiri::compiler {

std::string_view backend_kind_name(BackendKind kind) {
    switch (kind) {
        case BackendKind::Cpu:    return "cpu";
        case BackendKind::Cuda:   return "cuda";
        case BackendKind::Metal:  return "metal";
        case BackendKind::WebGpu: return "webgpu";
        case BackendKind::Wasm:   return "wasm";
        case BackendKind::Custom: return "custom";
        default:                  return "custom";
    }
}

std::string_view objective_name(OptObjective obj) {
    switch (obj) {
        case OptObjective::Latency:  return "latency";
        case OptObjective::Size:     return "size";
        case OptObjective::Balanced: return "balanced";
        default:                     return "latency";
    }
}

double TargetSpec::dequant_factor(int bits) const {
    if (auto it = dequant_overhead.find(bits); it != dequant_overhead.end()) return it->second;
    return 1.0;
}

kiri::json::Value TargetSpec::to_json_value() const {
    kiri::json::Value obj = make_json_object();
    json_set(obj, "name", make_json_string(name));
    json_set(obj, "backend", make_json_string(std::string(backend_kind_name(backend))));
    json_set(obj, "peak_flops_fp16", make_json_double(peak_flops_fp16));
    json_set(obj, "peak_flops_int8", make_json_double(peak_flops_int8));
    json_set(obj, "mem_bandwidth_bps", make_json_double(mem_bandwidth_bps));
    json_set(obj, "launch_overhead_us", make_json_double(launch_overhead_us));
    json_set(obj, "width_align", make_json_int(width_align));
    json_set(obj, "supports_fused_act", make_json_bool(supports_fused_act));
    json_set(obj, "supports_fused_residual", make_json_bool(supports_fused_residual));
    json_set(obj, "supports_horizontal_linear_fuse", make_json_bool(supports_horizontal_linear_fuse));
    json_set(obj, "supports_shared_fwht", make_json_bool(supports_shared_fwht));
    json_set(obj, "supports_f16_arena", make_json_bool(supports_f16_arena));
    json_set(obj, "supports_fused_elementwise", make_json_bool(supports_fused_elementwise));
    json_set(obj, "factorize_speedup_guard", make_json_double(factorize_speedup_guard));
    kiri::json::Value dq = make_json_object();
    for (const auto& [bits, factor] : dequant_overhead) {
        json_set(dq, std::to_string(bits), make_json_double(factor));
    }
    json_set(obj, "dequant_overhead", std::move(dq));
    return obj;
}

namespace {

int op_effective_bits(const OpNode& op, const WeightStore* weights) {
    if (op.op == "e8_linear") {
        int k = static_cast<int>(op.attrs.get_int("k_level", op.attrs.get_int("k", 4)));
        return std::clamp(k, 1, 4);
    }
    if (op.op == "trellis_linear") {
        int kb = static_cast<int>(op.attrs.get_int("k_bits", 3));
        return std::clamp((kb + 1) / 2, 1, 3);
    }
    if (op.op == "w4_linear") return 4;
    if (op.op == "w8_linear") return 8;
    if (weights != nullptr) {
        if (auto it = op.weights.find("weight"); it != op.weights.end()) {
            if (const auto* wt = weights->find(it->second)) {
                return static_cast<int>(dtype_nbytes(wt->dtype) * 8);
            }
        }
    }
    return 16;
}

size_t op_weight_bytes(const OpNode& op, const WeightStore* weights) {
    if (!weights) return 0;
    size_t sum = 0;
    for (const auto& [_, wkey] : op.weights) {
        if (const auto* wt = weights->find(wkey)) sum += wt->nbytes();
    }
    return sum;
}

double scale_act_bytes(const TensorNode* tn, int64_t batch_tokens) {
    if (!tn) return 0.0;
    double b = static_cast<double>(tn->bytes);
    if (batch_tokens > 0 && tn->shape.size() >= 2 && tn->shape[tn->shape.size() - 2] > 0) {
        // Scale sequence/token dimension conservatively if requested differs from max shape.
        double cur_m = static_cast<double>(tn->shape[0]);
        if (tn->shape.size() >= 3) cur_m *= static_cast<double>(tn->shape[1]);
        if (cur_m > 0.0) {
            return b * (static_cast<double>(batch_tokens) / cur_m);
        }
    }
    return b;
}

} // namespace

OpCost TargetTransformInfo::estimate_op_cost(
    const IRFunction& fn,
    const OpNode& op,
    const WeightStore* weights,
    const WorkloadSpec& wl
) const {
    if (auto it = spec_.custom_op_costs.find(op.op); it != spec_.custom_op_costs.end()) {
        return it->second(fn, op, weights, wl);
    }
    if (const OpSpec* os = op_reg_.find(op.op); os && os->cost_fn) {
        if (auto custom = os->cost_fn(fn, op, spec_, wl)) return *custom;
    }

    OpCost cost;
    cost.weight_bytes = op_weight_bytes(op, weights);

    size_t act_in = 0;
    for (TensorId tid : op.inputs) {
        act_in += static_cast<size_t>(scale_act_bytes(fn.get_tensor(tid), wl.batch_tokens));
    }
    size_t act_out = 0;
    for (TensorId tid : op.outputs) {
        act_out += static_cast<size_t>(scale_act_bytes(fn.get_tensor(tid), wl.batch_tokens));
    }
    cost.act_bytes = act_in + act_out;

    const int64_t M = std::max<int64_t>(1, wl.batch_tokens);
    const TensorNode* in0 = op.inputs.empty() ? nullptr : fn.get_tensor(op.inputs[0]);
    const TensorNode* out0 = op.outputs.empty() ? nullptr : fn.get_tensor(op.outputs[0]);

    if (op_reg_.has_trait(op.op, OpTraits::LinearLike)) {
        double K = (in0 && !in0->shape.empty()) ? static_cast<double>(in0->shape.back()) : 0.0;
        double N = (out0 && !out0->shape.empty()) ? static_cast<double>(out0->shape.back()) : 0.0;
        int bits = op_effective_bits(op, weights);
        double w_bytes = static_cast<double>(cost.weight_bytes);
        if (w_bytes == 0.0 && K > 0.0 && N > 0.0) {
            w_bytes = K * N * (static_cast<double>(bits) / 8.0);
            cost.weight_bytes = static_cast<size_t>(w_bytes);
        }
        double flops = 2.0 * static_cast<double>(M) * K * N;
        double peak = (bits <= 8) ? spec_.peak_flops_int8 : spec_.peak_flops_fp16;
        double total_bytes = w_bytes + static_cast<double>(cost.act_bytes);
        double t_mem = (total_bytes / std::max(1.0, spec_.mem_bandwidth_bps)) * 1e6;
        double t_cmp = (flops / std::max(1.0, peak)) * 1e6;
        double deq = spec_.dequant_factor(bits);
        cost.flops = flops;
        cost.memory_bound = t_mem >= t_cmp;
        cost.latency_us = spec_.launch_overhead_us + std::max(t_mem, t_cmp) * deq;

        // Tiny inline epilogue cost (register-resident vs separate kernel launch + DRAM round-trip).
        if (op.attrs.get_string("fused_act", "") != "" && op.attrs.get_string("fused_act", "") != "none") {
            double out_elems = out0 ? static_cast<double>(out0->numel()) : 0.0;
            cost.flops += out_elems * 4.0;
            cost.latency_us += (out_elems * 4.0 / std::max(1.0, spec_.peak_flops_fp16)) * 1e6;
        }
        if (op.attrs.get_bool("fused_residual", false)) {
            double out_elems = out0 ? static_cast<double>(out0->numel()) : 0.0;
            cost.flops += out_elems;
        }
        return cost;
    }

    if (op.op == "conv1d" || op.op == "conv2d" || op.op == "conv_transpose1d") {
        double out_elems = out0 ? static_cast<double>(out0->numel()) : 0.0;
        double k_mul = 1.0;
        if (weights) {
            if (auto it = op.weights.find("weight"); it != op.weights.end()) {
                if (const auto* wt = weights->find(it->second); wt && wt->shape.size() >= 3) {
                    k_mul = static_cast<double>(wt->shape[1]);
                    for (size_t d = 2; d < wt->shape.size(); ++d) k_mul *= static_cast<double>(wt->shape[d]);
                }
            }
        }
        cost.flops = 2.0 * out_elems * k_mul;
        double t_mem = (static_cast<double>(cost.weight_bytes + cost.act_bytes) / std::max(1.0, spec_.mem_bandwidth_bps)) * 1e6;
        double t_cmp = (cost.flops / std::max(1.0, spec_.peak_flops_fp16)) * 1e6;
        cost.memory_bound = t_mem >= t_cmp;
        cost.latency_us = spec_.launch_overhead_us + std::max(t_mem, t_cmp);
        return cost;
    }

    if (op.op == "reshape") {
        // Pure metadata view alias in runtime (minimal dispatch cost).
        cost.latency_us = 0.05;
        cost.memory_bound = true;
        return cost;
    }

    double t_mem = (static_cast<double>(cost.weight_bytes + cost.act_bytes) / std::max(1.0, spec_.mem_bandwidth_bps)) * 1e6;
    cost.latency_us = spec_.launch_overhead_us + t_mem;
    cost.memory_bound = true;
    return cost;
}

GraphCost TargetTransformInfo::estimate_function_cost(
    const IRFunction& fn,
    const WeightStore* weights,
    const WorkloadSpec& wl
) const {
    GraphCost gc;
    gc.arena_bytes = fn.arena_bytes;
    gc.op_count = fn.op_order.size();
    for (OpId oid : fn.op_order) {
        const auto* op = fn.get_op(oid);
        if (!op || !op->alive) continue;
        OpCost oc = estimate_op_cost(fn, *op, weights, wl);
        gc.total_latency_us += oc.latency_us;
        gc.total_weight_bytes += oc.weight_bytes;
        gc.total_flops += oc.flops;
    }
    return gc;
}

bool TargetTransformInfo::is_op_legal(const OpNode& op, std::string* reason) const {
    if (!spec_.legal_ops.empty() && !spec_.legal_ops.contains(op.op)) {
        if (reason) *reason = "op '" + op.op + "' is not in target legal_ops";
        return false;
    }
    std::string fused_act = op.attrs.get_string("fused_act", "");
    if (!fused_act.empty() && fused_act != "none" && !spec_.supports_fused_act) {
        if (reason) *reason = "target does not support fused_act='" + fused_act + "'";
        return false;
    }
    if (op.attrs.get_bool("fused_residual", false) && !spec_.supports_fused_residual) {
        if (reason) *reason = "target does not support fused_residual";
        return false;
    }
    if (op.op == "fused_elementwise" && !spec_.supports_fused_elementwise) {
        if (reason) *reason = "target does not support fused_elementwise";
        return false;
    }
    return true;
}

bool TargetTransformInfo::is_profitable(
    const GraphCost& before,
    const GraphCost& after,
    const WorkloadSpec& wl,
    double min_gain
) const {
    if (wl.max_arena_bytes > 0 && after.arena_bytes > wl.max_arena_bytes) return false;
    switch (wl.objective) {
        case OptObjective::Latency:
            return after.total_latency_us <= before.total_latency_us * (1.0 - min_gain) + 1e-9;
        case OptObjective::Size:
            if (after.total_weight_bytes != before.total_weight_bytes) {
                return static_cast<double>(after.total_weight_bytes) <=
                       static_cast<double>(before.total_weight_bytes) * (1.0 - min_gain) + 1e-9;
            }
            return after.arena_bytes <= before.arena_bytes &&
                   after.total_latency_us <= before.total_latency_us + 1e-9;
        case OptObjective::Balanced: {
            double lat_ratio = before.total_latency_us > 0.0 ? after.total_latency_us / before.total_latency_us : 1.0;
            double sz_ratio = before.total_weight_bytes > 0
                ? static_cast<double>(after.total_weight_bytes) / static_cast<double>(before.total_weight_bytes)
                : 1.0;
            return (0.6 * lat_ratio + 0.4 * sz_ratio) <= (1.0 - min_gain) + 1e-9;
        }
    }
    return true;
}

// =========================================================================
// TargetRegistry
// =========================================================================

void TargetRegistry::register_target(TargetSpec spec) {
    std::string key = spec.name;
    targets_[std::move(key)] = std::move(spec);
}

std::expected<std::string, std::string> TargetRegistry::register_target_from_json(std::string_view json_src) {
    kiri::json::Value root;
    kiri::Str err;
    if (!kiri::json::parse(json_src, root, err)) {
        return std::unexpected("target JSON parse error: " + err);
    }
    if (!root.is_object()) return std::unexpected("target JSON must be an object");
    std::string name = root.get_string("name", "");
    if (name.empty()) return std::unexpected("target JSON missing 'name'");

    TargetSpec ts;
    if (const auto* base = find(root.get_string("inherits", ""))) {
        ts = *base;
    }
    ts.name = name;
    std::string bk = root.get_string("backend", std::string(backend_kind_name(ts.backend)));
    if (bk == "cpu") ts.backend = BackendKind::Cpu;
    else if (bk == "cuda") ts.backend = BackendKind::Cuda;
    else if (bk == "metal") ts.backend = BackendKind::Metal;
    else if (bk == "webgpu") ts.backend = BackendKind::WebGpu;
    else if (bk == "wasm") ts.backend = BackendKind::Wasm;
    else ts.backend = BackendKind::Custom;

    if (root.find("peak_flops_fp16")) ts.peak_flops_fp16 = root.get_double("peak_flops_fp16", ts.peak_flops_fp16);
    if (root.find("peak_flops_int8")) ts.peak_flops_int8 = root.get_double("peak_flops_int8", ts.peak_flops_int8);
    if (root.find("mem_bandwidth_bps")) ts.mem_bandwidth_bps = root.get_double("mem_bandwidth_bps", ts.mem_bandwidth_bps);
    if (root.find("launch_overhead_us")) ts.launch_overhead_us = root.get_double("launch_overhead_us", ts.launch_overhead_us);
    if (root.find("width_align")) ts.width_align = static_cast<int>(root.get_int("width_align", ts.width_align));
    if (root.find("supports_fused_act")) ts.supports_fused_act = root.get_bool("supports_fused_act", ts.supports_fused_act);
    if (root.find("supports_fused_residual")) ts.supports_fused_residual = root.get_bool("supports_fused_residual", ts.supports_fused_residual);
    if (root.find("supports_horizontal_linear_fuse")) ts.supports_horizontal_linear_fuse = root.get_bool("supports_horizontal_linear_fuse", ts.supports_horizontal_linear_fuse);
    if (root.find("supports_shared_fwht")) ts.supports_shared_fwht = root.get_bool("supports_shared_fwht", ts.supports_shared_fwht);
    if (root.find("supports_f16_arena")) ts.supports_f16_arena = root.get_bool("supports_f16_arena", ts.supports_f16_arena);
    if (root.find("supports_fused_elementwise")) ts.supports_fused_elementwise = root.get_bool("supports_fused_elementwise", ts.supports_fused_elementwise);
    if (root.find("factorize_speedup_guard")) ts.factorize_speedup_guard = root.get_double("factorize_speedup_guard", ts.factorize_speedup_guard);

    if (const auto* lo = root.find("legal_ops"); lo && lo->is_array()) {
        ts.legal_ops.clear();
        for (const auto& item : lo->arr_val) {
            if (item.is_string()) ts.legal_ops.insert(item.str_val);
        }
    }
    if (const auto* dq = root.find("dequant_overhead"); dq && dq->is_object()) {
        for (const auto& [k, v] : dq->obj_val) {
            if (v.is_number()) {
                try { ts.dequant_overhead[std::stoi(k)] = v.as_double(); } catch (...) {}
            }
        }
    }

    register_target(std::move(ts));
    return name;
}

const TargetSpec* TargetRegistry::find(std::string_view name) const {
    if (auto it = targets_.find(std::string(name)); it != targets_.end()) {
        return &it->second;
    }
    std::string lower(name);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (auto it = targets_.find(lower); it != targets_.end()) {
        return &it->second;
    }
    std::string_view alias;
    if (lower == "cuda") alias = "rtx_5090";
    else if (lower == "metal") alias = "apple_m4_metal";
    else if (lower == "cpu") alias = "apple_m4_cpu";
    else if (lower == "webgpu") alias = "webgpu_m4";
    else if (lower == "wasm") alias = "wasm_simd128";
    if (!alias.empty()) {
        auto it = targets_.find(std::string(alias));
        return (it == targets_.end()) ? nullptr : &it->second;
    }
    return nullptr;
}

std::vector<std::string> TargetRegistry::list_targets() const {
    std::vector<std::string> out;
    out.reserve(targets_.size());
    for (const auto& [k, _] : targets_) out.push_back(k);
    return out;
}

kiri::json::Value TargetRegistry::to_json_value() const {
    kiri::json::Value arr;
    arr.type = kiri::json::Value::Type::Array;
    for (const auto& [_, spec] : targets_) arr.arr_val.push_back(spec.to_json_value());
    return arr;
}

TargetRegistry TargetRegistry::make_default() {
    TargetRegistry reg;
    auto add = [&](std::string name, BackendKind bk, double fp16, double i8, double bw, double launch, int align,
                   bool fused_act = true, bool fused_res = true, bool horiz = true) {
        TargetSpec s;
        s.name = std::move(name);
        s.backend = bk;
        s.peak_flops_fp16 = fp16;
        s.peak_flops_int8 = i8;
        s.mem_bandwidth_bps = bw;
        s.launch_overhead_us = launch;
        s.width_align = align;
        s.supports_fused_act = fused_act;
        s.supports_fused_residual = fused_res;
        s.supports_horizontal_linear_fuse = horiz;
        s.supports_fused_elementwise = (bk != BackendKind::WebGpu);
        reg.register_target(std::move(s));
    };

    add("apple_m4_cpu",   BackendKind::Cpu,    2.0e12,   4.0e12,   120.0e9,   5.0,  8);
    add("cpu_arm64",      BackendKind::Cpu,    1.5e12,   3.0e12,   100.0e9,   8.0,  8);
    add("cpu_x86_avx2",   BackendKind::Cpu,    1.8e12,   3.6e12,    90.0e9,   8.0,  8);
    add("cpu_x86_avx512", BackendKind::Cpu,    2.5e12,   8.0e12,   120.0e9,   7.0, 16);
    add("rtx_5090",       BackendKind::Cuda, 419.0e12, 838.0e12, 1792.0e9,   4.5, 16);
    add("a100",           BackendKind::Cuda, 312.0e12, 624.0e12, 2039.0e9,   5.5, 16);
    add("l4",             BackendKind::Cuda, 121.0e12, 242.0e12,  300.0e9,   6.5, 16);
    add("t4",             BackendKind::Cuda,  65.0e12, 130.0e12,  320.0e9,   7.5, 16);
    add("apple_m_mps",    BackendKind::Metal, 18.0e12,  18.0e12,  200.0e9,  18.0, 16);
    add("apple_m4_metal", BackendKind::Metal,  4.6e12,   4.6e12,  120.0e9,  15.0, 16);
    add("webgpu_m4",      BackendKind::WebGpu,12.0e12,  12.0e12,  120.0e9,  22.0, 16);
    add("wasm_simd128",   BackendKind::Wasm,   0.3e12,   0.6e12,   40.0e9,  12.0,  8);
    return reg;
}

TargetRegistry& TargetRegistry::global() {
    static TargetRegistry instance = make_default();
    return instance;
}

} // namespace kiri::compiler
