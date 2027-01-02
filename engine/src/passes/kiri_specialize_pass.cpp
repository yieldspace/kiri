#include "kiri_specialize_pass.hpp"

#include "../kiri_analysis.hpp"
#include "../kiri_egraph.hpp"
#include "../kiri_verifier.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

namespace {

std::string trim_ws(std::string_view s) {
    size_t lo = 0;
    while (lo < s.size() && std::isspace(static_cast<unsigned char>(s[lo]))) ++lo;
    size_t hi = s.size();
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) --hi;
    return std::string(s.substr(lo, hi - lo));
}

// Parse bindings like "T=1", "T:1", "B=1+T=1", "B:1/T:1"
std::expected<std::map<std::string, int64_t>, std::string> parse_dim_bindings(std::string_view raw) {
    std::map<std::string, int64_t> out;
    if (raw.empty()) return out;

    size_t pos = 0;
    while (pos < raw.size()) {
        size_t sep = raw.find_first_of("+/|,", pos);
        if (sep == std::string_view::npos) sep = raw.size();
        std::string item = trim_ws(raw.substr(pos, sep - pos));
        pos = sep + 1;
        if (item.empty()) continue;

        size_t eq = item.find_first_of("=:");
        if (eq == std::string::npos || eq == 0 || eq + 1 >= item.size()) {
            return std::unexpected("invalid dim binding '" + item + "' (expected SYM=VAL or SYM:VAL)");
        }
        std::string sym = trim_ws(std::string_view(item).substr(0, eq));
        std::string val_s = trim_ws(std::string_view(item).substr(eq + 1));
        try {
            int64_t val = std::stoll(val_s);
            if (val <= 0) {
                return std::unexpected("dim binding '" + item + "' must have positive integer value");
            }
            out[sym] = val;
        } catch (...) {
            return std::unexpected("invalid integer in dim binding '" + item + "'");
        }
    }
    return out;
}

// Auto-detect primary token/sequence symbolic dimension from first input (for default decode T=1)
std::string detect_sequence_symbol(const IRFunction& fn) {
    static constexpr std::string_view kPreferred[] = {"T", "S", "seq_len", "L", "N"};
    if (!fn.input_ids.empty()) {
        if (const TensorNode* in0 = fn.get_tensor(fn.input_ids[0])) {
            for (std::string_view pref : kPreferred) {
                for (const std::string& sym : in0->sym_shape) {
                    if (sym == pref) return sym;
                }
            }
            for (auto it = in0->sym_shape.rbegin(); it != in0->sym_shape.rend(); ++it) {
                if (!it->empty()) return *it;
            }
        }
    }
    for (std::string_view pref : kPreferred) {
        if (fn.max_dims.contains(std::string(pref))) return std::string(pref);
    }
    if (!fn.max_dims.empty()) return fn.max_dims.begin()->first;
    return "";
}

class GraphSpecializePass final : public ModulePass {
public:
    std::string_view name() const override { return "specialize-fn"; }

    std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) override {
        const std::string req_src = ctx.get_opt("source", "");
        const std::string req_name = ctx.get_opt("name", "decode");
        const std::string dims_opt = ctx.get_opt("dims", "");
        const bool in_place = ctx.get_opt_bool("in_place", false);
        const bool freeze_unit_max = ctx.get_opt_bool("freeze_unit_max", true);
        const bool run_opt = ctx.get_opt_bool("optimize", true);
        const bool update_pipeline = ctx.get_opt_bool("update_pipeline", true);
        const int64_t req_batch_tokens = static_cast<int64_t>(ctx.get_opt_int("batch_tokens", 0));

        // 1. Resolve source function
        IRFunction* src_fn = nullptr;
        if (!req_src.empty()) {
            src_fn = mod.find_function(req_src);
        } else if (auto* def = mod.find_function(mod.default_function)) {
            src_fn = def;
        } else if (!mod.functions.empty()) {
            src_fn = &mod.functions.front();
        }
        if (!src_fn) return PreservedAnalyses::all();

        // 2. Parse or infer symbolic dimension bindings
        auto parsed_dims = parse_dim_bindings(dims_opt);
        if (!parsed_dims) return std::unexpected(parsed_dims.error());
        std::map<std::string, int64_t> bound = std::move(*parsed_dims);

        if (bound.empty()) {
            std::string seq_sym = detect_sequence_symbol(*src_fn);
            if (seq_sym.empty()) {
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Missed, "specialize-fn", src_fn->name, INVALID_ID, "",
                    "skipped specialization: no symbolic dimensions found", 0.0, 0
                });
                return PreservedAnalyses::all();
            }
            bound[seq_sym] = 1;
        }

        // Optionally freeze any symbolic dim whose max_dims is already 1 (provably constant 1)
        if (freeze_unit_max) {
            for (const auto& [sym, max_v] : src_fn->max_dims) {
                if (max_v == 1 && !bound.contains(sym)) {
                    bound[sym] = 1;
                }
            }
        }

        // Validate bindings against max_dims if present
        for (const auto& [sym, val] : bound) {
            if (auto it = src_fn->max_dims.find(sym); it != src_fn->max_dims.end()) {
                if (val > it->second) {
                    return std::unexpected(
                        "specialized dim '" + sym + "=" + std::to_string(val) +
                        "' exceeds max_dims[" + sym + "]=" + std::to_string(it->second)
                    );
                }
            }
        }

        const std::string src_name = src_fn->name;
        const size_t ops_before = src_fn->live_op_count();
        const size_t arena_before = src_fn->arena_bytes;
        const size_t weights_before = mod.weights ? mod.weights->total_bytes() : 0;

        // 3. Clone (or edit in-place) and apply static dimension constant propagation
        IRFunction spec = *src_fn;
        if (!in_place) {
            spec.name = req_name.empty() ? (src_name + "_spec") : req_name;
        }

        // Record original tensor shapes before binding so slice attrs can stay consistent
        std::unordered_map<TensorId, std::vector<int64_t>> old_shapes;
        std::unordered_map<TensorId, std::vector<std::string>> old_syms;
        for (const auto& tn : spec.tensors) {
            if (!tn.alive) continue;
            old_shapes[tn.id] = tn.shape;
            old_syms[tn.id] = tn.sym_shape;
        }

        for (const auto& [sym, _] : bound) {
            spec.max_dims.erase(sym);
        }

        size_t bound_tensor_dims = 0;
        for (TensorNode& tn : spec.tensors) {
            if (!tn.alive) continue;
            bool touched = false;
            bool any_sym_left = false;
            for (size_t d = 0; d < tn.sym_shape.size() && d < tn.shape.size(); ++d) {
                if (tn.sym_shape[d].empty()) continue;
                if (auto it = bound.find(tn.sym_shape[d]); it != bound.end()) {
                    tn.shape[d] = it->second;
                    tn.sym_shape[d].clear();
                    touched = true;
                    ++bound_tensor_dims;
                } else {
                    any_sym_left = true;
                }
            }
            if (!any_sym_left) tn.sym_shape.clear();
            if (touched) {
                tn.arena_offset = -1;
                tn.recompute_bytes();
            }
        }

        if (bound_tensor_dims == 0) {
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Missed, "specialize-fn", src_name, INVALID_ID, "",
                "no tensors referenced the requested symbolic dimensions", 0.0, 0
            });
            return PreservedAnalyses::all();
        }

        // 4. Keep op shape/slice attributes consistent with newly specialized tensor shapes
        for (OpId oid : spec.op_order) {
            OpNode* op = spec.get_op(oid);
            if (!op || !op->alive) continue;
            if (op->op == "reshape" && !op->outputs.empty()) {
                if (const TensorNode* out_tn = spec.get_tensor(op->outputs[0])) {
                    if (op->attrs.find("shape") != nullptr) {
                        json_set(op->attrs, "shape", make_json_int_array(out_tn->shape));
                    }
                }
            } else if (op->op == "slice" && !op->inputs.empty() && !op->outputs.empty()) {
                const TensorNode* in_tn = spec.get_tensor(op->inputs[0]);
                const TensorNode* out_tn = spec.get_tensor(op->outputs[0]);
                auto oit = old_shapes.find(op->inputs[0]);
                if (in_tn && out_tn && oit != old_shapes.end() && !in_tn->shape.empty()) {
                    int64_t rank = static_cast<int64_t>(in_tn->shape.size());
                    int64_t ax = op->attrs.get_int("axis", -1);
                    if (ax < 0) ax += rank;
                    if (ax >= 0 && ax < rank) {
                        int64_t old_dim = oit->second[static_cast<size_t>(ax)];
                        int64_t new_dim = in_tn->shape[static_cast<size_t>(ax)];
                        if (new_dim != old_dim) {
                            int64_t st = op->attrs.get_int("start", 0);
                            const auto* ev = op->attrs.find("end");
                            int64_t en = (ev && !ev->is_null()) ? ev->as_int(old_dim) : old_dim;
                            if (st < 0) st = std::max<int64_t>(0, new_dim + st);
                            if (en < 0) en = std::max<int64_t>(st, new_dim + en);
                            if (en == old_dim) en = new_dim;
                            st = std::clamp<int64_t>(st, 0, new_dim);
                            en = std::clamp<int64_t>(en, st, new_dim);
                            json_set(op->attrs, "start", make_json_int(st));
                            json_set(op->attrs, "end", make_json_int(en));
                            if (TensorNode* mout = spec.get_tensor(op->outputs[0])) {
                                mout->shape[static_cast<size_t>(ax)] = std::max<int64_t>(1, en - st);
                                mout->recompute_bytes();
                            }
                        }
                    }
                }
            }
        }

        // 5. Run specialized E-graph optimization + arena planning for the specialized workload!
        WorkloadSpec spec_wl = ctx.workload;
        if (req_batch_tokens > 0) {
            spec_wl.batch_tokens = req_batch_tokens;
        } else {
            int64_t prod = 1;
            for (const auto& [_, v] : bound) prod *= v;
            spec_wl.batch_tokens = std::max<int64_t>(1, prod);
        }

        if (run_opt && spec.live_op_count() > 0) {
            EGraphConfig ecfg;
            ecfg.max_iters = std::clamp(ctx.get_opt_int("max_iters", 8), 1, 32);
            ecfg.max_nodes = std::clamp<size_t>(spec.live_op_count() * 16, 4096, 65536);

            const GraphCost before_cost = ctx.tti.estimate_function_cost(spec, ctx.weights, spec_wl);
            const auto orig_wkeys = spec.referenced_weights();

            EGraph eg(ctx.weights, ctx.op_reg);
            auto mapping = eg.import_function(spec);
            if (!mapping.has_unsupported_multi_output) {
                auto rules = make_default_egraph_rules(ecfg);
                eg.saturate(rules, ctx.tti, spec_wl, ecfg);
                auto extracted = eg.extract_function(spec, mapping, ctx.weights, ctx.tti, spec_wl, ecfg);
                if (extracted) {
                    IRFunction cand = std::move(*extracted);
                    auto ver = verify_function(cand, ctx.weights, &ctx.tti, &ctx.op_reg);
                    const GraphCost after_cost = ctx.tti.estimate_function_cost(cand, ctx.weights, spec_wl);
                    bool keep = ver.has_value() && (
                        after_cost.total_latency_us + 1e-6 < before_cost.total_latency_us ||
                        (after_cost.op_count < before_cost.op_count &&
                         after_cost.total_latency_us <= before_cost.total_latency_us + 1e-6)
                    );
                    if (keep) {
                        spec = std::move(cand);
                    } else if (ctx.weights) {
                        for (const std::string& wk : cand.referenced_weights()) {
                            if (!orig_wkeys.contains(wk)) ctx.weights->tensors.erase(wk);
                        }
                    }
                }
            }
        }

        spec.compact_and_renumber();
        auto arena_res = spec.plan_arena(true);
        if (!arena_res) {
            return std::unexpected("arena planning failed for specialized function '" + spec.name + "': " + arena_res.error());
        }

        auto final_ver = verify_function(spec, ctx.weights, &ctx.tti, &ctx.op_reg);
        if (!final_ver) {
            return std::unexpected(
                "specialized function '" + spec.name + "' failed verification:\n" +
                format_diagnostics(final_ver.error())
            );
        }

        const size_t ops_after = spec.live_op_count();
        const size_t arena_after = spec.arena_bytes;
        const std::string spec_name = spec.name;

        // 6. Install specialized function into IRModule (replacing existing with same name if present)
        if (in_place) {
            *src_fn = std::move(spec);
        } else {
            if (auto* existing = mod.find_function(spec_name)) {
                *existing = std::move(spec);
            } else {
                mod.functions.push_back(std::move(spec));
            }
        }

        // 7. Record specialization metadata in mod.pipeline
        if (update_pipeline) {
            if (!mod.pipeline.is_object()) mod.pipeline = make_json_object();
            kiri::json::Value entry = make_json_object();
            json_set(entry, "name", make_json_string(spec_name));
            json_set(entry, "source", make_json_string(src_name));
            json_set(entry, "batch_tokens", make_json_int(spec_wl.batch_tokens));
            kiri::json::Value bobj = make_json_object();
            for (const auto& [sym, val] : bound) json_set(bobj, sym, make_json_int(val));
            json_set(entry, "bound_dims", std::move(bobj));
            json_set(entry, "ops_before", make_json_int(static_cast<int64_t>(ops_before)));
            json_set(entry, "ops_after", make_json_int(static_cast<int64_t>(ops_after)));
            json_set(entry, "arena_before_bytes", make_json_int(static_cast<int64_t>(arena_before)));
            json_set(entry, "arena_after_bytes", make_json_int(static_cast<int64_t>(arena_after)));

            kiri::json::Value specs_obj = make_json_object();
            if (const auto* prev = mod.pipeline.find("specializations"); prev && prev->is_object()) {
                specs_obj = *prev;
            }
            json_set(specs_obj, spec_name, std::move(entry));
            json_set(mod.pipeline, "specializations", std::move(specs_obj));
        }

        const int64_t extra_wbytes = mod.weights
            ? (static_cast<int64_t>(mod.weights->total_bytes()) - static_cast<int64_t>(weights_before))
            : 0;

        std::string dim_desc;
        for (const auto& [sym, val] : bound) {
            if (!dim_desc.empty()) dim_desc += ",";
            dim_desc += sym + "=" + std::to_string(val);
        }
        ctx.remarks.push_back(PassRemark{
            RemarkKind::Applied,
            "specialize-fn",
            spec_name,
            INVALID_ID,
            "",
            "specialized '" + src_name + "' -> '" + spec_name + "' (" + dim_desc + "): ops " +
                std::to_string(ops_before) + " -> " + std::to_string(ops_after) +
                ", arena " + std::to_string(arena_before) + " -> " + std::to_string(arena_after) + " B",
            0.0,
            extra_wbytes,
        });
        return PreservedAnalyses::none();
    }
};

} // namespace

void register_specialize_passes(PassRegistry& pass_reg) {
    pass_reg.register_module_pass<GraphSpecializePass>({
        "specialize-fn",
        {"specialize-decode", "fn-specialize"},
        PassPhase::Structural,
        "Clone and specialize symbolic dimensions (e.g. T=1 Decode vs Prefill) with E-graph & arena re-planning",
        true,
        2,
    });
}

} // namespace kiri::compiler
