#include "kiri_vertical_passes.hpp"

#include "kiri_quant_passes.hpp"
#include "../kiri_analysis.hpp"
#include "../kiri_loop_align.hpp"
#include "../kiri_pgo.hpp"
#include "../kiri_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

namespace {

using namespace quant_detail;

bool is_compute_op_for_bypass(std::string_view op) {
    return op == "linear" || op == "w4_linear" || op == "w8_linear" || op == "e8_linear" ||
           op == "shared_basis_linear" || op == "affine_bypass_ffn" || op == "licm_linear" ||
           op == "conv1d" || op == "conv2d" || op == "sdpa" || op == "matmul";
}

bool is_f32_sensitive_op(std::string_view op) {
    return op == "rms_norm" || op == "layer_norm" || op == "batch_norm" || op == "group_norm" ||
           op == "softmax" || op == "log_softmax" || op == "reduce_sum" || op == "reduce_mean" ||
           op == "exp" || op == "log" || op == "sqrt" || op == "pow" || op == "div" ||
           op == "stft" || op == "istft" || op == "snake1d" || op == "length_regulate" ||
           op == "argmax" || op == "cast" || op == "constant" || op == "gather" || op == "where";
}

bool is_f16_eligible_op(std::string_view op) {
    return op == "linear" || op == "w4_linear" || op == "w8_linear" || op == "e8_linear" ||
           op == "shared_fwht" || op == "shared_basis_linear" || op == "affine_bypass_ffn" ||
           op == "licm_linear" || op == "conv1d" || op == "conv2d" || op == "matmul" ||
           op == "sdpa" || op == "rope" || op == "rel_shift" || op == "embedding" ||
           op == "e8_embedding" || op == "silu" || op == "gelu" || op == "relu" ||
           op == "tanh" || op == "sigmoid" || op == "glu" || op == "add" || op == "sub" ||
           op == "mul" || op == "neg" || op == "scale" || op == "residual_add" ||
           op == "reshape" || op == "transpose" || op == "slice" || op == "concat" ||
           op == "pad" || op == "kv_cache_update";
}

bool is_pointwise_act_or_norm(std::string_view op) {
    return op == "silu" || op == "gelu" || op == "gelu_tanh" || op == "relu" ||
           op == "tanh" || op == "sigmoid" || op == "snake1d" || op == "scale";
}

bool is_integer_input_slot(std::string_view op, size_t idx) {
    if ((op == "embedding" || op == "e8_embedding") && idx == 0) return true;
    if (op == "rope" && idx == 1) return true;
    return false;
}

bool op_has_protected_weight(const OpNode& op, const std::vector<std::string>& globs) {
    if (globs.empty()) return false;
    for (const auto& [_, wk] : op.weights) {
        if (is_protected(wk, globs)) return true;
    }
    return false;
}

std::string resolve_pgo_prefix_for_op(const OpNode& op) {
    if (auto it = op.weights.find("weight"); it != op.weights.end()) return it->second;
    if (auto it = op.weights.find("qweight"); it != op.weights.end()) return it->second;
    if (auto it = op.weights.find("codes"); it != op.weights.end()) return it->second;
    return "";
}

struct BypassRule {
    std::string pattern;
    std::string mode; // "zero" | "const"
};

std::vector<BypassRule> parse_bypass_rules(std::string_view raw) {
    std::vector<BypassRule> out;
    for (const auto& entry : split_list(raw, '|')) {
        auto parts = split_list(entry, ':');
        if (parts.size() < 2) continue;
        if (parts[1] == "zero" || parts[1] == "const") {
            out.push_back(BypassRule{parts[0], parts[1]});
        }
    }
    return out;
}

std::expected<WeightTensor, std::string> slice_conv1d_weight(
    const WeightTensor& wt,
    const std::vector<int64_t>* keep_out,
    const std::vector<int64_t>* keep_in
) {
    if (wt.shape.size() != 3) return std::unexpected("expected 3D conv1d weight [C_out, C_in_g, K]");
    auto vals = wt.to_f64();
    if (!vals) return std::unexpected(vals.error());
    const int64_t C_out = wt.shape[0];
    const int64_t C_in = wt.shape[1];
    const int64_t K = wt.shape[2];
    const int64_t n_out = keep_out ? static_cast<int64_t>(keep_out->size()) : C_out;
    const int64_t n_in = keep_in ? static_cast<int64_t>(keep_in->size()) : C_in;
    std::vector<double> out(static_cast<size_t>(n_out * n_in * K));
    for (int64_t o = 0; o < n_out; ++o) {
        int64_t ro = keep_out ? (*keep_out)[static_cast<size_t>(o)] : o;
        for (int64_t i = 0; i < n_in; ++i) {
            int64_t ri = keep_in ? (*keep_in)[static_cast<size_t>(i)] : i;
            for (int64_t k = 0; k < K; ++k) {
                out[static_cast<size_t>((o * n_in + i) * K + k)] =
                    (*vals)[static_cast<size_t>((ro * C_in + ri) * K + k)];
            }
        }
    }
    return WeightTensor::from_f64(out, {n_out, n_in, K}, wt.dtype);
}

// =========================================================================
// Pass 1: Native Embedding & Tied `lm_head` Quantization (`graph-quantize-embed`)
// =========================================================================

class GraphQuantizeEmbedPass final : public ModulePass {
public:
    std::string_view name() const override { return "graph-quantize-embed"; }

    std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) override {
        if (!mod.weights) return PreservedAnalyses::all();
        auto mode_res = parse_quant_mode(ctx.get_opt("mode", "w4"));
        if (!mode_res) return std::unexpected(mode_res.error());
        const QuantMode req_mode = *mode_res;
        if (req_mode == QuantMode::Fp16) return PreservedAnalyses::all();

        const int group_size = ctx.get_opt_int("group_size", 128);
        const bool use_obq = ctx.get_opt_bool("use_obq", true);
        const bool use_fwht = ctx.get_opt_bool("use_fwht", true);
        const int fwht_bs = ctx.get_opt_int("fwht_block_size", 128);
        const int min_elems = std::max(1, ctx.get_opt_int("min_elements", 256));
        const bool tie_lm_head = ctx.get_opt_bool("tie_lm_head", true);
        const int req_threads = ctx.get_opt_int("threads", 0);
        if (req_threads > 0) kiri_cpu_quant_set_num_threads(req_threads);
        const std::string scale_quant = ctx.get_opt("scale_quant", "f16");
        const bool use_u8_scales = (scale_quant == "uint8_row" || scale_quant == "u8_row" || scale_quant == "u8");
        const std::string effort = ctx.get_opt("effort", "balanced");
        const auto embed_rules = parse_quant_rules(ctx.get_opt("rules", ""));
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');

        struct OpRef {
            size_t fn_idx = 0;
            OpId oid = INVALID_ID;
        };
        struct EmbedGroup {
            std::string wkey;
            int V = 0;
            int D = 0;
            std::vector<OpRef> embed_ops;
            std::vector<OpRef> tied_linears;
            const std::vector<double>* H = nullptr;
            const std::vector<double>* token_freq = nullptr;
            uint64_t seed = 0x517cc1b727220a95ULL;
        };

        std::map<std::string, EmbedGroup> groups;
        for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
            const IRFunction& fn = mod.functions[fi];
            for (OpId oid : fn.op_order) {
                const OpNode* op = fn.get_op(oid);
                if (!op || !op->alive || op->op != "embedding") continue;
                auto wit = op->weights.find("weight");
                if (wit == op->weights.end()) continue;
                if (is_protected(wit->second, protect)) continue;
                const WeightTensor* wt = mod.weights->find(wit->second);
                if (!wt || wt->shape.size() != 2 || !is_floating_dtype(wt->dtype)) continue;
                int V = static_cast<int>(wt->shape[0]);
                int D = static_cast<int>(wt->shape[1]);
                if (static_cast<int64_t>(V) * D < min_elems) continue;

                auto& grp = groups[wit->second];
                if (grp.wkey.empty()) {
                    grp.wkey = wit->second;
                    grp.V = V;
                    grp.D = D;
                    uint64_t s = 0x9e3779b97f4a7c15ULL;
                    for (char ch : wit->second) s = s * 131ULL + static_cast<uint8_t>(ch);
                    grp.seed = s;
                }
                grp.embed_ops.push_back(OpRef{fi, oid});
                if (mod.pgo && !grp.token_freq) {
                    if (const auto* st = mod.pgo->find_for_op(*op, &fn); st && st->has_token_freq() &&
                        static_cast<int>(st->token_freq.size()) == V) {
                        grp.token_freq = &st->token_freq;
                    }
                }
            }
        }
        if (groups.empty()) return PreservedAnalyses::all();

        // Discover tied dense `linear` (`lm_head`) sharing the exact same weight key
        if (tie_lm_head) {
            for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
                const IRFunction& fn = mod.functions[fi];
                for (OpId oid : fn.op_order) {
                    const OpNode* op = fn.get_op(oid);
                    if (!op || !op->alive || op->op != "linear") continue;
                    auto wit = op->weights.find("weight");
                    if (wit == op->weights.end()) continue;
                    auto git = groups.find(wit->second);
                    if (git == groups.end()) continue;
                    git->second.tied_linears.push_back(OpRef{fi, oid});
                    if (mod.pgo && !git->second.H) {
                        if (const auto* st = mod.pgo->find_for_op(*op, &fn); st && st->has_gram() &&
                            st->dim == git->second.D) {
                            git->second.H = &st->gram;
                        }
                    }
                }
            }
        }

        bool changed = false;
        for (auto& [wkey, grp] : groups) {
            const WeightTensor* wt = mod.weights->find(wkey);
            if (!wt) continue;
            auto W_orig = wt->to_f64();
            if (!W_orig) continue;
            const size_t old_bytes = wt->nbytes();

            QuantMode eff_mode = req_mode;
            if (const QuantRule* matched = match_quant_rule(wkey, embed_rules)) {
                eff_mode = matched->mode;
            }
            if (eff_mode == QuantMode::Fp16) continue;
            if (eff_mode == QuantMode::Auto) {
                // Choose between W4 / W8 / E8_2p0 using token_freq-weighted distortion vs target BW
                const std::vector<QuantMode> cands = {QuantMode::W4, QuantMode::W8, QuantMode::E8_2p0};
                double best_score = 1e30;
                eff_mode = QuantMode::W4;
                for (QuantMode cm : cands) {
                    auto probe = quantize_for_mode(
                        cm, *W_orig, grp.V, grp.D, group_size, use_obq, use_fwht, fwht_bs, grp.seed, grp.H, 0, 8, 0.0, effort, true, use_u8_scales
                    );
                    if (!probe) continue;
                    double size_ratio = static_cast<double>(probe->weight_bytes) / std::max<double>(1.0, static_cast<double>(old_bytes));
                    double score = (ctx.workload.objective == OptObjective::Size)
                        ? (size_ratio + 0.1 * probe->distortion / std::max<double>(1.0, static_cast<double>(grp.V) * grp.D))
                        : (0.4 * size_ratio + 0.6 * probe->distortion / std::max<double>(1.0, static_cast<double>(grp.V) * grp.D));
                    if (score < best_score) { best_score = score; eff_mode = cm; }
                }
            }

            const bool is_e8 = (eff_mode == QuantMode::E8_1p0 || eff_mode == QuantMode::E8_1p5 ||
                                eff_mode == QuantMode::E8_2p0 || eff_mode == QuantMode::E8_2p5 ||
                                eff_mode == QuantMode::E8_3p0);
            const bool is_w4 = (eff_mode == QuantMode::W4);
            std::expected<QuantizedArtifact, std::string> art = is_e8
                ? quantize_for_mode(eff_mode, *W_orig, grp.V, grp.D, group_size, use_obq, use_fwht, fwht_bs, grp.seed, grp.H, 0, 8, 0.0, effort, false, use_u8_scales)
                : quantize_scalar_wn(*W_orig, grp.V, grp.D, is_w4 ? 4 : 8, group_size, use_obq, grp.H);
            if (!art) return std::unexpected(art.error());

            std::map<std::string, std::string> stored_keys;
            for (auto& [role, t] : art->tensors) {
                stored_keys[role] = mod.weights->add_unique(wkey + "." + role, std::move(t));
            }

            // Rewrite all embedding ops sharing this weight
            for (const OpRef& r : grp.embed_ops) {
                OpNode* op = mod.functions[r.fn_idx].get_op(r.oid);
                if (!op) continue;
                op->weights = stored_keys;
                if (is_e8) {
                    op->op = "e8_embedding";
                    json_set(op->attrs, "embedding_dim", make_json_int(grp.D));
                    for (const auto& [k, v] : art->int_attrs) json_set(op->attrs, k, make_json_int(v));
                } else {
                    op->op = "embedding";
                    for (const auto& [k, v] : art->int_attrs) json_set(op->attrs, k, make_json_int(v));
                }
                changed = true;
            }

            // Rewrite all tied `lm_head` linear ops sharing the EXACT SAME quantized buffers!
            for (const OpRef& r : grp.tied_linears) {
                OpNode* op = mod.functions[r.fn_idx].get_op(r.oid);
                if (!op) continue;
                std::string bias_key;
                if (auto bit = op->weights.find("bias"); bit != op->weights.end()) bias_key = bit->second;
                op->op = art->target_op;
                op->weights = stored_keys;
                if (!bias_key.empty()) {
                    if (const auto* bt = mod.weights->find(bias_key)) {
                        if (bt->dtype != KIRI_DTYPE_F32) {
                            if (auto bv = bt->to_f64()) {
                                if (auto bf32 = WeightTensor::from_f64(*bv, bt->shape, KIRI_DTYPE_F32)) {
                                    bias_key = mod.weights->add_unique(bias_key + ".f32", std::move(*bf32));
                                }
                            }
                        }
                        op->weights["bias"] = bias_key;
                    }
                }
                for (const auto& [k, v] : art->int_attrs) json_set(op->attrs, k, make_json_int(v));
                for (const auto& [k, v] : art->bool_attrs) json_set(op->attrs, k, make_json_bool(v));
                changed = true;
            }

            std::string msg = "quantized embedding " + std::to_string(grp.V) + "x" + std::to_string(grp.D) +
                              " -> " + std::string(quant_mode_name(eff_mode));
            if (!grp.tied_linears.empty()) msg += " (tied lm_head x" + std::to_string(grp.tied_linears.size()) + ")";
            if (grp.H && use_obq) msg += " (OBQ)";
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "graph-quantize-embed",
                mod.functions[grp.embed_ops[0].fn_idx].name, grp.embed_ops[0].oid,
                is_e8 ? "e8_embedding" : "embedding",
                std::move(msg), 0.0,
                static_cast<int64_t>(art->weight_bytes) - static_cast<int64_t>(old_bytes),
            });
        }

        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 2: PGO-Guarded Automatic Mixed-Precision (`graph-mixed-precision`)
// =========================================================================

class GraphMixedPrecisionPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-mixed-precision"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.tti.spec().supports_f16_arena) return PreservedAnalyses::all();
        const bool keep_io_f32 = ctx.get_opt_bool("keep_io_f32", true);
        const double fp16_safe_max = ctx.get_opt_double("fp16_safe_max", 16384.0);
        const bool convert_weights = ctx.get_opt_bool("convert_weights", true);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');
        const auto extra_f32_vec = split_list(ctx.get_opt("keep_f32_ops", ""), ',');
        std::unordered_set<std::string> extra_f32(extra_f32_vec.begin(), extra_f32_vec.end());

        // 1. Decide per-op target precision (true = lower to f16, false = keep f32)
        std::unordered_map<OpId, bool> run_f16;
        std::unordered_map<std::string, int> w_f32_refs;
        std::unordered_map<std::string, int> w_f16_refs;

        size_t n_f16 = 0;
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            bool eligible = is_f16_eligible_op(op->op) && !is_f32_sensitive_op(op->op) &&
                            !extra_f32.contains(op->op) && !op_has_protected_weight(*op, protect);
            if (eligible && ctx.pgo) {
                if (const auto* st = ctx.pgo->find_for_op(*op, &fn); st && st->has_absmax()) {
                    if (st->in_absmax > fp16_safe_max || st->out_absmax > fp16_safe_max) {
                        eligible = false;
                        ctx.remarks.push_back(PassRemark{
                            RemarkKind::Missed, "graph-mixed-precision", fn.name, oid, op->op,
                            "kept F32 due to PGO absmax > fp16_safe_max (" +
                                std::to_string(static_cast<int64_t>(std::max(st->in_absmax, st->out_absmax))) + ")",
                            0.0, 0
                        });
                    }
                }
            }
            // Ensure op actually has at least one F32 floating output tensor to lower
            bool has_f32_out = false;
            for (TensorId ot : op->outputs) {
                const auto* tn = fn.get_tensor(ot);
                if (tn && tn->dtype == KIRI_DTYPE_F32) { has_f32_out = true; break; }
            }
            if (!has_f32_out) eligible = false;

            run_f16[oid] = eligible;
            if (eligible) ++n_f16;
            if (auto wit = op->weights.find("weight"); wit != op->weights.end()) {
                if (eligible) w_f16_refs[wit->second]++;
                else w_f32_refs[wit->second]++;
            }
        }
        if (n_f16 == 0) return PreservedAnalyses::all();

        // 2. Optionally downcast F32 dense weights used by F16 ops (copying if also referenced by F32 op)
        std::unordered_map<std::string, std::string> f16_weight_alias;
        if (convert_weights && ctx.weights) {
            for (OpId oid : fn.op_order) {
                OpNode* op = fn.get_op(oid);
                if (!op || !run_f16[oid]) continue;
                if (op->op != "linear" && op->op != "conv1d" && op->op != "conv2d" && op->op != "embedding") {
                    continue;
                }
                auto wit = op->weights.find("weight");
                if (wit == op->weights.end()) continue;
                const std::string& wkey = wit->second;
                if (auto ait = f16_weight_alias.find(wkey); ait != f16_weight_alias.end()) {
                    wit->second = ait->second;
                    continue;
                }
                const WeightTensor* wt = ctx.weights->find(wkey);
                if (!wt || wt->dtype != KIRI_DTYPE_F32) continue;
                auto wf = wt->to_f64();
                if (!wf) continue;
                WeightTensor wf16 = make_f16_tensor_from_f64(*wf, wt->shape);
                std::string new_key;
                if (w_f32_refs[wkey] == 0 && w_f16_refs[wkey] >= 1) {
                    new_key = ctx.weights->add_unique(wkey + ".f16", std::move(wf16));
                } else {
                    new_key = ctx.weights->add_unique(wkey + ".f16copy", std::move(wf16));
                }
                f16_weight_alias[wkey] = new_key;
                wit->second = new_key;
            }
        }

        // 3. Rebuild op_order inserting deduplicated cast ops cleanly in SSA order
        std::unordered_map<TensorId, TensorId> f32_to_f16;
        std::unordered_map<TensorId, TensorId> f16_to_f32;
        std::unordered_set<TensorId> orig_f32_outputs;
        for (TensorId tid : fn.output_ids) {
            const auto* tn = fn.get_tensor(tid);
            if (tn && tn->dtype == KIRI_DTYPE_F32) orig_f32_outputs.insert(tid);
        }

        auto old_order = fn.op_order;
        std::vector<OpId> new_order;
        new_order.reserve(old_order.size() * 2);

        auto make_cast = [&](TensorId src_tid, KiriDType dst_dt, std::unordered_map<TensorId, TensorId>& cache) -> TensorId {
            if (auto it = cache.find(src_tid); it != cache.end()) return it->second;
            const TensorNode* src_tn = fn.get_tensor(src_tid);
            if (!src_tn) return src_tid;
            TensorNode cast_tn;
            cast_tn.name = src_tn->name + (dst_dt == KIRI_DTYPE_F16 ? "_f16" : "_f32");
            cast_tn.dtype = dst_dt;
            cast_tn.shape = src_tn->shape;
            cast_tn.sym_shape = src_tn->sym_shape;
            cast_tn.recompute_bytes();
            TensorId dst_tid = fn.add_tensor(std::move(cast_tn));

            OpNode cop;
            cop.op = "cast";
            cop.inputs = {src_tid};
            cop.outputs = {dst_tid};
            json_set(cop.attrs, "dtype", make_json_string(std::string(dtype_to_ir_name(dst_dt))));
            OpId cid = fn.append_op(std::move(cop));
            new_order.push_back(cid);
            cache[src_tid] = dst_tid;
            return dst_tid;
        };

        size_t n_casts = 0;
        for (OpId oid : old_order) {
            OpNode* op0 = fn.get_op(oid);
            if (!op0 || !op0->alive) continue;
            const bool to_f16 = run_f16[oid];
            const KiriDType want_dt = to_f16 ? KIRI_DTYPE_F16 : KIRI_DTYPE_F32;
            const std::string op_name = op0->op;
            std::vector<TensorId> new_inputs = op0->inputs;
            std::vector<TensorId> outs = op0->outputs;

            for (size_t i = 0; i < new_inputs.size(); ++i) {
                if (is_integer_input_slot(op_name, i)) continue;
                TensorId in_tid = new_inputs[i];
                const TensorNode* in_tn = fn.get_tensor(in_tid);
                if (!in_tn || !is_floating_dtype(in_tn->dtype) || in_tn->dtype == want_dt) continue;
                if (want_dt == KIRI_DTYPE_F16 && in_tn->dtype == KIRI_DTYPE_F32) {
                    size_t before = f32_to_f16.size();
                    new_inputs[i] = make_cast(in_tid, KIRI_DTYPE_F16, f32_to_f16);
                    if (f32_to_f16.size() > before) ++n_casts;
                } else if (want_dt == KIRI_DTYPE_F32 && in_tn->dtype == KIRI_DTYPE_F16) {
                    size_t before = f16_to_f32.size();
                    new_inputs[i] = make_cast(in_tid, KIRI_DTYPE_F32, f16_to_f32);
                    if (f16_to_f32.size() > before) ++n_casts;
                }
            }

            // Re-fetch op after make_cast() since fn.ops may have reallocated!
            if (OpNode* op = fn.get_op(oid)) {
                op->inputs = std::move(new_inputs);
            }
            if (to_f16) {
                for (TensorId ot : outs) {
                    TensorNode* otn = fn.get_tensor(ot);
                    if (otn && otn->dtype == KIRI_DTYPE_F32) {
                        otn->dtype = KIRI_DTYPE_F16;
                        otn->recompute_bytes();
                    }
                }
            }
            new_order.push_back(oid);
        }

        if (keep_io_f32) {
            for (size_t k = 0; k < fn.output_ids.size(); ++k) {
                TensorId ot = fn.output_ids[k];
                const TensorNode* otn = fn.get_tensor(ot);
                if (otn && orig_f32_outputs.contains(ot) && otn->dtype == KIRI_DTYPE_F16) {
                    const std::string orig_out_name = otn->name;
                    size_t before = f16_to_f32.size();
                    TensorId cast_tid = make_cast(ot, KIRI_DTYPE_F32, f16_to_f32);
                    if (f16_to_f32.size() > before) {
                        ++n_casts;
                        if (TensorNode* inner = fn.get_tensor(ot)) inner->name = orig_out_name + "_f16";
                        if (TensorNode* outer = fn.get_tensor(cast_tid)) outer->name = orig_out_name;
                    }
                    fn.output_ids[k] = cast_tid;
                }
            }
        }

        fn.set_op_order(std::move(new_order));
        ctx.remarks.push_back(PassRemark{
            RemarkKind::Applied, "graph-mixed-precision", fn.name, INVALID_ID, "cast",
            "lowered " + std::to_string(n_f16) + " ops to F16 with " + std::to_string(n_casts) + " boundary casts",
            0.0, 0
        });
        return PreservedAnalyses::none();
    }
};

// =========================================================================
// Pass 3: Conv1d Channel Pruning, Pointwise Lowering & FP16 Pack (`graph-conv1d-opt`)
// =========================================================================

class GraphConv1dOptPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-conv1d-opt"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const bool lower_pw = ctx.get_opt_bool("lower_pointwise", true);
        const double budget = ctx.get_opt_double("budget", 1.0);
        const int req_align = ctx.get_opt_int("align", 0);
        const int align = req_align > 0 ? req_align : std::max(1, ctx.tti.spec().width_align);
        const int min_ch = std::max(1, ctx.get_opt_int("min_channels", 8));
        const bool pack_fp16 = ctx.get_opt_bool("pack_fp16", false);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');

        bool changed = false;

        // Sub-step 1: PGO-guided RD channel pruning on `conv1d_up -> [act/norm] -> [dw_conv1d] -> [act] -> conv1d_down`
        if (budget > 0.0 && budget < 1.0) {
            DefUseResult du = DefUseAnalysis::compute(fn, ctx.weights, ctx.tti, ctx.workload);
            struct ConvChain {
                OpId up_id = INVALID_ID;
                OpId dw_id = INVALID_ID;
                OpId down_id = INVALID_ID;
                std::vector<TensorId> mid_tensors;
                int64_t C_mid = 0;
                std::vector<double> scores;
            };
            std::vector<ConvChain> chains;
            std::unordered_set<OpId> used_ups;

            for (OpId dn_id : fn.op_order) {
                const OpNode* dn = fn.get_op(dn_id);
                if (!dn || !dn->alive || dn->op != "conv1d" || dn->inputs.empty()) continue;
                if (dn->attrs.get_int("groups", 1) != 1 || op_has_protected_weight(*dn, protect)) continue;

                // Walk backward through pointwise act / single depthwise conv1d
                std::vector<TensorId> mids;
                OpId dw_id = INVALID_ID;
                TensorId cur_t = dn->inputs[0];
                OpId up_id = INVALID_ID;
                for (int hops = 0; hops < 4; ++hops) {
                    if (du.use_count(cur_t) != 1) break;
                    OpId pid = du.get_producer(cur_t);
                    const OpNode* pop = fn.get_op(pid);
                    if (!pop || !pop->alive || pop->inputs.empty()) break;
                    if (pop->op == "conv1d") {
                        int64_t g = pop->attrs.get_int("groups", 1);
                        const auto* pw = pop->weights.contains("weight") ? ctx.weights->find(pop->weights.at("weight")) : nullptr;
                        if (!pw || pw->shape.size() != 3) break;
                        if (g == pw->shape[0] && dw_id == INVALID_ID && !op_has_protected_weight(*pop, protect)) {
                            // Depthwise conv1d in middle
                            dw_id = pid;
                            mids.push_back(cur_t);
                            cur_t = pop->inputs[0];
                            continue;
                        }
                        if (g == 1 && !used_ups.contains(pid) && !op_has_protected_weight(*pop, protect)) {
                            mids.push_back(cur_t);
                            up_id = pid;
                        }
                        break;
                    }
                    if (is_pointwise_act_or_norm(pop->op)) {
                        mids.push_back(cur_t);
                        cur_t = pop->inputs[0];
                        continue;
                    }
                    break;
                }
                if (up_id == INVALID_ID) continue;
                const OpNode* up = fn.get_op(up_id);
                const auto* w_up = ctx.weights->find(up->weights.at("weight"));
                const auto* w_dn = ctx.weights->find(dn->weights.at("weight"));
                if (!w_up || !w_dn || w_up->shape.size() != 3 || w_dn->shape.size() != 3) continue;
                int64_t C_mid = w_up->shape[0];
                if (C_mid != w_dn->shape[1] || C_mid <= min_ch) continue;
                auto wu_f = w_up->to_f64();
                auto wd_f = w_dn->to_f64();
                if (!wu_f || !wd_f) continue;

                std::vector<double> scores(static_cast<size_t>(C_mid), 0.0);
                const OpPgoStats* up_pgo = ctx.pgo ? ctx.pgo->find_for_op(*up, &fn) : nullptr;
                const OpPgoStats* dn_pgo = ctx.pgo ? ctx.pgo->find_for_op(*dn, &fn) : nullptr;
                const int64_t u_in = w_up->shape[1], u_k = w_up->shape[2];
                const int64_t d_out = w_dn->shape[0], d_k = w_dn->shape[2];
                for (int64_t c = 0; c < C_mid; ++c) {
                    double un = 0.0;
                    for (int64_t i = 0; i < u_in * u_k; ++i) {
                        double v = (*wu_f)[static_cast<size_t>(c * u_in * u_k + i)];
                        un += v * v;
                    }
                    double dn_n = 0.0;
                    for (int64_t o = 0; o < d_out; ++o) {
                        for (int64_t k = 0; k < d_k; ++k) {
                            double v = (*wd_f)[static_cast<size_t>((o * C_mid + c) * d_k + k)];
                            dn_n += v * v;
                        }
                    }
                    double act_s = 1.0;
                    if (up_pgo && static_cast<int64_t>(up_pgo->out_rms.size()) == C_mid) {
                        act_s = up_pgo->out_rms[static_cast<size_t>(c)];
                    } else if (dn_pgo && static_cast<int64_t>(dn_pgo->rms.size()) == C_mid) {
                        act_s = dn_pgo->rms[static_cast<size_t>(c)];
                    }
                    scores[static_cast<size_t>(c)] = std::max(0.0, act_s) * std::sqrt(un * dn_n);
                }
                used_ups.insert(up_id);
                chains.push_back(ConvChain{up_id, dw_id, dn_id, std::move(mids), C_mid, std::move(scores)});
            }

            if (!chains.empty()) {
                std::vector<SiteCandidates> rd_sites;
                double total_c = 0.0;
                for (size_t ci = 0; ci < chains.size(); ++ci) {
                    const auto& ch = chains[ci];
                    total_c += static_cast<double>(ch.C_mid);
                    std::vector<int64_t> order(static_cast<size_t>(ch.C_mid));
                    std::iota(order.begin(), order.end(), 0);
                    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                        return ch.scores[static_cast<size_t>(a)] > ch.scores[static_cast<size_t>(b)];
                    });
                    double sum_all = 0.0;
                    for (double s : ch.scores) sum_all += s;
                    sum_all = std::max(sum_all, 1e-12);

                    SiteCandidates sc;
                    sc.site_name = "conv_" + std::to_string(ci);
                    sc.weight = 1.0;
                    int64_t eff_align = (ch.C_mid >= 2 * align) ? align : 1;
                    int64_t lo = std::min<int64_t>(ch.C_mid, ((min_ch + eff_align - 1) / eff_align) * eff_align);
                    for (int64_t k = lo; k <= ch.C_mid; k += eff_align) {
                        double drop_s = 0.0;
                        for (int64_t j = k; j < ch.C_mid; ++j) drop_s += ch.scores[static_cast<size_t>(order[static_cast<size_t>(j)])];
                        sc.options.push_back(CandidateOption{
                            std::to_string(k), "conv1d_carve", static_cast<double>(k),
                            static_cast<double>(k), drop_s / sum_all, "{}"
                        });
                    }
                    if (sc.options.empty() || sc.options.back().option_id != std::to_string(ch.C_mid)) {
                        sc.options.push_back(CandidateOption{
                            std::to_string(ch.C_mid), "keep", static_cast<double>(ch.C_mid),
                            static_cast<double>(ch.C_mid), 0.0, "{}"
                        });
                    }
                    rd_sites.push_back(std::move(sc));
                }

                SolverConfig cfg;
                cfg.objective = OptObjective::Size;
                cfg.budget_cost = total_c * budget;
                auto sol = solve_global_rd(rd_sites, cfg);
                if (sol) {
                    for (size_t ci = 0; ci < chains.size(); ++ci) {
                        const auto& ch = chains[ci];
                        auto it = sol->selected_option_ids.find("conv_" + std::to_string(ci));
                        if (it == sol->selected_option_ids.end()) continue;
                        int64_t keep_k = std::stoll(it->second);
                        if (keep_k >= ch.C_mid || keep_k <= 0) continue;
                        std::vector<int64_t> order(static_cast<size_t>(ch.C_mid));
                        std::iota(order.begin(), order.end(), 0);
                        std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                            return ch.scores[static_cast<size_t>(a)] > ch.scores[static_cast<size_t>(b)];
                        });
                        std::vector<int64_t> keep_idx(order.begin(), order.begin() + keep_k);
                        std::sort(keep_idx.begin(), keep_idx.end());

                        OpNode* up = fn.get_op(ch.up_id);
                        OpNode* dn = fn.get_op(ch.down_id);
                        auto n_wu = slice_conv1d_weight(*ctx.weights->find(up->weights.at("weight")), &keep_idx, nullptr);
                        auto n_wd = slice_conv1d_weight(*ctx.weights->find(dn->weights.at("weight")), nullptr, &keep_idx);
                        if (!n_wu || !n_wd) continue;
                        up->weights["weight"] = ctx.weights->add_unique(up->weights["weight"], std::move(*n_wu));
                        dn->weights["weight"] = ctx.weights->add_unique(dn->weights["weight"], std::move(*n_wd));
                        if (auto bit = up->weights.find("bias"); bit != up->weights.end()) {
                            if (auto nb = slice_weight_rows_cols(*ctx.weights->find(bit->second), &keep_idx, nullptr)) {
                                bit->second = ctx.weights->add_unique(bit->second, std::move(*nb));
                            }
                        }
                        if (ch.dw_id != INVALID_ID) {
                            OpNode* dw = fn.get_op(ch.dw_id);
                            if (auto n_dw = slice_conv1d_weight(*ctx.weights->find(dw->weights.at("weight")), &keep_idx, nullptr)) {
                                dw->weights["weight"] = ctx.weights->add_unique(dw->weights["weight"], std::move(*n_dw));
                                json_set(dw->attrs, "groups", make_json_int(keep_k));
                            }
                            if (auto bit = dw->weights.find("bias"); bit != dw->weights.end()) {
                                if (auto nb = slice_weight_rows_cols(*ctx.weights->find(bit->second), &keep_idx, nullptr)) {
                                    bit->second = ctx.weights->add_unique(bit->second, std::move(*nb));
                                }
                            }
                        }
                        for (TensorId mt : ch.mid_tensors) {
                            TensorNode* tn = fn.get_tensor(mt);
                            if (tn && tn->shape.size() == 3) {
                                tn->shape[1] = keep_k;
                                tn->recompute_bytes();
                            }
                        }
                        changed = true;
                        ctx.remarks.push_back(PassRemark{
                            RemarkKind::Applied, "graph-conv1d-opt", fn.name, ch.up_id, "conv1d",
                            "carved conv1d channels " + std::to_string(ch.C_mid) + " -> " + std::to_string(keep_k),
                            0.0, 0
                        });
                    }
                }
            }
        }

        // Sub-step 2: Lower pointwise conv1d(K_w=1, stride=1, pad=0, dil=1, groups=1) -> transpose -> linear -> transpose
        if (lower_pw) {
            auto order_copy = fn.op_order;
            for (OpId oid : order_copy) {
                OpNode* op = fn.get_op(oid);
                if (!op || !op->alive || op->op != "conv1d") continue;
                if (op->inputs.size() != 1 || op->outputs.size() != 1) continue;
                if (op_has_protected_weight(*op, protect)) continue;
                int64_t stride = op->attrs.get_int("stride", 1);
                int64_t pad = op->attrs.get_int("padding", 0);
                int64_t dil = op->attrs.get_int("dilation", 1);
                int64_t groups = op->attrs.get_int("groups", 1);
                if (stride != 1 || pad != 0 || dil != 1 || groups != 1) continue;
                auto wit = op->weights.find("weight");
                if (wit == op->weights.end()) continue;
                const WeightTensor* wt = ctx.weights->find(wit->second);
                if (!wt || wt->shape.size() != 3 || wt->shape[2] != 1) continue;
                const TensorNode* in_tn = fn.get_tensor(op->inputs[0]);
                const TensorNode* out_tn = fn.get_tensor(op->outputs[0]);
                if (!in_tn || !out_tn || in_tn->shape.size() != 3 || out_tn->shape.size() != 3) continue;

                const int64_t B = in_tn->shape[0];
                const int64_t C_in = in_tn->shape[1];
                const int64_t L = in_tn->shape[2];
                const int64_t C_out = wt->shape[0];
                const KiriDType dt = in_tn->dtype;
                std::vector<std::string> sym_blc;
                if (in_tn->sym_shape.size() == 3) {
                    sym_blc = {in_tn->sym_shape[0], in_tn->sym_shape[2], in_tn->sym_shape[1]};
                }
                std::vector<std::string> sym_blo;
                if (out_tn->sym_shape.size() == 3) {
                    sym_blo = {out_tn->sym_shape[0], out_tn->sym_shape[2], out_tn->sym_shape[1]};
                }

                // Reshape weight [C_out, C_in, 1] -> [C_out, C_in]
                WeightTensor w2d = *wt;
                w2d.shape = {C_out, C_in};
                std::string w2d_key = ctx.weights->add_unique(wit->second + ".pw2d", std::move(w2d));
                std::string bias_key;
                if (auto bit = op->weights.find("bias"); bit != op->weights.end()) bias_key = bit->second;

                TensorId in_tid = op->inputs[0];
                TensorId out_tid = op->outputs[0];

                TensorNode tn_in_t;
                tn_in_t.name = in_tn->name + "_nwc";
                tn_in_t.dtype = dt;
                tn_in_t.shape = {B, L, C_in};
                tn_in_t.sym_shape = std::move(sym_blc);
                tn_in_t.recompute_bytes();
                TensorId tid_in_t = fn.add_tensor(std::move(tn_in_t));

                TensorNode tn_mid;
                tn_mid.name = out_tn->name + "_nwc";
                tn_mid.dtype = dt;
                tn_mid.shape = {B, L, C_out};
                tn_mid.sym_shape = std::move(sym_blo);
                tn_mid.recompute_bytes();
                TensorId tid_mid = fn.add_tensor(std::move(tn_mid));

                const int64_t perm[3] = {0, 2, 1};
                OpNode t1;
                t1.op = "transpose";
                t1.inputs = {in_tid};
                t1.outputs = {tid_in_t};
                json_set(t1.attrs, "perm", make_json_int_array(perm));

                OpNode lin;
                lin.op = "linear";
                lin.inputs = {tid_in_t};
                lin.outputs = {tid_mid};
                lin.weights["weight"] = std::move(w2d_key);
                if (!bias_key.empty()) lin.weights["bias"] = std::move(bias_key);

                OpNode t2;
                t2.op = "transpose";
                t2.inputs = {tid_mid};
                t2.outputs = {out_tid};
                json_set(t2.attrs, "perm", make_json_int_array(perm));

                OpId id_t1 = fn.insert_op_before(oid, std::move(t1));
                OpId id_lin = fn.insert_op_after(id_t1, std::move(lin));
                fn.insert_op_after(id_lin, std::move(t2));
                fn.erase_op(oid);
                changed = true;
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Applied, "graph-conv1d-opt", fn.name, id_lin, "linear",
                    "lowered pointwise conv1d(" + std::to_string(C_in) + "->" + std::to_string(C_out) +
                        ", K=1) to transpose->linear->transpose",
                    0.0, 0
                });
            }
        }

        // Sub-step 3: Optional FP16 weight packing for remaining conv1d weights
        if (pack_fp16) {
            for (OpId oid : fn.op_order) {
                OpNode* op = fn.get_op(oid);
                if (!op || !op->alive || op->op != "conv1d") continue;
                if (op_has_protected_weight(*op, protect)) continue;
                auto wit = op->weights.find("weight");
                if (wit == op->weights.end()) continue;
                const WeightTensor* wt = ctx.weights->find(wit->second);
                if (!wt || wt->dtype != KIRI_DTYPE_F32) continue;
                auto vals = wt->to_f64();
                if (!vals) continue;
                WeightTensor wf16 = make_f16_tensor_from_f64(*vals, wt->shape);
                size_t saved = wt->nbytes() - wf16.nbytes();
                wit->second = ctx.weights->add_unique(wit->second + ".f16", std::move(wf16));
                changed = true;
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Applied, "graph-conv1d-opt", fn.name, oid, "conv1d",
                    "packed conv1d weight to F16", 0.0, -static_cast<int64_t>(saved)
                });
            }
        }

        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 4: Graph IR Direct Depth / Sub-block Bypass (`graph-block-bypass`)
// =========================================================================

class GraphBlockBypassPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-block-bypass"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        const double max_ratio = ctx.get_opt_double("max_ratio", 0.0);
        const double keep_ratio = ctx.get_opt_double("keep_ratio", 1.0);
        const bool allow_const = ctx.get_opt_bool("allow_const", true);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');
        const auto rules = parse_bypass_rules(ctx.get_opt("rules", ""));

        if (max_ratio <= 0.0 && keep_ratio >= 1.0 && rules.empty()) {
            return PreservedAnalyses::all();
        }

        DefUseResult du = DefUseAnalysis::compute(fn, ctx.weights, ctx.tti, ctx.workload);
        std::unordered_set<TensorId> input_set(fn.input_ids.begin(), fn.input_ids.end());
        std::unordered_set<TensorId> output_set(fn.output_ids.begin(), fn.output_ids.end());

        struct BranchSite {
            OpId merge_id = INVALID_ID;
            TensorId x_tid = INVALID_ID;
            TensorId b_tid = INVALID_ID;
            TensorId y_tid = INVALID_ID;
            double alpha = 1.0;
            std::unordered_set<OpId> ops;
            double lat_saved = 0.0;
            int64_t weight_bytes = 0;
            double zero_dist = 1.0;
            double const_dist = 1.0;
            bool has_const_mean = false;
            std::vector<double> const_vec;
            std::string explicit_mode;
        };

        std::vector<BranchSite> sites;
        std::unordered_set<OpId> claimed_ops;

        for (OpId oid : fn.op_order) {
            const OpNode* merge = fn.get_op(oid);
            if (!merge || !merge->alive || merge->inputs.size() != 2 || merge->outputs.size() != 1) continue;
            if (merge->op != "add" && merge->op != "residual_add") continue;
            TensorId y_tid = merge->outputs[0];
            double alpha = (merge->op == "residual_add") ? merge->attrs.get_double("alpha", 1.0) : 1.0;

            const TensorNode* ta = fn.get_tensor(merge->inputs[0]);
            const TensorNode* tb = fn.get_tensor(merge->inputs[1]);
            if (!ta || !tb || ta->dtype != tb->dtype || ta->shape != tb->shape) continue;

            // Try either (x=in0, b=in1) or (x=in1, b=in0) for commutative `add`
            for (int side = 0; side < (merge->op == "add" ? 2 : 1); ++side) {
                TensorId x_tid = merge->inputs[static_cast<size_t>(side)];
                TensorId b_tid = merge->inputs[static_cast<size_t>(1 - side)];
                if (input_set.contains(b_tid) || du.use_count(b_tid) != 1 || output_set.contains(b_tid)) continue;

                // Backward BFS from b_tid stopping at x_tid
                std::unordered_set<OpId> sub_ops;
                std::unordered_set<TensorId> sub_defs;
                std::queue<TensorId> q;
                q.push(b_tid);
                bool ok = true;
                bool has_compute = false;
                while (!q.empty() && ok) {
                    TensorId t = q.front();
                    q.pop();
                    if (t == x_tid) continue;
                    if (input_set.contains(t)) { ok = false; break; }
                    OpId pid = du.get_producer(t);
                    if (pid == INVALID_ID) { ok = false; break; }
                    if (claimed_ops.contains(pid)) { ok = false; break; }
                    if (sub_ops.contains(pid)) continue;
                    const OpNode* pop = fn.get_op(pid);
                    if (!pop || !pop->alive) { ok = false; break; }
                    if (ctx.op_reg.has_trait(pop->op, OpTraits::Stateful) ||
                        !ctx.op_reg.has_trait(pop->op, OpTraits::Pure)) {
                        ok = false; break;
                    }
                    if (op_has_protected_weight(*pop, protect)) { ok = false; break; }
                    sub_ops.insert(pid);
                    if (is_compute_op_for_bypass(pop->op)) has_compute = true;
                    for (TensorId ot : pop->outputs) sub_defs.insert(ot);
                    for (TensorId it : pop->inputs) {
                        if (it != x_tid) q.push(it);
                    }
                }
                if (!ok || !has_compute || sub_ops.empty()) continue;

                // Verify single-exit: no internal tensor (other than b_tid) escapes sub_ops
                for (TensorId dt : sub_defs) {
                    if (dt == b_tid) continue;
                    if (output_set.contains(dt)) { ok = false; break; }
                    if (auto cit = du.consumers.find(dt); cit != du.consumers.end()) {
                        for (OpId uoid : cit->second) {
                            if (!sub_ops.contains(uoid)) { ok = false; break; }
                        }
                    }
                    if (!ok) break;
                }
                if (!ok) continue;

                // Gather cost & explicit rule match
                BranchSite bs;
                bs.merge_id = oid;
                bs.x_tid = x_tid;
                bs.b_tid = b_tid;
                bs.y_tid = y_tid;
                bs.alpha = alpha;
                bs.ops = std::move(sub_ops);

                std::string match_key;
                for (OpId soid : bs.ops) {
                    const OpNode* sop = fn.get_op(soid);
                    if (!sop) continue;
                    OpCost oc = ctx.tti.estimate_op_cost(fn, *sop, ctx.weights, ctx.workload);
                    bs.lat_saved += oc.latency_us;
                    bs.weight_bytes += static_cast<int64_t>(oc.weight_bytes);
                    if (match_key.empty()) match_key = resolve_pgo_prefix_for_op(*sop);
                    for (const auto& r : rules) {
                        if (bs.explicit_mode.empty()) {
                            for (const auto& [_, wk] : sop->weights) {
                                if (glob_match(r.pattern, wk)) { bs.explicit_mode = r.mode; break; }
                            }
                        }
                    }
                }

                // Vertical PGO scoring on branch exit (b_tid producer) and entry (x_tid consumer)
                const OpNode* b_prod = fn.get_op(du.get_producer(b_tid));
                const OpPgoStats* b_pgo = (ctx.pgo && b_prod) ? ctx.pgo->find_for_op(*b_prod, &fn) : nullptr;
                double in_rms_sq = 1.0;
                if (ctx.pgo) {
                    for (OpId soid : bs.ops) {
                        const OpNode* sop = fn.get_op(soid);
                        if (!sop || sop->inputs.empty() || sop->inputs[0] != x_tid) continue;
                        if (const auto* xp = ctx.pgo->find_for_op(*sop, &fn); xp && !xp->rms.empty()) {
                            double acc = 0.0;
                            for (double v : xp->rms) acc += v * v;
                            in_rms_sq = std::max(acc / static_cast<double>(xp->rms.size()), 1e-8);
                            break;
                        }
                    }
                }
                if (b_pgo && b_pgo->residual_ratio >= 0.0) {
                    bs.zero_dist = b_pgo->residual_ratio * b_pgo->residual_ratio;
                } else if (b_pgo && !b_pgo->out_rms.empty()) {
                    double acc = 0.0;
                    for (double v : b_pgo->out_rms) acc += v * v;
                    double mean_r2 = acc / static_cast<double>(b_pgo->out_rms.size());
                    bs.zero_dist = (alpha * alpha * mean_r2) / in_rms_sq;
                } else {
                    bs.zero_dist = 1.0;
                }
                if (allow_const && b_pgo && !b_pgo->out_mean.empty() && !b_pgo->out_var.empty()) {
                    double v_acc = 0.0;
                    for (double v : b_pgo->out_var) v_acc += v;
                    double mean_var = v_acc / static_cast<double>(b_pgo->out_var.size());
                    bs.const_dist = (alpha * alpha * mean_var) / in_rms_sq;
                    bs.has_const_mean = true;
                    bs.const_vec.reserve(b_pgo->out_mean.size());
                    for (double m : b_pgo->out_mean) bs.const_vec.push_back(alpha * m);
                }

                for (OpId soid : bs.ops) claimed_ops.insert(soid);
                claimed_ops.insert(oid);
                sites.push_back(std::move(bs));
                break;
            }
        }

        if (sites.empty()) return PreservedAnalyses::all();

        // Decide which sites to bypass and mode ("none" | "zero" | "const")
        std::vector<std::string> choice(sites.size(), "none");
        std::vector<size_t> rd_indices;
        for (size_t i = 0; i < sites.size(); ++i) {
            if (!sites[i].explicit_mode.empty()) {
                choice[i] = sites[i].explicit_mode;
            } else if (max_ratio > 0.0) {
                double z_ratio = std::sqrt(std::max(0.0, sites[i].zero_dist));
                double c_ratio = sites[i].has_const_mean ? std::sqrt(std::max(0.0, sites[i].const_dist)) : 1e9;
                if (z_ratio <= max_ratio && z_ratio <= c_ratio) {
                    choice[i] = "zero";
                } else if (allow_const && sites[i].has_const_mean && c_ratio <= max_ratio) {
                    choice[i] = "const";
                }
            } else if (keep_ratio < 1.0) {
                rd_indices.push_back(i);
            }
        }

        if (keep_ratio < 1.0 && !rd_indices.empty()) {
            std::vector<SiteCandidates> rd_sites;
            double total_lat = 0.0;
            for (size_t idx : rd_indices) {
                const auto& bs = sites[idx];
                total_lat += bs.lat_saved;
                SiteCandidates sc;
                sc.site_name = "blk_" + std::to_string(idx);
                sc.weight = 1.0;
                sc.options.push_back(CandidateOption{"none", "keep", bs.lat_saved, static_cast<double>(bs.weight_bytes), 0.0, "{}"});
                sc.options.push_back(CandidateOption{"zero", "bypass_zero", 0.0, 0.0, bs.zero_dist, "{}"});
                if (allow_const && bs.has_const_mean) {
                    sc.options.push_back(CandidateOption{"const", "bypass_const", 0.5, static_cast<double>(bs.const_vec.size() * 4), bs.const_dist, "{}"});
                }
                rd_sites.push_back(std::move(sc));
            }
            SolverConfig cfg;
            cfg.objective = OptObjective::Latency;
            cfg.budget_cost = total_lat * keep_ratio;
            if (auto sol = solve_global_rd(rd_sites, cfg)) {
                for (size_t idx : rd_indices) {
                    if (auto it = sol->selected_option_ids.find("blk_" + std::to_string(idx));
                        it != sol->selected_option_ids.end()) {
                        choice[idx] = it->second;
                    }
                }
            }
        }

        bool changed = false;
        std::unordered_map<TensorId, TensorId> tid_remap;
        auto resolve_tid = [&](TensorId t) -> TensorId {
            for (auto it = tid_remap.find(t); it != tid_remap.end(); it = tid_remap.find(t)) {
                if (it->second == t) break;
                t = it->second;
            }
            return t;
        };

        for (size_t i = 0; i < sites.size(); ++i) {
            const std::string& mode = choice[i];
            if (mode == "none") continue;
            const auto& bs = sites[i];
            if (mode == "const" && (!bs.has_const_mean || !ctx.weights)) {
                continue;
            }
            const TensorId eff_x = resolve_tid(bs.x_tid);
            if (mode == "zero") {
                fn.replace_all_uses_with(bs.y_tid, eff_x);
                for (TensorId& oid_ref : fn.output_ids) {
                    if (oid_ref == bs.y_tid) oid_ref = eff_x;
                }
                tid_remap[bs.y_tid] = eff_x;
                fn.erase_op(bs.merge_id);
            } else {
                const TensorNode* y_tn = fn.get_tensor(bs.y_tid);
                if (!y_tn || y_tn->shape.empty()) continue;
                int64_t D = y_tn->shape.back();
                if (static_cast<int64_t>(bs.const_vec.size()) != D) continue;
                std::vector<int64_t> c_shape(y_tn->shape.size(), 1);
                c_shape.back() = D;
                auto cwt = WeightTensor::from_f64(bs.const_vec, c_shape, y_tn->dtype);
                if (!cwt) continue;
                std::string ckey = ctx.weights->add_unique("bypass_const_" + fn.name + "_" + std::to_string(bs.merge_id), std::move(*cwt));

                TensorNode c_tn;
                c_tn.name = "bypass_const_" + std::to_string(bs.merge_id);
                c_tn.dtype = y_tn->dtype;
                c_tn.shape = c_shape;
                c_tn.recompute_bytes();
                TensorId c_tid = fn.add_tensor(std::move(c_tn));

                OpNode cop;
                cop.op = "constant";
                cop.outputs = {c_tid};
                cop.weights["value"] = std::move(ckey);
                fn.insert_op_before(bs.merge_id, std::move(cop));

                OpNode* merge = fn.get_op(bs.merge_id);
                merge->op = "add";
                merge->inputs = {eff_x, c_tid};
                json_erase(merge->attrs, "alpha");
            }
            for (OpId soid : bs.ops) {
                fn.erase_op(soid);
            }
            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "graph-block-bypass", fn.name, bs.merge_id, mode == "zero" ? "bypass_zero" : "bypass_const",
                "bypassed residual block (" + std::to_string(bs.ops.size()) + " ops) via " + mode,
                -bs.lat_saved, -bs.weight_bytes
            });
        }

        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 5: Offline Graph IR Inter-Layer Loop Folding (`graph-loop-fold`)
// =========================================================================

class GraphLoopFoldPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-loop-fold"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const double min_cosine = ctx.get_opt_double("min_cosine", 0.75);
        const int max_folds = static_cast<int>(ctx.get_opt_double("max_folds", -1.0));
        const int max_cluster_size = std::max(2, static_cast<int>(ctx.get_opt_double("max_cluster_size", 2.0)));
        const int max_distance = std::max(1, static_cast<int>(ctx.get_opt_double("max_distance", 1.0)));
        const bool keep_own_norms = ctx.get_opt_bool("keep_own_norms", true);
        const bool align_gauge = ctx.get_opt_bool("align_gauge", true);
        const bool use_centroid = ctx.get_opt_bool("centroid", false);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');

        if (max_folds == 0) return PreservedAnalyses::all();

        DefUseResult du = DefUseAnalysis::compute(fn, ctx.weights, ctx.tti, ctx.workload);
        std::unordered_set<TensorId> input_set(fn.input_ids.begin(), fn.input_ids.end());
        std::unordered_set<TensorId> output_set(fn.output_ids.begin(), fn.output_ids.end());

        struct ResBlock {
            OpId merge_id = INVALID_ID;
            TensorId x_tid = INVALID_ID;
            TensorId y_tid = INVALID_ID;
            std::vector<OpId> ordered_ops;
            std::string signature;
        };

        std::unordered_map<OpId, size_t> op_pos;
        for (size_t i = 0; i < fn.op_order.size(); ++i) op_pos[fn.op_order[i]] = i;

        std::vector<ResBlock> blocks;
        std::unordered_set<OpId> claimed_ops;

        for (OpId oid : fn.op_order) {
            const OpNode* merge = fn.get_op(oid);
            if (!merge || !merge->alive || merge->inputs.size() != 2 || merge->outputs.size() != 1) continue;
            if (merge->op != "add" && merge->op != "residual_add") continue;
            const TensorNode* ta = fn.get_tensor(merge->inputs[0]);
            const TensorNode* tb = fn.get_tensor(merge->inputs[1]);
            if (!ta || !tb || ta->dtype != tb->dtype || ta->shape != tb->shape) continue;

            for (int side = 0; side < (merge->op == "add" ? 2 : 1); ++side) {
                TensorId x_tid = merge->inputs[static_cast<size_t>(side)];
                TensorId b_tid = merge->inputs[static_cast<size_t>(1 - side)];
                if (input_set.contains(b_tid) || du.use_count(b_tid) != 1 || output_set.contains(b_tid)) continue;

                std::unordered_set<OpId> sub_ops;
                std::unordered_set<TensorId> sub_defs;
                std::queue<TensorId> q;
                q.push(b_tid);
                bool ok = true;
                bool has_linear = false;
                while (!q.empty() && ok) {
                    TensorId t = q.front();
                    q.pop();
                    if (t == x_tid) continue;
                    if (input_set.contains(t)) { ok = false; break; }
                    OpId pid = du.get_producer(t);
                    if (pid == INVALID_ID || claimed_ops.contains(pid)) { ok = false; break; }
                    if (sub_ops.contains(pid)) continue;
                    const OpNode* pop = fn.get_op(pid);
                    if (!pop || !pop->alive) { ok = false; break; }
                    if (ctx.op_reg.has_trait(pop->op, OpTraits::Stateful) ||
                        !ctx.op_reg.has_trait(pop->op, OpTraits::Pure)) {
                        ok = false; break;
                    }
                    if (op_has_protected_weight(*pop, protect)) { ok = false; break; }
                    sub_ops.insert(pid);
                    if (pop->op == "linear" || pop->op == "w4_linear" || pop->op == "w8_linear" ||
                        pop->op == "e8_linear" || pop->op == "trellis_linear") {
                        has_linear = true;
                    }
                    for (TensorId ot : pop->outputs) sub_defs.insert(ot);
                    for (TensorId it : pop->inputs) {
                        if (it != x_tid) q.push(it);
                    }
                }
                if (!ok || !has_linear || sub_ops.empty()) continue;

                for (TensorId dt : sub_defs) {
                    if (dt == b_tid) continue;
                    if (output_set.contains(dt)) { ok = false; break; }
                    if (auto cit = du.consumers.find(dt); cit != du.consumers.end()) {
                        for (OpId uoid : cit->second) {
                            if (!sub_ops.contains(uoid)) { ok = false; break; }
                        }
                    }
                    if (!ok) break;
                }
                if (!ok) continue;

                ResBlock rb;
                rb.merge_id = oid;
                rb.x_tid = x_tid;
                rb.y_tid = merge->outputs[0];
                rb.ordered_ops.assign(sub_ops.begin(), sub_ops.end());
                std::sort(rb.ordered_ops.begin(), rb.ordered_ops.end(), [&](OpId a, OpId b) {
                    return op_pos[a] < op_pos[b];
                });

                std::string sig;
                for (OpId soid : rb.ordered_ops) {
                    const OpNode* sop = fn.get_op(soid);
                    sig += sop->op;
                    sig += "(";
                    for (const auto& [wslot, wkey] : sop->weights) {
                        sig += wslot + ":";
                        if (const auto* wt = ctx.weights->find(wkey)) {
                            for (int64_t d : wt->shape) sig += std::to_string(d) + "x";
                            sig += std::to_string(static_cast<int>(wt->dtype));
                        }
                        sig += ",";
                    }
                    sig += ");";
                }
                rb.signature = std::move(sig);
                for (OpId soid : rb.ordered_ops) claimed_ops.insert(soid);
                blocks.push_back(std::move(rb));
                break;
            }
        }

        if (blocks.size() < 2) return PreservedAnalyses::all();

        auto weight_to_f32 = [](const WeightTensor* wt) -> std::vector<float> {
            if (!wt) return {};
            auto vals = wt->to_f64();
            if (!vals) return {};
            std::vector<float> out(vals->size());
            for (size_t i = 0; i < vals->size(); ++i) out[i] = static_cast<float>((*vals)[i]);
            return out;
        };

        auto cosine_f32 = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
            if (a.size() != b.size() || a.empty()) return 0.0;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double x = a[i], y = b[i];
                dot += x * y; na += x * x; nb += y * y;
            }
            double den = std::sqrt(na * nb);
            return (den > 1e-12) ? (dot / den) : 0.0;
        };

        struct PairEval {
            size_t base_idx = 0;
            size_t tgt_idx = 0;
            double eff_cos = 0.0;
            std::vector<size_t> dense_lin_idxs;
            std::vector<std::vector<float>> aligned_weights; // parallel to dense_lin_idxs when centroid enabled
        };

        auto eval_pair = [&](size_t b_i, size_t t_i) -> PairEval {
            PairEval pe;
            pe.base_idx = b_i;
            pe.tgt_idx = t_i;
            const ResBlock& base_b = blocks[b_i];
            const ResBlock& tgt_b = blocks[t_i];
            if (base_b.signature != tgt_b.signature || base_b.ordered_ops.size() != tgt_b.ordered_ops.size()) {
                return pe;
            }
            double cos_sum = 0.0;
            int cos_cnt = 0;
            std::vector<std::vector<float>> base_f32s, tgt_f32s;
            std::vector<std::vector<int64_t>> shapes;
            for (size_t k = 0; k < base_b.ordered_ops.size(); ++k) {
                const OpNode* bo = fn.get_op(base_b.ordered_ops[k]);
                const OpNode* to = fn.get_op(tgt_b.ordered_ops[k]);
                if (!bo || !to || bo->op != "linear") continue;
                auto b_it = bo->weights.find("weight");
                auto t_it = to->weights.find("weight");
                if (b_it == bo->weights.end() || t_it == to->weights.end()) continue;
                const auto* bwt = ctx.weights->find(b_it->second);
                const auto* twt = ctx.weights->find(t_it->second);
                auto wb = weight_to_f32(bwt);
                auto wt = weight_to_f32(twt);
                if (!wb.empty() && wb.size() == wt.size() && bwt && bwt->shape.size() == 2) {
                    cos_sum += cosine_f32(wb, wt);
                    cos_cnt += 1;
                    pe.dense_lin_idxs.push_back(k);
                    base_f32s.push_back(std::move(wb));
                    tgt_f32s.push_back(std::move(wt));
                    shapes.push_back(bwt->shape);
                }
            }
            pe.eff_cos = (cos_cnt > 0) ? (cos_sum / cos_cnt) : 0.0;
            if (use_centroid) pe.aligned_weights = tgt_f32s;

            if (align_gauge && pe.dense_lin_idxs.size() == 3 &&
                shapes[0] == shapes[1] && shapes[0][0] == shapes[2][1] && shapes[0][1] == shapes[2][0]) {
                const int d_ff = static_cast<int>(shapes[0][0]);
                const int d_model = static_cast<int>(shapes[0][1]);
                auto al = align_gated_mlp_f32(
                    base_f32s[0].data(), base_f32s[1].data(), base_f32s[2].data(),
                    tgt_f32s[0].data(), tgt_f32s[1].data(), tgt_f32s[2].data(),
                    d_ff, d_model, /*allow_signed_scale=*/true
                );
                if (al.w_cos_after > pe.eff_cos) {
                    pe.eff_cos = al.w_cos_after;
                    if (use_centroid && static_cast<int>(al.perm.size()) == d_ff) {
                        std::vector<float> a0(base_f32s[0].size()), a1(base_f32s[1].size()), a2(base_f32s[2].size());
                        for (int r = 0; r < d_ff; ++r) {
                            const int j = al.perm[static_cast<size_t>(r)];
                            const float gg = al.g_gate[static_cast<size_t>(r)];
                            const float go = al.g_out[static_cast<size_t>(r)];
                            for (int c = 0; c < d_model; ++c) {
                                a0[static_cast<size_t>(r) * d_model + c] = tgt_f32s[0][static_cast<size_t>(j) * d_model + c];
                                a1[static_cast<size_t>(r) * d_model + c] = tgt_f32s[1][static_cast<size_t>(j) * d_model + c] * gg;
                                a2[static_cast<size_t>(c) * d_ff + r] = tgt_f32s[2][static_cast<size_t>(c) * d_ff + j] * go;
                            }
                        }
                        pe.aligned_weights = {std::move(a0), std::move(a1), std::move(a2)};
                    }
                }
            } else if (align_gauge && pe.dense_lin_idxs.size() == 2 &&
                       shapes[0][0] == shapes[1][1] && shapes[0][1] == shapes[1][0]) {
                const int d_ff = static_cast<int>(shapes[0][0]);
                const int d_model = static_cast<int>(shapes[0][1]);
                auto perm = align_plain_ffn_f32(
                    base_f32s[0].data(), base_f32s[1].data(),
                    tgt_f32s[0].data(), tgt_f32s[1].data(),
                    d_ff, d_model
                );
                if (static_cast<int>(perm.size()) == d_ff) {
                    std::vector<float> a0(base_f32s[0].size()), a1(base_f32s[1].size());
                    for (int r = 0; r < d_ff; ++r) {
                        const int j = perm[static_cast<size_t>(r)];
                        for (int c = 0; c < d_model; ++c) {
                            a0[static_cast<size_t>(r) * d_model + c] = tgt_f32s[0][static_cast<size_t>(j) * d_model + c];
                            a1[static_cast<size_t>(c) * d_ff + r] = tgt_f32s[1][static_cast<size_t>(c) * d_ff + j];
                        }
                    }
                    double c_after = 0.5 * (cosine_f32(base_f32s[0], a0) + cosine_f32(base_f32s[1], a1));
                    if (c_after > pe.eff_cos) {
                        pe.eff_cos = c_after;
                        if (use_centroid) pe.aligned_weights = {std::move(a0), std::move(a1)};
                    }
                }
            } else if (align_gauge && pe.dense_lin_idxs.size() == 4 &&
                       shapes[1] == shapes[2] && shapes[0][1] == shapes[1][1] &&
                       shapes[0][0] == shapes[3][1] && shapes[0][0] % shapes[1][0] == 0) {
                const int q_dim = static_cast<int>(shapes[0][0]);
                const int kv_dim = static_cast<int>(shapes[1][0]);
                const int d_in = static_cast<int>(shapes[0][1]);
                const int d_out = static_cast<int>(shapes[3][0]);
                int head_dim = 0;
                for (int cand_dh : {128, 64, 32, 16, 8}) {
                    if (kv_dim % cand_dh == 0 && q_dim % cand_dh == 0 && (kv_dim / cand_dh) >= 2) {
                        head_dim = cand_dh;
                        break;
                    }
                }
                if (head_dim > 0) {
                    const int nq = q_dim / head_dim;
                    const int nkv = kv_dim / head_dim;
                    auto al = align_attention_qkv_o_f32(
                        base_f32s[0].data(), base_f32s[1].data(), base_f32s[2].data(), base_f32s[3].data(),
                        tgt_f32s[0].data(), tgt_f32s[1].data(), tgt_f32s[2].data(), tgt_f32s[3].data(),
                        nq, nkv, head_dim, d_in, d_out
                    );
                    if (al.w_cos_after > pe.eff_cos) {
                        pe.eff_cos = al.w_cos_after;
                        if (use_centroid && static_cast<int>(al.q_perm.size()) == nq && static_cast<int>(al.kv_perm.size()) == nkv) {
                            std::vector<float> aq(base_f32s[0].size()), ak(base_f32s[1].size()),
                                               av(base_f32s[2].size()), ao(base_f32s[3].size());
                            const size_t hd_in = static_cast<size_t>(head_dim) * d_in;
                            for (int h = 0; h < nq; ++h) {
                                const int ht = al.q_perm[static_cast<size_t>(h)];
                                std::copy_n(tgt_f32s[0].data() + static_cast<size_t>(ht) * hd_in, hd_in,
                                            aq.data() + static_cast<size_t>(h) * hd_in);
                                for (int r = 0; r < d_out; ++r) {
                                    std::copy_n(tgt_f32s[3].data() + static_cast<size_t>(r) * q_dim + static_cast<size_t>(ht) * head_dim,
                                                head_dim,
                                                ao.data() + static_cast<size_t>(r) * q_dim + static_cast<size_t>(h) * head_dim);
                                }
                            }
                            for (int h = 0; h < nkv; ++h) {
                                const int ht = al.kv_perm[static_cast<size_t>(h)];
                                std::copy_n(tgt_f32s[1].data() + static_cast<size_t>(ht) * hd_in, hd_in,
                                            ak.data() + static_cast<size_t>(h) * hd_in);
                                std::copy_n(tgt_f32s[2].data() + static_cast<size_t>(ht) * hd_in, hd_in,
                                            av.data() + static_cast<size_t>(h) * hd_in);
                            }
                            pe.aligned_weights = {std::move(aq), std::move(ak), std::move(av), std::move(ao)};
                        }
                    }
                }
            }
            return pe;
        };

        std::vector<PairEval> candidates;
        for (size_t b_i = 0; b_i < blocks.size(); ++b_i) {
            const size_t t_end = std::min(blocks.size(), b_i + static_cast<size_t>(max_distance) + 1);
            for (size_t t_i = b_i + 1; t_i < t_end; ++t_i) {
                if (blocks[b_i].signature != blocks[t_i].signature) continue;
                auto pe = eval_pair(b_i, t_i);
                if (pe.eff_cos >= min_cosine) candidates.push_back(std::move(pe));
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const PairEval& a, const PairEval& b) {
            if (a.eff_cos != b.eff_cos) return a.eff_cos > b.eff_cos;
            const size_t da = a.tgt_idx - a.base_idx;
            const size_t db = b.tgt_idx - b.base_idx;
            if (da != db) return da < db;
            if (a.base_idx != b.base_idx) return a.base_idx < b.base_idx;
            return a.tgt_idx < b.tgt_idx;
        });

        bool changed = false;
        int folded_count = 0;
        std::unordered_set<size_t> folded_targets;
        std::unordered_set<size_t> bases_used;
        std::unordered_map<size_t, std::vector<PairEval>> cluster_followers;

        for (auto& pe : candidates) {
            if (max_folds > 0 && folded_count >= max_folds) break;
            if (folded_targets.contains(pe.tgt_idx) || bases_used.contains(pe.tgt_idx)) continue;
            if (folded_targets.contains(pe.base_idx)) continue;
            auto& fls = cluster_followers[pe.base_idx];
            if (static_cast<int>(fls.size()) >= max_cluster_size - 1) continue;
            folded_targets.insert(pe.tgt_idx);
            bases_used.insert(pe.base_idx);
            fls.push_back(std::move(pe));
            folded_count += 1;
        }

        for (const auto& [b_i, fls] : cluster_followers) {
            if (fls.empty()) continue;
            const ResBlock& base_b = blocks[b_i];

            // Optional Centroid merge: replace base linear weights with mean of base + aligned followers
            if (use_centroid && !fls[0].dense_lin_idxs.empty()) {
                const auto& lin_idxs = fls[0].dense_lin_idxs;
                const double inv_n = 1.0 / static_cast<double>(1 + fls.size());
                for (size_t li = 0; li < lin_idxs.size(); ++li) {
                    const OpNode* bo = fn.get_op(base_b.ordered_ops[lin_idxs[li]]);
                    if (!bo) continue;
                    auto b_it = bo->weights.find("weight");
                    if (b_it == bo->weights.end()) continue;
                    auto wit = ctx.weights->tensors.find(b_it->second);
                    if (wit == ctx.weights->tensors.end()) continue;
                    WeightTensor* bwt = &wit->second;
                    auto acc_opt = bwt->to_f64();
                    if (!acc_opt) continue;
                    auto& acc = *acc_opt;
                    bool all_ok = true;
                    for (const auto& pe : fls) {
                        if (li >= pe.aligned_weights.size() || pe.aligned_weights[li].size() != acc.size()) {
                            all_ok = false;
                            break;
                        }
                        for (size_t e = 0; e < acc.size(); ++e) {
                            acc[e] += static_cast<double>(pe.aligned_weights[li][e]);
                        }
                    }
                    if (!all_ok) continue;
                    for (double& v : acc) v *= inv_n;
                    if (auto new_wt = WeightTensor::from_f64(acc, bwt->shape, bwt->dtype)) {
                        *bwt = std::move(*new_wt);
                    }
                }
            }

            for (const auto& pe : fls) {
                const ResBlock& tgt_b = blocks[pe.tgt_idx];
                int64_t bytes_saved = 0;
                bool rewrote_any = false;
                for (size_t k = 0; k < base_b.ordered_ops.size(); ++k) {
                    const OpNode* bo = fn.get_op(base_b.ordered_ops[k]);
                    OpNode* to = fn.get_op(tgt_b.ordered_ops[k]);
                    if (!bo || !to) continue;
                    if (keep_own_norms && ctx.op_reg.has_trait(to->op, OpTraits::NormLike)) continue;
                    for (const auto& [slot, b_wkey] : bo->weights) {
                        auto tit = to->weights.find(slot);
                        if (tit != to->weights.end() && tit->second != b_wkey) {
                            if (const auto* tw = ctx.weights->find(tit->second)) {
                                bytes_saved += static_cast<int64_t>(tw->nbytes());
                            }
                            tit->second = b_wkey;
                            rewrote_any = true;
                        }
                    }
                }
                if (rewrote_any) {
                    changed = true;
                    ctx.remarks.push_back(PassRemark{
                        RemarkKind::Applied, "graph-loop-fold", fn.name, tgt_b.merge_id, "loop_fold",
                        "folded isomorphic block " + std::to_string(pe.tgt_idx) + " onto base " +
                            std::to_string(pe.base_idx) + " (cos=" + std::to_string(pe.eff_cos) +
                            (use_centroid ? ", centroid" : "") + ")",
                        0.0, -bytes_saved
                    });
                }
            }
        }

        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

} // namespace

void register_vertical_passes(PassRegistry& pass_reg) {
    pass_reg.register_module_pass<GraphQuantizeEmbedPass>(
        {"graph-quantize-embed", {"quantize-embed", "quantize-lm-head"}, PassPhase::Legalize,
         "Native W4/W8/E8 quantization for embedding and tied lm_head (single shared buffer)", true, 2});
    pass_reg.register_function_pass<GraphMixedPrecisionPass>(
        {"graph-mixed-precision", {"auto-fp16", "mixed-precision"}, PassPhase::Layout,
         "PGO absmax-guarded automatic FP16 lowering (F32-safe norms/I/O)", false, 2});
    pass_reg.register_function_pass<GraphConv1dOptPass>(
        {"graph-conv1d-opt", {"conv1d-opt", "conv1d-carve"}, PassPhase::Structural,
         "Conv1d PGO RD channel pruning, pointwise->linear lowering & FP16 weight packing", false, 2});
    pass_reg.register_function_pass<GraphBlockBypassPass>(
        {"graph-block-bypass", {"depth-bypass", "subblock-bypass"}, PassPhase::Structural,
         "Graph IR direct Depth / Sub-block Bypass (zero / const) guided by PGO", false, 2});
    pass_reg.register_function_pass<GraphLoopFoldPass>(
        {"graph-loop-fold", {"loop-fold", "inter-layer-loop-fold"}, PassPhase::Structural,
         "Automatic isomorphic residual block detection, gauge alignment, and inter-layer weight loop folding", false, 2});
}

} // namespace kiri::compiler
