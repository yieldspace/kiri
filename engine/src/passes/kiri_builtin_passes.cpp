#include "kiri_builtin_passes.hpp"
#include "kiri_quant_passes.hpp"
#include "kiri_vertical_passes.hpp"
#include "../kiri_pgo.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace kiri::compiler {

namespace {

bool has_fused_act(const OpNode& op) {
    std::string a = op.attrs.get_string("fused_act", "");
    return !a.empty() && a != "none";
}

bool has_fused_residual(const OpNode& op) {
    return op.attrs.get_bool("fused_residual", false);
}

std::vector<int64_t> get_perm_attr(const OpNode& op, size_t rank) {
    kiri::Vec<int64_t> raw;
    if (op.attrs.get_int_array("perm", raw) || op.attrs.get_int_array("dims", raw)) {
        return std::vector<int64_t>(raw.begin(), raw.end());
    }
    if (rank == 2) return {1, 0};
    std::vector<int64_t> p(rank);
    for (size_t i = 0; i < rank; ++i) p[i] = static_cast<int64_t>(i);
    return p;
}

bool is_identity_perm(const std::vector<int64_t>& perm) {
    for (size_t i = 0; i < perm.size(); ++i) {
        if (perm[i] != static_cast<int64_t>(i)) return false;
    }
    return true;
}

// =========================================================================
// 1. Dead Code Elimination (`dce`)
// =========================================================================

class DcePass final : public FunctionPass {
public:
    std::string_view name() const override { return "dce"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        std::unordered_set<TensorId> live_tensors(fn.output_ids.begin(), fn.output_ids.end());
        std::unordered_set<OpId> live_ops;
        std::queue<OpId> work;

        auto mark_op = [&](OpId oid) {
            if (oid == INVALID_ID || !live_ops.insert(oid).second) return;
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) return;
            for (TensorId tid : op->inputs) {
                if (live_tensors.insert(tid).second) {
                    OpId prod = du.get_producer(tid);
                    if (prod != INVALID_ID) work.push(prod);
                }
            }
        };

        for (TensorId tid : fn.output_ids) {
            OpId prod = du.get_producer(tid);
            if (prod != INVALID_ID) work.push(prod);
        }
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            if (ctx.op_reg.has_trait(op->op, OpTraits::Stateful)) work.push(oid);
        }
        while (!work.empty()) {
            OpId cur = work.front();
            work.pop();
            mark_op(cur);
        }

        std::vector<OpId> to_erase;
        for (OpId oid : fn.op_order) {
            if (!live_ops.contains(oid)) to_erase.push_back(oid);
        }
        if (to_erase.empty()) return PreservedAnalyses::all();

        for (OpId oid : to_erase) {
            const OpNode* op = fn.get_op(oid);
            std::string op_name = op ? op->op : "";
            fn.erase_op(oid);
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "dce", fn.name, oid, op_name, "eliminated dead op", 0.0, 0
            });
        }
        return PreservedAnalyses::none();
    }
};

// =========================================================================
// 2. Identity Elimination (`identity-elim`, pattern-driven)
// =========================================================================

class IdentityElimPass final : public FunctionPass {
public:
    std::string_view name() const override { return "identity-elim"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        PatternSet ps = PatternRegistry::global().get_group("canonicalize");
        if (ps.empty()) {
            ps.add_lambda("nop_scale", 3, [](IRFunction& f, OpId oid, PatternRewriter& rw) {
                const OpNode* op = f.get_op(oid);
                if (!op || op->op != "scale" || op->inputs.size() != 1) return false;
                double alpha = op->attrs.get_double("alpha", 1.0);
                double bias = op->attrs.get_double("bias", 0.0);
                if (std::abs(alpha - 1.0) > 1e-12 || std::abs(bias) > 1e-12) return false;
                rw.emit_remark(RemarkKind::Applied, oid, "scale", "eliminated scale(1.0, 0.0)");
                rw.replace_op_with_tensor(oid, op->inputs[0]);
                return true;
            });
        }
        return GreedyPatternRewriteDriver::run(
            fn, ctx.weights, ctx.tti, ctx.workload, ctx.op_reg, ctx.am, ctx.remarks, name(), std::move(ps), 8
        );
    }
};

// =========================================================================
// 3. Common Subexpression Elimination (`cse`)
// =========================================================================

class CsePass final : public FunctionPass {
public:
    std::string_view name() const override { return "cse"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        std::unordered_map<std::string, TensorId> seen;
        std::vector<std::pair<OpId, TensorId>> replacements;

        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || op->outputs.size() != 1) continue;
            if (!ctx.op_reg.has_trait(op->op, OpTraits::Pure)) continue;

            std::vector<TensorId> ins = op->inputs;
            if (ctx.op_reg.has_trait(op->op, OpTraits::Commutative)) {
                std::sort(ins.begin(), ins.end());
            }

            std::string key = op->op + "|in:";
            for (TensorId t : ins) key += std::to_string(t) + ",";
            key += "|w:";
            for (const auto& [slot, wkey] : op->weights) key += slot + "=" + wkey + ",";
            key += "|a:" + json_canonical_string(op->attrs);

            if (auto it = seen.find(key); it != seen.end()) {
                replacements.emplace_back(oid, it->second);
            } else {
                seen.emplace(std::move(key), op->outputs[0]);
            }
        }

        if (replacements.empty()) return PreservedAnalyses::all();
        for (auto [oid, canon_tid] : replacements) {
            const OpNode* op = fn.get_op(oid);
            std::string op_name = op ? op->op : "";
            TensorId old_tid = op && !op->outputs.empty() ? op->outputs[0] : INVALID_ID;
            if (old_tid != INVALID_ID) {
                fn.replace_all_uses_with(old_tid, canon_tid);
            }
            fn.erase_op(oid);
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "cse", fn.name, oid, op_name, "merged duplicate pure op", 0.0, 0
            });
        }
        return PreservedAnalyses::none();
    }
};

// =========================================================================
// 4. Algebraic Simplification (`algebraic-simplify`, pattern-driven)
// =========================================================================

class AlgebraicSimplifyPass final : public FunctionPass {
public:
    std::string_view name() const override { return "algebraic-simplify"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        PatternSet ps = PatternRegistry::global().get_group("algebraic");
        if (ps.empty()) {
            return PreservedAnalyses::all();
        }
        return GreedyPatternRewriteDriver::run(
            fn, ctx.weights, ctx.tti, ctx.workload, ctx.op_reg, ctx.am, ctx.remarks, name(), std::move(ps), 8
        );
    }
};

// =========================================================================
// 5. Conv + BatchNorm Folding (`conv-bn-fold`)
// =========================================================================

class ConvBnFoldPass final : public FunctionPass {
public:
    std::string_view name() const override { return "conv-bn-fold"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        bool changed = false;

        std::vector<OpId> snapshot = fn.op_order;
        for (OpId bn_id : snapshot) {
            OpNode* bn = fn.get_op(bn_id);
            if (!bn || !bn->alive || bn->op != "batch_norm" || bn->inputs.size() != 1 || bn->outputs.size() != 1) {
                continue;
            }
            TensorId mid_tid = bn->inputs[0];
            if (du.single_consumer(mid_tid) != bn_id) continue;
            OpId conv_id = du.get_producer(mid_tid);
            OpNode* conv = fn.get_op(conv_id);
            if (!conv || !conv->alive || (conv->op != "conv1d" && conv->op != "conv2d") || conv->outputs.size() != 1) {
                continue;
            }
            auto cw_it = conv->weights.find("weight");
            auto rm_it = bn->weights.find("running_mean");
            auto rv_it = bn->weights.find("running_var");
            if (cw_it == conv->weights.end() || rm_it == bn->weights.end() || rv_it == bn->weights.end()) continue;

            const WeightTensor* w_conv = ctx.weights->find(cw_it->second);
            const WeightTensor* w_mean = ctx.weights->find(rm_it->second);
            const WeightTensor* w_var  = ctx.weights->find(rv_it->second);
            if (!w_conv || !w_mean || !w_var || w_conv->shape.empty()) continue;

            auto conv_f = w_conv->to_f64();
            auto mean_f = w_mean->to_f64();
            auto var_f  = w_var->to_f64();
            if (!conv_f || !mean_f || !var_f) continue;

            const size_t c_out = static_cast<size_t>(w_conv->shape[0]);
            if (mean_f->size() < c_out || var_f->size() < c_out) continue;

            std::vector<double> bias_f(c_out, 0.0);
            if (auto cb_it = conv->weights.find("bias"); cb_it != conv->weights.end()) {
                if (const auto* wb = ctx.weights->find(cb_it->second)) {
                    if (auto bf = wb->to_f64(); bf && bf->size() >= c_out) bias_f = std::move(*bf);
                }
            }
            std::vector<double> gamma_f(c_out, 1.0);
            if (auto g_it = bn->weights.find("weight"); g_it != bn->weights.end()) {
                if (const auto* wg = ctx.weights->find(g_it->second)) {
                    if (auto gf = wg->to_f64(); gf && gf->size() >= c_out) gamma_f = std::move(*gf);
                }
            }
            std::vector<double> beta_f(c_out, 0.0);
            if (auto bt_it = bn->weights.find("bias"); bt_it != bn->weights.end()) {
                if (const auto* wbt = ctx.weights->find(bt_it->second)) {
                    if (auto btf = wbt->to_f64(); btf && btf->size() >= c_out) beta_f = std::move(*btf);
                }
            }

            const double eps = bn->attrs.get_double("eps", 1e-5);
            const size_t inner = conv_f->size() / c_out;
            std::vector<double> new_w(conv_f->size());
            std::vector<double> new_b(c_out);
            for (size_t c = 0; c < c_out; ++c) {
                double sc = gamma_f[c] / std::sqrt((*var_f)[c] + eps);
                for (size_t j = 0; j < inner; ++j) {
                    new_w[c * inner + j] = (*conv_f)[c * inner + j] * sc;
                }
                new_b[c] = (bias_f[c] - (*mean_f)[c]) * sc + beta_f[c];
            }

            auto wt_new = WeightTensor::from_f64(new_w, w_conv->shape, KIRI_DTYPE_F32);
            auto bt_new = WeightTensor::from_f64(new_b, {static_cast<int64_t>(c_out)}, KIRI_DTYPE_F32);
            if (!wt_new || !bt_new) continue;

            std::string wkey = ctx.weights->add_unique(cw_it->second + "_bn_folded", std::move(*wt_new));
            std::string bkey = ctx.weights->add_unique(cw_it->second + "_bn_folded_bias", std::move(*bt_new));
            conv->weights["weight"] = std::move(wkey);
            conv->weights["bias"] = std::move(bkey);

            TensorId bn_out = bn->outputs[0];
            conv->outputs[0] = bn_out;
            fn.erase_op(bn_id);
            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "conv-bn-fold", fn.name, conv_id, conv->op, "folded batch_norm into conv", 0.0, 0
            });
            break; // refresh DefUse safely via next outer iteration if more exist
        }
        if (changed) {
            ctx.am.invalidate(PreservedAnalyses::none());
            // Re-run recursively to fold all remaining Conv+BN pairs cleanly.
            auto more = run(fn, ctx);
            if (!more) return more;
            return PreservedAnalyses::none();
        }
        return PreservedAnalyses::all();
    }
};

// =========================================================================
// 6. Linear + Scale Folding (`linear-scale-fold`)
// =========================================================================

class LinearScaleFoldPass final : public FunctionPass {
public:
    std::string_view name() const override { return "linear-scale-fold"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        for (OpId sc_id : std::vector<OpId>(fn.op_order)) {
            OpNode* sc = fn.get_op(sc_id);
            if (!sc || !sc->alive || sc->op != "scale" || sc->inputs.size() != 1 || sc->outputs.size() != 1) continue;
            TensorId mid = sc->inputs[0];
            if (du.single_consumer(mid) != sc_id) continue;
            OpId lin_id = du.get_producer(mid);
            OpNode* lin = fn.get_op(lin_id);
            if (!lin || !lin->alive || lin->op != "linear" || lin->outputs.size() != 1) continue;
            if (has_fused_act(*lin) || has_fused_residual(*lin)) continue;
            auto wit = lin->weights.find("weight");
            if (wit == lin->weights.end()) continue;
            const WeightTensor* w = ctx.weights->find(wit->second);
            if (!w || !is_floating_dtype(w->dtype)) continue;

            auto wf = w->to_f64();
            if (!wf) continue;
            double alpha = sc->attrs.get_double("alpha", 1.0);
            double scale_bias = sc->attrs.get_double("bias", 0.0);
            for (double& v : *wf) v *= alpha;
            auto new_w = WeightTensor::from_f64(*wf, w->shape, w->dtype);
            if (!new_w) continue;
            lin->weights["weight"] = ctx.weights->add_unique(wit->second + "_scaled", std::move(*new_w));

            if (auto bit = lin->weights.find("bias"); bit != lin->weights.end()) {
                if (const auto* b = ctx.weights->find(bit->second); b && is_floating_dtype(b->dtype)) {
                    if (auto bf = b->to_f64()) {
                        for (double& v : *bf) v = v * alpha + scale_bias;
                        if (auto new_b = WeightTensor::from_f64(*bf, b->shape, b->dtype)) {
                            lin->weights["bias"] = ctx.weights->add_unique(bit->second + "_scaled", std::move(*new_b));
                        }
                    }
                }
            } else if (std::abs(scale_bias) > 1e-12 && !w->shape.empty() && w->shape[0] > 0) {
                std::vector<double> bf(static_cast<size_t>(w->shape[0]), scale_bias);
                if (auto new_b = WeightTensor::from_f64(bf, {w->shape[0]}, w->dtype)) {
                    lin->weights["bias"] = ctx.weights->add_unique(wit->second + "_scale_bias", std::move(*new_b));
                }
            }
            lin->outputs[0] = sc->outputs[0];
            fn.erase_op(sc_id);
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "linear-scale-fold", fn.name, lin_id, "linear", "folded scale into linear weights", 0.0, 0
            });
            ctx.am.invalidate(PreservedAnalyses::none());
            auto more = run(fn, ctx);
            if (!more) return more;
            return PreservedAnalyses::none();
        }
        return PreservedAnalyses::all();
    }
};

// =========================================================================
// 7. Sequential Linear Fusion (`linear-fusion`, TTI-gated)
// =========================================================================

class LinearFusionPass final : public FunctionPass {
public:
    std::string_view name() const override { return "linear-fusion"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        for (OpId l2_id : std::vector<OpId>(fn.op_order)) {
            OpNode* l2 = fn.get_op(l2_id);
            if (!l2 || !l2->alive || l2->op != "linear" || l2->inputs.size() != 1 || l2->outputs.size() != 1) continue;
            if (has_fused_act(*l2) || has_fused_residual(*l2)) continue;
            TensorId mid = l2->inputs[0];
            if (du.single_consumer(mid) != l2_id) continue;
            OpId l1_id = du.get_producer(mid);
            OpNode* l1 = fn.get_op(l1_id);
            if (!l1 || !l1->alive || l1->op != "linear" || l1->inputs.size() != 1 || l1->outputs.size() != 1) continue;
            if (has_fused_act(*l1) || has_fused_residual(*l1)) continue;
            if (l1->weights.contains("bias")) continue;

            auto w1_it = l1->weights.find("weight");
            auto w2_it = l2->weights.find("weight");
            if (w1_it == l1->weights.end() || w2_it == l2->weights.end()) continue;
            const WeightTensor* w1 = ctx.weights->find(w1_it->second);
            const WeightTensor* w2 = ctx.weights->find(w2_it->second);
            if (!w1 || !w2 || w1->shape.size() != 2 || w2->shape.size() != 2) continue;
            if (!is_floating_dtype(w1->dtype) || !is_floating_dtype(w2->dtype)) continue;

            const int64_t R = w1->shape[0];
            const int64_t K = w1->shape[1];
            const int64_t N = w2->shape[0];
            if (w2->shape[1] != R) continue;
            if (R * (K + N) < K * N && ctx.workload.objective == OptObjective::Size) continue;

            double before_lat = ctx.tti.estimate_op_cost(fn, *l1, ctx.weights, ctx.workload).latency_us +
                                ctx.tti.estimate_op_cost(fn, *l2, ctx.weights, ctx.workload).latency_us;
            auto f1 = w1->to_f64();
            auto f2 = w2->to_f64();
            if (!f1 || !f2) continue;

            // W_eff = W2 @ W1 : [N, K]
            std::vector<double> weff(static_cast<size_t>(N * K), 0.0);
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t r = 0; r < R; ++r) {
                    double a = (*f2)[static_cast<size_t>(n * R + r)];
                    for (int64_t k = 0; k < K; ++k) {
                        weff[static_cast<size_t>(n * K + k)] += a * (*f1)[static_cast<size_t>(r * K + k)];
                    }
                }
            }
            auto wt_eff = WeightTensor::from_f64(weff, {N, K}, w2->dtype);
            if (!wt_eff) continue;
            std::string new_wkey = ctx.weights->add_unique(w2_it->second + "_fused", std::move(*wt_eff));

            // Check latency profitability via TTI
            OpNode cand = *l2;
            cand.inputs[0] = l1->inputs[0];
            cand.weights["weight"] = new_wkey;
            double after_lat = ctx.tti.estimate_op_cost(fn, cand, ctx.weights, ctx.workload).latency_us;
            if (ctx.workload.objective == OptObjective::Latency && after_lat > before_lat + 1e-9) {
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Missed, "linear-fusion", fn.name, l2_id, "linear",
                    "skipped fusion: fused dense linear slower than factorized pair",
                    after_lat - before_lat, 0
                });
                continue;
            }

            l2->inputs[0] = l1->inputs[0];
            l2->weights["weight"] = std::move(new_wkey);
            fn.erase_op(l1_id);
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "linear-fusion", fn.name, l2_id, "linear",
                "collapsed consecutive bias-free linears", after_lat - before_lat, 0
            });
            ctx.am.invalidate(PreservedAnalyses::none());
            auto more = run(fn, ctx);
            if (!more) return more;
            return PreservedAnalyses::none();
        }
        return PreservedAnalyses::all();
    }
};

// =========================================================================
// 8. Shared-FWHT Graph Fusion (`shared-fwht`)
// =========================================================================

class SharedFwhtPass final : public FunctionPass {
public:
    std::string_view name() const override { return "shared-fwht"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights || !ctx.tti.spec().supports_shared_fwht) return PreservedAnalyses::all();
        struct GroupKey {
            TensorId in_tid;
            int64_t bs;
            std::string hash;
            bool operator==(const GroupKey& o) const = default;
        };
        std::vector<std::pair<GroupKey, std::vector<OpId>>> groups;
        std::unordered_map<std::string, size_t> gmap;
        std::unordered_map<std::string, std::string> sign_key_for_group;

        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || (op->op != "e8_linear" && op->op != "trellis_linear") || op->inputs.empty()) continue;
            if (op->attrs.get_bool("pre_rotated", false)) continue;
            if (op->weights.contains("lrq_u") || op->weights.contains("lrq_v")) continue;
            if (op->weights.contains("sp_row_ptr") || op->weights.contains("sp_vals")) continue;
            auto sit = op->weights.find("fwht_signs");
            if (sit == op->weights.end()) continue;
            const WeightTensor* sw = ctx.weights->find(sit->second);
            if (!sw) continue;
            int64_t bs = op->attrs.get_int("fwht_block_size", 0);
            if (bs <= 0) continue;

            std::string h = sw->content_hash_hex();
            std::string gk = std::to_string(op->inputs[0]) + "|" + std::to_string(bs) + "|" + h;
            if (auto it = gmap.find(gk); it != gmap.end()) {
                groups[it->second].second.push_back(oid);
            } else {
                gmap[gk] = groups.size();
                sign_key_for_group[gk] = sit->second;
                groups.push_back({GroupKey{op->inputs[0], bs, h}, {oid}});
            }
        }

        bool changed = false;
        int count = 0;
        for (const auto& [gk, oids] : groups) {
            if (oids.size() < 2) continue;
            const TensorNode* in_tn = fn.get_tensor(gk.in_tid);
            if (!in_tn || in_tn->shape.empty()) continue;
            int64_t k_dim = in_tn->shape.back();
            int64_t n_head = (k_dim / gk.bs) * gk.bs;
            if (n_head <= 0) continue;

            TensorNode rot_tn = *in_tn;
            rot_tn.name = in_tn->name + "_fwht_" + std::to_string(count++);
            rot_tn.arena_offset = -1;
            bool has_trellis = false;
            for (OpId oid : oids) {
                const OpNode* op = fn.get_op(oid);
                if (op && op->op == "trellis_linear") {
                    has_trellis = true;
                    break;
                }
            }
            if (has_trellis && rot_tn.dtype != KIRI_DTYPE_F32) {
                rot_tn.dtype = KIRI_DTYPE_F32;
                rot_tn.recompute_bytes();
            }
            TensorId rot_tid = fn.add_tensor(std::move(rot_tn));

            std::string key_str = std::to_string(gk.in_tid) + "|" + std::to_string(gk.bs) + "|" + gk.hash;
            OpNode fwht_op;
            fwht_op.op = "shared_fwht";
            fwht_op.inputs = {gk.in_tid};
            fwht_op.outputs = {rot_tid};
            fwht_op.weights["fwht_signs"] = sign_key_for_group[key_str];
            json_set(fwht_op.attrs, "block_size", make_json_int(gk.bs));
            json_set(fwht_op.attrs, "n_head", make_json_int(n_head));
            json_set(fwht_op.attrs, "inverse", make_json_bool(false));

            OpId fid = fn.insert_op_before(oids.front(), std::move(fwht_op));
            for (OpId oid : oids) {
                OpNode* op = fn.get_op(oid);
                if (!op) continue;
                op->inputs[0] = rot_tid;
                json_set(op->attrs, "pre_rotated", make_json_bool(true));
                op->weights.erase("fwht_signs");
            }
            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "shared-fwht", fn.name, fid, "shared_fwht",
                "hoisted shared FWHT across " + std::to_string(oids.size()) + " linear ops", 0.0, 0
            });
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// 9. RMSNorm Gamma Absorption (`fuse-norm-linear`)
// =========================================================================

class FuseNormLinearPass final : public FunctionPass {
public:
    std::string_view name() const override { return "fuse-norm-linear"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        std::unordered_set<TensorId> output_set(fn.output_ids.begin(), fn.output_ids.end());
        bool changed = false;

        for (OpId norm_id : fn.op_order) {
            OpNode* norm = fn.get_op(norm_id);
            if (!norm || !norm->alive || norm->op != "rms_norm" || norm->outputs.size() != 1) continue;
            TensorId mid = norm->outputs[0];
            if (output_set.contains(mid)) continue;
            auto git = norm->weights.find("weight");
            if (git == norm->weights.end()) git = norm->weights.find("gamma");
            if (git == norm->weights.end()) continue;
            const WeightTensor* g = ctx.weights->find(git->second);
            if (!g || !is_floating_dtype(g->dtype)) continue;

            // Fast lossless path: if gamma is identically ~1.0 (e.g. after pre-quantization
            // RMSNorm absorption), strip the redundant gamma weight regardless of consumer op type!
            if (auto gf_chk = g->to_f64(); gf_chk && !gf_chk->empty()) {
                bool all_ones = true;
                for (double v : *gf_chk) {
                    if (std::abs(v - 1.0) > 1e-6) { all_ones = false; break; }
                }
                if (all_ones) {
                    norm->weights.erase(git->first);
                    changed = true;
                    ctx.remarks.push_back(PassRemark{
                        RemarkKind::Applied, "fuse-norm-linear", fn.name, norm_id, "rms_norm",
                        "stripped unit rms_norm gamma weight (lossless)", 0.0, 0
                    });
                    continue;
                }
            }

            auto cit = du.consumers.find(mid);
            if (cit == du.consumers.end() || cit->second.empty()) continue;
            const auto& cons = cit->second;

            // Validate ALL consumers are dense floating linears with K == g->numel()
            // and none rely on PGO Gram scaled to the original post-gamma activation.
            bool all_ok = true;
            std::unordered_set<std::string> wkeys_seen;
            for (OpId cid : cons) {
                const OpNode* lin = fn.get_op(cid);
                if (!lin || !lin->alive || lin->op != "linear" || lin->inputs.empty() || lin->inputs[0] != mid) {
                    all_ok = false; break;
                }
                if (ctx.pgo) {
                    if (const auto* st = ctx.pgo->find_for_op(*lin, &fn); st && st->has_gram()) {
                        all_ok = false; break;
                    }
                }
                auto wit = lin->weights.find("weight");
                if (wit == lin->weights.end()) { all_ok = false; break; }
                const WeightTensor* w = ctx.weights->find(wit->second);
                if (!w || w->shape.size() != 2 || !is_floating_dtype(w->dtype) || w->shape[1] != g->numel()) {
                    all_ok = false; break;
                }
                wkeys_seen.insert(wit->second);
            }
            if (!all_ok) continue;

            auto gf = g->to_f64();
            if (!gf) continue;
            const int64_t K = g->numel();

            // Absorb gamma into each unique linear weight key once (handles shared weights safely)
            std::unordered_map<std::string, std::string> folded_map;
            for (const std::string& wkey : wkeys_seen) {
                const WeightTensor* w = ctx.weights->find(wkey);
                if (!w) continue;
                auto wf = w->to_f64();
                if (!wf) continue;
                const int64_t N = w->shape[0];
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t k = 0; k < K; ++k) {
                        (*wf)[static_cast<size_t>(n * K + k)] *= (*gf)[static_cast<size_t>(k)];
                    }
                }
                auto new_w = WeightTensor::from_f64(*wf, w->shape, w->dtype);
                if (!new_w) continue;
                folded_map[wkey] = ctx.weights->add_unique(wkey + "_rms_folded", std::move(*new_w));
            }
            if (folded_map.size() != wkeys_seen.size()) continue;

            for (OpId cid : cons) {
                if (OpNode* lin = fn.get_op(cid)) {
                    auto wit = lin->weights.find("weight");
                    if (wit != lin->weights.end()) wit->second = folded_map.at(wit->second);
                }
            }
            norm->weights.erase(git->first);
            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "fuse-norm-linear", fn.name, norm_id, "rms_norm",
                "absorbed rms_norm gamma into " + std::to_string(cons.size()) + " downstream linear(s)", 0.0, 0
            });
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// 10. Vertical Fusion: Linear + Act + ResidualAdd (`fuse-linear-act`)
// =========================================================================

class FuseLinearActPass final : public FunctionPass {
public:
    std::string_view name() const override { return "fuse-linear-act"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        bool any_changed = false;
        const bool can_act = ctx.tti.spec().supports_fused_act;
        const bool can_res = ctx.tti.spec().supports_fused_residual;
        if (!can_act && !can_res) return PreservedAnalyses::all();

        // Phase A: fuse single-use activation into LinearLike
        if (can_act) {
            bool iter_changed = true;
            while (iter_changed) {
                iter_changed = false;
                const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
                for (OpId act_id : std::vector<OpId>(fn.op_order)) {
                    OpNode* act = fn.get_op(act_id);
                    if (!act || !act->alive || act->inputs.size() != 1 || act->outputs.size() != 1) continue;
                    std::string act_name;
                    if (act->op == "silu") act_name = "silu";
                    else if (act->op == "relu") act_name = "relu";
                    else if (act->op == "gelu") {
                        act_name = (act->attrs.get_string("approximate", "none") == "tanh") ? "gelu_tanh" : "gelu";
                    } else continue;

                    TensorId mid = act->inputs[0];
                    if (du.single_consumer(mid) != act_id) continue;
                    OpId lin_id = du.get_producer(mid);
                    OpNode* lin = fn.get_op(lin_id);
                    if (!lin || !lin->alive || lin->outputs.size() != 1) continue;
                    if (!ctx.op_reg.has_trait(lin->op, OpTraits::HasFusedEpilogue)) continue;
                    if (has_fused_act(*lin) || has_fused_residual(*lin)) continue;

                    double saved_us = ctx.tti.estimate_op_cost(fn, *act, ctx.weights, ctx.workload).latency_us;
                    json_set(lin->attrs, "fused_act", make_json_string(act_name));
                    lin->outputs[0] = act->outputs[0];
                    fn.erase_op(act_id);
                    ctx.am.invalidate(PreservedAnalyses::none());
                    ctx.remarks.push_back(PassRemark{
                        RemarkKind::Applied, "fuse-linear-act", fn.name, lin_id, lin->op,
                        "fused epilogue activation '" + act_name + "'", -saved_us, 0
                    });
                    iter_changed = true;
                    any_changed = true;
                    break;
                }
            }
        }

        // Phase B: fuse single-use residual_add / add into LinearLike (checking dominance!)
        if (can_res) {
            bool iter_changed = true;
            while (iter_changed) {
                iter_changed = false;
                const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
                for (OpId add_id : std::vector<OpId>(fn.op_order)) {
                    OpNode* add = fn.get_op(add_id);
                    if (!add || !add->alive || add->inputs.size() != 2 || add->outputs.size() != 1) continue;
                    if (add->op != "residual_add" && add->op != "add") continue;

                    double alpha = (add->op == "residual_add") ? add->attrs.get_double("alpha", 1.0) : 1.0;
                    auto try_side = [&](int y_idx, int r_idx) -> bool {
                        if (add->op == "residual_add" && y_idx == 0 && std::abs(alpha - 1.0) > 1e-12) return false;
                        TensorId y_tid = add->inputs[static_cast<size_t>(y_idx)];
                        TensorId r_tid = add->inputs[static_cast<size_t>(r_idx)];
                        if (y_tid == r_tid) return false;
                        if (du.single_consumer(y_tid) != add_id) return false;
                        OpId lin_id = du.get_producer(y_tid);
                        OpNode* lin = fn.get_op(lin_id);
                        if (!lin || !lin->alive || lin->outputs.size() != 1) return false;
                        if (!ctx.op_reg.has_trait(lin->op, OpTraits::HasFusedEpilogue)) return false;
                        if (has_fused_residual(*lin) || lin->inputs.size() != 1) return false;

                        const TensorNode* y_tn = fn.get_tensor(y_tid);
                        const TensorNode* r_tn = fn.get_tensor(r_tid);
                        if (!y_tn || !r_tn || y_tn->shape != r_tn->shape) return false;

                        // Check strict dominance: residual must be graph input or produced BEFORE lin_id
                        size_t lin_pos = du.position_of(lin_id);
                        OpId r_prod = du.get_producer(r_tid);
                        if (r_prod != INVALID_ID && du.position_of(r_prod) >= lin_pos) return false;

                        double saved_us = ctx.tti.estimate_op_cost(fn, *add, ctx.weights, ctx.workload).latency_us;
                        lin->inputs.push_back(r_tid);
                        json_set(lin->attrs, "fused_residual", make_json_bool(true));
                        if (std::abs(alpha - 1.0) > 1e-12) {
                            json_set(lin->attrs, "fused_residual_alpha", make_json_double(alpha));
                        }
                        lin->outputs[0] = add->outputs[0];
                        fn.erase_op(add_id);
                        ctx.am.invalidate(PreservedAnalyses::none());
                        ctx.remarks.push_back(PassRemark{
                            RemarkKind::Applied, "fuse-linear-act", fn.name, lin_id, lin->op,
                            "fused residual add epilogue", -saved_us, 0
                        });
                        return true;
                    };

                    if (try_side(1, 0) || try_side(0, 1)) {
                        iter_changed = true;
                        any_changed = true;
                        break;
                    }
                }
            }
        }
        return any_changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// 11. Horizontal Linear Fusion (e.g. Q/K/V, Gate/Up) (`horizontal-linear-fuse`)
// =========================================================================

class HorizontalLinearFusePass final : public FunctionPass {
public:
    std::string_view name() const override { return "horizontal-linear-fuse"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const bool force = ctx.get_opt_bool("force", false);
        if (!force && !ctx.tti.spec().supports_horizontal_linear_fuse) return PreservedAnalyses::all();
        const auto protect = quant_detail::split_list(ctx.get_opt("protect", ""), ',');
        const auto rules = quant_detail::parse_quant_rules(ctx.get_opt("rules", ""));
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);

        // Group eligible sibling dense & quantized linears by shared input + compatible schema
        auto is_hfuse_op = [](std::string_view op_name) {
            return op_name == "linear" || op_name == "w4_linear" || op_name == "w8_linear" ||
                   op_name == "e8_linear" || op_name == "trellis_linear";
        };
        auto primary_weight_slot = [](std::string_view op_name) -> std::string_view {
            if (op_name == "linear") return "weight";
            if (op_name == "w4_linear" || op_name == "w8_linear") return "qweight";
            return "codes";
        };

        std::map<std::string, std::vector<OpId>> groups;
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || !is_hfuse_op(op->op) || op->inputs.size() != 1 || op->outputs.size() != 1) continue;
            if (has_fused_act(*op) || has_fused_residual(*op)) continue;
            std::string wslot(primary_weight_slot(op->op));
            auto wit = op->weights.find(wslot);
            if (wit == op->weights.end()) continue;
            if (quant_detail::is_protected(wit->second, protect)) continue;
            const WeightTensor* w = ctx.weights->find(wit->second);
            if (!w) continue;
            const TensorNode* in_tn = fn.get_tensor(op->inputs[0]);
            const TensorNode* out_tn = fn.get_tensor(op->outputs[0]);
            if (!in_tn || !out_tn || out_tn->shape.empty() || in_tn->shape.empty()) continue;

            std::string extra_sig;
            if (op->op == "linear") {
                if (w->shape.size() != 2 || !is_floating_dtype(w->dtype)) continue;
                std::string rule_sig = "default";
                if (!rules.empty()) {
                    if (const auto* r = quant_detail::match_quant_rule(wit->second, rules)) {
                        rule_sig = std::string(quant_detail::quant_mode_name(r->mode)) + ":" + std::to_string(r->lrq_rank);
                    }
                }
                extra_sig = "dense|" + std::to_string(static_cast<int>(w->dtype)) + "|" + rule_sig;
            } else if (op->op == "w4_linear" || op->op == "w8_linear") {
                if (w->shape.size() != 2) continue;
                auto sit = op->weights.find("scales");
                if (sit == op->weights.end()) continue;
                const WeightTensor* sw = ctx.weights->find(sit->second);
                if (!sw || sw->shape.size() != 2 || sw->shape[0] != out_tn->shape.back()) continue;
                bool has_zp = op->weights.contains("zero_points");
                int zp_dt = has_zp && ctx.weights->find(op->weights.at("zero_points"))
                                ? static_cast<int>(ctx.weights->find(op->weights.at("zero_points"))->dtype)
                                : -1;
                extra_sig = "wq|" + std::to_string(static_cast<int>(w->dtype)) + "|" +
                            std::to_string(w->shape[1]) + "|" +
                            std::to_string(static_cast<int>(sw->dtype)) + "|" +
                            std::to_string(sw->shape[1]) + "|" +
                            std::to_string(op->attrs.get_int("group_size", 128)) + "|" +
                            std::to_string(op->attrs.get_bool("symmetric", true) ? 1 : 0) + "|" +
                            std::to_string(zp_dt);
            } else if (op->op == "e8_linear") {
                if (op->weights.contains("lrq_u") || op->weights.contains("lrq_v")) continue;
                auto sit = op->weights.find("scales");
                if (sit == op->weights.end()) continue;
                const WeightTensor* sw = ctx.weights->find(sit->second);
                if (!sw || w->shape.empty() || w->shape[0] != out_tn->shape.back()) continue;
                std::string fw_h = "none";
                if (auto fit = op->weights.find("fwht_signs"); fit != op->weights.end()) {
                    const WeightTensor* fw = ctx.weights->find(fit->second);
                    if (!fw) continue;
                    fw_h = fw->content_hash_hex();
                }
                int sr_dt = op->weights.contains("scale_row") && ctx.weights->find(op->weights.at("scale_row"))
                                ? static_cast<int>(ctx.weights->find(op->weights.at("scale_row"))->dtype)
                                : -1;
                extra_sig = "e8|" + std::to_string(static_cast<int>(w->dtype)) + "|" +
                            std::to_string(static_cast<int>(sw->dtype)) + "|" +
                            std::to_string(sr_dt) + "|" +
                            std::to_string(op->attrs.get_int("bits", 0)) + "|" +
                            std::to_string(op->attrs.get_int("group_blocks", 0)) + "|" +
                            std::to_string(op->attrs.get_bool("pre_rotated", false) ? 1 : 0) + "|" +
                            std::to_string(op->attrs.get_int("fwht_block_size", 0)) + "|" + fw_h;
            } else if (op->op == "trellis_linear") {
                if (op->weights.contains("lrq_u") || op->weights.contains("lrq_v") ||
                    op->weights.contains("col_perm") || op->weights.contains("gauss_inv") ||
                    op->weights.contains("sp_row_ptr") || op->weights.contains("sp_vals")) continue;
                int64_t tile_n = op->attrs.get_int("tile_n", 256);
                int64_t N_out = out_tn->shape.back();
                if (tile_n <= 0 || N_out <= 0 || (N_out % tile_n) != 0) continue;
                if (w->dtype != KIRI_DTYPE_U8 || w->shape.size() != 1 || w->data.size() < 4) continue;
                auto sit = op->weights.find("scales");
                if (sit == op->weights.end()) continue;
                const WeightTensor* sw = ctx.weights->find(sit->second);
                if (!sw || sw->shape.size() != 2 || sw->shape[0] != N_out) continue;
                std::string fw_h = "none";
                if (auto fit = op->weights.find("fwht_signs"); fit != op->weights.end()) {
                    const WeightTensor* fw = ctx.weights->find(fit->second);
                    if (!fw) continue;
                    fw_h = fw->content_hash_hex();
                }
                int sr_dt = op->weights.contains("scale_row") && ctx.weights->find(op->weights.at("scale_row"))
                                ? static_cast<int>(ctx.weights->find(op->weights.at("scale_row"))->dtype)
                                : -1;
                extra_sig = "trellis|" + std::to_string(static_cast<int>(sw->dtype)) + "|" +
                            std::to_string(sr_dt) + "|" +
                            std::to_string(op->attrs.get_int("L", 12)) + "|" +
                            std::to_string(op->attrs.get_int("V", 2)) + "|" +
                            std::to_string(op->attrs.get_int("k_bits", 4)) + "|" +
                            std::to_string(tile_n) + "|" +
                            std::to_string(op->attrs.get_int("group_size", 64)) + "|" +
                            op->attrs.get_string("codebook_mode", "ih4") + "|" +
                            std::to_string(op->attrs.get_int("trellis_seed", 0)) + "|" +
                            std::to_string(op->attrs.get_bool("pre_rotated", false) ? 1 : 0) + "|" +
                            std::to_string(op->attrs.get_int("fwht_block_size", 0)) + "|" + fw_h;
            }

            std::string key = op->op + "|" +
                              std::to_string(op->inputs[0]) + "|" +
                              std::to_string(static_cast<int>(in_tn->dtype)) + "|" +
                              std::to_string(static_cast<int>(out_tn->dtype)) + "|" +
                              extra_sig;
            groups[key].push_back(oid);
        }

        // Helper: check if `target` depends transitively on `src` in the DAG
        auto depends_on = [&](OpId target, OpId src) -> bool {
            if (target == src) return false;
            std::queue<OpId> q;
            std::unordered_set<OpId> vis;
            q.push(target);
            while (!q.empty()) {
                OpId cur = q.front();
                q.pop();
                if (!vis.insert(cur).second) continue;
                const OpNode* op = fn.get_op(cur);
                if (!op) continue;
                for (TensorId t : op->inputs) {
                    OpId p = du.get_producer(t);
                    if (p == src) return true;
                    if (p != INVALID_ID && !vis.contains(p)) q.push(p);
                }
            }
            return false;
        };

        bool any_changed = false;
        for (const auto& [_, raw_oids] : groups) {
            if (raw_oids.size() < 2) continue;
            // Pick maximal mutually independent subset
            std::vector<OpId> oids;
            for (OpId cand : raw_oids) {
                bool indep = true;
                for (OpId picked : oids) {
                    if (depends_on(cand, picked) || depends_on(picked, cand)) {
                        indep = false;
                        break;
                    }
                }
                if (indep) oids.push_back(cand);
            }
            if (oids.size() < 2) continue;

            // Sort by original op_order position so we insert at earliest safe anchor
            std::sort(oids.begin(), oids.end(), [&](OpId a, OpId b) {
                return du.position_of(a) < du.position_of(b);
            });

            const OpNode* first = fn.get_op(oids.front());
            const std::string op_kind = first->op;
            const std::string wslot(primary_weight_slot(op_kind));
            TensorId shared_in = first->inputs[0];
            const TensorNode* in_tn = fn.get_tensor(shared_in);
            const TensorNode* first_out = fn.get_tensor(first->outputs[0]);
            const WeightTensor* first_w = ctx.weights->find(first->weights.at(wslot));

            // Helper: bit-exact axis-0 raw byte concatenation for tensors with identical trailing dims
            auto concat_axis0 = [&](const std::string& slot, bool allow_zero_fill, KiriDType fill_dt) -> std::optional<WeightTensor> {
                std::vector<const WeightTensor*> parts;
                parts.reserve(oids.size());
                const WeightTensor* proto = nullptr;
                for (OpId oid : oids) {
                    const OpNode* op = fn.get_op(oid);
                    auto it = op->weights.find(slot);
                    if (it == op->weights.end()) {
                        if (!allow_zero_fill) return std::nullopt;
                        parts.push_back(nullptr);
                    } else {
                        const WeightTensor* t = ctx.weights->find(it->second);
                        if (!t) return std::nullopt;
                        if (!proto) proto = t;
                        else {
                            if (t->dtype != proto->dtype || t->shape.size() != proto->shape.size()) return std::nullopt;
                            for (size_t d = 1; d < t->shape.size(); ++d) {
                                if (t->shape[d] != proto->shape[d]) return std::nullopt;
                            }
                        }
                        parts.push_back(t);
                    }
                }
                if (!proto) return std::nullopt;
                WeightTensor out;
                out.dtype = proto->dtype;
                out.shape = proto->shape;
                out.shape[0] = 0;
                size_t total_bytes = 0;
                size_t elem_sz = dtype_nbytes(out.dtype);
                size_t row_elems = 1;
                for (size_t d = 1; d < out.shape.size(); ++d) row_elems *= static_cast<size_t>(out.shape[d]);
                for (size_t i = 0; i < oids.size(); ++i) {
                    const TensorNode* otn = fn.get_tensor(fn.get_op(oids[i])->outputs[0]);
                    int64_t ni = otn->shape.back();
                    if (parts[i]) {
                        out.shape[0] += parts[i]->shape[0];
                        total_bytes += parts[i]->data.size();
                    } else {
                        (void)fill_dt;
                        out.shape[0] += ni;
                        total_bytes += static_cast<size_t>(ni) * row_elems * elem_sz;
                    }
                }
                out.data.reserve(total_bytes);
                for (size_t i = 0; i < oids.size(); ++i) {
                    if (parts[i]) {
                        out.data.insert(out.data.end(), parts[i]->data.begin(), parts[i]->data.end());
                    } else {
                        const TensorNode* otn = fn.get_tensor(fn.get_op(oids[i])->outputs[0]);
                        size_t zbytes = static_cast<size_t>(otn->shape.back()) * row_elems * elem_sz;
                        out.data.insert(out.data.end(), zbytes, 0u);
                    }
                }
                return out;
            };

            bool any_bias = false;
            int64_t total_N = 0;
            double before_lat = 0.0;
            std::vector<int64_t> n_sizes;
            bool valid = true;
            for (OpId oid : oids) {
                const OpNode* op = fn.get_op(oid);
                const TensorNode* otn = fn.get_tensor(op->outputs[0]);
                if (!otn || otn->shape.empty()) { valid = false; break; }
                int64_t ni = otn->shape.back();
                n_sizes.push_back(ni);
                total_N += ni;
                if (op->weights.contains("bias")) any_bias = true;
                before_lat += ctx.tti.estimate_op_cost(fn, *op, ctx.weights, ctx.workload).latency_us;
            }
            if (!valid || total_N <= 0) continue;

            // Build descriptive fused weight prefix preserving common module path & leaf names
            auto strip_weight_suffix = [&](std::string_view k) -> std::string_view {
                std::string suf = "." + wslot;
                if (k.size() > suf.size() && k.ends_with(suf)) return k.substr(0, k.size() - suf.size());
                return k;
            };
            auto split_dots = [](std::string_view s) {
                std::vector<std::string_view> parts;
                size_t start = 0;
                while (start <= s.size()) {
                    size_t dot = s.find('.', start);
                    if (dot == std::string_view::npos) {
                        parts.push_back(s.substr(start));
                        break;
                    }
                    parts.push_back(s.substr(start, dot - start));
                    start = dot + 1;
                }
                return parts;
            };
            std::vector<std::string_view> common_parts = split_dots(strip_weight_suffix(first->weights.at(wslot)));
            std::vector<std::string> leaf_names;
            for (size_t i = 0; i < oids.size(); ++i) {
                auto parts = split_dots(strip_weight_suffix(fn.get_op(oids[i])->weights.at(wslot)));
                size_t k = 0;
                while (k < common_parts.size() && k < parts.size() && common_parts[k] == parts[k]) ++k;
                common_parts.resize(k);
                if (!parts.empty()) {
                    std::string leaf(parts.back());
                    if (std::find(leaf_names.begin(), leaf_names.end(), leaf) == leaf_names.end()) {
                        leaf_names.push_back(std::move(leaf));
                    }
                }
            }
            std::string fused_prefix;
            for (size_t i = 0; i < common_parts.size(); ++i) {
                if (i > 0) fused_prefix += '.';
                fused_prefix += common_parts[i];
            }
            if (fused_prefix.empty()) fused_prefix = fn.name;
            std::string leaf_tag = "hfused";
            for (size_t i = 0; i < std::min<size_t>(3, leaf_names.size()); ++i) {
                leaf_tag += "_" + leaf_names[i];
            }
            std::string fw_base = fused_prefix + "." + leaf_tag;
            if (fw_base.size() > 120) fw_base.resize(120);

            // Construct fused op weights bit-exactly
            OpNode fused_op;
            fused_op.op = op_kind;
            fused_op.inputs = {shared_in};
            fused_op.attrs = first->attrs;
            const std::string first_wkey = first->weights.at(wslot);
            if (op_kind == "linear") {
                json_set(fused_op.attrs, "pgo_key", make_json_string(first_wkey));
                auto fw = concat_axis0("weight", false, first_w->dtype);
                if (!fw) continue;
                fused_op.weights["weight"] = ctx.weights->add_unique(fw_base + ".weight", std::move(*fw));
            } else if (op_kind == "w4_linear" || op_kind == "w8_linear") {
                auto fq = concat_axis0("qweight", false, first_w->dtype);
                auto fs = concat_axis0("scales", false, KIRI_DTYPE_F16);
                if (!fq || !fs) continue;
                fused_op.weights["qweight"] = ctx.weights->add_unique(fw_base + ".qweight", std::move(*fq));
                fused_op.weights["scales"] = ctx.weights->add_unique(fw_base + ".scales", std::move(*fs));
                if (first->weights.contains("zero_points")) {
                    auto fz = concat_axis0("zero_points", false, KIRI_DTYPE_F16);
                    if (!fz) continue;
                    fused_op.weights["zero_points"] = ctx.weights->add_unique(fw_base + ".zero_points", std::move(*fz));
                }
            } else if (op_kind == "e8_linear") {
                auto fc = concat_axis0("codes", false, first_w->dtype);
                auto fs = concat_axis0("scales", false, KIRI_DTYPE_F16);
                if (!fc || !fs) continue;
                fused_op.weights["codes"] = ctx.weights->add_unique(fw_base + ".codes", std::move(*fc));
                fused_op.weights["scales"] = ctx.weights->add_unique(fw_base + ".scales", std::move(*fs));
                if (first->weights.contains("scale_row")) {
                    auto fsr = concat_axis0("scale_row", false, KIRI_DTYPE_F16);
                    if (!fsr) continue;
                    fused_op.weights["scale_row"] = ctx.weights->add_unique(fw_base + ".scale_row", std::move(*fsr));
                }
                if (auto fit = first->weights.find("fwht_signs"); fit != first->weights.end()) {
                    fused_op.weights["fwht_signs"] = fit->second;
                }
            } else if (op_kind == "trellis_linear") {
                // Bitstream format: full_region bytes + 4 trailing zero pad bytes per sibling!
                WeightTensor fc;
                fc.dtype = KIRI_DTYPE_U8;
                size_t body_bytes = 0;
                for (OpId oid : oids) {
                    const WeightTensor* ct = ctx.weights->find(fn.get_op(oid)->weights.at("codes"));
                    if (!ct || ct->data.size() < 4) { valid = false; break; }
                    body_bytes += ct->data.size() - 4;
                }
                if (!valid) continue;
                fc.data.reserve(body_bytes + 4);
                for (OpId oid : oids) {
                    const WeightTensor* ct = ctx.weights->find(fn.get_op(oid)->weights.at("codes"));
                    fc.data.insert(fc.data.end(), ct->data.begin(), ct->data.end() - 4);
                }
                fc.data.insert(fc.data.end(), 4, 0u);
                fc.shape = {static_cast<int64_t>(fc.data.size())};
                auto fs = concat_axis0("scales", false, KIRI_DTYPE_F16);
                if (!fs) continue;
                fused_op.weights["codes"] = ctx.weights->add_unique(fw_base + ".codes", std::move(fc));
                fused_op.weights["scales"] = ctx.weights->add_unique(fw_base + ".scales", std::move(*fs));
                if (first->weights.contains("scale_row")) {
                    auto fsr = concat_axis0("scale_row", false, KIRI_DTYPE_F16);
                    if (!fsr) continue;
                    fused_op.weights["scale_row"] = ctx.weights->add_unique(fw_base + ".scale_row", std::move(*fsr));
                }
                if (auto fit = first->weights.find("fwht_signs"); fit != first->weights.end()) {
                    fused_op.weights["fwht_signs"] = fit->second;
                }
            }
            if (any_bias) {
                auto fb = concat_axis0("bias", true, first_out->dtype);
                if (fb) fused_op.weights["bias"] = ctx.weights->add_unique(fw_base + ".bias", std::move(*fb));
            }

            std::vector<int64_t> fused_shape = first_out->shape;
            fused_shape.back() = total_N;
            TensorNode fused_tn;
            fused_tn.name = first_out->name + "_hfused";
            fused_tn.dtype = first_out->dtype;
            fused_tn.shape = fused_shape;
            fused_tn.sym_shape = first_out->sym_shape;
            fused_tn.recompute_bytes();

            TensorId fused_tid = fn.add_tensor(fused_tn);
            fused_op.outputs = {fused_tid};

            double after_lat = ctx.tti.estimate_op_cost(fn, fused_op, ctx.weights, ctx.workload).latency_us;
            int64_t offset = 0;
            for (size_t i = 0; i < oids.size(); ++i) {
                OpNode sl;
                sl.op = "slice";
                sl.inputs = {fused_tid};
                sl.outputs = fn.get_op(oids[i])->outputs;
                json_set(sl.attrs, "axis", make_json_int(-1));
                json_set(sl.attrs, "start", make_json_int(offset));
                json_set(sl.attrs, "end", make_json_int(offset + n_sizes[i]));
                after_lat += ctx.tti.estimate_op_cost(fn, sl, ctx.weights, ctx.workload).latency_us;
                offset += n_sizes[i];
            }

            if (!force && ctx.workload.objective == OptObjective::Latency && after_lat > before_lat + 1e-9) {
                fn.erase_tensor(fused_tid);
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Missed, "horizontal-linear-fuse", fn.name, oids.front(), op_kind,
                    "skipped horizontal fusion: not profitable on target TTI",
                    after_lat - before_lat, 0
                });
                continue;
            }

            OpId anchor = oids.front();
            OpId foid = fn.insert_op_before(anchor, std::move(fused_op));
            OpId prev = foid;
            offset = 0;
            for (size_t i = 0; i < oids.size(); ++i) {
                OpNode sl;
                sl.op = "slice";
                sl.inputs = {fused_tid};
                sl.outputs = fn.get_op(oids[i])->outputs;
                json_set(sl.attrs, "axis", make_json_int(-1));
                json_set(sl.attrs, "start", make_json_int(offset));
                json_set(sl.attrs, "end", make_json_int(offset + n_sizes[i]));
                prev = fn.insert_op_after(prev, std::move(sl));
                offset += n_sizes[i];
            }
            for (OpId oid : oids) fn.erase_op(oid);

            any_changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "horizontal-linear-fuse", fn.name, foid, op_kind,
                "horizontally fused " + std::to_string(oids.size()) + " sibling " + op_kind + " ops",
                after_lat - before_lat, 0
            });
            ctx.am.invalidate(PreservedAnalyses::none());
            break; // restart cleanly on updated op_order
        }

        if (any_changed) {
            auto more = run(fn, ctx);
            if (!more) return more;
            return PreservedAnalyses::none();
        }
        return PreservedAnalyses::all();
    }
};

// =========================================================================
// 12. Weight Content Deduplication & GC (`weight-dedup`, ModulePass)
// =========================================================================

class WeightDedupPass final : public ModulePass {
public:
    std::string_view name() const override { return "weight-dedup"; }

    std::expected<PreservedAnalyses, std::string> run(IRModule& mod, PassContext& ctx) override {
        if (!mod.weights) return PreservedAnalyses::all();
        auto live_keys = mod.referenced_weights();
        size_t before_bytes = mod.weights->total_bytes();
        std::unordered_map<std::string, std::vector<std::string>> buckets;
        std::unordered_map<std::string, std::string> remap;

        for (const auto& [key, wt] : mod.weights->tensors) {
            if (!live_keys.contains(key)) continue;
            std::string h = wt.content_hash_hex();
            auto& bucket = buckets[h];
            bool found_dup = false;
            for (const auto& canon : bucket) {
                if (const auto* cwt = mod.weights->find(canon); cwt && cwt->exact_equals(wt)) {
                    remap[key] = canon;
                    found_dup = true;
                    break;
                }
            }
            if (!found_dup) bucket.push_back(key);
        }

        if (!remap.empty()) {
            for (auto& fn : mod.functions) {
                for (OpId oid : fn.op_order) {
                    OpNode* op = fn.get_op(oid);
                    if (!op || !op->alive) continue;
                    for (auto& [_, wkey] : op->weights) {
                        if (auto it = remap.find(wkey); it != remap.end()) wkey = it->second;
                    }
                }
            }
        }

        auto final_live = mod.referenced_weights();
        size_t removed = mod.weights->gc_unreferenced(final_live);
        size_t after_bytes = mod.weights->total_bytes();
        if (remap.empty() && removed == 0) return PreservedAnalyses::all();

        ctx.remarks.push_back(PassRemark{
            RemarkKind::Applied, "weight-dedup", "<module>", INVALID_ID, "",
            "deduped " + std::to_string(remap.size()) + " duplicate keys, gc'd " +
            std::to_string(removed) + " unreferenced tensors",
            0.0, static_cast<int64_t>(after_bytes) - static_cast<int64_t>(before_bytes)
        });
        return PreservedAnalyses::none();
    }
};

// =========================================================================
// 13. Memory-Pressure-Aware List Scheduling (`schedule-min-arena`)
// =========================================================================

class ScheduleMinArenaPass final : public FunctionPass {
public:
    std::string_view name() const override { return "schedule-min-arena"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (fn.op_order.size() < 3) return PreservedAnalyses::all();
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        const auto& live_before = ctx.am.get<LivenessAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);

        std::unordered_map<OpId, int> indeg;
        std::unordered_map<OpId, std::vector<OpId>> succ;
        std::unordered_map<TensorId, int> rem_uses;
        std::unordered_set<TensorId> pinned_out(fn.output_ids.begin(), fn.output_ids.end());

        for (OpId oid : fn.op_order) {
            indeg[oid] = 0;
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            for (TensorId t : op->inputs) ++rem_uses[t];
        }

        OpId last_barrier = INVALID_ID;
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            std::unordered_set<OpId> added;
            for (TensorId t : op->inputs) {
                OpId p = du.get_producer(t);
                if (p != INVALID_ID && p != oid && added.insert(p).second) {
                    succ[p].push_back(oid);
                    ++indeg[oid];
                }
            }
            if (ctx.op_reg.has_trait(op->op, OpTraits::NoReorder)) {
                if (last_barrier != INVALID_ID && added.insert(last_barrier).second) {
                    succ[last_barrier].push_back(oid);
                    ++indeg[oid];
                }
                last_barrier = oid;
            }
        }

        std::vector<OpId> ready;
        for (OpId oid : fn.op_order) {
            if (indeg[oid] == 0) ready.push_back(oid);
        }

        std::vector<OpId> new_order;
        new_order.reserve(fn.op_order.size());
        while (!ready.empty()) {
            // Greedy Sethi-Ullman / memory-pressure heuristic: pick ready op minimizing delta live bytes.
            size_t best_idx = 0;
            int64_t best_delta = std::numeric_limits<int64_t>::max();
            size_t best_orig_pos = std::numeric_limits<size_t>::max();

            for (size_t i = 0; i < ready.size(); ++i) {
                OpId oid = ready[i];
                const OpNode* op = fn.get_op(oid);
                int64_t delta = 0;
                for (TensorId t : op->outputs) {
                    if (const auto* tn = fn.get_tensor(t)) delta += static_cast<int64_t>(tn->bytes);
                }
                std::unordered_map<TensorId, int> dec;
                for (TensorId t : op->inputs) ++dec[t];
                for (const auto& [t, cnt] : dec) {
                    if (pinned_out.contains(t)) continue;
                    if (rem_uses[t] == cnt && du.get_producer(t) != INVALID_ID) {
                        if (const auto* tn = fn.get_tensor(t)) delta -= static_cast<int64_t>(tn->bytes);
                    }
                }
                size_t opos = du.position_of(oid);
                if (delta < best_delta || (delta == best_delta && opos < best_orig_pos)) {
                    best_delta = delta;
                    best_idx = i;
                    best_orig_pos = opos;
                }
            }

            OpId pick = ready[best_idx];
            ready.erase(ready.begin() + static_cast<std::ptrdiff_t>(best_idx));
            new_order.push_back(pick);
            const OpNode* op = fn.get_op(pick);
            for (TensorId t : op->inputs) --rem_uses[t];
            for (OpId nxt : succ[pick]) {
                if (--indeg[nxt] == 0) ready.push_back(nxt);
            }
        }

        if (new_order.size() != fn.op_order.size() || new_order == fn.op_order) {
            return PreservedAnalyses::all();
        }

        std::vector<OpId> old_order = fn.op_order;
        size_t old_peak = live_before.peak_live_bytes;
        fn.set_op_order(std::move(new_order));
        auto new_live = LivenessAnalysis::compute(fn, ctx.weights, ctx.tti, ctx.workload);
        if (new_live.peak_live_bytes < old_peak) {
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "schedule-min-arena", fn.name, INVALID_ID, "",
                "reduced peak live bytes " + std::to_string(old_peak) + " -> " + std::to_string(new_live.peak_live_bytes),
                0.0, static_cast<int64_t>(new_live.peak_live_bytes) - static_cast<int64_t>(old_peak)
            });
            return PreservedAnalyses::none();
        }
        fn.set_op_order(std::move(old_order));
        return PreservedAnalyses::all();
    }
};

// =========================================================================
// 14. Target Legalization (`target-legalize`)
// =========================================================================

class TargetLegalizePass final : public FunctionPass {
public:
    std::string_view name() const override { return "target-legalize"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        bool changed = false;
        const bool can_act = ctx.tti.spec().supports_fused_act;
        const bool can_res = ctx.tti.spec().supports_fused_residual;

        for (OpId oid : std::vector<OpId>(fn.op_order)) {
            OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;

            std::string f_act = op->attrs.get_string("fused_act", "");
            bool f_res = op->attrs.get_bool("fused_residual", false);
            bool need_unfuse_act = (!f_act.empty() && f_act != "none" && !can_act);
            bool need_unfuse_res = (f_res && !can_res);
            if (!need_unfuse_act && !need_unfuse_res) continue;

            TensorId final_out = op->outputs[0];
            const TensorNode* out_tn = fn.get_tensor(final_out);
            if (!out_tn) continue;

            TensorId cur_tid = final_out;
            OpId anchor = oid;

            if (need_unfuse_act) {
                TensorNode mid = *out_tn;
                mid.name += "_unfused_lin";
                mid.arena_offset = -1;
                TensorId mid_tid = fn.add_tensor(std::move(mid));
                op->outputs[0] = mid_tid;
                json_erase(op->attrs, "fused_act");

                OpNode act_op;
                if (f_act == "gelu_tanh") {
                    act_op.op = "gelu";
                    json_set(act_op.attrs, "approximate", make_json_string("tanh"));
                } else {
                    act_op.op = f_act;
                }
                act_op.inputs = {mid_tid};

                TensorId act_out_tid = final_out;
                if (need_unfuse_res) {
                    TensorNode mid2 = *out_tn;
                    mid2.name += "_unfused_act";
                    mid2.arena_offset = -1;
                    act_out_tid = fn.add_tensor(std::move(mid2));
                }
                act_op.outputs = {act_out_tid};
                anchor = fn.insert_op_after(anchor, std::move(act_op));
                cur_tid = act_out_tid;
                changed = true;
            }

            if (need_unfuse_res) {
                if (op->inputs.size() < 2) {
                    return std::unexpected("cannot legalize fused_residual without residual input");
                }
                TensorId res_tid = op->inputs[1];
                double alpha = op->attrs.get_double("fused_residual_alpha", 1.0);
                op->inputs.resize(1);
                json_erase(op->attrs, "fused_residual");
                json_erase(op->attrs, "fused_residual_alpha");

                if (!need_unfuse_act) {
                    TensorNode mid = *out_tn;
                    mid.name += "_unfused_pre_res";
                    mid.arena_offset = -1;
                    TensorId mid_tid = fn.add_tensor(std::move(mid));
                    op->outputs[0] = mid_tid;
                    cur_tid = mid_tid;
                }
                OpNode r_op;
                r_op.op = "residual_add";
                r_op.inputs = {res_tid, cur_tid};
                r_op.outputs = {final_out};
                if (std::abs(alpha - 1.0) > 1e-12) {
                    json_set(r_op.attrs, "alpha", make_json_double(alpha));
                }
                fn.insert_op_after(anchor, std::move(r_op));
                changed = true;
            }

            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "target-legalize", fn.name, oid, op->op,
                "lowered unsupported fused epilogue for target '" + ctx.tti.spec().name + "'", 0.0, 0
            });
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// 15. Compact + Exact Static Arena Planning (`arena-plan`)
// =========================================================================

class ArenaPlanPass final : public FunctionPass {
public:
    std::string_view name() const override { return "arena-plan"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        size_t before = fn.arena_bytes;
        fn.compact_and_renumber();
        auto res = fn.plan_arena(true);
        if (!res) return std::unexpected(res.error());
        ctx.remarks.push_back(PassRemark{
            RemarkKind::Analysis, "arena-plan", fn.name, INVALID_ID, "",
            "planned static arena " + std::to_string(fn.arena_bytes) + " B (naive " +
            std::to_string(fn.naive_bytes) + " B, slots=" + std::to_string(fn.num_slots) + ")",
            0.0, static_cast<int64_t>(fn.arena_bytes) - static_cast<int64_t>(before)
        });
        return PreservedAnalyses::none();
    }
};

// =========================================================================
// Default Pattern Groups (`canonicalize`, `algebraic`)
// =========================================================================

void register_default_patterns(PatternRegistry& pr) {
    // canonicalize
    pr.register_lambda("canonicalize", "nop_reshape", 4, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        const OpNode* op = fn.get_op(oid);
        if (!op || op->op != "reshape" || op->inputs.size() != 1 || op->outputs.size() != 1) return false;
        const auto* in_tn = fn.get_tensor(op->inputs[0]);
        const auto* out_tn = fn.get_tensor(op->outputs[0]);
        if (!in_tn || !out_tn || in_tn->shape != out_tn->shape) return false;
        rw.emit_remark(RemarkKind::Applied, oid, "reshape", "eliminated no-op reshape");
        rw.replace_op_with_tensor(oid, op->inputs[0]);
        return true;
    });

    pr.register_lambda("canonicalize", "nop_transpose", 4, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        const OpNode* op = fn.get_op(oid);
        if (!op || op->op != "transpose" || op->inputs.size() != 1 || op->outputs.size() != 1) return false;
        const auto* in_tn = fn.get_tensor(op->inputs[0]);
        if (!in_tn) return false;
        auto perm = get_perm_attr(*op, in_tn->shape.size());
        if (perm.size() != in_tn->shape.size() || !is_identity_perm(perm)) return false;
        rw.emit_remark(RemarkKind::Applied, oid, "transpose", "eliminated identity transpose");
        rw.replace_op_with_tensor(oid, op->inputs[0]);
        return true;
    });

    pr.register_lambda("canonicalize", "nop_cast", 4, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        const OpNode* op = fn.get_op(oid);
        if (!op || op->op != "cast" || op->inputs.size() != 1 || op->outputs.size() != 1) return false;
        const auto* in_tn = fn.get_tensor(op->inputs[0]);
        const auto* out_tn = fn.get_tensor(op->outputs[0]);
        if (!in_tn || !out_tn || in_tn->dtype != out_tn->dtype) return false;
        rw.emit_remark(RemarkKind::Applied, oid, "cast", "eliminated same-dtype cast");
        rw.replace_op_with_tensor(oid, op->inputs[0]);
        return true;
    });

    pr.register_lambda("canonicalize", "nop_scale", 4, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        const OpNode* op = fn.get_op(oid);
        if (!op || op->op != "scale" || op->inputs.size() != 1 || op->outputs.size() != 1) return false;
        double alpha = op->attrs.get_double("alpha", 1.0);
        double bias = op->attrs.get_double("bias", 0.0);
        if (std::abs(alpha - 1.0) > 1e-12 || std::abs(bias) > 1e-12) return false;
        rw.emit_remark(RemarkKind::Applied, oid, "scale", "eliminated scale(1.0, 0.0)");
        rw.replace_op_with_tensor(oid, op->inputs[0]);
        return true;
    });

    pr.register_lambda("canonicalize", "nop_full_slice", 3, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        const OpNode* op = fn.get_op(oid);
        if (!op || op->op != "slice" || op->inputs.size() != 1 || op->outputs.size() != 1) return false;
        const auto* in_tn = fn.get_tensor(op->inputs[0]);
        if (!in_tn || in_tn->shape.empty()) return false;
        int64_t ax = op->attrs.get_int("axis", -1);
        if (ax < 0) ax += static_cast<int64_t>(in_tn->shape.size());
        if (ax < 0 || ax >= static_cast<int64_t>(in_tn->shape.size())) return false;
        int64_t dim = in_tn->shape[static_cast<size_t>(ax)];
        int64_t st = op->attrs.get_int("start", 0);
        const auto* ev = op->attrs.find("end");
        int64_t en = (ev && !ev->is_null()) ? ev->as_int(dim) : dim;
        if (st == 0 && en == dim) {
            rw.emit_remark(RemarkKind::Applied, oid, "slice", "eliminated full-range slice");
            rw.replace_op_with_tensor(oid, op->inputs[0]);
            return true;
        }
        return false;
    });

    // algebraic
    pr.register_lambda("algebraic", "combine_scale_scale", 5, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        OpId inner_id = INVALID_ID;
        auto m = pat::m_SingleUseInput(0, pat::m_BindOp(inner_id, pat::m_Op("scale")));
        const OpNode* outer = fn.get_op(oid);
        if (!outer || outer->op != "scale") return false;
        pat::MatchContext mc{fn, rw.def_use, rw.op_reg};
        if (!m(mc, oid)) return false;
        const OpNode* inner = fn.get_op(inner_id);
        double a = inner->attrs.get_double("alpha", 1.0);
        double b1 = inner->attrs.get_double("bias", 0.0);
        double b = outer->attrs.get_double("alpha", 1.0);
        double b2 = outer->attrs.get_double("bias", 0.0);
        double new_bias = b * b1 + b2;
        OpNode* om = fn.get_op(oid);
        om->inputs[0] = inner->inputs[0];
        json_set(om->attrs, "alpha", make_json_double(a * b));
        if (std::abs(new_bias) > 1e-12 || om->attrs.find("bias") != nullptr) {
            json_set(om->attrs, "bias", make_json_double(new_bias));
        }
        rw.erase_op(inner_id);
        rw.emit_remark(RemarkKind::Applied, oid, "scale", "combined scale(scale(x))");
        return true;
    });

    pr.register_lambda("algebraic", "compose_transpose_transpose", 5, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        OpId inner_id = INVALID_ID;
        auto m = pat::m_SingleUseInput(0, pat::m_BindOp(inner_id, pat::m_Op("transpose")));
        const OpNode* outer = fn.get_op(oid);
        if (!outer || outer->op != "transpose") return false;
        pat::MatchContext mc{fn, rw.def_use, rw.op_reg};
        if (!m(mc, oid)) return false;
        const OpNode* inner = fn.get_op(inner_id);
        const auto* in_tn = fn.get_tensor(inner->inputs[0]);
        if (!in_tn) return false;
        size_t rank = in_tn->shape.size();
        auto p1 = get_perm_attr(*inner, rank);
        auto p2 = get_perm_attr(*outer, rank);
        if (p1.size() != rank || p2.size() != rank) return false;
        std::vector<int64_t> comp(rank);
        for (size_t i = 0; i < rank; ++i) comp[i] = p1[static_cast<size_t>(p2[i])];
        if (is_identity_perm(comp)) {
            rw.emit_remark(RemarkKind::Applied, oid, "transpose", "cancelled transpose(transpose(x))");
            rw.replace_op_with_tensor(oid, inner->inputs[0]);
            rw.erase_op(inner_id);
            return true;
        }
        OpNode* om = fn.get_op(oid);
        om->inputs[0] = inner->inputs[0];
        json_set(om->attrs, "perm", make_json_int_array(comp));
        json_erase(om->attrs, "dims");
        rw.erase_op(inner_id);
        rw.emit_remark(RemarkKind::Applied, oid, "transpose", "composed transpose(transpose(x))");
        return true;
    });

    pr.register_lambda("algebraic", "collapse_reshape_reshape", 5, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        OpId inner_id = INVALID_ID;
        auto m = pat::m_SingleUseInput(0, pat::m_BindOp(inner_id, pat::m_Op("reshape")));
        const OpNode* outer = fn.get_op(oid);
        if (!outer || outer->op != "reshape") return false;
        pat::MatchContext mc{fn, rw.def_use, rw.op_reg};
        if (!m(mc, oid)) return false;
        const OpNode* inner = fn.get_op(inner_id);
        OpNode* om = fn.get_op(oid);
        om->inputs[0] = inner->inputs[0];
        rw.erase_op(inner_id);
        rw.emit_remark(RemarkKind::Applied, oid, "reshape", "collapsed reshape(reshape(x))");
        return true;
    });

    pr.register_lambda("algebraic", "collapse_cast_cast_roundtrip", 5, [](IRFunction& fn, OpId oid, PatternRewriter& rw) {
        OpId inner_id = INVALID_ID;
        auto m = pat::m_SingleUseInput(0, pat::m_BindOp(inner_id, pat::m_Op("cast")));
        const OpNode* outer = fn.get_op(oid);
        if (!outer || outer->op != "cast") return false;
        pat::MatchContext mc{fn, rw.def_use, rw.op_reg};
        if (!m(mc, oid)) return false;
        const OpNode* inner = fn.get_op(inner_id);
        const auto* src_tn = fn.get_tensor(inner->inputs[0]);
        const auto* mid_tn = fn.get_tensor(outer->inputs[0]);
        const auto* dst_tn = fn.get_tensor(outer->outputs[0]);
        if (!src_tn || !mid_tn || !dst_tn) return false;
        // Safe when mid is wider than or equal to src and dst == src (e.g. f16 -> f32 -> f16)
        if (src_tn->dtype == dst_tn->dtype && dtype_nbytes(mid_tn->dtype) >= dtype_nbytes(src_tn->dtype)) {
            rw.emit_remark(RemarkKind::Applied, oid, "cast", "cancelled widening cast roundtrip");
            rw.replace_op_with_tensor(oid, inner->inputs[0]);
            rw.erase_op(inner_id);
            return true;
        }
        return false;
    });
}

} // namespace

void register_builtin_passes(PassRegistry& pass_reg, PatternRegistry& pat_reg) {
    static bool global_pat_init = false;
    if (!global_pat_init) {
        register_default_patterns(PatternRegistry::global());
        global_pat_init = true;
    }
    if (&pat_reg != &PatternRegistry::global() && pat_reg.get_group("canonicalize").empty()) {
        register_default_patterns(pat_reg);
    }

    pass_reg.register_function_pass<DcePass>(
        {"dce", {"dead-code-elim"}, PassPhase::Cleanup, "Remove unreachable dead ops via backward liveness", false, 1});
    pass_reg.register_function_pass<IdentityElimPass>(
        {"identity-elim", {"canonicalize"}, PassPhase::Cleanup, "Eliminate identity reshape/transpose/cast/scale/slice ops", false, 1});
    pass_reg.register_function_pass<CsePass>(
        {"cse", {"gvn"}, PassPhase::Cleanup, "Value-numbering CSE for pure & commutative ops", false, 1});
    pass_reg.register_function_pass<AlgebraicSimplifyPass>(
        {"algebraic-simplify", {"alg-simp"}, PassPhase::Algebraic, "Greedy pattern rewriter for algebraic identities", false, 1});
    pass_reg.register_function_pass<ConvBnFoldPass>(
        {"conv-bn-fold", {}, PassPhase::Algebraic, "Fold BatchNorm into preceding Conv1d/Conv2d in FP64", false, 2});
    pass_reg.register_function_pass<LinearScaleFoldPass>(
        {"linear-scale-fold", {}, PassPhase::Algebraic, "Fold scalar scale into preceding dense Linear weight/bias", false, 2});
    pass_reg.register_function_pass<LinearFusionPass>(
        {"linear-fusion", {}, PassPhase::Algebraic, "Collapse consecutive bias-free dense Linears (TTI-gated)", false, 2});
    pass_reg.register_function_pass<SharedFwhtPass>(
        {"shared-fwht", {}, PassPhase::Fusion, "Hoist shared FWHT rotation across sibling e8_linear ops", false, 2});
    pass_reg.register_function_pass<FuseNormLinearPass>(
        {"fuse-norm-linear", {}, PassPhase::Fusion, "Absorb RMSNorm gamma into downstream dense Linear weight", false, 2});
    pass_reg.register_function_pass<FuseLinearActPass>(
        {"fuse-linear-act", {"vertical-fuse"}, PassPhase::Fusion, "Vertically fuse Linear/E8/W4/W8 + Act + ResidualAdd epilogue", false, 2});
    pass_reg.register_function_pass<HorizontalLinearFusePass>(
        {"horizontal-linear-fuse", {"qkv-fuse"}, PassPhase::Fusion, "Horizontally fuse sibling dense Linears (Q/K/V, Gate/Up)", false, 3});
    pass_reg.register_module_pass<WeightDedupPass>(
        {"weight-dedup", {}, PassPhase::MemoryPlan, "Content-hash weight deduplication and unreferenced GC", true, 3});
    pass_reg.register_function_pass<ScheduleMinArenaPass>(
        {"schedule-min-arena", {}, PassPhase::Scheduling, "Memory-pressure-aware list scheduling minimizing peak arena", false, 3});
    pass_reg.register_function_pass<TargetLegalizePass>(
        {"target-legalize", {"legalize"}, PassPhase::Legalize, "Lower unsupported fused epilogues for target capabilities", false, 0});
    pass_reg.register_function_pass<ArenaPlanPass>(
        {"arena-plan", {}, PassPhase::MemoryPlan, "Compact IR IDs and run exact static arena interval coloring", false, 0});

    register_quant_and_pgo_passes(pass_reg);
    register_vertical_passes(pass_reg);
}

} // namespace kiri::compiler
