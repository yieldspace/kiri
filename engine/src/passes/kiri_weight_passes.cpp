#include "kiri_weight_passes.hpp"

#include "kiri_quant_passes.hpp"
#include "../kiri_analysis.hpp"
#include "../kiri_intra_fold.hpp"
#include "../kiri_pgo.hpp"
#include "../kiri_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

namespace {

using namespace quant_detail;

// Bit-exact raw-byte axis-0 slice [lo, hi) for any tensor with shape[0] == N
std::optional<WeightTensor> slice_axis0_raw(const WeightTensor& wt, int64_t lo, int64_t hi) {
    if (wt.shape.empty() || lo < 0 || hi <= lo || hi > wt.shape[0]) return std::nullopt;
    const size_t elem_sz = dtype_nbytes(wt.dtype);
    if (elem_sz == 0) return std::nullopt;
    size_t row_elems = 1;
    for (size_t d = 1; d < wt.shape.size(); ++d) {
        if (wt.shape[d] <= 0) return std::nullopt;
        row_elems *= static_cast<size_t>(wt.shape[d]);
    }
    const size_t row_bytes = row_elems * elem_sz;
    const size_t start_off = static_cast<size_t>(lo) * row_bytes;
    const size_t slice_bytes = static_cast<size_t>(hi - lo) * row_bytes;
    if (start_off + slice_bytes > wt.data.size()) return std::nullopt;

    WeightTensor out;
    out.dtype = wt.dtype;
    out.shape = wt.shape;
    out.shape[0] = hi - lo;
    out.data.assign(
        wt.data.begin() + static_cast<std::ptrdiff_t>(start_off),
        wt.data.begin() + static_cast<std::ptrdiff_t>(start_off + slice_bytes)
    );
    return out;
}

// =========================================================================
// Pass 1: Lossless Demanded-Elements Row Pruning & Zero-Bias Removal
//         (`demanded-elements`)
// =========================================================================

class DemandedElementsPass final : public FunctionPass {
public:
    std::string_view name() const override { return "demanded-elements"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const double zero_eps = ctx.get_opt_double("zero_bias_eps", 1e-8);
        bool changed = false;

        // Sub-pass A: Lossless zero-bias elimination
        for (OpId oid : fn.op_order) {
            OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            if (op->op != "linear" && op->op != "w4_linear" && op->op != "w8_linear" &&
                op->op != "e8_linear" && op->op != "trellis_linear" &&
                op->op != "shared_basis_linear" && op->op != "conv1d" && op->op != "conv2d") {
                continue;
            }
            auto bit = op->weights.find("bias");
            if (bit == op->weights.end()) continue;
            const WeightTensor* bt = ctx.weights->find(bit->second);
            if (!bt || !is_floating_dtype(bt->dtype)) continue;
            auto vals = bt->to_f64();
            if (!vals) continue;
            double max_abs = 0.0;
            for (double v : *vals) max_abs = std::max(max_abs, std::abs(v));
            if (max_abs <= zero_eps) {
                const int64_t saved = static_cast<int64_t>(bt->nbytes());
                op->weights.erase(bit);
                changed = true;
                ctx.remarks.push_back(PassRemark{
                    RemarkKind::Applied, "demanded-elements", fn.name, oid, op->op,
                    "eliminated zero bias tensor", 0.0, -saved
                });
            }
        }

        // Sub-pass B: Backward demanded-elements row pruning for linear/w4/w8/e8 -> slice(axis=-1)
        const auto& du = ctx.am.get<DefUseAnalysis>(fn, ctx.weights, ctx.tti, ctx.workload);
        std::unordered_set<TensorId> output_set(fn.output_ids.begin(), fn.output_ids.end());

        auto primary_slot = [](std::string_view op_name) -> std::string_view {
            if (op_name == "linear") return "weight";
            if (op_name == "w4_linear" || op_name == "w8_linear") return "qweight";
            if (op_name == "e8_linear") return "codes";
            return "";
        };

        for (OpId oid : std::vector<OpId>(fn.op_order)) {
            OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || op->outputs.size() != 1) continue;
            std::string_view pslot = primary_slot(op->op);
            if (pslot.empty()) continue;
            if (op->attrs.get_bool("fused_residual", false)) continue;
            if (op->weights.contains("sp_row_ptr") || op->weights.contains("sp_vals")) continue;

            TensorId out_tid = op->outputs[0];
            if (output_set.contains(out_tid)) continue;
            const TensorNode* out_tn = fn.get_tensor(out_tid);
            if (!out_tn || out_tn->shape.empty()) continue;
            const int64_t rank = static_cast<int64_t>(out_tn->shape.size());
            const int64_t N_out = out_tn->shape.back();
            if (N_out <= 1) continue;

            auto cit = du.consumers.find(out_tid);
            if (cit == du.consumers.end() || cit->second.empty()) continue;

            // Every consumer must be a last-axis slice
            int64_t lo = N_out;
            int64_t hi = 0;
            bool all_last_slices = true;
            std::vector<std::tuple<OpId, int64_t, int64_t>> slices;
            for (OpId cid : cit->second) {
                const OpNode* cop = fn.get_op(cid);
                if (!cop || !cop->alive || cop->op != "slice" || cop->inputs.size() != 1 || cop->outputs.size() != 1) {
                    all_last_slices = false;
                    break;
                }
                int64_t ax = cop->attrs.get_int("axis", -1);
                if (ax < 0) ax += rank;
                if (ax != rank - 1) {
                    all_last_slices = false;
                    break;
                }
                int64_t st = cop->attrs.get_int("start", 0);
                const auto* ev = cop->attrs.find("end");
                int64_t en = (ev && !ev->is_null()) ? ev->as_int(N_out) : N_out;
                if (st < 0) st += N_out;
                if (en < 0) en += N_out;
                st = std::clamp<int64_t>(st, 0, N_out);
                en = std::clamp<int64_t>(en, st, N_out);
                if (en <= st) {
                    all_last_slices = false;
                    break;
                }
                lo = std::min(lo, st);
                hi = std::max(hi, en);
                slices.emplace_back(cid, st, en);
            }
            if (!all_last_slices || lo >= hi || (lo == 0 && hi == N_out)) continue;

            // Verify all axis-0-indexed weight tensors match N_out and can be sliced bit-exactly
            static constexpr std::string_view kRowSlots[] = {
                "weight", "qweight", "codes", "scales", "zero_points", "scale_row", "bias", "lrq_u"
            };
            std::map<std::string, WeightTensor> sliced_weights;
            size_t before_wbytes = 0;
            size_t after_wbytes = 0;
            bool ok = true;
            for (std::string_view slot_sv : kRowSlots) {
                std::string slot(slot_sv);
                auto wit = op->weights.find(slot);
                if (wit == op->weights.end()) continue;
                const WeightTensor* wt = ctx.weights->find(wit->second);
                if (!wt || wt->shape.empty() || wt->shape[0] != N_out) {
                    ok = false;
                    break;
                }
                auto sw = slice_axis0_raw(*wt, lo, hi);
                if (!sw) {
                    ok = false;
                    break;
                }
                before_wbytes += wt->nbytes();
                after_wbytes += sw->nbytes();
                sliced_weights.emplace(std::move(slot), std::move(*sw));
            }
            if (!ok || !sliced_weights.contains(std::string(pslot))) continue;

            // Commit sliced weights
            for (auto& [slot, sw] : sliced_weights) {
                std::string orig_key = op->weights.at(slot);
                op->weights[slot] = ctx.weights->add_unique(
                    orig_key + "_rows_" + std::to_string(lo) + "_" + std::to_string(hi),
                    std::move(sw)
                );
            }
            const int64_t new_N = hi - lo;
            if (TensorNode* mtn = fn.get_tensor(out_tid)) {
                mtn->shape.back() = new_N;
                mtn->recompute_bytes();
            }

            // Rebase downstream slice bounds; eliminate full-range slices immediately!
            for (const auto& [cid, st, en] : slices) {
                OpNode* cop = fn.get_op(cid);
                if (!cop || !cop->alive) continue;
                const int64_t nst = st - lo;
                const int64_t nen = en - lo;
                if (nst == 0 && nen == new_N) {
                    TensorId sl_out = cop->outputs[0];
                    if (output_set.contains(sl_out)) {
                        // Preserve graph output tensor name by redirecting op output directly
                        if (TensorNode* sl_tn = fn.get_tensor(sl_out)) {
                            if (TensorNode* otn = fn.get_tensor(out_tid)) otn->name = sl_tn->name;
                        }
                    }
                    fn.replace_all_uses_with(sl_out, out_tid);
                    fn.erase_op(cid);
                } else {
                    json_set(cop->attrs, "start", make_json_int(nst));
                    json_set(cop->attrs, "end", make_json_int(nen));
                }
            }

            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "demanded-elements", fn.name, oid, op->op,
                "pruned unused output rows " + std::to_string(N_out) + " -> " + std::to_string(new_N) +
                    " ([" + std::to_string(lo) + ":" + std::to_string(hi) + "])",
                0.0, static_cast<int64_t>(after_wbytes) - static_cast<int64_t>(before_wbytes)
            });
            ctx.am.invalidate(PreservedAnalyses::none());
            auto more = run(fn, ctx);
            if (!more) return more;
            return PreservedAnalyses::none();
        }

        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 2: Zipf Frequency-Aware Mixed-Precision Embedding (`graph-zipf-embed`)
// =========================================================================

class GraphZipfEmbedPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-zipf-embed"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const double hot_ratio = std::clamp(ctx.get_opt_double("hot_ratio", 0.1), 0.01, 0.5);
        auto hot_mode_res = parse_quant_mode(ctx.get_opt("hot_mode", "fp16"));
        auto cold_mode_res = parse_quant_mode(ctx.get_opt("cold_mode", "e8_2p0"));
        if (!hot_mode_res) return std::unexpected(hot_mode_res.error());
        if (!cold_mode_res) return std::unexpected(cold_mode_res.error());
        const QuantMode hot_mode = *hot_mode_res;
        const QuantMode cold_mode = *cold_mode_res;

        const int group_size = ctx.get_opt_int("group_size", 128);
        const bool use_fwht = ctx.get_opt_bool("use_fwht", true);
        const int fwht_bs = ctx.get_opt_int("fwht_block_size", 128);
        const int64_t min_vocab = std::max<int64_t>(16, static_cast<int64_t>(ctx.get_opt_int("min_vocab", 256)));
        const std::string effort = ctx.get_opt("effort", "balanced");
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');

        auto encode_partition = [&](
            QuantMode mode,
            const std::vector<double>& W_sub,
            int V_sub,
            int D,
            uint64_t seed
        ) -> std::expected<QuantizedArtifact, std::string> {
            if (mode == QuantMode::Fp16) {
                QuantizedArtifact art;
                art.target_op = "zipf_embedding";
                WeightTensor wt16 = make_f16_tensor_from_f64(W_sub, {V_sub, D});
                art.weight_bytes = wt16.nbytes();
                art.tensors["weight"] = std::move(wt16);
                return art;
            }
            const bool is_e8 = (mode == QuantMode::E8_1p0 || mode == QuantMode::E8_1p5 ||
                                mode == QuantMode::E8_2p0 || mode == QuantMode::E8_2p5 ||
                                mode == QuantMode::E8_3p0);
            if (is_e8) {
                return quantize_for_mode(
                    mode, W_sub, V_sub, D, group_size, false, use_fwht, fwht_bs, seed, nullptr, 0, 8, 0.0, effort, false, false
                );
            }
            const int bits = (mode == QuantMode::W4) ? 4 : 8;
            return quantize_scalar_wn(W_sub, V_sub, D, bits, group_size, false, nullptr, false);
        };

        bool changed = false;
        std::vector<OpId> snapshot = fn.op_order;
        for (OpId oid : snapshot) {
            OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || op->op != "embedding" || op->inputs.size() != 1 || op->outputs.size() != 1) {
                continue;
            }
            auto wit = op->weights.find("weight");
            if (wit == op->weights.end()) continue;
            if (is_protected(wit->second, protect)) continue;
            const std::string wkey = wit->second;
            const WeightTensor* wt = ctx.weights->find(wkey);
            if (!wt || wt->shape.size() != 2 || !is_floating_dtype(wt->dtype)) continue;
            const int64_t V = wt->shape[0];
            const int64_t D = wt->shape[1];
            if (V < min_vocab || D < 8) continue;

            auto W_all = wt->to_f64();
            if (!W_all) continue;
            const size_t old_bytes = wt->nbytes();

            // Determine hot token ranking (PGO token_freq DESC, fallback BPE low-ID-first)
            std::vector<int64_t> order(static_cast<size_t>(V));
            std::iota(order.begin(), order.end(), 0);
            if (ctx.pgo) {
                if (const auto* st = ctx.pgo->find_for_op(*op, &fn);
                    st && st->has_token_freq() && static_cast<int64_t>(st->token_freq.size()) == V) {
                    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                        return st->token_freq[static_cast<size_t>(a)] > st->token_freq[static_cast<size_t>(b)];
                    });
                }
            }

            const int64_t V_hot = std::clamp<int64_t>(
                static_cast<int64_t>(std::llround(static_cast<double>(V) * hot_ratio)), 1, V - 1
            );
            const int64_t V_cold = V - V_hot;

            // Build I32 row_map[V]: hot -> hot_idx (>= 0), cold -> ~cold_idx (< 0)
            std::vector<int32_t> row_map_vals(static_cast<size_t>(V), 0);
            std::vector<double> W_hot(static_cast<size_t>(V_hot * D));
            std::vector<double> W_cold(static_cast<size_t>(V_cold * D));
            for (int64_t hi = 0; hi < V_hot; ++hi) {
                const int64_t tok = order[static_cast<size_t>(hi)];
                row_map_vals[static_cast<size_t>(tok)] = static_cast<int32_t>(hi);
                std::memcpy(
                    W_hot.data() + static_cast<size_t>(hi * D),
                    W_all->data() + static_cast<size_t>(tok * D),
                    static_cast<size_t>(D) * sizeof(double)
                );
            }
            for (int64_t ci = 0; ci < V_cold; ++ci) {
                const int64_t tok = order[static_cast<size_t>(V_hot + ci)];
                row_map_vals[static_cast<size_t>(tok)] = ~static_cast<int32_t>(ci);
                std::memcpy(
                    W_cold.data() + static_cast<size_t>(ci * D),
                    W_all->data() + static_cast<size_t>(tok * D),
                    static_cast<size_t>(D) * sizeof(double)
                );
            }

            uint64_t seed = 0x9e3779b97f4a7c15ULL;
            for (char ch : wkey) seed = seed * 131ULL + static_cast<uint8_t>(ch);

            auto hot_art = encode_partition(hot_mode, W_hot, static_cast<int>(V_hot), static_cast<int>(D), seed ^ 0x1111ULL);
            auto cold_art = encode_partition(cold_mode, W_cold, static_cast<int>(V_cold), static_cast<int>(D), seed ^ 0x2222ULL);
            if (!hot_art) return std::unexpected(hot_art.error());
            if (!cold_art) return std::unexpected(cold_art.error());

            WeightTensor rm_wt;
            rm_wt.dtype = KIRI_DTYPE_I32;
            rm_wt.shape = {V};
            rm_wt.data.resize(static_cast<size_t>(V) * sizeof(int32_t));
            std::memcpy(rm_wt.data.data(), row_map_vals.data(), rm_wt.data.size());

            const size_t new_bytes = hot_art->weight_bytes + cold_art->weight_bytes + rm_wt.nbytes();
            if (new_bytes >= old_bytes) continue;

            std::string rm_key = ctx.weights->add_unique(wkey + ".zipf_row_map", std::move(rm_wt));

            std::map<std::string, std::string> hot_keys;
            for (auto& [role, t] : hot_art->tensors) {
                hot_keys[role] = ctx.weights->add_unique(wkey + ".zipf_hot." + role, std::move(t));
            }
            hot_keys["row_map"] = rm_key;

            std::map<std::string, std::string> cold_keys;
            for (auto& [role, t] : cold_art->tensors) {
                cold_keys[role] = ctx.weights->add_unique(wkey + ".zipf_cold." + role, std::move(t));
            }
            cold_keys["row_map"] = rm_key;

            const TensorId idx_tid = op->inputs[0];
            const TensorId orig_out = op->outputs[0];
            const TensorNode orig_out_tn = *fn.get_tensor(orig_out);

            TensorNode hot_tn = orig_out_tn;
            hot_tn.id = INVALID_ID;
            hot_tn.name = orig_out_tn.name + "_zipf_hot";
            hot_tn.arena_offset = -1;
            TensorId hot_tid = fn.add_tensor(std::move(hot_tn));

            TensorNode cold_tn = orig_out_tn;
            cold_tn.id = INVALID_ID;
            cold_tn.name = orig_out_tn.name + "_zipf_cold";
            cold_tn.arena_offset = -1;
            TensorId cold_tid = fn.add_tensor(std::move(cold_tn));

            OpNode op_hot;
            op_hot.op = "zipf_embedding";
            op_hot.inputs = {idx_tid};
            op_hot.outputs = {hot_tid};
            op_hot.weights = std::move(hot_keys);
            json_set(op_hot.attrs, "zipf_part", make_json_string("hot"));
            json_set(op_hot.attrs, "embedding_dim", make_json_int(D));
            for (const auto& [k, v] : hot_art->int_attrs) json_set(op_hot.attrs, k, make_json_int(v));

            OpNode op_cold;
            op_cold.op = "zipf_embedding";
            op_cold.inputs = {idx_tid};
            op_cold.outputs = {cold_tid};
            op_cold.weights = std::move(cold_keys);
            json_set(op_cold.attrs, "zipf_part", make_json_string("cold"));
            json_set(op_cold.attrs, "embedding_dim", make_json_int(D));
            for (const auto& [k, v] : cold_art->int_attrs) json_set(op_cold.attrs, k, make_json_int(v));

            OpNode op_sum;
            op_sum.op = "add";
            op_sum.inputs = {hot_tid, cold_tid};
            op_sum.outputs = {orig_out};

            OpId h_id = fn.insert_op_before(oid, std::move(op_hot));
            OpId c_id = fn.insert_op_after(h_id, std::move(op_cold));
            fn.insert_op_after(c_id, std::move(op_sum));
            fn.erase_op(oid);

            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "graph-zipf-embed", fn.name, h_id, "zipf_embedding",
                "split embedding " + std::to_string(V) + "x" + std::to_string(D) +
                    " into hot(" + std::to_string(V_hot) + " " + std::string(quant_mode_name(hot_mode)) +
                    ") + cold(" + std::to_string(V_cold) + " " + std::string(quant_mode_name(cold_mode)) + ")",
                0.0, static_cast<int64_t>(new_bytes) - static_cast<int64_t>(old_bytes)
            });
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 3: Cross-Layer Shared Basis Extraction (`graph-shared-basis`)
// =========================================================================

class GraphSharedBasisPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-shared-basis"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const int req_rank = ctx.get_opt_int("rank", 0);
        const double rank_ratio = std::clamp(ctx.get_opt_double("rank_ratio", 0.5), 0.05, 0.95);
        const int min_group = std::max(2, ctx.get_opt_int("min_group", 2));
        const int64_t min_dim = std::max<int64_t>(8, static_cast<int64_t>(ctx.get_opt_int("min_dim", 16)));
        const int align = std::max(1, ctx.get_opt_int("align", 8));
        const double damp_rel = ctx.get_opt_double("damp_rel", 1e-2);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');

        struct GroupKey {
            int64_t N = 0;
            int64_t K = 0;
            KiriDType dtype = KIRI_DTYPE_F32;
            bool operator<(const GroupKey& o) const {
                if (N != o.N) return N < o.N;
                if (K != o.K) return K < o.K;
                return static_cast<int>(dtype) < static_cast<int>(o.dtype);
            }
        };

        std::map<GroupKey, std::vector<OpId>> groups;
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || op->op != "linear" || op->inputs.size() != 1 || op->outputs.size() != 1) continue;
            if (op->attrs.find("fused_act") || op->attrs.get_bool("fused_residual", false)) continue;
            auto wit = op->weights.find("weight");
            if (wit == op->weights.end()) continue;
            if (is_protected(wit->second, protect)) continue;
            const WeightTensor* wt = ctx.weights->find(wit->second);
            if (!wt || wt->shape.size() != 2 || !is_floating_dtype(wt->dtype)) continue;
            const int64_t N = wt->shape[0];
            const int64_t K = wt->shape[1];
            if (N < min_dim || K < min_dim) continue;
            groups[GroupKey{N, K, wt->dtype}].push_back(oid);
        }

        bool changed = false;
        int group_idx = 0;
        for (const auto& [gk, oids] : groups) {
            const int64_t L = static_cast<int64_t>(oids.size());
            if (L < min_group) continue;
            const int64_t N = gk.N;
            const int64_t K = gk.K;

            int r = req_rank > 0
                ? req_rank
                : std::max(align, static_cast<int>(std::llround((static_cast<double>(K) * rank_ratio) / align)) * align);
            r = std::min<int>(r, static_cast<int>(std::min(K - 1, L * N - 1)));
            if (r <= 0) continue;

            // Strict size reduction check: shared V [R, K] + L * C_l [N, R] < L * W_l [N, K]
            const int64_t old_params = L * N * K;
            const int64_t new_params = static_cast<int64_t>(r) * K + L * N * static_cast<int64_t>(r);
            if (new_params >= old_params) continue;

            // Stack all L weight matrices vertically into [L*N, K] and optionally average PGO Grams
            std::vector<float> W_stack(static_cast<size_t>(L * N * K));
            std::vector<double> gram_avg;
            int gram_cnt = 0;
            bool ok = true;
            for (int64_t l = 0; l < L; ++l) {
                const OpNode* op = fn.get_op(oids[static_cast<size_t>(l)]);
                const WeightTensor* wt = ctx.weights->find(op->weights.at("weight"));
                auto wf64 = wt ? wt->to_f64() : std::unexpected("missing weight");
                if (!wf64 || static_cast<int64_t>(wf64->size()) != N * K) { ok = false; break; }
                float* dst = W_stack.data() + static_cast<size_t>(l * N * K);
                for (size_t i = 0; i < wf64->size(); ++i) dst[i] = static_cast<float>((*wf64)[i]);

                if (ctx.pgo) {
                    if (const auto* st = ctx.pgo->find_for_op(*op, &fn); st && st->has_gram() && st->dim == K) {
                        if (gram_avg.empty()) gram_avg.assign(static_cast<size_t>(K * K), 0.0);
                        for (size_t i = 0; i < gram_avg.size(); ++i) gram_avg[i] += st->gram[i];
                        ++gram_cnt;
                    }
                }
            }
            if (!ok) continue;
            if (gram_cnt > 0) {
                for (double& v : gram_avg) v /= static_cast<double>(gram_cnt);
            }

            std::vector<float> v_f32(static_cast<size_t>(r * K));
            std::vector<float> u_stack_f32(static_cast<size_t>(L * N * r));
            if (!factorize_linear_gram_svd_f32(
                    W_stack.data(),
                    gram_cnt > 0 ? gram_avg.data() : nullptr,
                    static_cast<int>(L * N),
                    static_cast<int>(K),
                    r,
                    damp_rel,
                    v_f32.data(),
                    u_stack_f32.data())) {
                continue;
            }

            std::vector<double> v_f64(v_f32.begin(), v_f32.end());
            auto v_wt = WeightTensor::from_f64(v_f64, {r, K}, gk.dtype);
            if (!v_wt) continue;
            const size_t v_bytes = v_wt->nbytes();
            std::string v_key = ctx.weights->add_unique(
                "shared_basis.g" + std::to_string(group_idx++) + ".V", std::move(*v_wt)
            );

            size_t before_bytes = 0;
            size_t after_bytes = v_bytes;
            for (int64_t l = 0; l < L; ++l) {
                OpNode* op = fn.get_op(oids[static_cast<size_t>(l)]);
                const std::string orig_wkey = op->weights.at("weight");
                if (const auto* owt = ctx.weights->find(orig_wkey)) before_bytes += owt->nbytes();

                const float* src_c = u_stack_f32.data() + static_cast<size_t>(l * N * r);
                std::vector<double> c_f64(static_cast<size_t>(N * r));
                for (size_t i = 0; i < c_f64.size(); ++i) c_f64[i] = static_cast<double>(src_c[i]);
                auto c_wt = WeightTensor::from_f64(c_f64, {N, r}, gk.dtype);
                if (!c_wt) continue;
                after_bytes += c_wt->nbytes();
                std::string c_key = ctx.weights->add_unique(orig_wkey + ".sb_coeff", std::move(*c_wt));

                std::string bias_key;
                if (auto bit = op->weights.find("bias"); bit != op->weights.end()) bias_key = bit->second;

                op->op = "shared_basis_linear";
                op->weights.clear();
                op->weights["basis"] = v_key;
                op->weights["coeff"] = std::move(c_key);
                if (!bias_key.empty()) op->weights["bias"] = std::move(bias_key);
                json_set(op->attrs, "mode", make_json_string("row"));
            }

            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "graph-shared-basis", fn.name, oids.front(), "shared_basis_linear",
                "extracted shared rank-" + std::to_string(r) + " basis across " + std::to_string(L) +
                    " linears [" + std::to_string(N) + "x" + std::to_string(K) + "]",
                0.0, static_cast<int64_t>(after_bytes) - static_cast<int64_t>(before_bytes)
            });
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

// =========================================================================
// Pass 4: Global RD-Guided Low-Rank SVD Decomposition (`graph-low-rank`)
// =========================================================================

class GraphLowRankPass final : public FunctionPass {
public:
    std::string_view name() const override { return "graph-low-rank"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        if (!ctx.weights) return PreservedAnalyses::all();
        const double budget = ctx.get_opt_double("budget", 0.75);
        if (budget <= 0.0 || budget >= 1.0 - 1e-9) return PreservedAnalyses::all();
        const double min_rank_ratio = std::clamp(ctx.get_opt_double("min_rank_ratio", 0.25), 0.05, 0.95);
        const int align = std::max(1, ctx.get_opt_int("align", 8));
        const int64_t min_params = std::max<int64_t>(64, static_cast<int64_t>(ctx.get_opt_int("min_params", 1024)));
        const double damp_rel = ctx.get_opt_double("damp_rel", 1e-2);
        const auto protect = split_list(ctx.get_opt("protect", ""), ',');

        struct LinearSite {
            OpId oid = INVALID_ID;
            std::string wkey;
            int64_t N = 0;
            int64_t K = 0;
            KiriDType dtype = KIRI_DTYPE_F32;
            int r_max = 0;
            std::vector<float> v_full; // [r_max, K]
            std::vector<float> u_full; // [N, r_max]
        };

        std::vector<LinearSite> sites;
        std::vector<SiteCandidates> rd_sites;
        double total_bytes = 0.0;

        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive || op->op != "linear" || op->inputs.size() != 1 || op->outputs.size() != 1) continue;
            if (op->attrs.find("fused_act") || op->attrs.get_bool("fused_residual", false)) continue;
            auto wit = op->weights.find("weight");
            if (wit == op->weights.end()) continue;
            if (is_protected(wit->second, protect)) continue;
            const WeightTensor* wt = ctx.weights->find(wit->second);
            if (!wt || wt->shape.size() != 2 || !is_floating_dtype(wt->dtype)) continue;

            const int64_t N = wt->shape[0];
            const int64_t K = wt->shape[1];
            if (N * K < min_params || std::min(N, K) < 4) continue;

            // Maximum rank strictly reducing parameters: R * (N + K) < N * K
            const int64_t r_break = (N * K - 1) / (N + K);
            const int r_max = static_cast<int>(std::min<int64_t>(std::min(N - 1, K - 1), r_break));
            if (r_max < 1) continue;

            auto wf64 = wt->to_f64();
            if (!wf64) continue;
            std::vector<float> wf32(wf64->size());
            double w_norm2 = 0.0;
            for (size_t i = 0; i < wf64->size(); ++i) {
                wf32[i] = static_cast<float>((*wf64)[i]);
                w_norm2 += (*wf64)[i] * (*wf64)[i];
            }
            w_norm2 = std::max(w_norm2, 1e-12);

            const double* gram_ptr = nullptr;
            std::vector<double> gram_buf;
            if (ctx.pgo) {
                if (const auto* st = ctx.pgo->find_for_op(*op, &fn); st && st->has_gram() && st->dim == K) {
                    gram_buf = st->gram;
                    gram_ptr = gram_buf.data();
                }
            }

            std::vector<float> v_full(static_cast<size_t>(r_max * K));
            std::vector<float> u_full(static_cast<size_t>(N * r_max));
            if (!factorize_linear_gram_svd_f32(
                    wf32.data(), gram_ptr, static_cast<int>(N), static_cast<int>(K), r_max, damp_rel,
                    v_full.data(), u_full.data())) {
                continue;
            }

            // Build candidate ranks in descending-SVD-component order
            const int eff_align = (r_max >= 2 * align) ? align : 1;
            const int r_lo = std::clamp(
                static_cast<int>(std::llround((static_cast<double>(r_max) * min_rank_ratio) / eff_align)) * eff_align,
                1, r_max
            );
            std::vector<int> cand_ranks;
            for (int r = r_lo; r <= r_max; r += eff_align) cand_ranks.push_back(r);
            if (cand_ranks.empty() || cand_ranks.back() != r_max) cand_ranks.push_back(r_max);

            const size_t elem_sz = dtype_nbytes(wt->dtype);
            const double full_b = static_cast<double>(wt->nbytes());
            total_bytes += full_b;

            SiteCandidates sc;
            sc.site_name = "lr_" + std::to_string(sites.size());
            sc.weight = 1.0;

            // Evaluate exact Frobenius reconstruction error for each candidate rank:
            // - Unweighted SVD (gram == nullptr): U_j and V_j are orthogonal with balanced sqrt(sigma_j) scaling,
            //   so by Parseval's identity ||W - U_r V_r||_F^2 = ||W||_F^2 - sum_{j<r} ||u_j||_2^2 * ||v_j||_2^2 in O(r_max*(N+K)).
            // - Gram-weighted SVD (gram != nullptr): single incremental residual pass O(N*K*r_max) instead of O(|cands|*N*K*r_max).
            std::vector<double> rank_err2(cand_ranks.size(), 0.0);
            if (!gram_ptr) {
                std::vector<double> sv2(static_cast<size_t>(r_max), 0.0);
                for (int j = 0; j < r_max; ++j) {
                    double un2 = 0.0, vn2 = 0.0;
                    for (int64_t n = 0; n < N; ++n) {
                        double u = static_cast<double>(u_full[static_cast<size_t>(n * r_max + j)]);
                        un2 += u * u;
                    }
                    for (int64_t k = 0; k < K; ++k) {
                        double v = static_cast<double>(v_full[static_cast<size_t>(j * K + k)]);
                        vn2 += v * v;
                    }
                    sv2[static_cast<size_t>(j)] = un2 * vn2;
                }
                double captured = 0.0;
                int prev_r = 0;
                for (size_t ci = 0; ci < cand_ranks.size(); ++ci) {
                    int r = cand_ranks[ci];
                    for (int j = prev_r; j < r; ++j) captured += sv2[static_cast<size_t>(j)];
                    prev_r = r;
                    rank_err2[ci] = std::max(0.0, w_norm2 - captured);
                }
            } else {
                std::vector<double> resid = *wf64;
                int prev_r = 0;
                for (size_t ci = 0; ci < cand_ranks.size(); ++ci) {
                    int r = cand_ranks[ci];
                    for (int j = prev_r; j < r; ++j) {
                        const float* vj = v_full.data() + static_cast<size_t>(j * K);
                        for (int64_t n = 0; n < N; ++n) {
                            double unj = static_cast<double>(u_full[static_cast<size_t>(n * r_max + j)]);
                            double* rn = resid.data() + static_cast<size_t>(n * K);
                            for (int64_t k = 0; k < K; ++k) {
                                rn[k] -= unj * static_cast<double>(vj[k]);
                            }
                        }
                    }
                    prev_r = r;
                    double e2 = 0.0;
                    for (double rv : resid) e2 += rv * rv;
                    rank_err2[ci] = e2;
                }
            }
            for (size_t ci = 0; ci < cand_ranks.size(); ++ci) {
                int r = cand_ranks[ci];
                double c_bytes = static_cast<double>(r * (N + K)) * static_cast<double>(elem_sz);
                sc.options.push_back(CandidateOption{
                    std::to_string(r), "low_rank", c_bytes, c_bytes, rank_err2[ci] / w_norm2, "{}"
                });
            }
            // Original full-rank option
            sc.options.push_back(CandidateOption{
                "keep", "keep", full_b, full_b, 0.0, "{}"
            });

            rd_sites.push_back(std::move(sc));
            sites.push_back(LinearSite{oid, wit->second, N, K, wt->dtype, r_max, std::move(v_full), std::move(u_full)});
        }

        if (sites.empty()) return PreservedAnalyses::all();

        SolverConfig scfg;
        scfg.objective = OptObjective::Size;
        scfg.budget_cost = total_bytes * budget;
        auto sol = solve_global_rd(rd_sites, scfg);
        if (!sol) return std::unexpected("graph-low-rank RD solver failed: " + sol.error());

        bool changed = false;
        for (size_t si = 0; si < sites.size(); ++si) {
            const auto& site = sites[si];
            auto it = sol->selected_option_ids.find("lr_" + std::to_string(si));
            if (it == sol->selected_option_ids.end() || it->second == "keep") continue;
            int r = 0;
            try { r = std::stoi(it->second); } catch (...) { continue; }
            if (r <= 0 || r > site.r_max) continue;

            OpNode* op = fn.get_op(site.oid);
            if (!op || !op->alive) continue;
            const TensorNode* in_tn = fn.get_tensor(op->inputs[0]);
            const TensorNode* out_tn = fn.get_tensor(op->outputs[0]);
            if (!in_tn || !out_tn || in_tn->shape.empty()) continue;

            // Slice top-r components from v_full [r_max, K] and u_full [N, r_max]
            std::vector<double> v_f64(static_cast<size_t>(r * site.K));
            for (int j = 0; j < r; ++j) {
                for (int64_t k = 0; k < site.K; ++k) {
                    v_f64[static_cast<size_t>(j * site.K + k)] =
                        static_cast<double>(site.v_full[static_cast<size_t>(j * site.K + k)]);
                }
            }
            std::vector<double> u_f64(static_cast<size_t>(site.N * r));
            for (int64_t n = 0; n < site.N; ++n) {
                for (int j = 0; j < r; ++j) {
                    u_f64[static_cast<size_t>(n * r + j)] =
                        static_cast<double>(site.u_full[static_cast<size_t>(n * site.r_max + j)]);
                }
            }

            auto v_wt = WeightTensor::from_f64(v_f64, {r, site.K}, site.dtype);
            auto u_wt = WeightTensor::from_f64(u_f64, {site.N, r}, site.dtype);
            if (!v_wt || !u_wt) continue;

            const size_t before_b = ctx.weights->find(site.wkey)->nbytes();
            const size_t after_b = v_wt->nbytes() + u_wt->nbytes();
            std::string vk = ctx.weights->add_unique(site.wkey + ".lr_v", std::move(*v_wt));
            std::string uk = ctx.weights->add_unique(site.wkey + ".lr_u", std::move(*u_wt));

            TensorNode mid_tn;
            mid_tn.name = out_tn->name + "_lr" + std::to_string(r);
            mid_tn.dtype = out_tn->dtype;
            mid_tn.shape = in_tn->shape;
            mid_tn.shape.back() = r;
            mid_tn.sym_shape = in_tn->sym_shape;
            if (!mid_tn.sym_shape.empty()) mid_tn.sym_shape.back().clear();
            mid_tn.recompute_bytes();
            TensorId mid_tid = fn.add_tensor(std::move(mid_tn));

            OpNode proj_in;
            proj_in.op = "linear";
            proj_in.inputs = {op->inputs[0]};
            proj_in.outputs = {mid_tid};
            proj_in.weights["weight"] = std::move(vk);
            json_set(proj_in.attrs, "preserve_bottleneck", make_json_bool(true));

            op->inputs[0] = mid_tid;
            op->weights["weight"] = std::move(uk);
            json_set(op->attrs, "preserve_bottleneck", make_json_bool(true));
            fn.insert_op_before(site.oid, std::move(proj_in));

            changed = true;
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Applied, "graph-low-rank", fn.name, site.oid, "linear",
                "RD-SVD factorized [" + std::to_string(site.N) + "x" + std::to_string(site.K) +
                    "] -> rank " + std::to_string(r),
                0.0, static_cast<int64_t>(after_b) - static_cast<int64_t>(before_b)
            });
        }
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

} // namespace

void register_weight_reduction_passes(PassRegistry& pass_reg) {
    pass_reg.register_function_pass<DemandedElementsPass>({
        "demanded-elements",
        {"slice-weight-prune", "prune-unused-rows"},
        PassPhase::Structural,
        "Lossless backward demanded-elements row pruning for linear/w4/w8/e8 + zero-bias elimination",
        false,
        2,
    });
    pass_reg.register_function_pass<GraphZipfEmbedPass>({
        "graph-zipf-embed",
        {"zipf-embed", "zipf-quantize-embed"},
        PassPhase::Structural,
        "Frequency-aware mixed-precision Zipf embedding split (hot high-bit + cold low-bit E8/W4)",
        false,
        2,
    });
    pass_reg.register_function_pass<GraphSharedBasisPass>({
        "graph-shared-basis",
        {"shared-basis"},
        PassPhase::Structural,
        "Cross-layer shared right-basis extraction into shared_basis_linear",
        false,
        2,
    });
    pass_reg.register_function_pass<GraphLowRankPass>({
        "graph-low-rank",
        {"low-rank-svd", "rd-svd"},
        PassPhase::Structural,
        "Global RD-guided PGO-SVD low-rank factorization across dense linear layers",
        false,
        2,
    });
}

} // namespace kiri::compiler
