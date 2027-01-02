#include "kiri_egraph_pass.hpp"

#include "../kiri_egraph.hpp"
#include "../kiri_verifier.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_set>

namespace kiri::compiler {

namespace {

class EGraphOptPass final : public FunctionPass {
public:
    std::string_view name() const override { return "egraph-opt"; }

    std::expected<PreservedAnalyses, std::string> run(IRFunction& fn, PassContext& ctx) override {
        const size_t ops_before = fn.live_op_count();
        if (ops_before == 0) return PreservedAnalyses::all();

        EGraphConfig cfg;
        cfg.max_iters = std::clamp(ctx.get_opt_int("max_iters", 8), 1, 32);
        int req_nodes = ctx.get_opt_int("max_nodes", 0);
        if (req_nodes > 0) {
            cfg.max_nodes = static_cast<size_t>(req_nodes);
        } else {
            cfg.max_nodes = std::clamp<size_t>(ops_before * 16, 4096, 65536);
        }
        cfg.max_time_ms = std::max(1.0, ctx.get_opt_double("max_time_ms", 500.0));
        cfg.dag_refine_passes = std::clamp(ctx.get_opt_int("dag_refine", 4), 0, 16);
        cfg.enable_identities = ctx.get_opt_bool("identities", true);
        cfg.enable_constant_fold = ctx.get_opt_bool("constant_fold", true);
        cfg.enable_transpose_sink = ctx.get_opt_bool("transpose_sink", true);
        cfg.enable_slice_hoist = ctx.get_opt_bool("slice_hoist", true);
        cfg.enable_linear_algebra = ctx.get_opt_bool("linear_algebra", true);
        cfg.enable_epilogue_fuse = ctx.get_opt_bool("epilogue_fuse", true);
        cfg.enable_cast_absorption = ctx.get_opt_bool("cast_absorb", true);
        const bool force = ctx.get_opt_bool("force", false);

        const GraphCost before_cost = ctx.tti.estimate_function_cost(fn, ctx.weights, ctx.workload);
        const auto orig_wkeys = fn.referenced_weights();

        EGraph eg(ctx.weights, ctx.op_reg);
        auto mapping = eg.import_function(fn);
        if (mapping.has_unsupported_multi_output) {
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Missed, "egraph-opt", fn.name, INVALID_ID, "",
                "skipped function with multi-output ops", 0.0, 0
            });
            return PreservedAnalyses::all();
        }

        auto rules = make_default_egraph_rules(cfg);
        EGraphStats st = eg.saturate(rules, ctx.tti, ctx.workload, cfg);

        // Quick exit if no rewrites fired and no CSE merges occurred
        if (st.rules_applied == 0 && st.merges == 0 && eg.total_nodes() == ops_before + fn.input_ids.size()) {
            return PreservedAnalyses::all();
        }

        auto extracted = eg.extract_function(fn, mapping, ctx.weights, ctx.tti, ctx.workload, cfg);
        if (!extracted) {
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Warning, "egraph-opt", fn.name, INVALID_ID, "",
                "extraction failed: " + extracted.error(), 0.0, 0
            });
            return PreservedAnalyses::all();
        }

        IRFunction cand = std::move(*extracted);
        auto cleanup_new_weights = [&]() {
            if (!ctx.weights) return;
            for (const std::string& wk : cand.referenced_weights()) {
                if (!orig_wkeys.contains(wk)) {
                    ctx.weights->tensors.erase(wk);
                }
            }
        };

        // Verify candidate SSA & target legality before accepting
        auto ver = verify_function(cand, ctx.weights, &ctx.tti, &ctx.op_reg);
        if (!ver) {
            cleanup_new_weights();
            ctx.remarks.push_back(PassRemark{
                RemarkKind::Warning, "egraph-opt", fn.name, INVALID_ID, "",
                "candidate rejected by verifier: " + format_diagnostics(ver.error()), 0.0, 0
            });
            return PreservedAnalyses::all();
        }

        const GraphCost after_cost = ctx.tti.estimate_function_cost(cand, ctx.weights, ctx.workload);
        const bool strictly_better_lat = after_cost.total_latency_us + 1e-6 < before_cost.total_latency_us;
        const bool strictly_smaller_w = after_cost.total_weight_bytes < before_cost.total_weight_bytes;
        const bool fewer_ops = after_cost.op_count < before_cost.op_count;

        bool accept = false;
        if (force) {
            accept = true;
        } else {
            switch (ctx.workload.objective) {
                case OptObjective::Latency:
                    accept = strictly_better_lat ||
                             (fewer_ops && after_cost.total_latency_us <= before_cost.total_latency_us + 1e-6);
                    break;
                case OptObjective::Size:
                    accept = strictly_smaller_w ||
                             (after_cost.total_weight_bytes <= before_cost.total_weight_bytes &&
                              (strictly_better_lat || fewer_ops));
                    break;
                case OptObjective::Balanced: {
                    double base_l = std::max(1.0, before_cost.total_latency_us);
                    double base_w = std::max(1.0, static_cast<double>(before_cost.total_weight_bytes));
                    double score = 0.6 * (after_cost.total_latency_us / base_l) +
                                   0.4 * (static_cast<double>(after_cost.total_weight_bytes) / base_w);
                    accept = (score < 1.0 - 1e-6) || (fewer_ops && score <= 1.0 + 1e-6);
                    break;
                }
            }
        }

        if (!accept) {
            cleanup_new_weights();
            return PreservedAnalyses::all();
        }

        fn = std::move(cand);
        std::string msg = "e-graph saturated in " + std::to_string(st.iterations) + " iters (" +
                          std::to_string(st.num_eclasses) + " classes, " +
                          std::to_string(st.num_enodes) + " nodes, " +
                          std::to_string(st.rules_applied) + " rewrites): ops " +
                          std::to_string(before_cost.op_count) + " -> " +
                          std::to_string(after_cost.op_count);
        ctx.remarks.push_back(PassRemark{
            RemarkKind::Applied,
            "egraph-opt",
            fn.name,
            INVALID_ID,
            "",
            std::move(msg),
            after_cost.total_latency_us - before_cost.total_latency_us,
            static_cast<int64_t>(after_cost.total_weight_bytes) - static_cast<int64_t>(before_cost.total_weight_bytes),
        });
        return PreservedAnalyses::none();
    }
};

} // namespace

void register_egraph_passes(PassRegistry& pass_reg) {
    pass_reg.register_function_pass<EGraphOptPass>({
        "egraph-opt",
        {"eqsat", "egraph"},
        PassPhase::Algebraic,
        "Equality saturation (E-graph) with lazy symbolic weight algebra and TTI DAG-aware extraction",
        false,
        2,
    });
}

} // namespace kiri::compiler
