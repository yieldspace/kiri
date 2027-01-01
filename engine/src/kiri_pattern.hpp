#pragma once

/*
 * kiri_pattern.hpp — Composable C++23 Pattern Matchers, RewritePattern,
 * PatternRegistry, PassRemarks, and GreedyPatternRewriteDriver.
 */

#include "kiri_analysis.hpp"
#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_target.hpp"

#include <algorithm>
#include <expected>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kiri::compiler {

enum class RemarkKind { Applied, Missed, RolledBack, Analysis, Warning };

inline std::string_view remark_kind_name(RemarkKind k) {
    switch (k) {
        case RemarkKind::Applied:    return "applied";
        case RemarkKind::Missed:     return "missed";
        case RemarkKind::RolledBack: return "rolled_back";
        case RemarkKind::Analysis:   return "analysis";
        case RemarkKind::Warning:    return "warning";
    }
    return "analysis";
}

struct PassRemark {
    RemarkKind kind = RemarkKind::Applied;
    std::string pass_name;
    std::string function_name;
    OpId op_id = INVALID_ID;
    std::string op_name;
    std::string message;
    double delta_latency_us = 0.0;
    int64_t delta_bytes = 0;

    kiri::json::Value to_json_value() const {
        kiri::json::Value o = make_json_object();
        json_set(o, "kind", make_json_string(std::string(remark_kind_name(kind))));
        json_set(o, "pass", make_json_string(pass_name));
        json_set(o, "function", make_json_string(function_name));
        json_set(o, "op_id", make_json_int(op_id));
        json_set(o, "op", make_json_string(op_name));
        json_set(o, "message", make_json_string(message));
        json_set(o, "delta_latency_us", make_json_double(delta_latency_us));
        json_set(o, "delta_bytes", make_json_int(delta_bytes));
        return o;
    }
};

// =========================================================================
// Composable LLVM PatternMatch-style Matchers
// =========================================================================

namespace pat {

struct MatchContext {
    const IRFunction& fn;
    const DefUseResult& def_use;
    const OpRegistry& op_reg;
};

template <typename M>
concept OpMatcher = requires(const M& m, const MatchContext& ctx, OpId oid) {
    { m(ctx, oid) } -> std::convertible_to<bool>;
};

inline auto m_Any() {
    return [](const MatchContext& ctx, OpId oid) -> bool {
        const OpNode* op = ctx.fn.get_op(oid);
        return op != nullptr && op->alive;
    };
}

inline auto m_Op(std::string_view name) {
    return [name](const MatchContext& ctx, OpId oid) -> bool {
        const OpNode* op = ctx.fn.get_op(oid);
        return op != nullptr && op->alive && op->op == name;
    };
}

inline auto m_OpIn(std::initializer_list<std::string_view> names) {
    std::vector<std::string> list(names.begin(), names.end());
    return [list = std::move(list)](const MatchContext& ctx, OpId oid) -> bool {
        const OpNode* op = ctx.fn.get_op(oid);
        if (!op || !op->alive) return false;
        return std::find(list.begin(), list.end(), op->op) != list.end();
    };
}

inline auto m_Trait(OpTraits trait) {
    return [trait](const MatchContext& ctx, OpId oid) -> bool {
        const OpNode* op = ctx.fn.get_op(oid);
        return op != nullptr && op->alive && ctx.op_reg.has_trait(op->op, trait);
    };
}

template <OpMatcher Inner>
inline auto m_BindOp(OpId& out_id, Inner inner) {
    return [&out_id, inner = std::move(inner)](const MatchContext& ctx, OpId oid) -> bool {
        if (!inner(ctx, oid)) return false;
        out_id = oid;
        return true;
    };
}

template <OpMatcher ProducerMatcher>
inline auto m_SingleUseInput(size_t input_idx, ProducerMatcher prod_matcher) {
    return [input_idx, prod_matcher = std::move(prod_matcher)](const MatchContext& ctx, OpId oid) -> bool {
        const OpNode* op = ctx.fn.get_op(oid);
        if (!op || !op->alive || input_idx >= op->inputs.size()) return false;
        TensorId tid = op->inputs[input_idx];
        if (ctx.def_use.single_consumer(tid) != oid) return false;
        OpId prod = ctx.def_use.get_producer(tid);
        if (prod == INVALID_ID) return false;
        return prod_matcher(ctx, prod);
    };
}

} // namespace pat

// =========================================================================
// PatternRewriter, RewritePattern, PatternSet, PatternRegistry
// =========================================================================

struct PatternRewriter {
    IRFunction& fn;
    WeightStore* weights;
    const DefUseResult& def_use;
    const TargetTransformInfo& tti;
    const WorkloadSpec& workload;
    const OpRegistry& op_reg;
    std::vector<PassRemark>& remarks;
    std::string_view pass_name;
    bool changed = false;

    void replace_op_with_tensor(OpId oid, TensorId replacement) {
        OpNode* op = fn.get_op(oid);
        if (!op || !op->alive || op->outputs.empty()) return;
        TensorId old_out = op->outputs[0];
        fn.replace_all_uses_with(old_out, replacement);
        fn.erase_op(oid);
        changed = true;
    }

    void erase_op(OpId oid) {
        fn.erase_op(oid);
        changed = true;
    }

    void mark_changed() { changed = true; }

    void emit_remark(
        RemarkKind kind,
        OpId oid,
        std::string_view op_name,
        std::string msg,
        double delta_lat = 0.0,
        int64_t delta_bytes = 0
    ) {
        remarks.push_back(PassRemark{
            kind,
            std::string(pass_name),
            fn.name,
            oid,
            std::string(op_name),
            std::move(msg),
            delta_lat,
            delta_bytes,
        });
    }
};

class RewritePattern {
public:
    virtual ~RewritePattern() = default;
    virtual std::string_view name() const = 0;
    virtual int benefit() const { return 1; }
    virtual bool match_and_rewrite(IRFunction& fn, OpId op_id, PatternRewriter& rewriter) const = 0;
};

template <typename Fn>
class LambdaRewritePattern final : public RewritePattern {
public:
    LambdaRewritePattern(std::string name, int benefit, Fn fn)
        : name_(std::move(name)), benefit_(benefit), fn_(std::move(fn)) {}
    std::string_view name() const override { return name_; }
    int benefit() const override { return benefit_; }
    bool match_and_rewrite(IRFunction& fn, OpId oid, PatternRewriter& rw) const override {
        return fn_(fn, oid, rw);
    }

private:
    std::string name_;
    int benefit_;
    Fn fn_;
};

class PatternSet {
public:
    template <typename T, typename... Args>
    void add(Args&&... args) {
        patterns_.push_back(std::make_shared<T>(std::forward<Args>(args)...));
    }

    void add_pattern(std::shared_ptr<RewritePattern> pat) {
        patterns_.push_back(std::move(pat));
    }

    template <typename Fn>
    void add_lambda(std::string name, int benefit, Fn fn) {
        patterns_.push_back(std::make_shared<LambdaRewritePattern<Fn>>(
            std::move(name), benefit, std::move(fn)
        ));
    }

    const std::vector<std::shared_ptr<RewritePattern>>& patterns() const { return patterns_; }
    bool empty() const { return patterns_.empty(); }

    void sort_by_benefit() {
        std::stable_sort(patterns_.begin(), patterns_.end(), [](const auto& a, const auto& b) {
            return a->benefit() > b->benefit();
        });
    }

private:
    std::vector<std::shared_ptr<RewritePattern>> patterns_;
};

class PatternRegistry {
public:
    void register_pattern(std::string_view group, std::shared_ptr<RewritePattern> pat) {
        groups_[std::string(group)].add_pattern(std::move(pat));
    }

    template <typename Fn>
    void register_lambda(std::string_view group, std::string name, int benefit, Fn fn) {
        groups_[std::string(group)].add_lambda(std::move(name), benefit, std::move(fn));
    }

    PatternSet get_group(std::string_view group) const {
        if (auto it = groups_.find(std::string(group)); it != groups_.end()) {
            return it->second;
        }
        return PatternSet{};
    }

    static PatternRegistry& global() {
        static PatternRegistry instance;
        return instance;
    }

private:
    std::unordered_map<std::string, PatternSet> groups_;
};

class GreedyPatternRewriteDriver {
public:
    static std::expected<PreservedAnalyses, std::string> run(
        IRFunction& fn,
        WeightStore* weights,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl,
        const OpRegistry& op_reg,
        AnalysisManager& am,
        std::vector<PassRemark>& remarks,
        std::string_view pass_name,
        PatternSet patterns,
        int max_iters = 16
    ) {
        patterns.sort_by_benefit();
        bool ever_changed = false;

        for (int iter = 0; iter < max_iters; ++iter) {
            bool iter_changed = false;
            std::vector<OpId> snapshot = fn.op_order;
            for (OpId oid : snapshot) {
                const OpNode* op = fn.get_op(oid);
                if (!op || !op->alive) continue;

                const DefUseResult& du = am.get<DefUseAnalysis>(fn, weights, tti, wl);
                PatternRewriter rw{fn, weights, du, tti, wl, op_reg, remarks, pass_name, false};
                for (const auto& pat : patterns.patterns()) {
                    const OpNode* cur = fn.get_op(oid);
                    if (!cur || !cur->alive) break;
                    if (pat->match_and_rewrite(fn, oid, rw)) {
                        iter_changed = true;
                        ever_changed = true;
                        am.invalidate(PreservedAnalyses::none());
                        break;
                    }
                }
            }
            if (!iter_changed) break;
        }
        return ever_changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

} // namespace kiri::compiler
