#pragma once

/*
 * kiri_analysis.hpp — Cached AnalysisManager & PreservedAnalyses (LLVM New-PM style).
 *
 * Uses C++23 concepts so users can define new analyses in ~10 lines and get
 * automatic caching, invalidation, and hit/miss telemetry across any pass pipeline.
 */

#include "kiri_ir.hpp"
#include "kiri_target.hpp"

#include <algorithm>
#include <any>
#include <concepts>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

template <typename A>
concept AnalysisConcept = requires(
    const IRFunction& fn,
    const WeightStore* w,
    const TargetTransformInfo& tti,
    const WorkloadSpec& wl
) {
    { A::id() } -> std::convertible_to<std::string_view>;
    { A::compute(fn, w, tti, wl) };
};

class PreservedAnalyses {
public:
    static PreservedAnalyses all() {
        PreservedAnalyses p;
        p.all_preserved_ = true;
        return p;
    }

    static PreservedAnalyses none() {
        return PreservedAnalyses{};
    }

    template <AnalysisConcept A>
    PreservedAnalyses& preserve() {
        return preserve_by_id(A::id());
    }

    PreservedAnalyses& preserve_by_id(std::string_view id) {
        if (!all_preserved_) preserved_ids_.insert(std::string(id));
        return *this;
    }

    template <AnalysisConcept A>
    PreservedAnalyses& abandon() {
        return abandon_by_id(A::id());
    }

    PreservedAnalyses& abandon_by_id(std::string_view id) {
        abandoned_ids_.insert(std::string(id));
        preserved_ids_.erase(std::string(id));
        return *this;
    }

    bool are_all_preserved() const {
        return all_preserved_ && abandoned_ids_.empty();
    }

    bool is_preserved(std::string_view id) const {
        std::string key(id);
        if (abandoned_ids_.contains(key)) return false;
        return all_preserved_ || preserved_ids_.contains(key);
    }

    void intersect(const PreservedAnalyses& other) {
        if (other.all_preserved_) {
            for (const auto& ab : other.abandoned_ids_) {
                abandoned_ids_.insert(ab);
                preserved_ids_.erase(ab);
            }
            return;
        }
        if (all_preserved_) {
            all_preserved_ = false;
            preserved_ids_ = other.preserved_ids_;
            for (const auto& ab : abandoned_ids_) preserved_ids_.erase(ab);
            return;
        }
        std::erase_if(preserved_ids_, [&](const std::string& id) {
            return !other.preserved_ids_.contains(id);
        });
    }

private:
    bool all_preserved_ = false;
    std::unordered_set<std::string> preserved_ids_;
    std::unordered_set<std::string> abandoned_ids_;
};

class AnalysisManager {
public:
    template <AnalysisConcept A>
    const auto& get(
        const IRFunction& fn,
        const WeightStore* weights,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl
    ) {
        using ResultT = decltype(A::compute(fn, weights, tti, wl));
        std::string key(A::id());
        if (auto it = cache_.find(key); it != cache_.end()) {
            ++hits_;
            return std::any_cast<const ResultT&>(it->second);
        }
        ++misses_;
        auto [it, _] = cache_.emplace(key, std::any(A::compute(fn, weights, tti, wl)));
        return std::any_cast<const ResultT&>(it->second);
    }

    void invalidate(const PreservedAnalyses& pa) {
        if (pa.are_all_preserved()) return;
        std::erase_if(cache_, [&](const auto& kv) { return !pa.is_preserved(kv.first); });
    }

    void clear() { cache_.clear(); }

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    size_t cached_count() const { return cache_.size(); }

private:
    std::unordered_map<std::string, std::any> cache_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// =========================================================================
// Built-in Analyses
// =========================================================================

struct DefUseResult {
    std::unordered_map<TensorId, OpId> producer;
    std::unordered_map<TensorId, std::vector<OpId>> consumers;
    std::unordered_map<OpId, size_t> op_pos;
    std::unordered_set<TensorId> pinned_inputs;
    std::unordered_set<TensorId> pinned_outputs;

    size_t use_count(TensorId tid) const {
        if (auto it = consumers.find(tid); it != consumers.end()) return it->second.size();
        return 0;
    }

    OpId get_producer(TensorId tid) const {
        if (auto it = producer.find(tid); it != producer.end()) return it->second;
        return INVALID_ID;
    }

    bool is_pinned(TensorId tid) const {
        return pinned_inputs.contains(tid) || pinned_outputs.contains(tid);
    }

    OpId single_consumer(TensorId tid) const {
        if (pinned_outputs.contains(tid)) return INVALID_ID;
        if (auto it = consumers.find(tid); it != consumers.end() && it->second.size() == 1) {
            return it->second.front();
        }
        return INVALID_ID;
    }

    size_t position_of(OpId oid) const {
        if (auto it = op_pos.find(oid); it != op_pos.end()) return it->second;
        return std::numeric_limits<size_t>::max();
    }
};

struct DefUseAnalysis {
    static constexpr std::string_view id() { return "def_use"; }

    static DefUseResult compute(
        const IRFunction& fn,
        const WeightStore*,
        const TargetTransformInfo&,
        const WorkloadSpec&
    ) {
        DefUseResult res;
        for (TensorId tid : fn.input_ids) res.pinned_inputs.insert(tid);
        for (TensorId tid : fn.output_ids) res.pinned_outputs.insert(tid);
        for (size_t pos = 0; pos < fn.op_order.size(); ++pos) {
            OpId oid = fn.op_order[pos];
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            res.op_pos[oid] = pos;
            for (TensorId tid : op->outputs) res.producer[tid] = oid;
            for (TensorId tid : op->inputs) res.consumers[tid].push_back(oid);
        }
        return res;
    }
};

struct LivenessResult {
    std::unordered_map<TensorId, int64_t> birth;
    std::unordered_map<TensorId, int64_t> death;
    std::vector<size_t> live_bytes_at;
    size_t peak_live_bytes = 0;
    size_t naive_bytes = 0;
};

struct LivenessAnalysis {
    static constexpr std::string_view id() { return "liveness"; }

    static LivenessResult compute(
        const IRFunction& fn,
        const WeightStore*,
        const TargetTransformInfo&,
        const WorkloadSpec&
    ) {
        LivenessResult res;
        const int64_t n_ops = static_cast<int64_t>(fn.op_order.size());
        constexpr int64_t INF = std::numeric_limits<int64_t>::max() / 4;

        std::unordered_set<TensorId> used_tids;
        for (TensorId tid : fn.input_ids) {
            used_tids.insert(tid);
            res.birth[tid] = -1;
            res.death[tid] = n_ops;
        }
        for (int64_t k = 0; k < n_ops; ++k) {
            const OpNode* op = fn.get_op(fn.op_order[static_cast<size_t>(k)]);
            if (!op || !op->alive) continue;
            for (TensorId tid : op->outputs) {
                used_tids.insert(tid);
                if (!res.birth.contains(tid) || k < res.birth[tid]) res.birth[tid] = k;
                if (!res.death.contains(tid) || k > res.death[tid]) res.death[tid] = k;
            }
            for (TensorId tid : op->inputs) {
                used_tids.insert(tid);
                if (!res.birth.contains(tid)) res.birth[tid] = -1;
                if (!res.death.contains(tid) || k > res.death[tid]) res.death[tid] = k;
            }
        }
        for (TensorId tid : fn.output_ids) {
            used_tids.insert(tid);
            if (!res.birth.contains(tid)) res.birth[tid] = 0;
            res.death[tid] = n_ops;
        }

        res.live_bytes_at.assign(static_cast<size_t>(std::max<int64_t>(1, n_ops)), 0);
        for (TensorId tid : used_tids) {
            const TensorNode* tn = fn.get_tensor(tid);
            if (!tn || !tn->alive) continue;
            res.naive_bytes += tn->bytes;
            int64_t b = res.birth.contains(tid) ? res.birth[tid] : INF;
            int64_t d = res.death.contains(tid) ? res.death[tid] : -INF;
            int64_t lo = std::max<int64_t>(0, b);
            int64_t hi = std::min<int64_t>(n_ops - 1, d);
            for (int64_t k = lo; k <= hi; ++k) {
                res.live_bytes_at[static_cast<size_t>(k)] += tn->bytes;
            }
        }
        for (size_t v : res.live_bytes_at) res.peak_live_bytes = std::max(res.peak_live_bytes, v);
        return res;
    }
};

struct TopoWaveResult {
    std::unordered_map<OpId, int> level;
    std::vector<std::vector<OpId>> waves;
    int critical_path_len = 0;
};

struct TopoWaveAnalysis {
    static constexpr std::string_view id() { return "topo_waves"; }

    static TopoWaveResult compute(
        const IRFunction& fn,
        const WeightStore*,
        const TargetTransformInfo&,
        const WorkloadSpec&
    ) {
        TopoWaveResult res;
        std::unordered_map<TensorId, OpId> producer;
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            int lvl = 0;
            for (TensorId tid : op->inputs) {
                if (auto pit = producer.find(tid); pit != producer.end()) {
                    lvl = std::max(lvl, res.level[pit->second] + 1);
                }
            }
            res.level[oid] = lvl;
            if (static_cast<size_t>(lvl) >= res.waves.size()) res.waves.resize(static_cast<size_t>(lvl) + 1);
            res.waves[static_cast<size_t>(lvl)].push_back(oid);
            for (TensorId tid : op->outputs) producer[tid] = oid;
        }
        res.critical_path_len = static_cast<int>(res.waves.size());
        return res;
    }
};

struct CostResult {
    std::unordered_map<OpId, OpCost> op_costs;
    GraphCost graph_cost;
};

struct CostAnalysis {
    static constexpr std::string_view id() { return "cost"; }

    static CostResult compute(
        const IRFunction& fn,
        const WeightStore* weights,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl
    ) {
        CostResult res;
        res.graph_cost.arena_bytes = fn.arena_bytes;
        res.graph_cost.op_count = fn.op_order.size();
        for (OpId oid : fn.op_order) {
            const OpNode* op = fn.get_op(oid);
            if (!op || !op->alive) continue;
            OpCost oc = tti.estimate_op_cost(fn, *op, weights, wl);
            res.graph_cost.total_latency_us += oc.latency_us;
            res.graph_cost.total_weight_bytes += oc.weight_bytes;
            res.graph_cost.total_flops += oc.flops;
            res.op_costs[oid] = oc;
        }
        return res;
    }
};

} // namespace kiri::compiler
