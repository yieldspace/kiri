#pragma once

/*
 * kiri_egraph.hpp — C++23 Equality Saturation (E-graph) Engine with
 * Symbolic Weight Algebra (Lazy Materialization) & TTI DAG-Aware Extraction.
 *
 * Solves compiler phase-ordering problems across layout propagation
 * (bidirectional transpose sinking/hoisting), algebraic simplification,
 * linear/scale/bias folding, distributive factoring, data-reducing op
 * hoisting, and target-aware epilogue fusion in a single unified search.
 */

#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_target.hpp"

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

using EClassId = int32_t;
using WExprId = int32_t;
inline constexpr EClassId INVALID_ECLASS = -1;
inline constexpr WExprId INVALID_WEXPR = -1;

// =========================================================================
// Symbolic Weight Algebra (Lazy Materialization)
// =========================================================================

enum class WeightExprKind : uint8_t {
    Raw,             // Existing key in WeightStore
    Scale,           // alpha * inner
    ScaleAdd,        // alpha * inner + scalar_bias
    BroadcastScalar, // 1D vector [size] filled with scalar value
    MatMul,          // w2 [N, R] @ w1 [R, K] -> [N, K]
    MatVecAdd,       // w2 [N, R] @ b1 [R] (+ b2 [N]) -> [N]
    Add,             // a + b (same shape, elementwise)
    MulCol,          // w [N, K] * gamma [K] along last dim
    MulRow,          // w [N, K] * gamma [N] along row dim 0
    MulVec,          // a * b (same shape, elementwise)
    Transpose,       // transpose(inner, perm)
    Reshape,         // reshape(inner, new_shape)
    Cast,            // cast(inner, dst_dtype)
    Slice,           // slice(inner, axis, start, end)
    UnaryOp,         // unary elementwise op on constant tensor
    BinaryOp,        // binary elementwise op on two constant tensors (broadcastable)
};

struct WeightExpr {
    WeightExprKind kind = WeightExprKind::Raw;
    std::string raw_key;
    std::string op_name; // For UnaryOp / BinaryOp
    WExprId a = INVALID_WEXPR;
    WExprId b = INVALID_WEXPR;
    WExprId c = INVALID_WEXPR; // optional 3rd operand (e.g. b2 in MatVecAdd)
    double alpha = 1.0;
    double beta = 0.0;
    int64_t axis = 0;
    int64_t slice_start = 0;
    int64_t slice_end = 0;
    std::vector<int64_t> perm;

    // Cached static metadata (available without materializing numerical data)
    KiriDType dtype = KIRI_DTYPE_F32;
    std::vector<int64_t> shape;
    size_t nbytes = 0;
    std::string name_hint;
};

class WeightExprStore {
public:
    explicit WeightExprStore(const WeightStore* base_store = nullptr) : base_(base_store) {}

    WExprId make_raw(const std::string& key);
    WExprId make_scale(WExprId inner, double alpha);
    WExprId make_scale_add(WExprId inner, double alpha, double beta);
    WExprId make_broadcast(double value, int64_t size, KiriDType dtype, std::string name_hint = "const_bias");
    WExprId make_matmul(WExprId w2, WExprId w1);
    WExprId make_matvec_add(WExprId w2, WExprId b1, WExprId b2 = INVALID_WEXPR);
    WExprId make_add(WExprId a, WExprId b);
    WExprId make_mul_col(WExprId w, WExprId gamma);
    WExprId make_mul_row(WExprId w, WExprId gamma);
    WExprId make_mul_vec(WExprId a, WExprId b);
    WExprId make_transpose(WExprId inner, std::vector<int64_t> perm);
    WExprId make_reshape(WExprId inner, std::vector<int64_t> new_shape);
    WExprId make_cast(WExprId inner, KiriDType dst_dtype);
    WExprId make_slice(WExprId inner, int64_t axis, int64_t start, int64_t end);
    WExprId make_unary(WExprId inner, std::string op_name);
    WExprId make_binary(WExprId a, WExprId b, std::string op_name, double alpha = 1.0);

    // Lightweight constant-value inspection (cached; returns true if all elements equal out_val)
    bool try_get_uniform_scalar(WExprId id, double& out_val) const;
    // Returns true if tensor has 1D/trailing-dim vector shape [1,...,1,D] (numel == D)
    bool is_trailing_vector(WExprId id, int64_t dim) const;

    const WeightExpr* get(WExprId id) const {
        if (id < 0 || static_cast<size_t>(id) >= exprs_.size()) return nullptr;
        return &exprs_[static_cast<size_t>(id)];
    }

    size_t size() const { return exprs_.size(); }

    // Materialize ONLY selected symbolic weight expressions into WeightStore (memoized).
    std::expected<std::string, std::string> materialize(WExprId id, WeightStore& dst);

private:
    const WeightStore* base_ = nullptr;
    std::vector<WeightExpr> exprs_;
    std::unordered_map<std::string, WExprId> intern_;
    std::unordered_map<WExprId, std::string> materialized_;
    mutable std::unordered_map<WExprId, std::optional<double>> uniform_cache_;

    WExprId intern_expr(std::string key, WeightExpr expr);
    std::expected<std::vector<double>, std::string> eval_f64(
        WExprId id,
        const WeightStore& ws,
        std::unordered_map<WExprId, std::vector<double>>& memo
    ) const;
};

// =========================================================================
// E-Node & E-Class Representations
// =========================================================================

struct EClassMeta {
    KiriDType dtype = KIRI_DTYPE_F32;
    std::vector<int64_t> shape;
    std::vector<std::string> sym_shape;
    std::string name_hint;
    size_t bytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }

    void recompute_bytes() {
        size_t elem = dtype_nbytes(dtype);
        int64_t n = numel();
        bytes = (elem > 0 && n > 0) ? static_cast<size_t>(n) * elem : 0;
    }
};

enum class ENodeKind : uint8_t {
    GraphInput, // Leaf: graph input tensor (orig_tid)
    Op,         // Standard pure SSA op
    Barrier,    // Stateful / NoReorder / multi-output op (preserved in order)
};

struct ENode {
    ENodeKind kind = ENodeKind::Op;
    TensorId orig_tid = INVALID_ID; // For GraphInput
    OpId orig_oid = INVALID_ID;     // For Barrier or tie-breaking original ops
    int32_t barrier_seq = -1;       // Monotonic order for Barrier ops
    KiriDType out_dtype = KIRI_DTYPE_F32; // Disambiguates mixed-precision ops with identical inputs
    std::string op;
    std::vector<EClassId> inputs;
    std::map<std::string, WExprId> weights;
    kiri::json::Value attrs = make_json_object();
    std::string attrs_canon = "{}";
    bool is_original = false;

    std::string canonical_key() const;
};

struct EClass {
    EClassId id = INVALID_ECLASS;
    EClassMeta meta;
    std::vector<ENode> nodes;
};

// =========================================================================
// TTI-Aligned E-Node Cost
// =========================================================================

struct ENodeCost {
    double latency_us = 0.0;
    size_t weight_bytes = 0;
    double flops = 0.0;
    int op_count = 0;
};

// =========================================================================
// Saturation Config, Stats & Extensible Rewrite Rules
// =========================================================================

struct EGraphConfig {
    int max_iters = 8;
    size_t max_nodes = 16384;
    double max_time_ms = 500.0;
    int dag_refine_passes = 4;

    // Rule group toggles
    bool enable_identities = true;
    bool enable_constant_fold = true;
    bool enable_transpose_sink = true;
    bool enable_slice_hoist = true;
    bool enable_linear_algebra = true;
    bool enable_epilogue_fuse = true;
    bool enable_cast_absorption = true;
};

struct EGraphStats {
    int iterations = 0;
    bool saturated = false;
    bool hit_node_limit = false;
    bool hit_time_limit = false;
    size_t num_eclasses = 0;
    size_t num_enodes = 0;
    size_t rules_applied = 0;
    size_t merges = 0;
    double elapsed_ms = 0.0;
};

class EGraph;

struct EGraphRuleContext {
    EGraph& eg;
    const TargetTransformInfo& tti;
    const WorkloadSpec& workload;
    const OpRegistry& op_reg;
    const EGraphConfig& cfg;
    size_t& rules_applied;
};

class EGraphRule {
public:
    virtual ~EGraphRule() = default;
    virtual std::string_view name() const = 0;
    virtual void apply(EGraphRuleContext& ctx) const = 0;
};

// =========================================================================
// Core E-Graph Engine
// =========================================================================

class EGraph {
public:
    EGraph(const WeightStore* base_weights, const OpRegistry& op_reg)
        : wexprs_(base_weights), op_reg_(op_reg) {}

    WeightExprStore& weight_exprs() { return wexprs_; }
    const WeightExprStore& weight_exprs() const { return wexprs_; }
    const OpRegistry& op_registry() const { return op_reg_; }

    // Union-Find lookup (path compression)
    EClassId find(EClassId id) const;

    // Add a canonicalized e-node (returns existing e-class on hash-cons hit)
    EClassId add_node(ENode node, EClassMeta meta);

    // Add a GraphInput leaf
    EClassId add_input(TensorId orig_tid, EClassMeta meta);

    // Merge two e-classes (deferred congruence closure via rebuild())
    EClassId merge(EClassId a, EClassId b);

    // Restore hash-cons and congruence closure invariants
    size_t rebuild();

    // Accessors
    size_t num_classes() const;
    size_t total_nodes() const { return total_nodes_; }
    size_t raw_class_count() const { return classes_.size(); }
    const EClass* get_class(EClassId id) const;
    EClass* get_class_mut(EClassId id);
    const EClassMeta& meta_of(EClassId id) const;
    std::vector<EClassId> canonical_class_ids() const;

    // Build E-graph from an IRFunction
    struct ImportMapping {
        std::unordered_map<TensorId, EClassId> tensor_to_eclass;
        std::vector<EClassId> output_eclasses;
        std::vector<EClassId> barrier_eclasses;
        bool has_unsupported_multi_output = false;
    };

    ImportMapping import_function(const IRFunction& fn);

    // Run bounded equality saturation
    EGraphStats saturate(
        const std::vector<std::shared_ptr<EGraphRule>>& rules,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl,
        const EGraphConfig& cfg
    );

    // Compute TTI-aligned cost of a single e-node
    ENodeCost estimate_enode_cost(
        EClassId owner_cid,
        const ENode& node,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl
    ) const;

    // Extract globally optimal cycle-free DAG back into a fresh IRFunction
    std::expected<IRFunction, std::string> extract_function(
        const IRFunction& orig_fn,
        const ImportMapping& mapping,
        WeightStore* dst_weights,
        const TargetTransformInfo& tti,
        const WorkloadSpec& wl,
        const EGraphConfig& cfg
    );

private:
    WeightExprStore wexprs_;
    const OpRegistry& op_reg_;
    mutable std::vector<EClassId> parent_;
    std::vector<EClass> classes_;
    std::unordered_map<std::string, EClassId> hashcons_;
    std::vector<EClassId> pending_;
    size_t total_nodes_ = 0;

    void canonicalize_node(ENode& node) const;
};

// Build default built-in E-graph rewrite ruleset according to EGraphConfig
std::vector<std::shared_ptr<EGraphRule>> make_default_egraph_rules(const EGraphConfig& cfg);

} // namespace kiri::compiler
