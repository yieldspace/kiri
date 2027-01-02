#pragma once

/*
 * kiri_op_registry.hpp — Extensible Op & Trait Registry for KIRI C++23 Compiler.
 *
 * Allows dynamic registration of new ops, aliases, semantic traits, custom verifiers,
 * and custom cost estimators without modifying core compiler passes.
 */

#include "kiri_ir.hpp"

#include <algorithm>
#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kiri::compiler {

struct TargetSpec;
struct WorkloadSpec;
struct OpCost;

enum class OpTraits : uint32_t {
    None             = 0,
    Pure             = 1u << 0,
    Elementwise      = 1u << 1,
    LinearLike       = 1u << 2,
    NormLike         = 1u << 3,
    Activation       = 1u << 4,
    LayoutOnly       = 1u << 5,
    Stateful         = 1u << 6,
    Commutative      = 1u << 7,
    HasFusedEpilogue = 1u << 8,
    NoReorder        = 1u << 9,
};

inline constexpr OpTraits operator|(OpTraits a, OpTraits b) {
    return static_cast<OpTraits>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline constexpr uint32_t to_bits(OpTraits t) { return static_cast<uint32_t>(t); }
inline constexpr bool has_flag(uint32_t mask, OpTraits t) {
    return (mask & static_cast<uint32_t>(t)) != 0u;
}

struct OpSpec {
    std::string name;
    std::vector<std::string> aliases;
    uint32_t traits = 0;

    std::function<std::expected<void, std::string>(
        const IRFunction&, const OpNode&, const WeightStore*)> verifier;

    std::function<std::optional<OpCost>(
        const IRFunction&, const OpNode&, const TargetSpec&, const WorkloadSpec&)> cost_fn;
};

class OpRegistry {
public:
    OpRegistry() = default;

    void register_op(OpSpec spec) {
        std::string key = spec.name;
        for (const auto& al : spec.aliases) {
            alias_to_name_[al] = key;
        }
        ops_[std::move(key)] = std::move(spec);
    }

    const OpSpec* find(std::string_view name) const {
        if (auto it = ops_.find(std::string(name)); it != ops_.end()) {
            return &it->second;
        }
        if (auto ait = alias_to_name_.find(std::string(name)); ait != alias_to_name_.end()) {
            if (auto it = ops_.find(ait->second); it != ops_.end()) {
                return &it->second;
            }
        }
        return nullptr;
    }

    bool has_trait(std::string_view op_name, OpTraits trait) const {
        const OpSpec* spec = find(op_name);
        return spec != nullptr && has_flag(spec->traits, trait);
    }

    std::vector<std::string> list_ops() const {
        std::vector<std::string> names;
        names.reserve(ops_.size());
        for (const auto& [k, _] : ops_) names.push_back(k);
        std::sort(names.begin(), names.end());
        return names;
    }

    static OpRegistry make_default() {
        OpRegistry r;
        auto reg = [&](std::string name, uint32_t traits, std::vector<std::string> aliases = {}) {
            r.register_op(OpSpec{std::move(name), std::move(aliases), traits, {}, {}});
        };

        const uint32_t pure      = to_bits(OpTraits::Pure);
        const uint32_t pure_ew   = pure | to_bits(OpTraits::Elementwise);
        const uint32_t pure_comm = pure_ew | to_bits(OpTraits::Commutative);
        const uint32_t pure_act  = pure_ew | to_bits(OpTraits::Activation);
        const uint32_t pure_lay  = pure | to_bits(OpTraits::LayoutOnly);
        const uint32_t pure_norm = pure | to_bits(OpTraits::NormLike);
        const uint32_t lin_fused = pure | to_bits(OpTraits::LinearLike) | to_bits(OpTraits::HasFusedEpilogue);
        const uint32_t lin_only  = pure | to_bits(OpTraits::LinearLike);
        const uint32_t stateful  = to_bits(OpTraits::Stateful) | to_bits(OpTraits::NoReorder);

        // Linear / quantized / compiled layers
        reg("linear", lin_fused);
        reg("e8_linear", lin_fused);
        reg("trellis_linear", lin_fused);
        reg("w4_linear", lin_fused);
        reg("w8_linear", lin_fused);
        reg("shared_fwht", pure);
        reg("shared_basis_linear", lin_only);
        reg("affine_bypass_ffn", lin_only);
        reg("licm_linear", to_bits(OpTraits::LinearLike) | stateful);

        // Attention & Matmul
        reg("matmul", pure);
        reg("sdpa", pure);
        reg("rope", pure);
        reg("rel_shift", pure);

        // Convolutions & Pooling
        reg("conv1d", pure);
        reg("conv2d", pure);
        reg("conv_transpose1d", pure);
        reg("avg_pool1d", pure);
        reg("max_pool1d", pure);
        reg("avg_pool2d", pure);
        reg("max_pool2d", pure);

        // Norms
        reg("layer_norm", pure_norm);
        reg("rms_norm", pure_norm);
        reg("batch_norm", pure_norm);
        reg("group_norm", pure_norm);

        // Activations
        reg("silu", pure_act);
        reg("gelu", pure_act);
        reg("relu", pure_act);
        reg("tanh", pure_act);
        reg("sin", pure_ew);
        reg("cos", pure_ew);
        reg("snake1d", pure_act);
        reg("sigmoid", pure_act);
        reg("glu", pure | to_bits(OpTraits::Activation));

        // Elementwise arithmetic / math
        reg("add", pure_comm);
        reg("mul", pure_comm);
        reg("sub", pure_ew);
        reg("div", pure_ew);
        reg("neg", pure_ew);
        reg("exp", pure_ew);
        reg("log", pure_ew);
        reg("sqrt", pure_ew);
        reg("pow", pure_ew);
        reg("scale", pure_ew);
        reg("residual_add", pure_ew);
        reg("fused_elementwise", pure_ew);
        reg("where", pure_ew);

        // Softmax & reductions
        reg("softmax", pure);
        reg("log_softmax", pure);
        reg("reduce_sum", pure);
        reg("reduce_mean", pure);
        reg("argmax", pure);

        // Embedding & gather
        reg("embedding", pure);
        reg("e8_embedding", pure);
        reg("zipf_embedding", pure);
        reg("gather", pure);

        // Layout & views
        reg("cast", pure_ew);
        reg("constant", pure);
        reg("transpose", pure_lay);
        reg("reshape", pure_lay);
        reg("concat", pure_lay);
        reg("slice", pure_lay);
        reg("pad", pure_lay);

        // Audio / Speech / Stateful
        reg("stft", pure);
        reg("istft", pure);
        reg("length_regulate", pure);
        reg("kv_cache_update", stateful);

        return r;
    }

    static OpRegistry& global() {
        static OpRegistry instance = make_default();
        return instance;
    }

private:
    std::unordered_map<std::string, OpSpec> ops_;
    std::unordered_map<std::string, std::string> alias_to_name_;
};

} // namespace kiri::compiler
