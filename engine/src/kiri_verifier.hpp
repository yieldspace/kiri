#pragma once

/*
 * kiri_verifier.hpp — Structural, SSA, Shape, Weight, and Target-Legality Verifier.
 */

#include "kiri_ir.hpp"
#include "kiri_op_registry.hpp"
#include "kiri_target.hpp"

#include <expected>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kiri::compiler {

struct VerifyDiagnostic {
    std::string function_name;
    OpId op_id = INVALID_ID;
    TensorId tensor_id = INVALID_ID;
    std::string message;
};

inline std::string format_diagnostics(const std::vector<VerifyDiagnostic>& diags) {
    std::string out;
    for (const auto& d : diags) {
        out += "[verify:" + d.function_name;
        if (d.op_id != INVALID_ID) out += " op#" + std::to_string(d.op_id);
        if (d.tensor_id != INVALID_ID) out += " %" + std::to_string(d.tensor_id);
        out += "] " + d.message + "\n";
    }
    return out;
}

inline std::expected<void, std::vector<VerifyDiagnostic>> verify_function(
    const IRFunction& fn,
    const WeightStore* weights = nullptr,
    const TargetTransformInfo* tti = nullptr,
    const OpRegistry* op_reg = nullptr
) {
    const OpRegistry& reg = op_reg ? *op_reg : (tti ? tti->op_registry() : OpRegistry::global());
    std::vector<VerifyDiagnostic> diags;
    auto err = [&](OpId oid, TensorId tid, std::string msg) {
        diags.push_back(VerifyDiagnostic{fn.name, oid, tid, std::move(msg)});
    };

    // 1. Validate tensor nodes
    std::unordered_set<TensorId> input_set;
    for (TensorId tid : fn.input_ids) {
        const TensorNode* tn = fn.get_tensor(tid);
        if (!tn || !tn->alive) {
            err(INVALID_ID, tid, "graph input references missing or dead tensor");
            continue;
        }
        input_set.insert(tid);
    }

    for (const auto& tn : fn.tensors) {
        if (!tn.alive) continue;
        for (int64_t d : tn.shape) {
            if (d < 0) {
                err(INVALID_ID, tn.id, "negative tensor dimension " + std::to_string(d));
            }
        }
        if (dtype_nbytes(tn.dtype) == 0) {
            err(INVALID_ID, tn.id, "unsupported tensor dtype");
        }
    }

    // 2. Validate op_order uniqueness, SSA dominance, unique producers, weights & legality
    std::unordered_set<OpId> seen_ops;
    std::unordered_map<TensorId, OpId> producer;
    std::unordered_set<TensorId> available = input_set;

    for (OpId oid : fn.op_order) {
        const OpNode* op = fn.get_op(oid);
        if (!op || !op->alive) {
            err(oid, INVALID_ID, "op_order references missing or dead op");
            continue;
        }
        if (!seen_ops.insert(oid).second) {
            err(oid, INVALID_ID, "duplicate op id in op_order");
            continue;
        }
        if (op->op.empty()) {
            err(oid, INVALID_ID, "op has empty name");
        }

        // Inputs must exist, be alive, and be defined earlier (strict SSA dominance)
        for (TensorId tid : op->inputs) {
            const TensorNode* tn = fn.get_tensor(tid);
            if (!tn || !tn->alive) {
                err(oid, tid, "op '" + op->op + "' references missing or dead input tensor");
                continue;
            }
            if (!available.contains(tid)) {
                err(oid, tid, "SSA dominance violation: input %" + std::to_string(tid) +
                               " used before definition in op '" + op->op + "'");
            }
        }

        // Outputs must exist, be alive, not overwrite graph inputs, and have unique producer
        for (TensorId tid : op->outputs) {
            const TensorNode* tn = fn.get_tensor(tid);
            if (!tn || !tn->alive) {
                err(oid, tid, "op '" + op->op + "' references missing or dead output tensor");
                continue;
            }
            if (input_set.contains(tid)) {
                err(oid, tid, "op '" + op->op + "' overwrites graph input tensor %" + std::to_string(tid));
            }
            if (auto it = producer.find(tid); it != producer.end()) {
                err(oid, tid, "SSA violation: tensor %" + std::to_string(tid) +
                               " has multiple producers (op#" + std::to_string(it->second) +
                               " and op#" + std::to_string(oid) + ")");
            } else {
                producer[tid] = oid;
            }
        }

        // Weight references
        if (weights != nullptr) {
            for (const auto& [slot, wkey] : op->weights) {
                if (!weights->contains(wkey)) {
                    err(oid, INVALID_ID, "op '" + op->op + "' weight slot '" + slot +
                                          "' references missing weight '" + wkey + "'");
                }
            }
        }

        // Target legality check
        if (tti != nullptr) {
            std::string reason;
            if (!tti->is_op_legal(*op, &reason)) {
                err(oid, INVALID_ID, "illegal op for target '" + tti->spec().name + "': " + reason);
            }
        }

        // Custom op verifier hook from OpRegistry
        if (const OpSpec* spec = reg.find(op->op); spec && spec->verifier) {
            auto vr = spec->verifier(fn, *op, weights);
            if (!vr) {
                err(oid, INVALID_ID, "op verifier failed for '" + op->op + "': " + vr.error());
            }
        }

        for (TensorId tid : op->outputs) {
            available.insert(tid);
        }
    }

    // 3. Validate outputs exist, are alive, and are defined
    for (TensorId tid : fn.output_ids) {
        const TensorNode* tn = fn.get_tensor(tid);
        if (!tn || !tn->alive) {
            err(INVALID_ID, tid, "graph output references missing or dead tensor");
            continue;
        }
        if (!available.contains(tid)) {
            err(INVALID_ID, tid, "graph output tensor %" + std::to_string(tid) + " is never defined");
        }
    }

    if (!diags.empty()) return std::unexpected(std::move(diags));
    return {};
}

inline std::expected<void, std::vector<VerifyDiagnostic>> verify_module(
    const IRModule& mod,
    const TargetTransformInfo* tti = nullptr,
    const OpRegistry* op_reg = nullptr
) {
    std::vector<VerifyDiagnostic> all_diags;
    const WeightStore* w = mod.weights ? &(*mod.weights) : nullptr;
    for (const auto& fn : mod.functions) {
        auto res = verify_function(fn, w, tti, op_reg);
        if (!res) {
            all_diags.insert(all_diags.end(), res.error().begin(), res.error().end());
        }
    }
    if (!all_diags.empty()) return std::unexpected(std::move(all_diags));
    return {};
}

} // namespace kiri::compiler
