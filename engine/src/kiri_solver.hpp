#pragma once

/*
 * kiri_solver.hpp — Unified Global Multi-Pass Cost-Distortion Solver.
 *
 * Generalizes `kiri/joint_3d.py` to ANY set of approximate optimization passes
 * (Depth, Width, AffineBypass, SharedBasis, TrajectoryCSE, Quantization, LRQ, Fusion).
 * Every pass emits `(option_id, pass_name, cost_latency_us, cost_bytes, distortion)`;
 * this solver finds the globally optimal cross-pass combination via exact Lower Convex
 * Hull + dual Lagrangian search + discrete greedy coordinate refinement.
 */

#include "kiri_target.hpp"

#include <expected>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace kiri::compiler {

struct CandidateOption {
    std::string option_id;
    std::string pass_name;
    double cost_latency_us = 0.0;
    double cost_bytes = 0.0;
    double distortion = 0.0;
    std::string meta_json = "{}";
};

struct SiteCandidates {
    std::string site_name;
    double weight = 1.0;
    std::vector<CandidateOption> options;
};

struct SolverConfig {
    OptObjective objective = OptObjective::Latency;
    // Budget mode: budget_cost > 0 && max_distortion < 0 -> min distortion s.t. cost <= budget_cost
    // Distortion mode: max_distortion >= 0               -> min cost s.t. distortion <= max_distortion
    double budget_cost = 0.0;
    double max_distortion = -1.0;
    bool refine_local = true;
    bool enable_swap_repair = true;
    int max_swap_iters = 200;
    int max_bisect_iters = 80;
    bool exact_int_cost = false;
    bool strict_zero_budget = false;
};

struct GlobalSolution {
    std::map<std::string, std::string> selected_option_ids;
    std::map<std::string, std::string> selected_passes;
    double total_cost = 0.0;
    double total_latency_us = 0.0;
    double total_bytes = 0.0;
    double total_distortion = 0.0;
    double lagrange_mu = 0.0;
    double lower_bound = 0.0;
    double duality_gap = 0.0;
    bool feasible = true;

    std::string to_json(bool pretty = false) const;
};

std::expected<GlobalSolution, std::string> solve_global_rd(
    const std::vector<SiteCandidates>& sites,
    const SolverConfig& cfg
);

std::expected<std::string, std::string> solve_global_rd_json(
    std::string_view request_json,
    bool pretty = false
);

} // namespace kiri::compiler
