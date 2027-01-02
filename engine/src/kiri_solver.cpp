#include "kiri_solver.hpp"

#include "kiri_ir.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>

namespace kiri::compiler {

namespace {

double option_cost(const CandidateOption& opt, OptObjective obj) {
    switch (obj) {
        case OptObjective::Latency:  return opt.cost_latency_us;
        case OptObjective::Size:     return opt.cost_bytes;
        case OptObjective::Balanced: return 0.6 * opt.cost_latency_us + 0.4 * (opt.cost_bytes / 1024.0);
    }
    return opt.cost_latency_us;
}

struct PreparedOption {
    size_t orig_idx = 0;
    double cost = 0.0;
    double w_dist = 0.0;
};

// Keep only strict Pareto points sorted by (cost ASC, w_dist DESC).
std::vector<PreparedOption> filter_pareto(const SiteCandidates& site, OptObjective obj) {
    std::vector<PreparedOption> all;
    all.reserve(site.options.size());
    for (size_t i = 0; i < site.options.size(); ++i) {
        all.push_back(PreparedOption{
            i,
            std::max(0.0, option_cost(site.options[i], obj)),
            std::max(0.0, site.options[i].distortion * site.weight),
        });
    }
    std::sort(all.begin(), all.end(), [](const PreparedOption& a, const PreparedOption& b) {
        if (std::abs(a.cost - b.cost) > 1e-15) return a.cost < b.cost;
        return a.w_dist < b.w_dist;
    });
    std::vector<PreparedOption> pareto;
    double best_d = std::numeric_limits<double>::infinity();
    for (const auto& p : all) {
        if (p.w_dist < best_d - 1e-15) {
            pareto.push_back(p);
            best_d = p.w_dist;
        }
    }
    return pareto;
}

// Compute lower convex hull indices of Pareto points (cost ASC, w_dist DESC).
std::vector<size_t> lower_hull_indices(const std::vector<PreparedOption>& pts) {
    std::vector<size_t> hull;
    for (size_t i = 0; i < pts.size(); ++i) {
        while (hull.size() >= 2) {
            const auto& a = pts[hull[hull.size() - 2]];
            const auto& b = pts[hull.back()];
            const auto& c = pts[i];
            double cross = (b.cost - a.cost) * (c.w_dist - a.w_dist) -
                           (b.w_dist - a.w_dist) * (c.cost - a.cost);
            if (cross <= 1e-18) hull.pop_back();
            else break;
        }
        hull.push_back(i);
    }
    return hull;
}

} // namespace

std::string GlobalSolution::to_json(bool pretty) const {
    kiri::json::Value root = make_json_object();
    kiri::json::Value sel = make_json_object();
    for (const auto& [k, v] : selected_option_ids) json_set(sel, k, make_json_string(v));
    json_set(root, "selected_option_ids", std::move(sel));

    kiri::json::Value sp = make_json_object();
    for (const auto& [k, v] : selected_passes) json_set(sp, k, make_json_string(v));
    json_set(root, "selected_passes", std::move(sp));

    json_set(root, "total_cost", make_json_double(total_cost));
    json_set(root, "total_latency_us", make_json_double(total_latency_us));
    json_set(root, "total_bytes", make_json_double(total_bytes));
    json_set(root, "total_distortion", make_json_double(total_distortion));
    json_set(root, "lagrange_mu", make_json_double(lagrange_mu));
    json_set(root, "lower_bound", make_json_double(lower_bound));
    json_set(root, "duality_gap", make_json_double(duality_gap));
    json_set(root, "feasible", make_json_bool(feasible));
    return json_stringify(root, pretty);
}

std::expected<GlobalSolution, std::string> solve_global_rd(
    const std::vector<SiteCandidates>& sites,
    const SolverConfig& cfg
) {
    if (sites.empty()) return GlobalSolution{};
    for (const auto& s : sites) {
        if (s.options.empty()) {
            return std::unexpected("site '" + s.site_name + "' has no candidate options");
        }
    }

    const size_t n_sites = sites.size();
    std::vector<std::vector<PreparedOption>> pareto_all(n_sites);
    std::vector<double> slopes;

    double min_total_cost = 0.0;
    double max_total_cost = 0.0;
    double min_total_dist = 0.0;
    double max_total_dist = 0.0;

    for (size_t i = 0; i < n_sites; ++i) {
        pareto_all[i] = filter_pareto(sites[i], cfg.objective);
        min_total_cost += pareto_all[i].front().cost;
        max_total_cost += pareto_all[i].back().cost;
        min_total_dist += pareto_all[i].back().w_dist;
        max_total_dist += pareto_all[i].front().w_dist;

        auto hull = lower_hull_indices(pareto_all[i]);
        for (size_t k = 0; k + 1 < hull.size(); ++k) {
            const auto& a = pareto_all[i][hull[k]];
            const auto& b = pareto_all[i][hull[k + 1]];
            double dc = b.cost - a.cost;
            double dd = a.w_dist - b.w_dist;
            if (dc > 1e-15 && dd > 1e-15) slopes.push_back(dd / dc);
        }
    }

    // Select per-site Pareto index minimizing (w_dist + mu * cost)
    auto pick_for_mu = [&](double mu) -> std::vector<size_t> {
        std::vector<size_t> chosen(n_sites, 0);
        for (size_t i = 0; i < n_sites; ++i) {
            const auto& pts = pareto_all[i];
            size_t best = 0;
            double best_val = pts[0].w_dist + mu * pts[0].cost;
            for (size_t j = 1; j < pts.size(); ++j) {
                double val = pts[j].w_dist + mu * pts[j].cost;
                if (val < best_val - 1e-15 || (std::abs(val - best_val) <= 1e-15 && pts[j].cost < pts[best].cost)) {
                    best_val = val;
                    best = j;
                }
            }
            chosen[i] = best;
        }
        return chosen;
    };

    auto eval_choice = [&](const std::vector<size_t>& ch) -> std::pair<double, double> {
        double c = 0.0, d = 0.0;
        for (size_t i = 0; i < n_sites; ++i) {
            c += pareto_all[i][ch[i]].cost;
            d += pareto_all[i][ch[i]].w_dist;
        }
        return {c, d};
    };

    const bool distortion_mode = (cfg.max_distortion >= 0.0);
    double mu_lo = 0.0;
    double mu_hi = slopes.empty() ? 1.0 : (*std::max_element(slopes.begin(), slopes.end()) * 2.0 + 1e-9);
    std::vector<size_t> chosen;
    double final_mu = 0.0;
    double dual_lb = 0.0;
    bool feasible = true;

    if (distortion_mode) {
        // Minimize cost subject to total_distortion <= max_distortion.
        // Smaller mu -> lower distortion, higher cost.
        if (cfg.max_distortion < min_total_dist - 1e-12) {
            chosen = pick_for_mu(0.0);
            feasible = false;
        } else if (cfg.max_distortion >= max_total_dist) {
            chosen.assign(n_sites, 0);
            final_mu = mu_hi;
        } else {
            double lo = 0.0, hi = mu_hi;
            for (int it = 0; it < cfg.max_bisect_iters; ++it) {
                double mid = 0.5 * (lo + hi);
                auto ch = pick_for_mu(mid);
                auto [c, d] = eval_choice(ch);
                if (d <= cfg.max_distortion) lo = mid;
                else hi = mid;
            }
            final_mu = lo;
            chosen = pick_for_mu(lo);
        }
        // Greedy discrete upgrade if slightly above distortion cap
        if (cfg.refine_local && feasible) {
            auto [tot_c, tot_d] = eval_choice(chosen);
            while (tot_d > cfg.max_distortion + 1e-15) {
                bool improved = false;
                double best_ratio = std::numeric_limits<double>::infinity();
                size_t bi = 0, bj = 0;
                for (size_t i = 0; i < n_sites; ++i) {
                    size_t cur = chosen[i];
                    for (size_t j = cur + 1; j < pareto_all[i].size(); ++j) {
                        double dc = pareto_all[i][j].cost - pareto_all[i][cur].cost;
                        double dd = pareto_all[i][cur].w_dist - pareto_all[i][j].w_dist;
                        if (dd <= 1e-15) continue;
                        double ratio = dc / dd;
                        if (ratio < best_ratio) {
                            best_ratio = ratio;
                            bi = i;
                            bj = j;
                            improved = true;
                        }
                    }
                }
                if (!improved) break;
                tot_c += pareto_all[bi][bj].cost - pareto_all[bi][chosen[bi]].cost;
                tot_d += pareto_all[bi][bj].w_dist - pareto_all[bi][chosen[bi]].w_dist;
                chosen[bi] = bj;
            }
            // Greedy cost reduction without violating max_distortion
            while (true) {
                bool improved = false;
                double best_save = 0.0;
                size_t bi = 0, bj = 0;
                for (size_t i = 0; i < n_sites; ++i) {
                    size_t cur = chosen[i];
                    for (size_t j = 0; j < cur; ++j) {
                        double save = pareto_all[i][cur].cost - pareto_all[i][j].cost;
                        double dd = pareto_all[i][j].w_dist - pareto_all[i][cur].w_dist;
                        if (save > best_save && tot_d + dd <= cfg.max_distortion + 1e-15) {
                            best_save = save;
                            bi = i;
                            bj = j;
                            improved = true;
                        }
                    }
                }
                if (!improved) break;
                tot_c -= best_save;
                tot_d += pareto_all[bi][bj].w_dist - pareto_all[bi][chosen[bi]].w_dist;
                chosen[bi] = bj;
            }
        }
    } else {
        // Budget mode: minimize distortion subject to total_cost <= budget_cost.
        const double budget = (cfg.strict_zero_budget || cfg.budget_cost > 0.0) ? cfg.budget_cost : max_total_cost;
        const double tol = cfg.exact_int_cost
            ? 0.0
            : 1e-9 * std::max({1.0, std::abs(budget), std::abs(min_total_cost)});

        auto eval_mu_dual = [&](double mu) -> std::tuple<std::vector<size_t>, double, double> {
            auto ch = pick_for_mu(mu);
            double c = 0.0, dual_sum = 0.0;
            for (size_t i = 0; i < n_sites; ++i) {
                c += pareto_all[i][ch[i]].cost;
                dual_sum += pareto_all[i][ch[i]].w_dist + mu * pareto_all[i][ch[i]].cost;
            }
            return {std::move(ch), c, dual_sum - mu * budget};
        };

        if (budget < min_total_cost - tol) {
            chosen.assign(n_sites, 0);
            final_mu = std::numeric_limits<double>::infinity();
            feasible = false;
            dual_lb = max_total_dist;
        } else if (budget >= max_total_cost - tol) {
            chosen.resize(n_sites);
            for (size_t i = 0; i < n_sites; ++i) chosen[i] = pareto_all[i].size() - 1;
            final_mu = 0.0;
            dual_lb = min_total_dist;
        } else {
            auto [sel0, tot0, g0] = eval_mu_dual(0.0);
            double best_lb = g0;
            if (tot0 <= budget + tol) {
                chosen = std::move(sel0);
                final_mu = 0.0;
            } else {
                double lo = mu_lo, hi = mu_hi;
                auto [sel_hi, tot_hi, g_hi] = eval_mu_dual(hi);
                while (tot_hi > budget + tol && hi < 1e30) {
                    hi *= 4.0;
                    std::tie(sel_hi, tot_hi, g_hi) = eval_mu_dual(hi);
                }
                best_lb = std::max(best_lb, g_hi);
                chosen = std::move(sel_hi);
                for (int it = 0; it < cfg.max_bisect_iters; ++it) {
                    double mid = 0.5 * (lo + hi);
                    auto [cand, tot_c, g_mid] = eval_mu_dual(mid);
                    if (g_mid > best_lb) best_lb = g_mid;
                    if (tot_c > budget + tol) {
                        lo = mid;
                    } else {
                        hi = mid;
                        chosen = std::move(cand);
                    }
                    if (hi - lo <= 1e-15 * std::max(1.0, hi)) break;
                }
                final_mu = hi;
            }
            dual_lb = best_lb;

            // Local coordinate refinement to spend remaining budget slack maximally reducing distortion.
            if (cfg.refine_local && feasible) {
                auto [tot_c, tot_d] = eval_choice(chosen);
                // Stage 1: Greedy upward fill ranked by best efficiency (-dd / dc)
                while (true) {
                    bool improved = false;
                    double best_gain = 0.0;
                    size_t bi = 0, bj = 0;
                    for (size_t i = 0; i < n_sites; ++i) {
                        size_t cur = chosen[i];
                        double c_cur = pareto_all[i][cur].cost;
                        double d_cur = pareto_all[i][cur].w_dist;
                        for (size_t j = cur + 1; j < pareto_all[i].size(); ++j) {
                            double dc = pareto_all[i][j].cost - c_cur;
                            if (dc <= 0.0 || tot_c + dc > budget + tol) continue;
                            double dd = d_cur - pareto_all[i][j].w_dist;
                            if (dd <= 0.0) continue;
                            double gain = dd / dc;
                            if (gain > best_gain) {
                                best_gain = gain;
                                bi = i;
                                bj = j;
                                improved = true;
                            }
                        }
                    }
                    if (!improved) break;
                    tot_c += pareto_all[bi][bj].cost - pareto_all[bi][chosen[bi]].cost;
                    tot_d += pareto_all[bi][bj].w_dist - pareto_all[bi][chosen[bi]].w_dist;
                    chosen[bi] = bj;
                }

                // Stage 2: Bounded 1-for-1 swap repair across ALL Pareto points
                if (cfg.enable_swap_repair && n_sites >= 2) {
                    size_t total_opts = 0;
                    for (const auto& p : pareto_all) total_opts += p.size();
                    const bool full_win = (total_opts <= 1200);
                    const size_t win = 8;
                    for (int iter = 0; iter < cfg.max_swap_iters; ++iter) {
                        bool improved = false;
                        double best_dd = -1e-12;
                        size_t best_a = 0, best_na = 0, best_b = 0, best_nb = 0;
                        for (size_t a = 0; a < n_sites; ++a) {
                            size_t ca = chosen[a];
                            if (ca == 0) continue;
                            double c_a = pareto_all[a][ca].cost;
                            double d_a = pareto_all[a][ca].w_dist;
                            size_t a_start = full_win ? 0 : (ca > win ? ca - win : 0);
                            for (size_t dn_a = a_start; dn_a < ca; ++dn_a) {
                                double freed = c_a - pareto_all[a][dn_a].cost;
                                double loss_a = pareto_all[a][dn_a].w_dist - d_a;
                                double slack = (budget - tot_c) + freed;
                                for (size_t b = 0; b < n_sites; ++b) {
                                    if (a == b) continue;
                                    size_t cb = chosen[b];
                                    if (cb + 1 >= pareto_all[b].size()) continue;
                                    double c_b = pareto_all[b][cb].cost;
                                    double d_b = pareto_all[b][cb].w_dist;
                                    size_t b_end = full_win
                                        ? pareto_all[b].size()
                                        : std::min(pareto_all[b].size(), cb + 1 + win);
                                    for (size_t up_b = cb + 1; up_b < b_end; ++up_b) {
                                        double need = pareto_all[b][up_b].cost - c_b;
                                        if (need > slack + tol) break; // Pareto costs strictly increase
                                        double gain_b = pareto_all[b][up_b].w_dist - d_b; // negative
                                        double net_dd = loss_a + gain_b;
                                        if (net_dd < best_dd) {
                                            best_dd = net_dd;
                                            best_a = a; best_na = dn_a;
                                            best_b = b; best_nb = up_b;
                                            improved = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (!improved) break;
                        tot_c += (pareto_all[best_a][best_na].cost - pareto_all[best_a][chosen[best_a]].cost)
                               + (pareto_all[best_b][best_nb].cost - pareto_all[best_b][chosen[best_b]].cost);
                        tot_d += best_dd;
                        chosen[best_a] = best_na;
                        chosen[best_b] = best_nb;
                    }
                }
            }
        }
    }

    GlobalSolution sol;
    sol.lagrange_mu = final_mu;
    sol.feasible = feasible;
    for (size_t i = 0; i < n_sites; ++i) {
        const auto& opt = sites[i].options[pareto_all[i][chosen[i]].orig_idx];
        sol.selected_option_ids[sites[i].site_name] = opt.option_id;
        sol.selected_passes[sites[i].site_name] = opt.pass_name;
        sol.total_cost += pareto_all[i][chosen[i]].cost;
        sol.total_latency_us += opt.cost_latency_us;
        sol.total_bytes += opt.cost_bytes;
        sol.total_distortion += pareto_all[i][chosen[i]].w_dist;
    }
    if (!distortion_mode) {
        if (dual_lb > sol.total_distortion &&
            (dual_lb - sol.total_distortion) <= 1e-9 * std::max(1.0, std::abs(sol.total_distortion))) {
            dual_lb = sol.total_distortion;
        }
        sol.lower_bound = dual_lb;
        sol.duality_gap = feasible ? std::max(0.0, sol.total_distortion - dual_lb) : 0.0;
    }
    return sol;
}

std::expected<std::string, std::string> solve_global_rd_json(
    std::string_view request_json,
    bool pretty
) {
    kiri::json::Value root;
    kiri::Str err;
    if (!kiri::json::parse(request_json, root, err)) {
        return std::unexpected("RD solver JSON parse error: " + err);
    }
    if (!root.is_object()) return std::unexpected("RD solver request must be a JSON object");

    SolverConfig cfg;
    std::string obj_s = root.get_string("objective", "latency");
    if (obj_s == "size") cfg.objective = OptObjective::Size;
    else if (obj_s == "balanced") cfg.objective = OptObjective::Balanced;
    else cfg.objective = OptObjective::Latency;

    cfg.budget_cost = root.get_double("budget_cost", 0.0);
    cfg.max_distortion = root.get_double("max_distortion", -1.0);
    cfg.refine_local = root.get_bool("refine_local", true);
    cfg.enable_swap_repair = root.get_bool("enable_swap_repair", true);
    cfg.max_swap_iters = static_cast<int>(root.get_int("max_swap_iters", 200));
    cfg.max_bisect_iters = static_cast<int>(root.get_int("max_bisect_iters", 80));
    cfg.exact_int_cost = root.get_bool("exact_int_cost", false);
    cfg.strict_zero_budget = root.get_bool("strict_zero_budget", false);

    const auto* sites_v = root.find("sites");
    if (!sites_v || !sites_v->is_array()) {
        return std::unexpected("RD solver request missing 'sites' array");
    }

    std::vector<SiteCandidates> sites;
    sites.reserve(sites_v->arr_val.size());
    for (const auto& sv : sites_v->arr_val) {
        if (!sv.is_object()) return std::unexpected("site entry must be an object");
        SiteCandidates sc;
        sc.site_name = sv.get_string("name", "");
        sc.weight = sv.get_double("weight", 1.0);
        const auto* opts_v = sv.find("options");
        if (!opts_v || !opts_v->is_array()) {
            return std::unexpected("site '" + sc.site_name + "' missing 'options' array");
        }
        for (const auto& ov : opts_v->arr_val) {
            if (!ov.is_object()) continue;
            CandidateOption co;
            co.option_id = ov.get_string("option_id", ov.get_string("id", ""));
            co.pass_name = ov.get_string("pass_name", ov.get_string("pass", ""));
            co.cost_latency_us = ov.get_double("cost_latency_us", ov.get_double("latency_us", 0.0));
            co.cost_bytes = ov.get_double("cost_bytes", ov.get_double("bytes", 0.0));
            co.distortion = ov.get_double("distortion", 0.0);
            if (const auto* mv = ov.find("meta")) co.meta_json = json_stringify(*mv, false);
            sc.options.push_back(std::move(co));
        }
        sites.push_back(std::move(sc));
    }

    auto sol = solve_global_rd(sites, cfg);
    if (!sol) return std::unexpected(sol.error());
    return sol->to_json(pretty);
}

} // namespace kiri::compiler
