"""Global Rate-Distortion Lagrangian Budget Allocator (KIRI v4.0).

Solves:
    min_{m_i} sum_i D_i(m_i)   s.t.   sum_i C_i(m_i) <= B_cost

via:
  1. Strict 2D->1D Pareto frontier pruning
  2. Andrew's monotone chain lower convex hull
  3. Float-safe binary search on Lagrange multiplier mu >= 0
  4. Exact Lagrangian lower bound D_LB and duality gap = D_achieved - D_LB >= 0
  5. Two-stage discrete repair over ALL Pareto points:
       - Greedy upward fill (best -dd / dc)
       - Bounded 1-for-1 swap repair across site pairs
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple, Union


_EXACT_INT_METRICS = frozenset({"params", "bytes", "bits"})


class InfeasibleBudgetError(ValueError):
    """Raised when strict_budget=True and budget < sum_i min_cost_i."""


@dataclass(frozen=True)
class QuantStructChoice:
    """Joint structural + quantization decision at a single circuit site."""

    structure: int
    bits: Union[int, float] = 16
    bits_secondary: Optional[int] = None
    group_size: int = 128
    symmetric: bool = True
    quant_scheme: str = "scalar"
    seed_spec: Optional[object] = None
    mode_key: Optional[str] = None
    lrq_rank: int = 0


ChoiceValue = Union[int, QuantStructChoice]


@dataclass
class SiteOptionCurve:
    """Discrete (cost, distortion, choice_value) frontier for one site."""

    name: str
    choices: List[ChoiceValue]
    params: List[float]
    distortions: List[float]
    weight: float = 1.0
    cost_unit: str = "params"


@dataclass
class AllocationResult:
    choices: Dict[str, ChoiceValue]
    params_by_site: Dict[str, float]
    dist_by_site: Dict[str, float]
    total_params: float
    budget_params: float
    predicted_total_distortion: float
    lagrange_mu: float
    total_cost: float = 0.0
    budget_cost: float = 0.0
    cost_unit: str = "params"
    lower_bound: float = 0.0
    duality_gap: float = 0.0
    feasible: bool = True
    budget_shortfall: float = 0.0

    @property
    def target_params(self) -> float:
        return self.budget_params

    @property
    def total_distortion(self) -> float:
        return self.predicted_total_distortion

    @property
    def dual_lambda(self) -> float:
        return self.lagrange_mu


def _strict_pareto_indices(costs: Sequence[float], dists: Sequence[float]) -> List[int]:
    """Return indices of strictly Pareto-optimal points sorted by cost asc, dist desc."""
    order = sorted(range(len(costs)), key=lambda i: (float(costs[i]), float(dists[i])))
    dedup: List[int] = []
    for i in order:
        if dedup and abs(float(costs[i]) - float(costs[dedup[-1]])) <= 1e-12:
            if float(dists[i]) < float(dists[dedup[-1]]):
                dedup[-1] = i
        else:
            dedup.append(i)

    pareto: List[int] = []
    for i in dedup:
        if not pareto or float(dists[i]) < float(dists[pareto[-1]]) - 1e-15:
            pareto.append(i)
    return pareto if pareto else [dedup[0]]


def _lower_convex_hull(params: Sequence[float], dists: Sequence[float]) -> List[int]:
    """Return indices lying on the lower convex hull of (params, dists) sorted by params asc."""
    pareto = _strict_pareto_indices(params, dists)
    hull: List[int] = []
    for idx in pareto:
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            p1, d1 = float(params[i1]), float(dists[i1])
            p2, d2 = float(params[i2]), float(dists[i2])
            p3, d3 = float(params[idx]), float(dists[idx])
            cross = (p2 - p1) * (d3 - d1) - (d2 - d1) * (p3 - p1)
            scale = max(1.0, abs(p3 - p1) * abs(d3 - d1))
            if cross <= 1e-12 * scale:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull if hull else [pareto[0]]


def _maybe_int(val: float, is_params: bool) -> Union[int, float]:
    if is_params and abs(val - round(val)) <= 1e-9:
        return int(round(val))
    return float(val)


def allocate_hardware_budget(
    curves: Sequence[SiteOptionCurve],
    budget_cost: float,
    cost_metric: str = "latency_us",
    max_iter: int = 80,
    strict_budget: bool = True,
    enable_swap_repair: bool = True,
    max_swap_iters: int = 200,
) -> AllocationResult:
    """Allocate per-site choices to minimize total weighted distortion within budget_cost."""
    is_params = (cost_metric == "params")
    is_exact_int = (cost_metric in _EXACT_INT_METRICS)
    b_cost = float(budget_cost)
    if not math.isfinite(b_cost) or b_cost < 0.0:
        raise ValueError(f"budget_cost must be finite and >= 0, got {budget_cost}")
    if not curves:
        z = _maybe_int(0.0, is_params)
        bc = _maybe_int(b_cost, is_params)
        return AllocationResult(
            choices={},
            params_by_site={},
            dist_by_site={},
            total_params=z,
            budget_params=bc,
            predicted_total_distortion=0.0,
            lagrange_mu=0.0,
            total_cost=0.0,
            budget_cost=b_cost,
            cost_unit=cost_metric,
            lower_bound=0.0,
            duality_gap=0.0,
            feasible=True,
            budget_shortfall=0.0,
        )

    # Validate inputs, pre-sort, and strictly Pareto-prune every curve (2D -> 1D collapse)
    seen_names = set()
    seen_units = set()
    pareto_curves: List[SiteOptionCurve] = []
    hulls: List[List[int]] = []
    for c in curves:
        if c.name in seen_names:
            raise ValueError(f"Duplicate SiteOptionCurve name: '{c.name}'")
        seen_names.add(c.name)
        if not c.params:
            raise ValueError(f"SiteOptionCurve '{c.name}' has no options")
        if not (len(c.choices) == len(c.params) == len(c.distortions)):
            raise ValueError(
                f"SiteOptionCurve '{c.name}' length mismatch: "
                f"choices={len(c.choices)}, params={len(c.params)}, distortions={len(c.distortions)}"
            )
        w_val = float(c.weight)
        if not math.isfinite(w_val) or w_val < 0.0:
            raise ValueError(f"SiteOptionCurve '{c.name}' has invalid weight {c.weight}")
        for cv in c.params:
            fv = float(cv)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"SiteOptionCurve '{c.name}' has invalid cost value {cv}")
        for dv in c.distortions:
            fv = float(dv)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"SiteOptionCurve '{c.name}' has invalid distortion value {dv}")
        if c.cost_unit:
            seen_units.add(c.cost_unit)
        w_dists = [float(d) * w_val for d in c.distortions]
        p_idx = _strict_pareto_indices(c.params, w_dists)
        pc = SiteOptionCurve(
            name=c.name,
            choices=[c.choices[i] for i in p_idx],
            params=[float(c.params[i]) for i in p_idx],
            distortions=[w_dists[i] for i in p_idx],
            weight=c.weight,
            cost_unit=c.cost_unit or cost_metric,
        )
        pareto_curves.append(pc)
        hulls.append(_lower_convex_hull(pc.params, pc.distortions))

    if len(seen_units) > 1:
        raise ValueError(f"Mixed cost_unit values across curves: {sorted(seen_units)}")

    # Exact integer comparisons (zero tolerance!) for params/bytes/bits
    use_exact_int_cmp = is_exact_int and float(b_cost).is_integer() and all(
        float(v).is_integer() for pc in pareto_curves for v in pc.params
    )
    if use_exact_int_cmp:
        b_int = int(b_cost)
        min_total_int = sum(int(pc.params[0]) for pc in pareto_curves)
        max_total_int = sum(int(pc.params[-1]) for pc in pareto_curves)
        min_total = float(min_total_int)
        max_total = float(max_total_int)
        tol = 0.0
    else:
        min_total = math.fsum(pc.params[0] for pc in pareto_curves)
        max_total = math.fsum(pc.params[-1] for pc in pareto_curves)
        tol = 0.0 if is_exact_int else 1e-9 * max(1.0, abs(b_cost), abs(min_total))

    feasible = True
    shortfall = 0.0
    lower_bound = 0.0

    if b_cost >= max_total - tol:
        sel = [len(pc.params) - 1 for pc in pareto_curves]
        mu = 0.0
        lower_bound = sum(pc.distortions[i] for pc, i in zip(pareto_curves, sel))
    elif (b_int < min_total_int) if use_exact_int_cmp else (b_cost < min_total - tol):
        shortfall = float(min_total_int - b_int) if use_exact_int_cmp else max(0.0, min_total - b_cost)
        if strict_budget:
            raise InfeasibleBudgetError(
                f"Budget {b_cost:.4g} {cost_metric} is infeasible: minimum possible is "
                f"{min_total:.4g} {cost_metric} (shortfall {shortfall:.4g})."
            )
        feasible = False
        sel = [0 for _ in pareto_curves]
        mu = float("inf")
        lower_bound = sum(pc.distortions[0] for pc in pareto_curves)
    else:
        # Delegate core RD Lagrangian + greedy fill + swap repair to C++23 `kiri_solver.cpp`
        # (single source of truth per AGENTS.md); fall back to pure Python if native lib absent.
        native_solved = False
        try:
            from kiri.optimizer.native_engine import find_native_optimizer_lib, solve_rd

            if find_native_optimizer_lib() is not None:
                native_sites = [
                    {
                        "name": pc.name,
                        "weight": 1.0,
                        "options": [
                            {
                                "option_id": str(idx),
                                "pass_name": "rd",
                                "cost_bytes": float(pc.params[idx]),
                                "cost_latency_us": float(pc.params[idx]),
                                "distortion": float(pc.distortions[idx]),
                            }
                            for idx in range(len(pc.params))
                        ],
                    }
                    for pc in pareto_curves
                ]
                sol = solve_rd(
                    native_sites,
                    objective="size",
                    budget_cost=b_cost,
                    max_distortion=-1.0,
                    refine_local=True,
                    enable_swap_repair=enable_swap_repair,
                    max_swap_iters=max_swap_iters,
                    max_bisect_iters=max_iter,
                    exact_int_cost=use_exact_int_cmp or is_exact_int,
                    strict_zero_budget=True,
                )
                sel_ids = sol.get("selected_option_ids", {})
                if len(sel_ids) == len(pareto_curves):
                    sel = [int(sel_ids[pc.name]) for pc in pareto_curves]
                    mu = float(sol.get("lagrange_mu", 0.0))
                    lower_bound = float(sol.get("lower_bound", 0.0))
                    native_solved = True
        except Exception:
            native_solved = False

        if not native_solved:
            # Pure-Python fallback when libkiri_optimizer is unavailable
            max_slope = 1e-12
            for pc, hull in zip(pareto_curves, hulls):
                for a, b in zip(hull[:-1], hull[1:]):
                    dc = pc.params[b] - pc.params[a]
                    dd = pc.distortions[a] - pc.distortions[b]
                    if dc > 0.0 and dd > 0.0:
                        max_slope = max(max_slope, dd / dc)

            def eval_mu(mu_val: float) -> Tuple[List[int], float, float]:
                chosen: List[int] = []
                tot_c = 0.0
                dual_sum = 0.0
                for pc, hull in zip(pareto_curves, hulls):
                    best_i = hull[0]
                    best_val = pc.distortions[best_i] + mu_val * pc.params[best_i]
                    for idx in hull[1:]:
                        val = pc.distortions[idx] + mu_val * pc.params[idx]
                        if val < best_val:
                            best_val = val
                            best_i = idx
                    chosen.append(best_i)
                    tot_c += pc.params[best_i]
                    dual_sum += best_val
                g_mu = dual_sum - mu_val * b_cost
                return chosen, tot_c, g_mu

            # Check mu = 0 first
            sel0, tot0, g0 = eval_mu(0.0)
            best_lb = g0
            if tot0 <= b_cost + tol:
                sel = sel0
                mu = 0.0
            else:
                lo = 0.0
                hi = max_slope * 2.0 + 1e-9
                sel_hi, tot_hi, g_hi = eval_mu(hi)
                while tot_hi > b_cost + tol and hi < 1e30:
                    hi *= 4.0
                    sel_hi, tot_hi, g_hi = eval_mu(hi)
                best_lb = max(best_lb, g_hi)
                sel = sel_hi
                for _ in range(max_iter):
                    mid = 0.5 * (lo + hi)
                    cand, tot_c, g_mid = eval_mu(mid)
                    if g_mid > best_lb:
                        best_lb = g_mid
                    if tot_c > b_cost + tol:
                        lo = mid
                    else:
                        hi = mid
                        sel = cand
                    if hi - lo <= 1e-15 * max(1.0, hi):
                        break
                mu = hi

            # Stage 1: Greedy discrete upward fill over ALL Pareto points
            tot_c = sum(pc.params[i] for pc, i in zip(pareto_curves, sel))
            while True:
                best_gain = 0.0
                best_move: Optional[Tuple[int, int]] = None
                for s_idx, (pc, cur_i) in enumerate(zip(pareto_curves, sel)):
                    c_cur = pc.params[cur_i]
                    d_cur = pc.distortions[cur_i]
                    for nxt_i in range(cur_i + 1, len(pc.params)):
                        dc = pc.params[nxt_i] - c_cur
                        if dc <= 0.0 or tot_c + dc > b_cost + tol:
                            continue
                        dd = d_cur - pc.distortions[nxt_i]
                        if dd <= 0.0:
                            continue
                        gain = dd / dc
                        if gain > best_gain:
                            best_gain = gain
                            best_move = (s_idx, nxt_i)
                if best_move is None:
                    break
                s_idx, nxt_i = best_move
                tot_c += pareto_curves[s_idx].params[nxt_i] - pareto_curves[s_idx].params[sel[s_idx]]
                sel[s_idx] = nxt_i

            # Stage 2: Bounded 1-for-1 swap repair across ALL Pareto points
            if enable_swap_repair and len(pareto_curves) >= 2:
                total_opts = sum(len(pc.params) for pc in pareto_curves)
                win = None if total_opts <= 1200 else 8
                for _ in range(max_swap_iters):
                    best_dd = -1e-12
                    best_swap: Optional[Tuple[int, int, int, int]] = None
                    for a_idx, (pc_a, cur_a) in enumerate(zip(pareto_curves, sel)):
                        if cur_a == 0:
                            continue
                        c_a, d_a = pc_a.params[cur_a], pc_a.distortions[cur_a]
                        a_start = 0 if win is None else max(0, cur_a - win)
                        for dn_a in range(a_start, cur_a):
                            freed = c_a - pc_a.params[dn_a]
                            loss_a = pc_a.distortions[dn_a] - d_a
                            slack = (b_cost - tot_c) + freed
                            for b_idx, (pc_b, cur_b) in enumerate(zip(pareto_curves, sel)):
                                if b_idx == a_idx or cur_b + 1 >= len(pc_b.params):
                                    continue
                                c_b, d_b = pc_b.params[cur_b], pc_b.distortions[cur_b]
                                b_end = len(pc_b.params) if win is None else min(len(pc_b.params), cur_b + 1 + win)
                                for up_b in range(cur_b + 1, b_end):
                                    need = pc_b.params[up_b] - c_b
                                    if need > slack + tol:
                                        break  # Pareto costs strictly increase
                                    gain_b = pc_b.distortions[up_b] - d_b  # negative
                                    net_dd = loss_a + gain_b
                                    if net_dd < best_dd:
                                        best_dd = net_dd
                                        best_swap = (a_idx, dn_a, b_idx, up_b)
                    if best_swap is None:
                        break
                    a_idx, dn_a, b_idx, up_b = best_swap
                    tot_c += (pareto_curves[a_idx].params[dn_a] - pareto_curves[a_idx].params[sel[a_idx]])
                    tot_c += (pareto_curves[b_idx].params[up_b] - pareto_curves[b_idx].params[sel[b_idx]])
                    sel[a_idx] = dn_a
                    sel[b_idx] = up_b

            lower_bound = best_lb

    choices = {pc.name: pc.choices[i] for pc, i in zip(pareto_curves, sel)}
    cost_by_site = {pc.name: _maybe_int(pc.params[i], is_params) for pc, i in zip(pareto_curves, sel)}
    dist_by_site = {pc.name: float(pc.distortions[i]) for pc, i in zip(pareto_curves, sel)}
    total_cost = float(sum(pc.params[i] for pc, i in zip(pareto_curves, sel)))
    total_dist = float(sum(dist_by_site.values()))
    if lower_bound > total_dist and (lower_bound - total_dist) <= 1e-9 * max(1.0, abs(total_dist)):
        lower_bound = total_dist
    duality_gap = max(0.0, total_dist - lower_bound)

    return AllocationResult(
        choices=choices,
        params_by_site=cost_by_site,
        dist_by_site=dist_by_site,
        total_params=_maybe_int(total_cost, is_params),
        budget_params=_maybe_int(b_cost, is_params),
        predicted_total_distortion=total_dist,
        lagrange_mu=float(mu),
        total_cost=total_cost,
        budget_cost=b_cost,
        cost_unit=cost_metric,
        lower_bound=float(lower_bound),
        duality_gap=float(duality_gap),
        feasible=feasible,
        budget_shortfall=float(shortfall),
    )


def allocate_budget(
    curves: Sequence[SiteOptionCurve],
    budget_params: int,
    max_iter: int = 80,
    strict_budget: bool = False,
    enable_swap_repair: bool = True,
) -> AllocationResult:
    """Backward-compatible wrapper allocating parameter budget via allocate_hardware_budget."""
    return allocate_hardware_budget(
        curves=curves,
        budget_cost=float(budget_params),
        cost_metric="params",
        max_iter=max_iter,
        strict_budget=strict_budget,
        enable_swap_repair=enable_swap_repair,
    )
