"""Observation-set design.

Objective (D-optimal / Bayesian D-optimality)
---------------------------------------------
With a Gaussian prior ``theta ~ N(mu0, J0^{-1})`` and conditionally independent
observations with Fisher matrices ``A_i``, the posterior precision for a set ``S`` is

    J(S) = J0 + sum_{i in S} A_i ,
    F(S) = log det J(S)   =  2 * I(theta; y_S) + const .

``F`` is monotone and submodular because every ``A_i`` is positive semi-definite and
``log det`` is concave on the PSD cone; consequently the standard greedy algorithm
attains a ``(1 - 1/e)`` approximation of the optimal value.  ``selection.greedy``
implements it with lazy evaluation, plus a swap-based local search refinement.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .observation import Observation


def logdet(M: np.ndarray) -> float:
    sign, val = np.linalg.slogdet(M)
    if sign <= 0 or not np.isfinite(val):
        return -np.inf
    return float(val)


def objective(J0: np.ndarray, mats: Sequence[np.ndarray], sel: Sequence[int]) -> float:
    M = J0.copy()
    for i in sel:
        M = M + mats[i]
    return logdet(M)


def posterior_std(J0: np.ndarray, mats: Sequence[np.ndarray],
                  sel: Sequence[int]) -> np.ndarray:
    M = J0.copy()
    for i in sel:
        M = M + mats[i]
    return np.sqrt(np.diag(np.linalg.inv(M)))


# --------------------------------------------------------------------------- #
# Greedy family
# --------------------------------------------------------------------------- #
def greedy(J0: np.ndarray, mats: Sequence[np.ndarray], budget: int,
           costs: Optional[Sequence[float]] = None,
           lazy: bool = True) -> List[int]:
    """D-optimal greedy (lazy evaluation when ``lazy``)."""
    n = len(mats)
    costs = np.ones(n) if costs is None else np.asarray(costs, dtype=float)
    M = J0.copy()
    cur = logdet(M)
    chosen: List[int] = []
    remaining = set(range(n))

    if not lazy:
        for _ in range(budget):
            best, best_gain = -1, -np.inf
            for i in remaining:
                g = logdet(M + mats[i]) - cur
                g = g / costs[i]
                if g > best_gain:
                    best, best_gain = i, g
            if best < 0 or best_gain <= 1e-12:
                break
            chosen.append(best)
            remaining.discard(best)
            M = M + mats[best]
            cur = logdet(M)
        return chosen

    # lazy greedy: cache upper bounds on the marginal gain
    heap: List[Tuple[float, int, int]] = []
    for i in range(n):
        heap.append((-(logdet(M + mats[i]) - cur) / costs[i], i, 0))
    heap.sort()
    stamp = 0
    while len(chosen) < budget and heap:
        neg, i, s = heap.pop(0)
        if s == stamp:
            chosen.append(i)
            M = M + mats[i]
            cur = logdet(M)
            stamp += 1
            continue
        gain = (logdet(M + mats[i]) - cur) / costs[i]
        if gain <= 1e-12:
            continue
        heap.append((-gain, i, stamp))
        heap.sort()
    return chosen


def stochastic_greedy(J0: np.ndarray, mats: Sequence[np.ndarray], budget: int,
                      rng: np.random.Generator, sample_frac: float = 0.2) -> List[int]:
    n = len(mats)
    M = J0.copy()
    cur = logdet(M)
    chosen: List[int] = []
    remaining = np.arange(n)
    k = max(1, int(sample_frac * n))
    for _ in range(budget):
        if len(remaining) == 0:
            break
        pool = rng.choice(remaining, size=min(k, len(remaining)), replace=False)
        gains = np.array([logdet(M + mats[i]) - cur for i in pool])
        j = int(np.argmax(gains))
        if gains[j] <= 1e-12:
            break
        i = int(pool[j])
        chosen.append(i)
        M = M + mats[i]
        cur = logdet(M)
        remaining = remaining[remaining != i]
    return chosen


def swap_refine(J0: np.ndarray, mats: Sequence[np.ndarray], sel: List[int],
                max_iter: int = 3, pool: Optional[Sequence[int]] = None) -> List[int]:
    """1-swap local search on the selected set."""
    n = len(mats)
    pool = list(range(n)) if pool is None else list(pool)
    sel = list(sel)
    cur = objective(J0, mats, sel)
    for _ in range(max_iter):
        improved = False
        for pos in range(len(sel)):
            base = objective(J0, mats, sel[:pos] + sel[pos + 1:])
            best_i, best_val = -1, cur
            for i in pool:
                if i in sel:
                    continue
                v = base + 0.0
                M = J0.copy()
                for j in sel[:pos] + sel[pos + 1:]:
                    M = M + mats[j]
                v = logdet(M + mats[i])
                if v > best_val + 1e-9:
                    best_i, best_val = i, v
            if best_i >= 0:
                sel[pos] = best_i
                cur = best_val
                improved = True
        if not improved:
            break
    return sel


# --------------------------------------------------------------------------- #
# Cost-aware design (knapsack budget)
# --------------------------------------------------------------------------- #
def greedy_density(J0: np.ndarray, mats: Sequence[np.ndarray],
                   costs: Sequence[float], budget_cost: float,
                   eps_gain: float = 1e-12) -> List[int]:
    """Density rule: repeatedly add the observation with the largest
    marginal gain per unit cost while the cumulative cost stays within budget."""
    n = len(mats)
    costs = np.asarray(costs, dtype=float)
    M = J0.copy()
    cur = logdet(M)
    chosen: List[int] = []
    spent = 0.0
    remaining = set(range(n))
    while remaining:
        best, best_ratio, best_gain = -1, -np.inf, 0.0
        for i in remaining:
            if spent + costs[i] > budget_cost + 1e-12:
                continue
            g = logdet(M + mats[i]) - cur
            ratio = g / costs[i]
            if ratio > best_ratio:
                best, best_ratio, best_gain = i, ratio, g
        if best < 0 or best_gain <= eps_gain:
            break
        chosen.append(best)
        remaining.discard(best)
        spent += costs[best]
        M = M + mats[best]
        cur = logdet(M)
    return chosen


def cardinality_feasible(J0: np.ndarray, mats: Sequence[np.ndarray],
                         costs: Sequence[float], budget_cost: float) -> List[int]:
    """Unit-cost greedy order, truncated to the items that still fit the cost budget."""
    order = greedy(J0, mats, len(mats), costs=None, lazy=False)
    chosen: List[int] = []
    spent = 0.0
    for i in order:
        c = costs[i]
        if spent + c <= budget_cost + 1e-12:
            chosen.append(i)
            spent += c
    return chosen


def _project_knapsack(y: np.ndarray, costs: np.ndarray,
                      budget_cost: float) -> np.ndarray:
    """Euclidean projection onto {0 <= x <= 1, costs @ x <= budget_cost}."""
    if float(costs @ y) <= budget_cost:
        return np.clip(y, 0.0, 1.0)

    def x_of(lam: float) -> np.ndarray:
        return np.clip(y - lam * costs, 0.0, 1.0)

    lo, hi = 0.0, float(np.max(np.abs(y - np.clip(y, 0, 1)) / np.maximum(costs, 1e-12)))
    hi = max(hi, 1.0)
    while float(costs @ x_of(hi)) > budget_cost:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(costs @ x_of(mid)) > budget_cost:
            lo = mid
        else:
            hi = mid
    return x_of(hi)


def fractional_bound(J0: np.ndarray, mats: Sequence[np.ndarray],
                     costs: Sequence[float], budget_cost: float,
                     max_iter: int = 2000, tol: float = 1e-9) -> float:
    """Concave (fractional) relaxation of the knapsack D-optimal design.

    Maximises log det(J0 + sum_i x_i A_i) over 0 <= x <= 1, costs @ x <= W.
    The feasible polytope contains every integral design, so the optimum is an
    upper bound on the best attainable gain.  Solved by projected gradient ascent
    with backtracking (the objective is concave with analytic gradient
    tr(M^{-1} A_i)).
    """
    n = len(mats)
    costs = np.asarray(costs, dtype=float)
    A = np.asarray(mats)
    f0 = logdet(J0)
    x = np.zeros(n)
    f = f0

    def eval_fg(z: np.ndarray):
        M = J0 + np.tensordot(z, A, axes=(0, 0))
        val = logdet(M)
        Minv = np.linalg.inv(M)
        g = np.einsum("ij,kji->k", Minv, A)
        return val, g

    step = 1.0
    for _ in range(max_iter):
        val, g = eval_fg(x)
        # backtracking along the projected gradient direction
        while True:
            y = _project_knapsack(x + step * g, costs, budget_cost)
            d = y - x
            if float(np.max(np.abs(d))) < 1e-12:
                break
            new_val, _ = eval_fg(y)
            if new_val >= val - 1e-14:
                break
            step *= 0.5
            if step < 1e-12:
                break
        if float(np.max(np.abs(d))) < 1e-12 or new_val - val < tol:
            f = max(f, new_val)
            break
        x, f = y, new_val
        step = min(step * 1.5, 1e6)
    return float(max(f, f0) - f0)


# --------------------------------------------------------------------------- #
# Topology-driven baselines
# --------------------------------------------------------------------------- #
def _struct_index_by_node(cands: Sequence[Observation]) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for i, o in enumerate(cands):
        if o.modality == "struct":
            out.setdefault(o.target[0], []).append(i)
    return out


def select_by_node_rank(cands: Sequence[Observation], node_rank: Sequence[int],
                        budget: int) -> List[int]:
    """Pick, node by node in the given order, one structural observation each."""
    by_node = _struct_index_by_node(cands)
    sel: List[int] = []
    for v in node_rank:
        if len(sel) >= budget:
            break
        for i in by_node.get(int(v), []):
            sel.append(i)
            break
    # top up with physical observations if the budget is not exhausted
    if len(sel) < budget:
        for i, o in enumerate(cands):
            if len(sel) >= budget:
                break
            if i not in sel:
                sel.append(i)
    return sel[:budget]


def random_select(n: int, budget: int, rng: np.random.Generator) -> List[int]:
    return list(rng.choice(n, size=min(budget, n), replace=False))


def stratified_select(cands: Sequence[Observation], n_nodes: int, budget: int,
                      rng: np.random.Generator) -> List[int]:
    """Round-robin over routers, then over destinations: a measurement-plan heuristic."""
    by_node = _struct_index_by_node(cands)
    order = list(rng.permutation(list(by_node.keys())))
    sel: List[int] = []
    depth = 0
    while len(sel) < budget:
        added = False
        for v in order:
            lst = by_node[v]
            if depth < len(lst):
                sel.append(lst[depth])
                added = True
                if len(sel) >= budget:
                    break
        if not added:
            break
        depth += 1
    return sel[:budget]
