"""Experiment suite for the multimodal observability paper.

E1  Cramer-Rao tightness: empirical variance of the MLE vs the CRLB, over budgets.
E2  Observation-set design: D-optimal submodular greedy vs seven baselines.
E3  Modality ablation: marginal information of each modality and its coverage.
E4  Robustness: plain MLE vs consistency-filtered robust MLE under gross errors.
E5  Scalability: information-matrix construction and selection cost vs network size.

All experiments are driven by a single seed list so that every number in the paper
can be regenerated with ``python scripts/run_experiments.py``.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from . import selection as S
from .estimation import Dataset, mle, robust_mle
from .integrity import detect_cycles, detection_stats
from .observation import Channel, ObsConfig, Observation
from .protocol import FAMILIES, MetricFamily
from .topology import Topology, synthesize_features

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_instance(topo: Topology, family: MetricFamily, seed: int,
                  cfg: ObsConfig | None = None):
    rng = np.random.default_rng(seed)
    topo = Topology(topo.name, topo.graph, synthesize_features(topo, rng), dict(topo.meta))
    ch = Channel(topo, family, cfg or ObsConfig(seed=seed))
    theta = family.sample_theta(rng)
    ch.set_theta(theta)
    return topo, ch, theta, rng


def dest_set(rng, n: int, k: int) -> np.ndarray:
    return np.sort(rng.choice(n, size=min(k, n), replace=False))


def greedy_aopt(J0, mats, budget):
    """A-optimal greedy: minimise the trace of the posterior covariance."""
    M = J0.copy()
    chosen, remaining = [], set(range(len(mats)))
    cur = np.trace(np.linalg.inv(M))
    for _ in range(budget):
        best, best_v = -1, np.inf
        for i in remaining:
            v = np.trace(np.linalg.inv(M + mats[i]))
            if v < best_v:
                best, best_v = i, v
        if best < 0 or best_v > cur - 1e-12:
            break
        chosen.append(best)
        remaining.discard(best)
        M = M + mats[best]
        cur = best_v
    return chosen


def err_stats(thetas: List[np.ndarray], theta: np.ndarray,
              family: MetricFamily) -> Dict[str, float]:
    A = np.array([family.unpack(t) for t in thetas])
    t = family.unpack(theta)
    var = float(np.mean(np.var(A, axis=0)))
    bias = float(np.mean(np.abs(A.mean(axis=0) - t)))
    mse = float(np.mean((A - t) ** 2))
    return {"var": var, "bias": bias, "mse": mse}


# --------------------------------------------------------------------------- #
# E1: Cramer-Rao tightness
# --------------------------------------------------------------------------- #
def e1_crlb(tops: Sequence[Topology], families: Sequence[MetricFamily],
            budgets=(20, 40, 80, 160), reps: int = 20, n_dest: int = 15,
            seed0: int = 0, n_starts: int = 3,
            modality_sets=(("struct",), ("struct", "phys", "sem"))) -> pd.DataFrame:
    rows = []
    for ti, base in enumerate(tops):
        for fi, family in enumerate(families):
            seed = seed0 + 1000 * ti + 17 * fi
            topo, ch, theta, rng = make_instance(base, family, seed)
            dests = dest_set(rng, topo.num_nodes, n_dest)
            for mods in modality_sets:
                ch.set_theta(theta)            # restore the generating model
                cands = ch.candidates(dests, modalities=mods,
                                      max_struct_nodes=45, rng=rng)
                mats = [o.info for o in cands]
                J0 = np.eye(family.free_dim) * 0.25
                for B in budgets:
                    sel = S.greedy(J0, mats, B)
                    if not sel:
                        continue
                    J_data = sum(mats[i] for i in sel)
                    crlb = np.linalg.inv(J0 + J_data)      # Bayesian (posterior) bound
                    try:
                        ev = np.linalg.eigvalsh(J_data)
                        crlb_data = (np.linalg.inv(J_data) if ev.min() > 1e-8
                                     else np.linalg.pinv(J_data))
                        crlb_var_data = float(np.mean(np.diag(crlb_data)))
                    except np.linalg.LinAlgError:
                        crlb_var_data = float("inf")
                    crlb_var = float(np.mean(np.diag(crlb)))
                    obs = [cands[i] for i in sel]
                    gen_state = ch.state          # frozen: mle() rewrites ch.state
                    hats, t0 = [], time.time()
                    for r in range(reps):
                        rr = np.random.default_rng(9000 + 31 * r + B)
                        vals = np.array([ch.sample(o, rr, gen_state) for o in obs])
                        hats.append(mle(ch, family, Dataset(obs, vals),
                                        init=np.ones(family.dim), maxiter=300,
                                        n_starts=n_starts, rng=rr))
                    st = err_stats(hats, theta, family)
                    rows.append(dict(topology=topo.name, family=family.name,
                                     modalities="+".join(mods), budget=B,
                                     n_nodes=topo.num_nodes, n_obs=len(sel),
                                     crlb_var=crlb_var, crlb_var_data=crlb_var_data,
                                     emp_var=st["var"], bias=st["bias"],
                                     emp_mse=st["mse"],
                                     ratio=st["var"] / max(crlb_var_data, 1e-12),
                                     fit_time_s=(time.time() - t0) / reps))
                print(f"[E1] {topo.name:18s} {family.name:18s} {'+'.join(mods)}  done",
                      flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E2: observation-set design
# --------------------------------------------------------------------------- #
def e2_selection(tops: Sequence[Topology], families: Sequence[MetricFamily],
                 budgets=(5, 10, 20, 40, 60), n_dest: int = 15,
                 seed0: int = 0) -> pd.DataFrame:
    rows = []
    for ti, base in enumerate(tops):
        for fi, family in enumerate(families):
            seed = seed0 + 500 * ti + 13 * fi
            topo, ch, theta, rng = make_instance(base, family, seed)
            dests = dest_set(rng, topo.num_nodes, n_dest)
            cands = ch.candidates(dests, max_struct_nodes=50, rng=rng)
            mats = [o.info for o in cands]
            J0 = np.eye(family.free_dim) * 0.25
            f_empty = S.logdet(J0)
            n = topo.num_nodes
            deg_rank = np.argsort([-topo.graph.degree(v) for v in range(n)])
            bet = np.asarray(list(nx.betweenness_centrality(topo.graph).values()))
            bet_rank = np.argsort(-bet)
            for B in budgets:
                vals: Dict[str, List[int]] = {}
                vals["Ours (submodular)"] = S.greedy(J0, mats, B)
                vals["Greedy + swap"] = S.swap_refine(J0, mats,
                                                      S.greedy(J0, mats, B), max_iter=2)
                vals["Stochastic greedy"] = S.stochastic_greedy(J0, mats, B, rng)
                vals["A-optimal greedy"] = greedy_aopt(J0, mats, B)
                vals["Random"] = S.random_select(len(cands), B, rng)
                vals["Degree"] = S.select_by_node_rank(cands, deg_rank, B)
                vals["Betweenness"] = S.select_by_node_rank(cands, bet_rank, B)
                vals["Stratified"] = S.stratified_select(cands, n, B, rng)
                base_gain = S.objective(J0, mats, vals["Ours (submodular)"]) - f_empty
                for name, sel in vals.items():
                    gain = S.objective(J0, mats, sel) - f_empty
                    rows.append(dict(topology=topo.name, family=family.name, budget=B,
                                     method=name, gain=gain,
                                     ratio_to_greedy=gain / max(base_gain, 1e-12),
                                     n_phys=sum(1 for i in sel if cands[i].modality == "phys"),
                                     n_sem=sum(1 for i in sel if cands[i].modality == "sem"),
                                     n_struct=sum(1 for i in sel if cands[i].modality == "struct")))
            print(f"[E2] {topo.name:18s} {family.name:22s} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E3: modality ablation and information decomposition
# --------------------------------------------------------------------------- #
def e3_modality(tops: Sequence[Topology], families: Sequence[MetricFamily],
                budgets=(5, 10, 20, 40), n_dest: int = 15,
                seed0: int = 0) -> pd.DataFrame:
    """Long-format modality ablation.

    The information gain is reported as a function of the budget because it
    *saturates*: ``theta`` lives in a ``d``-dimensional space, so once ``J`` is well
    conditioned extra observations of the same link add nothing.  Comparing subsets
    at a single budget therefore hides the effect that matters -- how fast a subset
    reaches the saturation plateau, and what the plateau is worth.
    """
    rows = []
    subsets = {
        "S": ("struct",),
        "P": ("phys",),
        "M": ("sem",),
        "S+P": ("struct", "phys"),
        "S+M": ("struct", "sem"),
        "P+M": ("phys", "sem"),
        "S+P+M": ("struct", "phys", "sem"),
    }
    for ti, base in enumerate(tops):
        for fi, family in enumerate(families):
            seed = seed0 + 300 * ti + 11 * fi
            topo, ch, theta, rng = make_instance(base, family, seed)
            dests = dest_set(rng, topo.num_nodes, n_dest)
            J0 = np.eye(family.free_dim) * 0.25
            for label, mods in subsets.items():
                cands = ch.candidates(dests, modalities=mods,
                                      max_struct_nodes=50, rng=rng)
                mats = [o.info for o in cands]
                pick = S.greedy(J0, mats, max(budgets))
                for B in budgets:
                    sel = pick[:B]
                    rows.append(dict(
                        topology=topo.name, family=family.name,
                        n_nodes=topo.num_nodes, budget=B, subset=label,
                        n_cand=len(cands), n_obs=len(sel),
                        gain=(S.objective(J0, mats, sel) - S.logdet(J0))
                        if sel else 0.0))
            print(f"[E3] {topo.name:18s} {family.name:22s} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E4: robustness to gross reporting errors
# --------------------------------------------------------------------------- #
def e4_robust(tops: Sequence[Topology], family: MetricFamily,
              rates=(0.0, 0.05, 0.10, 0.20, 0.30), budget: int = 60,
              n_dest: int = 15, reps: int = 10, seed0: int = 0,
              p_flag: float = 0.02) -> pd.DataFrame:
    """Gross reporting errors: a fraction ``rate`` of structural observations is
    replaced by the *least* preferred next hop -- the failure mode of a stale RIB or
    of a policy that steers traffic onto a backup neighbour.

    The generating law is set to pure Gibbs (``eps = 0``) for this experiment.  That
    is essential: with a uniform floor ``eps`` present, every outcome -- genuine or
    grossly wrong -- carries probability at least ``eps/deg``, so contamination is
    unidentifiable *at the level of a single datum* and no detector can work.  With
    the floor removed a gross error has probability ``p_min`` while a genuine draw has
    probability of order one, which is exactly what the mixture weights exploit.

    Both bias and MSE are reported: gross errors act primarily on the bias, and the
    variance is set by the design, so the MSE alone hides the mechanism.
    """
    rows = []
    for ti, base in enumerate(tops):
        seed = seed0 + 700 * ti
        topo, ch, theta, rng = make_instance(base, family, seed)
        dests = dest_set(rng, topo.num_nodes, n_dest)
        cands = ch.candidates(dests, max_struct_nodes=50, rng=rng)
        mats = [o.info for o in cands]
        J0 = np.eye(family.free_dim) * 0.25
        sel = S.greedy(J0, mats, budget)
        obs = [cands[i] for i in sel]
        struct_idx = [j for j, o in enumerate(obs) if o.modality == "struct"]
        base_eps = ch.cfg.eps
        ch.cfg.eps = 0.0                      # pure Gibbs generating law
        gen_state = ch.state                  # frozen: the estimators rewrite ch.state
        for rate in rates:
            bn, br, mn, mr, det, rhat = [], [], [], [], [], []
            for r in range(reps):
                rr = np.random.default_rng(4000 + 37 * r + int(rate * 1000))
                vals = [ch.sample(o, rr, gen_state) for o in obs]
                corrupted = set()
                for j in struct_idx:
                    if rr.random() < rate:
                        v, d = obs[j].target
                        p, _, _ = ch.struct_probs(v, d, gen_state)
                        vals[j] = float(np.argmin(p))     # least likely next hop
                        corrupted.add((v, d))
                ds = Dataset(obs, np.asarray(vals, dtype=float))
                th_n = mle(ch, family, ds, init=np.ones(family.dim),
                           n_starts=2, rng=rr)
                th_r, rho = robust_mle(ch, family, ds, init=np.ones(family.dim),
                                       n_starts=2, rng=rr)
                dn = family.unpack(th_n) - family.unpack(theta)
                dr = family.unpack(th_r) - family.unpack(theta)
                bn.append(float(np.mean(np.abs(dn))))
                br.append(float(np.mean(np.abs(dr))))
                mn.append(float(np.mean(dn ** 2)))
                mr.append(float(np.mean(dr ** 2)))
                # residual detector: flag structural data whose fitted probability
                # falls below the trimmed-likelihood floor
                st = ch.set_theta(th_r)
                flags = set()
                for j in struct_idx:
                    v, d = obs[j].target
                    _, p_t, _ = ch.struct_probs(v, d, st)
                    if p_t[int(vals[j])] < p_flag:
                        flags.add((v, d))
                det.append(detection_stats(flags, corrupted))
                rhat.append(rho)
            rows.append(dict(topology=topo.name, rate=rate, n_struct=len(struct_idx),
                             bias_naive=float(np.mean(bn)),
                             bias_rob=float(np.mean(br)),
                             mse_naive=float(np.mean(mn)),
                             mse_rob=float(np.mean(mr)),
                             precision=float(np.mean([d["precision"] for d in det])),
                             recall=float(np.mean([d["recall"] for d in det])),
                             f1=float(np.mean([d["f1"] for d in det])),
                             rho_hat=float(np.mean(rhat))))
        ch.cfg.eps = base_eps
        print(f"[E4] {topo.name:18s} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E6: estimation-optimal vs discrimination-optimal design
# --------------------------------------------------------------------------- #
def e6_discrimination(tops: Sequence[Topology], fam_a: MetricFamily,
                      fam_b: MetricFamily, budget: int = 40, n_dest: int = 15,
                      seed0: int = 0) -> pd.DataFrame:
    """Compare a D-optimal plan (built for estimating ``theta``) with a plan built to
    tell two protocol families apart.

    The two objectives share the same catalogue and the same greedy machinery but
    reward different observations: estimation rewards large *gradients* of the
    response, discrimination rewards large *separations* between the two models.  For
    each plan we report both currencies, which makes the trade-off explicit.
    """
    rows = []
    for ti, base in enumerate(tops):
        seed = seed0 + 900 * ti
        topo, ch, theta_a, rng = make_instance(base, fam_a, seed)
        ch_b = Channel(topo, fam_b, ObsConfig(seed=seed))
        theta_b = np.ones(fam_b.dim)              # nominal weights of the rival family
        ch.set_theta(theta_a)
        ch_b.set_theta(theta_b)
        dests = dest_set(rng, topo.num_nodes, n_dest)
        cands = ch.candidates(dests, max_struct_nodes=50, rng=rng)
        mats = [o.info for o in cands]
        J0 = np.eye(fam_a.free_dim) * 0.25
        kl = np.array([max(ch.expected_kl(o, ch_b), 0.0) for o in cands])
        B = min(budget, len(cands))
        s_d = S.greedy(J0, mats, B)                       # estimation-optimal
        s_k = list(np.argsort(-kl)[:B])                   # discrimination-optimal
        f0 = S.logdet(J0)
        rows.append(dict(
            topology=topo.name, pair=f"{fam_a.name}>{fam_b.name}", budget=B,
            delta_design=float(S.objective(J0, mats, s_d) - f0),
            delta_disc=float(S.objective(J0, mats, s_k) - f0),
            kl_design=float(kl[s_d].sum()), kl_disc=float(kl[s_k].sum()),
            overlap=len(set(s_d) & set(s_k)) / max(1, B),
            n_cand=len(cands)))
        print(f"[E6] {topo.name:18s} {fam_a.name:>18s} vs {fam_b.name:18s} done",
              flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E7: redundancy control -- over-determination buys robustness
# --------------------------------------------------------------------------- #
def e7_redundancy(tops: Sequence[Topology], family: MetricFamily,
                  struct_counts=(12, 39), rates=(0.0, 0.10, 0.20, 0.30),
                  n_dest: int = 15, reps: int = 10, seed0: int = 0) -> pd.DataFrame:
    """Controlled test of the redundancy-to-robustness chain.

    Both plans share the same continuous anchor -- the physical and semantic
    observations chosen by the multimodal D-optimal plan at ``B = 60`` -- and the
    same catalogue, destination set and parameter draw as the corresponding E4
    instance.  They differ only in the number of structural observations, which
    are prefixes of one and the same structural-only D-optimal ordering: 12
    observations (4x over-determination of the three free parameters) against 39
    (13x).  Contamination acts only on structural reports, so any difference in how
    bias and MSE grow with the rate is attributable to redundancy alone.
    """
    rows = []
    for ti, base in enumerate(tops):
        seed = seed0 + 700 * ti
        topo, ch, theta, rng = make_instance(base, family, seed)
        dests = dest_set(rng, topo.num_nodes, n_dest)
        cands = ch.candidates(dests, max_struct_nodes=50, rng=rng)
        mats = [o.info for o in cands]
        J0 = np.eye(family.free_dim) * 0.25
        full = S.greedy(J0, mats, 60)
        anchors = [i for i in full if cands[i].modality != "struct"]
        s_idx = [i for i, o in enumerate(cands) if o.modality == "struct"]
        s_mats = [mats[i] for i in s_idx]
        s_order = [s_idx[j] for j in S.greedy(J0, s_mats, max(struct_counts))]
        ch.cfg.eps = 0.0                      # pure Gibbs generating law
        gen_state = ch.state
        for n_s in struct_counts:
            sel = s_order[:min(n_s, len(s_order))] + anchors
            obs = [cands[i] for i in sel]
            J_data = sum(mats[i] for i in sel)
            ev = np.linalg.eigvalsh(J_data)
            crlb_var = (float(np.mean(np.diag(np.linalg.inv(J_data))))
                        if ev.min() > 1e-8 else float("inf"))
            struct_pos = [j for j, i in enumerate(sel) if cands[i].modality == "struct"]
            for rate in rates:
                bs, ms = [], []
                for r in range(reps):
                    # common random numbers across rates: the same draws are
                    # used for every rate, so contamination is coupled and the
                    # comparison across rates is paired.
                    rr = np.random.default_rng(4100 + 41 * r + 7 * n_s)
                    vals = [ch.sample(o, rr, gen_state) for o in obs]
                    for j in struct_pos:
                        if rr.random() < rate:
                            v, d = obs[j].target
                            p, _, _ = ch.struct_probs(v, d, gen_state)
                            vals[j] = float(np.argmin(p))
                    ds = Dataset(obs, np.asarray(vals, dtype=float))
                    th = mle(ch, family, ds, init=np.ones(family.dim),
                             n_starts=2, rng=rr)
                    e = family.unpack(th) - family.unpack(theta)
                    bs.append(float(np.mean(np.abs(e))))
                    ms.append(float(np.mean(e ** 2)))
                rows.append(dict(topology=topo.name, n_struct=len(struct_pos),
                                 n_total=len(sel),
                                 overdet=len(struct_pos) / family.free_dim,
                                 rate=rate, bias=float(np.mean(bs)),
                                 mse=float(np.mean(ms)),
                                 crlb_var=crlb_var))
        print(f"[E7] {topo.name:18s} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E8: cost-aware design with heterogeneous observation costs
# --------------------------------------------------------------------------- #
def e8_cost_aware(tops: Sequence[Topology], families: Sequence[MetricFamily],
                  budgets=(40, 80, 160), cost_triple=(10.0, 1.0, 2.0),
                  n_dest: int = 15, seed0: int = 0) -> pd.DataFrame:
    """Density rule vs cardinality greedy under per-modality costs.

    Cost of a physical telemetry subscription : structural query : semantic log
    pull = 10 : 1 : 2 (set by ``cost_triple``).  For every cost budget we record
    the achieved information gain, the true cost actually consumed, and the gain
    per unit cost of four designs: the density (gain/cost) greedy, the unit-cost
    cardinality greedy run with the same item count as the budget, the same greedy
    order truncated to what fits the cost budget, and the concave fractional
    relaxation which bounds every integral design from above.
    """
    rows = []
    c_phys, c_struct, c_sem = cost_triple
    for ti, base in enumerate(tops):
        for fi, family in enumerate(families):
            seed = seed0 + 500 * ti + 13 * fi
            topo, ch, theta, rng = make_instance(base, family, seed)
            dests = dest_set(rng, topo.num_nodes, n_dest)
            cands = ch.candidates(dests, max_struct_nodes=50, rng=rng)
            mats = [o.info for o in cands]
            costs = np.array([c_phys if o.modality == "phys" else
                              c_sem if o.modality == "sem" else c_struct
                              for o in cands], dtype=float)
            J0 = np.eye(family.free_dim) * 0.25
            f0 = S.logdet(J0)
            for W in budgets:
                sel_d = S.greedy_density(J0, mats, costs, W)
                sel_c = S.greedy(J0, mats, W)
                sel_f = S.cardinality_feasible(J0, mats, costs, W)
                bound = S.fractional_bound(J0, mats, costs, W)
                for name, sel in (("density", sel_d),
                                  ("cardinality", sel_c),
                                  ("cardinality-feasible", sel_f)):
                    gain = S.objective(J0, mats, sel) - f0
                    cost = float(sum(costs[i] for i in sel))
                    rows.append(dict(
                        topology=topo.name, family=family.name, budget=W,
                        method=name, n_sel=len(sel), cost=cost, gain=gain,
                        gain_per_cost=gain / max(cost, 1e-12),
                        frac_bound=bound,
                        ratio_bound=gain / max(bound, 1e-12),
                        n_phys=sum(1 for i in sel if cands[i].modality == "phys"),
                        n_sem=sum(1 for i in sel if cands[i].modality == "sem"),
                        n_struct=sum(1 for i in sel if cands[i].modality == "struct")))
            print(f"[E8] {topo.name:18s} {family.name:22s} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# E5: scalability
# --------------------------------------------------------------------------- #
def e5_scalability(tops: Sequence[Topology], family: MetricFamily,
                   n_dest: int = 15, budget: int = 60, seed0: int = 0) -> pd.DataFrame:
    rows = []
    ordered = sorted(tops, key=lambda t: t.num_nodes)
    for ti, base in enumerate(ordered):
        seed = seed0 + 100 * ti
        topo, ch, theta, rng = make_instance(base, family, seed)
        dests = dest_set(rng, topo.num_nodes, n_dest)
        t0 = time.time()
        cands = ch.candidates(dests, max_struct_nodes=120, rng=rng)
        t_fim = time.time() - t0
        mats = [o.info for o in cands]
        J0 = np.eye(family.free_dim) * 0.25
        t0 = time.time()
        sel = S.greedy(J0, mats, min(budget, len(cands)))
        t_sel = time.time() - t0
        rows.append(dict(topology=topo.name, n_nodes=topo.num_nodes,
                         n_edges=topo.num_edges, n_candidates=len(cands),
                         t_fim=t_fim, t_select=t_sel,
                         gain=S.objective(J0, mats, sel) - S.logdet(J0)))
        print(f"[E5] {topo.name:18s} n={topo.num_nodes:4d} "
              f"fim={t_fim:.2f}s sel={t_sel:.2f}s", flush=True)
    return pd.DataFrame(rows)
