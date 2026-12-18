"""Multimodal observation model and Fisher-information machinery.

Three observation modalities are available on a limited-observation network.  All
three are noisy views of the same latent *metric field* ``m = f_theta(x)`` but they
differ in resolution, coverage and cost -- which is what makes observation design
non-trivial:

* ``struct`` (structural / logical): the next hop actually installed by router *v*
  for destination *d*.  It aggregates every link metric along the candidate paths,
  so it carries rich but indirect information at a coarse, discrete resolution.  It
  is modelled through a Gibbs (soft-max) likelihood whose temperature absorbs
  unmodelled tie-breaking, ECMP spraying and measurement error.
* ``phys`` (physical): a direct, noisy measurement of the metric of one instrumented
  link (e.g. one-way-delay telemetry).  High resolution, low coverage.
* ``sem`` (semantic): a threshold-crossing event reported in the device log -- a
  noisy binary indicator of ``m_e > kappa`` (e.g. "link cost exceeded the
  maintenance threshold").  Low resolution, high coverage, low cost.  ``kappa`` is a
  device-configured constant and is therefore treated as known.

Noise scales are calibrated once from the *nominal* protocol instance (all metric
weights equal to one) and then held fixed, so that the Fisher information depends on
``theta`` only through the mean response -- the standard "known noise model"
assumption of Cramer-Rao analysis.

Because the three modalities are conditionally independent given ``theta``, the
Fisher information of a set of observations is the sum of per-observation Fisher
matrices -- the property the observation-set design in :mod:`selection` exploits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import MetricFamily, RoutingState, compute_routing
from .topology import Topology

LOG2PI = math.log(2 * math.pi)


@dataclass
class ObsConfig:
    tau_rel: float = 0.30        # Gibbs temperature, relative to the mean metric
    eps: float = 0.05            # probability of a mis-reported next hop
    sigma_rel: float = 0.60      # std of the physical measurement, relative to std(m)
    kappa_quantile: float = 0.50  # semantic threshold, quantile of the nominal metric
    sem_slope_rel: float = 1.00  # logistic slope, relative to std(m)
    sem_flip: float = 0.05       # log-report error probability
    avail_phys: float = 0.25     # fraction of links carrying physical telemetry
    avail_sem: float = 0.40      # fraction of routers emitting semantic logs
    seed: int = 0


@dataclass
class Observation:
    modality: str
    target: Tuple[int, int]
    info: np.ndarray                 # (free_dim, free_dim) Fisher matrix
    cost: float = 1.0

    @property
    def key(self) -> Tuple[str, Tuple[int, int]]:
        return (self.modality, self.target)

    @property
    def label(self) -> str:
        return f"{self.modality}:{self.target[0]}-{self.target[1]}"


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Channel:
    """Generative model of the three observation channels for one protocol instance."""

    def __init__(self, topo: Topology, family: MetricFamily, cfg: ObsConfig):
        self.topo = topo
        self.family = family
        self.cfg = cfg
        self.edge_pos: Dict[Tuple[int, int], int] = {
            tuple(sorted(e)): k for k, e in enumerate(topo.features.edges)}
        self.nbrs: Dict[int, List[int]] = {
            v: sorted(topo.graph.neighbors(v)) for v in topo.graph.nodes()}
        self.state: Optional[RoutingState] = None
        self._calibrate()
        self._apply_availability()

    # -- calibration -------------------------------------------------------- #
    def _calibrate(self) -> None:
        X = self.topo.features.X
        m0 = self.family.value(X, np.ones(self.family.dim))
        scale = float(np.mean(np.abs(m0))) + 1e-12
        spread = float(np.std(m0)) + 1e-12
        self.tau = self.cfg.tau_rel * scale
        self.sigma = self.cfg.sigma_rel * spread
        self.kappa = float(np.quantile(m0, self.cfg.kappa_quantile))
        self.slope = self.cfg.sem_slope_rel * spread

    def _apply_availability(self) -> None:
        """Limited observation: only a fraction of links / routers is instrumented."""
        rs = np.random.default_rng(self.cfg.seed)
        m = len(self.topo.features.edges)
        n = self.topo.num_nodes
        n_phys = max(1, int(round(self.cfg.avail_phys * m)))
        n_sem = max(1, int(round(self.cfg.avail_sem * n)))
        self.phys_links = np.sort(rs.choice(m, size=min(n_phys, m), replace=False))
        self.sem_nodes = np.sort(rs.choice(n, size=min(n_sem, n), replace=False))

    # -- state ------------------------------------------------------------- #
    def set_theta(self, theta: np.ndarray) -> RoutingState:
        st = compute_routing(self.topo, self.family, theta)
        self.state = st
        return st

    # -- channel distributions ---------------------------------------------- #
    def struct_probs(self, v: int, d: int, state: Optional[RoutingState] = None):
        st = state or self.state
        nbrs = self.nbrs[v]
        C, G = [], []
        for u in nbrs:
            k = self.edge_pos[tuple(sorted((v, u)))]
            C.append(st.metric[k] + st.dist[u, d])
            G.append(st.metric_grad[k] + st.dist_grad[u, d])
        C = np.asarray(C)
        G = np.asarray(G)
        p = softmax(-C / self.tau)
        p_t = (1 - self.cfg.eps) * p + self.cfg.eps / len(nbrs)
        return p, p_t, G

    def sem_prob(self, k: int, state: Optional[RoutingState] = None) -> float:
        """Probability that the log reports a threshold-crossing event on link k."""
        st = state or self.state
        z = (st.metric[k] - self.kappa) / self.slope
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        return float((1 - self.cfg.sem_flip) * s + self.cfg.sem_flip * (1 - s))

    # -- Fisher information ------------------------------------------------- #
    def fisher(self, modality: str, target: Tuple[int, int],
               state: Optional[RoutingState] = None) -> np.ndarray:
        st = state or self.state
        cfg = self.cfg
        if modality == "struct":
            v, d = target
            p, p_t, G = self.struct_probs(v, d, st)
            gbar = p @ G
            dp = (1 - cfg.eps) * p[:, None] * (-(G - gbar) / self.tau)
            return dp.T @ (dp / p_t[:, None])
        if modality == "phys":
            k = self.edge_pos[tuple(sorted(target))]
            g = st.metric_grad[k]
            return np.outer(g, g) / (self.sigma ** 2)
        if modality == "sem":
            k = self.edge_pos[tuple(sorted(target))]
            z = (st.metric[k] - self.kappa) / self.slope
            s = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
            p = (1 - cfg.sem_flip) * s + cfg.sem_flip * (1 - s)
            dp = (1 - 2 * cfg.sem_flip) * s * (1 - s) * st.metric_grad[k] / self.slope
            return np.outer(dp, dp) / max(p * (1 - p), 1e-12)
        raise ValueError(modality)

    # -- candidate enumeration ---------------------------------------------- #
    def candidates(self, destinations: Sequence[int],
                   modalities: Sequence[str] = ("struct", "phys", "sem"),
                   max_struct_nodes: Optional[int] = None,
                   rng: Optional[np.random.Generator] = None) -> List[Observation]:
        st = self.state
        n = self.topo.num_nodes
        out: List[Observation] = []
        if "struct" in modalities:
            nodes = np.arange(n)
            if max_struct_nodes is not None and n > max_struct_nodes:
                nodes = np.sort(rng.choice(n, size=max_struct_nodes, replace=False))
            for v in nodes:
                if len(self.nbrs[v]) < 2:
                    continue
                for d in destinations:
                    d = int(d)
                    if d == v:
                        continue
                    A = self.fisher("struct", (int(v), d), st)
                    out.append(Observation("struct", (int(v), d), A))
        if "phys" in modalities:
            for k in self.phys_links:
                e = self.topo.features.edges[k]
                A = self.fisher("phys", (int(e[0]), int(e[1])), st)
                out.append(Observation("phys", (int(e[0]), int(e[1])), A))
        if "sem" in modalities:
            sem_edges = sorted({tuple(sorted((int(v), int(u))))
                                for v in self.sem_nodes for u in self.nbrs[int(v)]})
            for e in sem_edges:
                A = self.fisher("sem", (e[0], e[1]), st)
                out.append(Observation("sem", (e[0], e[1]), A))
        return out

    # -- sampling and likelihood -------------------------------------------- #
    def sample(self, obs: Observation, rng: np.random.Generator,
               state: Optional[RoutingState] = None) -> float:
        st = state or self.state
        cfg = self.cfg
        if obs.modality == "struct":
            v, d = obs.target
            p, _, _ = self.struct_probs(v, d, st)
            if rng.random() < cfg.eps:
                return float(rng.integers(0, len(self.nbrs[v])))
            return float(rng.choice(len(self.nbrs[v]), p=p))
        if obs.modality == "phys":
            k = self.edge_pos[tuple(sorted(obs.target))]
            return float(st.metric[k] + rng.normal(0, self.sigma))
        if obs.modality == "sem":
            p = self.sem_prob(self.edge_pos[tuple(sorted(obs.target))], st)
            return float(rng.random() < p)
        raise ValueError(obs.modality)

    def loglik(self, obs: Observation, value: float,
               state: Optional[RoutingState] = None) -> float:
        st = state or self.state
        if obs.modality == "struct":
            _, p_t, _ = self.struct_probs(obs.target[0], obs.target[1], st)
            return float(np.log(max(p_t[int(value)], 1e-12)))
        if obs.modality == "phys":
            k = self.edge_pos[tuple(sorted(obs.target))]
            r = (value - st.metric[k]) / self.sigma
            return float(-0.5 * r * r - LOG2PI / 2 - math.log(self.sigma))
        if obs.modality == "sem":
            p = self.sem_prob(self.edge_pos[tuple(sorted(obs.target))], st)
            p = min(max(p, 1e-12), 1 - 1e-12)
            return float(math.log(p) if value > 0.5 else math.log(1 - p))
        raise ValueError(obs.modality)

    # -- model discrimination ------------------------------------------------ #
    def expected_kl(self, obs: Observation, other: "Channel") -> float:
        """E[ log p(y|self) - log p(y|other) ] under this channel."""
        if obs.modality == "struct":
            v, d = obs.target
            _, pt1, _ = self.struct_probs(v, d)
            _, pt2, _ = other.struct_probs(v, d)
            if len(pt1) != len(pt2):
                return 0.0
            return float(np.sum(pt1 * (np.log(np.maximum(pt1, 1e-12)) -
                                      np.log(np.maximum(pt2, 1e-12)))))
        if obs.modality == "phys":
            k = self.edge_pos[tuple(sorted(obs.target))]
            m1, m2 = self.state.metric[k], other.state.metric[k]
            return float((m1 - m2) ** 2 / (2 * self.sigma ** 2))
        if obs.modality == "sem":
            k = self.edge_pos[tuple(sorted(obs.target))]
            p1 = min(max(self.sem_prob(k), 1e-12), 1 - 1e-12)
            p2 = min(max(other.sem_prob(k), 1e-12), 1 - 1e-12)
            return float(p1 * math.log(p1 / p2) + (1 - p1) * math.log((1 - p1) / (1 - p2)))
        raise ValueError(obs.modality)
