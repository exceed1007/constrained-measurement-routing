"""Parameterised routing-protocol model.

A private routing protocol is abstracted as

    m_e = f_theta(x_e)                    (link metric / metric-evaluation module)
    RT_v(d) = argmin_{n in N(v)} [ m_(v,n) + D_theta(n, d) ]   (decision engine)

where ``f_theta`` belongs to one of several interpretable metric families and
``D_theta`` is the shortest-path distance under the induced metric.  The module is
deliberately protocol-agnostic: link-state, distance-vector and hybrid protocols all
reduce to a metric function plus a propagation rule, and propagation only affects
*when* the fixed point of the decision engine is reached, not *what* it is.  For the
observability analysis we therefore work with the routing fixed point, which is the
object that external observations can constrain.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from .topology import LinkFeatures, Topology


# --------------------------------------------------------------------------- #
# Metric families
# --------------------------------------------------------------------------- #
class MetricFamily:
    """Base class: analytic metric value and analytic Jacobian w.r.t. theta."""

    name: str = "base"
    dim: int = 4
    param_names: Tuple[str, ...] = ()
    #: index of the parameter pinned to 1 to remove the scale symmetry of a metric
    anchor: int = 0
    description: str = ""

    def value(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def grad(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Return d m_e / d theta, shape (m, dim)."""
        raise NotImplementedError

    @property
    def free_dim(self) -> int:
        return self.dim - 1

    def pack(self, free: np.ndarray) -> np.ndarray:
        """Free parameters -> full parameter vector with the anchor pinned to 1."""
        full = np.ones(self.dim)
        idx = [i for i in range(self.dim) if i != self.anchor]
        full[idx] = np.asarray(free, dtype=float)
        return full

    def unpack(self, full: np.ndarray) -> np.ndarray:
        return np.asarray([full[i] for i in range(self.dim) if i != self.anchor])

    def free_grad(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        g = self.grad(X, theta)
        return np.delete(g, self.anchor, axis=1)

    def sample_theta(self, rng: np.random.Generator, lo=0.25, hi=1.75) -> np.ndarray:
        full = rng.uniform(lo, hi, size=self.dim)
        full[self.anchor] = 1.0
        return full


class AdditiveLinear(MetricFamily):
    name = "additive-linear"
    dim = 4
    param_names = ("w_delay", "w_loss", "w_util", "w_snr")
    description = "m = w1*d + w2*l + w3*u + w4*(1-s)   (classic additive IGP style)"

    def value(self, X, theta):
        Z = X.copy()
        Z[:, 3] = 1.0 - Z[:, 3]
        return Z @ theta

    def grad(self, X, theta):
        Z = X.copy()
        Z[:, 3] = 1.0 - Z[:, 3]
        return Z


class LogAffine(MetricFamily):
    name = "log-affine"
    dim = 4
    param_names = ("w_delay", "w_loss", "w_util", "w_snr")
    description = "m = sum_i w_i * log(1 + x_i)   (concave, saturating metric)"

    def value(self, X, theta):
        return np.log1p(X) @ theta

    def grad(self, X, theta):
        return np.log1p(X)


class CompositeUtil(MetricFamily):
    name = "composite-utilisation"
    dim = 4
    param_names = ("w_base", "w_util", "w_loss", "w_snr")
    description = ("m = (w1 + w2*u/(1.05-u)) * d + w3*(l/0.05) + w4*(1-s)   "
                   "(EIGRP-like composite metric)")

    def value(self, X, theta):
        d, l, u, s = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        base = theta[0] + theta[1] * u / (1.05 - u)
        return base * d + theta[2] * (l / 0.05) + theta[3] * (1.0 - s)

    def grad(self, X, theta):
        d, l, u, s = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        G = np.zeros((X.shape[0], 4))
        G[:, 0] = d
        G[:, 1] = d * u / (1.05 - u)
        G[:, 2] = l / 0.05
        G[:, 3] = 1.0 - s
        return G


class PowerLaw(MetricFamily):
    name = "power-law"
    dim = 4
    param_names = ("w_delay", "w_loss", "w_util", "w_snr")
    exponents = np.array([1.0, 0.5, 2.0, 1.5])
    description = "m = sum_i w_i * x_i^{p_i}   (non-linear, heterogeneous exponents)"

    def value(self, X, theta):
        Z = X.copy()
        Z[:, 3] = 1.0 - Z[:, 3]
        return (Z ** self.exponents) @ theta

    def grad(self, X, theta):
        Z = X.copy()
        Z[:, 3] = 1.0 - Z[:, 3]
        return Z ** self.exponents


FAMILIES: Dict[str, MetricFamily] = {
    f.name: f for f in (AdditiveLinear(), LogAffine(), CompositeUtil(), PowerLaw())
}


# --------------------------------------------------------------------------- #
# Routing fixed point
# --------------------------------------------------------------------------- #
@dataclass
class RoutingState:
    """Routing fixed point plus the sensitivities needed by the Fisher analysis."""
    topo_name: str
    theta: np.ndarray
    dist: np.ndarray            # (n, n) shortest-path metric distance
    nxt: np.ndarray             # (n, n) next hop towards d, -1 for unreachable
    dist_grad: np.ndarray       # (n, n, free_dim) d dist(n,d) / d theta_free
    metric: np.ndarray          # (m,) link metric values
    metric_grad: np.ndarray     # (m, free_dim)

    @property
    def num_nodes(self) -> int:
        return self.dist.shape[0]

    def routing_table(self) -> np.ndarray:
        return self.nxt


def _dijkstra_all(m: np.ndarray, edges: List[tuple], n: int):
    """Dense Dijkstra from every source; returns distance and next-hop matrices."""
    import heapq

    adj: List[List[Tuple[int, float, int]]] = [[] for _ in range(n)]
    for k, (u, v) in enumerate(edges):
        adj[u].append((v, m[k], k))
        adj[v].append((u, m[k], k))

    dist = np.full((n, n), np.inf)
    first = np.full((n, n), -1, dtype=int)
    for s in range(n):
        d = np.full(n, np.inf)
        hop = np.full(n, -1, dtype=int)
        d[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > d[u] + 1e-15:
                continue
            for v, w, _k in adj[u]:
                nd = du + w
                if nd < d[v] - 1e-15:
                    d[v] = nd
                    hop[v] = v if u == s else hop[u]
                    heapq.heappush(pq, (nd, v))
        hop[s] = s
        dist[s] = d
        first[s] = hop
    return dist, first


def _path_gradient_fast(dist: np.ndarray, m: np.ndarray, edges: List[tuple],
                        m_grad: np.ndarray, n: int) -> np.ndarray:
    """Exact d dist(s,d)/d theta via shortest-path DAG propagation."""
    dim = m_grad.shape[1]
    G = np.zeros((n, n, dim))

    inc: List[List[Tuple[int, int]]] = [[] for _ in range(n)]   # u -> [(v, edge)]
    for k, (a, b) in enumerate(edges):
        inc[a].append((b, k))
        inc[b].append((a, k))

    for s in range(n):
        order = np.argsort(dist[s])
        acc = np.zeros((n, dim))
        for u in order:
            if not np.isfinite(dist[s, u]):
                continue
            for v, k in inc[u]:
                if dist[s, v] <= dist[s, u] + 1e-12:
                    continue
                if abs(dist[s, u] + m[k] - dist[s, v]) <= 1e-9:
                    acc[v] = acc[u] + m_grad[k]
        G[s] = acc
    return G


def compute_routing(topo: Topology, family: MetricFamily, theta: np.ndarray) -> RoutingState:
    X = topo.features.X
    edges = topo.features.edges
    n = topo.num_nodes
    m = family.value(X, theta)
    m_grad_full = family.grad(X, theta)
    m_grad = np.delete(m_grad_full, family.anchor, axis=1)

    dist, first = _dijkstra_all(m, edges, n)
    G = _path_gradient_fast(dist, m, edges, m_grad, n)
    return RoutingState(topo.name, theta, dist, first, G, m, m_grad)


def check_gradient(topo: Topology, family: MetricFamily, theta: np.ndarray,
                   eps: float = 1e-6) -> float:
    """Relative error of the analytic metric Jacobian (sanity check used in tests)."""
    X = topo.features.X
    g = family.grad(X, theta)
    num = np.zeros_like(g)
    for i in range(family.dim):
        tp = theta.copy(); tp[i] += eps
        tm = theta.copy(); tm[i] -= eps
        num[:, i] = (family.value(X, tp) - family.value(X, tm)) / (2 * eps)
    return float(np.max(np.abs(g - num) / (np.abs(num) + 1e-8)))
