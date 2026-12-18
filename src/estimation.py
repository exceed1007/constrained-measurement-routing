"""Parameter estimation (MLE / robust MLE) and Cramer-Rao benchmarking.

The estimator maximises the exact observation-model likelihood of the selected
observation set.  Analytic gradients are available because every channel is
parameterised in closed form, which keeps the optimiser cheap and the comparison
against the Cramer-Rao bound fair (no finite-difference noise).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .observation import Channel, Observation
from .protocol import MetricFamily


@dataclass
class Dataset:
    """A realised observation set: which observations, and the values drawn."""
    obs: List[Observation]
    values: np.ndarray


def negloglik_and_grad(free: np.ndarray, channel: Channel, family: MetricFamily,
                       obs: Sequence[Observation], values: np.ndarray,
                       weights: Optional[np.ndarray] = None):
    theta = family.pack(free)
    st = channel.set_theta(theta)
    cfg = channel.cfg
    nll = 0.0
    grad = np.zeros(len(free))
    w = np.ones(len(obs)) if weights is None else weights

    for j, (o, y) in enumerate(zip(obs, values)):
        if w[j] == 0.0:
            continue
        if o.modality == "struct":
            v, d = o.target
            p, p_t, G = channel.struct_probs(v, d, st)
            a = int(y)
            nll -= w[j] * math.log(max(p_t[a], 1e-12))
            gbar = p @ G
            dp = (1 - cfg.eps) * p[:, None] * (-(G - gbar) / channel.tau)
            grad -= w[j] * dp[a] / max(p_t[a], 1e-12)
        elif o.modality == "phys":
            k = channel.edge_pos[tuple(sorted(o.target))]
            r = (y - st.metric[k]) / channel.sigma
            nll += w[j] * (0.5 * r * r + 0.5 * math.log(2 * math.pi) +
                           math.log(channel.sigma))
            grad += w[j] * (-r / channel.sigma) * st.metric_grad[k]
        else:  # sem: threshold-crossing event
            k = channel.edge_pos[tuple(sorted(o.target))]
            z = (st.metric[k] - channel.kappa) / channel.slope
            s = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
            p = (1 - cfg.sem_flip) * s + cfg.sem_flip * (1 - s)
            p = min(max(p, 1e-12), 1 - 1e-12)
            dp = (1 - 2 * cfg.sem_flip) * s * (1 - s) * st.metric_grad[k] / channel.slope
            if y > 0.5:
                nll -= w[j] * math.log(p)
                grad -= w[j] * dp / p
            else:
                nll -= w[j] * math.log(1 - p)
                grad += w[j] * dp / (1 - p)
    return nll, grad


def mle(channel: Channel, family: MetricFamily, ds: Dataset,
        init: Optional[np.ndarray] = None, weights: Optional[np.ndarray] = None,
        maxiter: int = 200, n_starts: int = 1,
        rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Maximum-likelihood estimate with optional multi-start to escape local optima.

    The routing likelihood is smooth almost everywhere but changes branch whenever a
    path becomes (sub)optimal, which creates shallow local optima.  ``n_starts > 1``
    adds random restarts inside the admissible box and keeps the best likelihood.
    """
    x0 = family.unpack(init) if init is not None else family.unpack(
        np.ones(family.dim))
    starts = [x0]
    if n_starts > 1:
        rs = rng if rng is not None else np.random.default_rng(0)
        for _ in range(n_starts - 1):
            starts.append(rs.uniform(0.2, 2.0, size=family.free_dim))
    best, best_f = None, np.inf
    for x in starts:
        res = minimize(lambda z: negloglik_and_grad(z, channel, family, ds.obs,
                                                    ds.values, weights),
                       x, jac=True, method="L-BFGS-B",
                       bounds=[(1e-3, 20.0)] * family.free_dim,
                       options={"maxiter": maxiter, "ftol": 1e-10})
        if res.fun < best_f:
            best, best_f = res.x, res.fun
    return family.pack(best)


def robust_mle(channel: Channel, family: MetricFamily, ds: Dataset,
               init: Optional[np.ndarray] = None, rounds: int = 8,
               rho0: float = 0.10, rho_max: float = 0.60, n_starts: int = 1,
               rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, float]:
    """MLE of a *contaminated* observation model, fitted by expectation-maximisation.

    A mis-reported next hop is not Gaussian noise: it is an outcome drawn from the
    wrong mechanism.  The natural model is therefore the contamination mixture

        p(y) = (1-rho) * p_theta(y) + rho / |N(v)| ,

    whose maximum-likelihood estimate can be computed by alternating

        E-step:  w_j = (1-rho) p_theta(y_j) / [ (1-rho) p_theta(y_j) + rho/|N(v)| ]
        M-step:  theta <- argmax sum_j w_j log p_theta(y_j),  rho <- 1 - mean_j w_j

    which is precisely an iteratively reweighted maximum-likelihood scheme, with the
    weights now carrying a probabilistic meaning (posterior probability that the datum
    is genuine) instead of a heuristic Huber penalty.  Two consequences matter.  First,
    the weights are bounded away from zero for genuine but unlikely outcomes, so the
    estimator does not throw away legitimate tail observations -- the failure mode of
    hard trimming.  Second, ``rho`` is estimated rather than assumed, so the operator
    learns the contamination level as a by-product.

    Returns ``(theta_hat, rho_hat)``.
    """
    theta = mle(channel, family, ds, init=init, n_starts=max(n_starts, 2), rng=rng)
    rho = rho0
    struct_idx = [j for j, o in enumerate(ds.obs) if o.modality == "struct"]
    if not struct_idx:
        return theta, 0.0
    n = len(ds.obs)
    for _ in range(rounds):
        st = channel.set_theta(theta)
        w = np.ones(n)
        for j in struct_idx:
            o = ds.obs[j]
            p, _, _ = channel.struct_probs(o.target[0], o.target[1], st)
            pin = (1 - rho) * float(p[int(ds.values[j])])
            pout = rho / len(p)
            w[j] = pin / max(pin + pout, 1e-30)
        rho = float(np.clip(1.0 - np.mean(w[struct_idx]), 1e-3, rho_max))
        if w[struct_idx].sum() < 3.0:
            break
        theta = mle(channel, family, ds, init=theta, weights=w, n_starts=1, rng=rng)
    return theta, rho


def cramer_rao(J0: np.ndarray, mats: Sequence[np.ndarray],
               sel: Sequence[int]) -> np.ndarray:
    J = J0.copy()
    for i in sel:
        J = J + mats[i]
    return np.linalg.inv(J)
