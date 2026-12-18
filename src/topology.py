"""Topology loading and link-feature synthesis for the LimitedObservedNetwork project.

Real ISP topologies are taken from the Internet Topology Zoo (GraphML).  Because the
Zoo only provides connectivity and node geography, the link-level features that a
private routing protocol would use as metric inputs are synthesised from geography
and from reproducible pseudo-random draws, following the methodology used by the
network-tomography literature (SNDlib / Topology-Zoo based studies).
"""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import networkx as nx
import numpy as np

EARTH_R_KM = 6371.0
FIBER_SLACK = 1.5          # fibre path is ~1.5x the great-circle distance
SPEED_KM_PER_MS = 200.0    # propagation speed in fibre, km per ms


def _haversine(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class LinkFeatures:
    """Feature matrix of a topology, one row per (undirected) link."""
    edges: List[tuple]
    names: List[str]
    X: np.ndarray            # (m, d) raw feature values

    def column(self, name: str) -> np.ndarray:
        return self.X[:, self.names.index(name)]


@dataclass
class Topology:
    name: str
    graph: nx.Graph
    features: Optional[LinkFeatures] = None
    meta: Dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_edges(self) -> int:
        return self.graph.number_of_edges()

    def edge_index(self) -> Dict[tuple, int]:
        return {e: i for i, e in enumerate(self.features.edges)}

    def copy_with_features(self, feats: LinkFeatures) -> "Topology":
        return Topology(self.name, self.graph, feats, dict(self.meta))


FEATURE_NAMES = ["delay", "loss", "util", "snr"]


def synthesize_features(topo: Topology, rng: np.random.Generator,
                        congestion_regime: str = "moderate") -> LinkFeatures:
    """Attach the four link features used by the protocol metric functions.

    delay : one-way propagation + queueing delay in ms (normalised later)
    loss  : link loss probability in [0, 0.05]
    util  : load factor in (0, 1) -- 1 - residual bandwidth
    snr   : normalised received SNR in (0, 1] (physical modality proxy)
    """
    g = topo.graph
    edges = [tuple(sorted(e)) for e in g.edges()]
    X = np.zeros((len(edges), len(FEATURE_NAMES)), dtype=float)

    base_util = {"light": 0.25, "moderate": 0.45, "heavy": 0.70}[congestion_regime]

    for i, (u, v) in enumerate(edges):
        du = g.nodes[u]
        dv = g.nodes[v]
        if "Latitude" in du and "Latitude" in dv:
            d_km = _haversine(float(du["Latitude"]), float(du["Longitude"]),
                              float(dv["Latitude"]), float(dv["Longitude"]))
        else:
            d_km = rng.uniform(50, 800)
        d_km = max(d_km, 10.0)
        prop_ms = FIBER_SLACK * d_km / SPEED_KM_PER_MS
        queue_ms = rng.gamma(shape=2.0, scale=0.35)
        delay = prop_ms + queue_ms

        # Longer links are more error prone; utilisation influences queueing loss.
        loss = np.clip(rng.beta(1.2, 60.0) + 2e-4 * d_km, 0.0, 0.05)
        util = np.clip(rng.beta(base_util * 6, (1 - base_util) * 6), 0.02, 0.98)
        snr = np.clip(rng.normal(0.72, 0.12), 0.05, 1.0)
        X[i] = [delay, loss, util, snr]

    # Global normalisation keeps metric coefficients on a comparable scale and is
    # the same preprocessing an operator would apply before fitting a model.
    X = X / np.maximum(X.max(axis=0, keepdims=True), 1e-9)
    return LinkFeatures(edges=edges, names=list(FEATURE_NAMES), X=X)


def load_topologies(data_dir: str, min_nodes: int = 8, max_nodes: int = 200,
                    names: Optional[List[str]] = None) -> List[Topology]:
    out: List[Topology] = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.graphml"))):
        base = os.path.splitext(os.path.basename(path))[0]
        if names is not None and base not in names:
            continue
        try:
            g = nx.read_graphml(path)
        except Exception:
            continue
        g = nx.Graph(g)                      # drop parallel edges / direction
        g.remove_edges_from(nx.selfloop_edges(g))
        if not nx.is_connected(g):
            g = g.subgraph(max(nx.connected_components(g), key=len)).copy()
        n = g.number_of_nodes()
        if n < min_nodes or n > max_nodes:
            continue
        g = nx.convert_node_labels_to_integers(g, label_attribute="orig")
        out.append(Topology(name=base, graph=g,
                            meta={"n": n, "m": g.number_of_edges()}))
    return out
