"""Consistency-based validation of structural observations.

A partial routing table observed at a subset of routers must still be a *tree* per
destination: following the next-hop pointers of a correct observation always
terminates at the destination.  A mis-reported entry, on the other hand, creates a
cycle or redirects the walk into a router whose own next hop contradicts the
reported one.  This yields a parameter-free detector that needs no knowledge of
``theta`` and can therefore be applied before estimation.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

import numpy as np


def detect_cycles(next_hop: Dict[Tuple[int, int], int], dests: Iterable[int],
                  num_nodes: int) -> Tuple[Set[Tuple[int, int]], int]:
    """Return (flagged structural observations, number of distinct cycles).

    ``next_hop[(v, d)]`` is the observed next hop of router ``v`` towards ``d``.
    An observation is flagged when its walk enters a cycle before reaching ``d``.
    """
    flagged: Set[Tuple[int, int]] = set()
    n_cycles = 0
    for d in dests:
        visited_global: Dict[int, int] = {}
        for s in range(num_nodes):
            if (s, d) not in next_hop:
                continue
            path: List[int] = []
            pos: Dict[int, int] = {}
            u = s
            while True:
                if u == d:
                    break
                if (u, d) not in next_hop:
                    break
                if u in pos:                      # cycle found
                    n_cycles += 1
                    for w in path[pos[u]:]:
                        flagged.add((w, d))
                    break
                pos[u] = len(path)
                path.append(u)
                u = next_hop[(u, d)]
    return flagged, n_cycles


def detection_stats(flagged: Set[Tuple[int, int]],
                    corrupted: Set[Tuple[int, int]]) -> Dict[str, float]:
    if not corrupted and not flagged:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    tp = len(flagged & corrupted)
    fp = len(flagged - corrupted)
    fn = len(corrupted - flagged)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return {"precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}
