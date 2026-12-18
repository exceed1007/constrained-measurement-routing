"""Companion run for E4: D-optimal design versus a degree-ranked design of the same size.

Both plans are drawn from the same catalogue on the same instance and evaluated on
independent parameter draws.  Only two contamination rates are needed (0 and 0.2):
the point of the comparison is the *level* of the error, not the slope, which E4 and
E7 already cover.

Writes ``results/tables/e4_degree_companion.csv``.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.topology import load_topologies
from src.protocol import FAMILIES
from src.estimation import Dataset, mle
from src import experiments as E, selection as S

NAMES = ["Ibm", "AttMpls", "BtNorthAmerica", "Geant2012", "Cernet",
         "BeyondTheNetwork", "Internetmci", "LambdaNet"]
REPS = 10


def main():
    tops = [t for t in load_topologies("data", 8, 800) if t.name in NAMES]
    fam = FAMILIES["additive-linear"]
    rows = []
    for ti, base in enumerate(tops):
        topo, ch, theta, rng = E.make_instance(base, fam, 1000 + ti)
        dests = E.dest_set(rng, topo.num_nodes, 15)
        cands = ch.candidates(dests, max_struct_nodes=50, rng=rng)
        mats = [o.info for o in cands]
        J0 = np.eye(fam.free_dim) * 0.25
        deg_rank = np.argsort([-topo.graph.degree(v) for v in range(topo.num_nodes)])
        plans = {
            "D-optimal": S.greedy(J0, mats, 60),
            "degree": S.select_by_node_rank(cands, deg_rank, 60),
        }
        eps0 = ch.cfg.eps
        ch.cfg.eps = 0.0
        gen = ch.state
        for plan, sel in plans.items():
            obs = [cands[i] for i in sel]
            sidx = [j for j, o in enumerate(obs) if o.modality == "struct"]
            for rate in (0.0, 0.2):
                err = []
                for r in range(REPS):
                    rr = np.random.default_rng(8100 + 43 * r)
                    vals = [ch.sample(o, rr, gen) for o in obs]
                    for j in sidx:
                        if rr.random() < rate:
                            v, d = obs[j].target
                            p, _, _ = ch.struct_probs(v, d, gen)
                            vals[j] = float(np.argmin(p))
                    ds = Dataset(obs, np.asarray(vals, float))
                    th = mle(ch, fam, ds, init=np.ones(fam.dim), n_starts=2, rng=rr)
                    err.append(float(np.mean((fam.unpack(th) - fam.unpack(theta)) ** 2)))
                rows.append(dict(topology=topo.name, plan=plan, rate=rate,
                                 n_struct=len(sidx),
                                 mse=float(np.median(err))))
        ch.cfg.eps = eps0
        print(f"[e4 companion] {topo.name} done", flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "results", "tables", "e4_degree_companion.csv")
    df.to_csv(out, index=False)
    print(df.groupby(["plan", "rate"])["mse"].median().round(4))


if __name__ == "__main__":
    main()
