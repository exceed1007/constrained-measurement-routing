"""Run the full experiment suite and regenerate every table and figure."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import experiments as E
from src.plotting import make_figures
from src.protocol import FAMILIES
from src.topology import load_topologies

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")

MAIN_TOPO = ["Cesnet1993", "Ibm", "Internetmci", "AttMpls", "BtNorthAmerica",
             "Geant2012", "Cernet", "LambdaNet", "Iris", "BeyondTheNetwork"]
E1_TOPO = ["Ibm", "AttMpls", "BtNorthAmerica", "Geant2012", "Cernet", "BeyondTheNetwork"]
E4_TOPO = ["Cesnet1993", "Ibm", "Internetmci", "AttMpls", "BtNorthAmerica",
           "Geant2012", "Cernet", "BeyondTheNetwork"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced repetitions")
    ap.add_argument("--only", default="all",
                    help="comma separated subset of {e1,e2,e3,e4,e5,e6,e7,e8} or 'all'")
    ap.add_argument("--reps-e7", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(os.path.join(RES, "tables"), exist_ok=True)
    os.makedirs(os.path.join(RES, "figures"), exist_ok=True)

    all_tops = load_topologies(DATA, min_nodes=8, max_nodes=800)
    main_tops = [t for t in all_tops if t.name in MAIN_TOPO]
    main_tops.sort(key=lambda t: t.num_nodes)
    print("main topologies:", [t.name for t in main_tops], flush=True)

    fam_all = [FAMILIES[k] for k in ("additive-linear", "log-affine",
                                     "composite-utilisation", "power-law")]
    fam_two = fam_all[:2]
    reps = 6 if args.quick else 20
    t_start = time.time()
    summary = {}

    only = set(args.only.split(",")) if args.only != "all" else {
        "e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8"}

    if "e1" in only:
        e1_tops = [t for t in main_tops if t.name in E1_TOPO]
        df = E.e1_crlb(e1_tops, fam_two, budgets=(20, 45, 90, 160),
                       reps=reps, n_dest=15)
        df.to_csv(os.path.join(RES, "tables", "e1_crlb.csv"), index=False)
        _g = (df.groupby(["family", "modalities", "budget"])
                [["crlb_var", "emp_var", "ratio"]].mean().round(5).reset_index())
        summary["e1"] = {f"{r.family}|{r.modalities}|{int(r.budget)}":
                         {c: float(getattr(r, c))
                          for c in ("crlb_var", "emp_var", "ratio")}
                         for r in _g.itertuples(index=False)}

    if "e2" in only:
        df = E.e2_selection(main_tops, fam_all, budgets=(5, 10, 20, 40, 60), n_dest=15)
        df.to_csv(os.path.join(RES, "tables", "e2_selection.csv"), index=False)
        _g = (df.groupby(["method", "budget"])["ratio_to_greedy"]
                .mean().round(4).reset_index())
        summary["e2"] = {m: {str(int(b)): float(v)
                             for b, v in zip(d.budget, d.ratio_to_greedy)}
                         for m, d in _g.groupby("method")}

    if "e3" in only:
        df = E.e3_modality(main_tops, fam_all, budgets=(5, 10, 20, 40), n_dest=15)
        df.to_csv(os.path.join(RES, "tables", "e3_modality.csv"), index=False)
        summary["e3"] = (df[df.budget == df.budget.max()]
                         .groupby("subset")[["gain", "n_cand", "n_obs"]]
                         .mean().round(3).to_dict("index"))
        summary["e3"] = {k: {c: float(v[c]) for c in v}
                         for k, v in summary["e3"].items()}

    if "e4" in only:
        e4_tops = [t for t in main_tops if t.name in E4_TOPO]
        df = E.e4_robust(e4_tops, FAMILIES["additive-linear"],
                         reps=4 if args.quick else 10)
        df.to_csv(os.path.join(RES, "tables", "e4_robust.csv"), index=False)
        _c = ["bias_naive", "bias_rob", "mse_naive", "mse_rob",
              "precision", "recall", "f1", "rho_hat"]
        _g = df.groupby("rate")[_c].mean().round(4).reset_index()
        summary["e4"] = {str(float(r.rate)): {c: float(getattr(r, c)) for c in _c}
                         for r in _g.itertuples(index=False)}

    if "e5" in only:
        df = E.e5_scalability(all_tops, FAMILIES["additive-linear"])
        df.to_csv(os.path.join(RES, "tables", "e5_scalability.csv"), index=False)
        summary["e5"] = df[["n_nodes", "n_candidates", "t_fim", "t_select"]].round(3).to_dict("records")

    if "e6" in only:
        pairs = [("additive-linear", "log-affine"),
                 ("additive-linear", "composite-utilisation"),
                 ("additive-linear", "power-law"),
                 ("composite-utilisation", "power-law")]
        frames = []
        for a, b in pairs:
            d = E.e6_discrimination(main_tops, FAMILIES[a], FAMILIES[b], budget=40)
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        df["kl_ratio"] = df["kl_design"] / df["kl_disc"].clip(lower=1e-12)
        df["delta_ratio"] = df["delta_disc"] / df["delta_design"].clip(lower=1e-12)
        df.to_csv(os.path.join(RES, "tables", "e6_discrimination.csv"), index=False)
        _g = df.groupby("pair")[["delta_design", "delta_disc", "kl_design",
                                 "kl_disc", "kl_ratio", "delta_ratio",
                                 "overlap"]].mean().round(4)
        summary["e6"] = {k: {c: float(v[c]) for c in _g.columns}
                         for k, v in _g.iterrows()}

    if "e7" in only:
        e7_tops = [t for t in main_tops if t.name in E4_TOPO]
        df = E.e7_redundancy(e7_tops, FAMILIES["additive-linear"],
                             reps=args.reps_e7)
        df.to_csv(os.path.join(RES, "tables", "e7_redundancy.csv"), index=False)
        _c = ["bias", "mse", "crlb_var"]
        _g = df.groupby(["n_struct", "overdet", "rate"])[_c].median().reset_index()
        summary["e7"] = {f"{int(r.n_struct)}|{float(r.rate)}":
                         {c: float(getattr(r, c)) for c in _c}
                         for r in _g.itertuples(index=False)}

    if "e8" in only:
        df = E.e8_cost_aware(main_tops, fam_all, budgets=(40, 80, 160))
        df.to_csv(os.path.join(RES, "tables", "e8_cost_aware.csv"), index=False)
        _c = ["n_sel", "cost", "gain", "gain_per_cost", "frac_bound", "ratio_bound"]
        _g = df.groupby(["budget", "method"])[_c].mean().round(4).reset_index()
        summary["e8"] = {f"{int(r.budget)}|{r.method}":
                         {c: float(getattr(r, c)) for c in _c}
                         for r in _g.itertuples(index=False)}
        df2 = E.e8_cost_aware(main_tops, fam_all, budgets=(40, 80, 160),
                              cost_triple=(20.0, 1.0, 2.0))
        df2.to_csv(os.path.join(RES, "tables", "e8_cost_alt.csv"), index=False)

    make_figures(RES)
    out = os.path.join(RES, "summary.json")
    if os.path.exists(out) and only != {"e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8"}:
        try:                                  # keep the blocks produced by earlier runs
            with open(out, encoding="utf-8") as f:
                merged = json.load(f)
            merged.update(summary)
            summary = merged
        except Exception:
            pass
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float, ensure_ascii=False)
    print(f"total wall time {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
