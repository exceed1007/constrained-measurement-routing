"""Render the result tables as markdown for the manuscript."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "results", "tables")


def md(df, floatfmt="{:.3f}", index=False):
    if index:
        df = df.reset_index()
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |",
           "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def e1():
    d = pd.read_csv(os.path.join(T, "e1_crlb.csv"))
    d["Family"] = d.family.map({"additive-linear": "Additive", "log-affine": "Log-affine"})
    d["Modalities"] = d.modalities.map({"struct": "S", "struct+phys+sem": "S+P+M"})
    d["CRLB"] = np.sqrt(d.crlb_var_data)
    d["RMSE"] = np.sqrt(d.emp_mse)
    d["MSE/CRLB"] = d.emp_mse / d.crlb_var_data
    g = (d.groupby(["Family", "Modalities", "budget"])
         [["CRLB", "RMSE", "MSE/CRLB", "bias"]].median().reset_index())
    g.columns = ["Family", "Modalities", "$B$", "CRLB (s.d.)", "RMSE", "MSE/CRLB", "bias"]
    g["$B$"] = g["$B$"].astype(int)
    return md(g)


def e1_fig():
    d = pd.read_csv(os.path.join(T, "e1_crlb.csv"))
    d["tag"] = d.family.map({"additive-linear": "AL", "log-affine": "LA"}) + "/" + \
        d.modalities.map({"struct": "S", "struct+phys+sem": "S+P+M"})
    d["mse_ratio"] = d.emp_mse / d.crlb_var_data
    return d.groupby("tag")[["ratio", "mse_ratio"]].median().round(3).to_string()


def e2():
    d = pd.read_csv(os.path.join(T, "e2_selection.csv"))
    order = ["Ours (submodular)", "Greedy + swap", "Stochastic greedy",
             "A-optimal greedy", "Random", "Degree", "Betweenness", "Stratified"]
    p = d.pivot_table(index="method", columns="budget",
                      values="ratio_to_greedy", aggfunc="mean").round(3)
    g = d.groupby("method")["gain"].mean().round(2)
    p = p.loc[order]
    p["mean"] = d.groupby("method")["ratio_to_greedy"].mean().round(3).loc[order]
    p["gain"] = g.loc[order]
    p = p.reset_index()
    p.columns = ["Method", "$B$=5", "10", "20", "40", "60", "mean", "gain (nats)"]
    return md(p)


def e3():
    d = pd.read_csv(os.path.join(T, "e3_modality.csv"))
    g = d.pivot_table(index="subset", columns="budget", values="gain",
                      aggfunc="mean").round(2)
    order = ["S", "P", "M", "S+P", "S+M", "P+M", "S+P+M"]
    g = g.loc[order]
    n = d[d.budget == d.budget.max()].groupby("subset")[["n_cand", "n_obs"]].mean().round(1)
    g["|C|"] = n["n_cand"].loc[order]
    g["|S|"] = n["n_obs"].loc[order]
    g = g.reset_index()
    g.columns = ["Modalities", "$B$=5", "10", "20", "40", "$|\\mathcal{C}|$", "$|\\mathcal{S}|$"]
    return md(g, floatfmt="{:.1f}")


def e5():
    d = pd.read_csv(os.path.join(T, "e5_scalability.csv")).sort_values("n_nodes")
    d["t_fim (ms)"] = d.t_fim * 1e3
    d["t_sel (ms)"] = d.t_select * 1e3
    d["gain"] = d.gain
    g = d[["topology", "n_nodes", "n_edges", "n_candidates", "t_fim (ms)",
           "t_sel (ms)", "gain"]]
    g.columns = ["Topology", "$|V|$", "$|E|$", "$|\\mathcal{C}|$",
                 "$t_{\\mathrm{FIM}}$ (ms)", "$t_{\\mathrm{sel}}$ (ms)", "gain (nats)"]
    return md(g, floatfmt="{:.1f}")


def e6():
    d = pd.read_csv(os.path.join(T, "e6_discrimination.csv"))
    g = d.groupby("pair")[["overlap", "kl_ratio", "delta_ratio",
                           "delta_design", "kl_disc"]].mean()
    g = g.reset_index()
    g["pair"] = g["pair"].str.replace("additive-linear", "additive") \
                         .str.replace("composite-utilisation", "composite") \
                         .str.replace("log-affine", "log-affine") \
                         .str.replace("power-law", "power-law") \
                         .str.replace(">", " vs. ")
    g.columns = ["Family pair", "overlap", "$\\mathrm{KL}_{D}/\\mathrm{KL}_{K}$",
                 "$\\Delta_{K}/\\Delta_{D}$", "$\\Delta_{D}$ (nats)", "$\\mathrm{KL}_{K}$"]
    g["$\\mathrm{KL}_{K}$"] = g["$\\mathrm{KL}_{K}$"].map(lambda v: f"{v:.1f}")
    return md(g)


def e4():
    p = os.path.join(T, "e4_robust.csv")
    if not os.path.exists(p):
        return "(pending)"
    d = pd.read_csv(p)
    g = d.groupby("rate")[["bias_naive", "bias_rob", "mse_naive", "mse_rob",
                           "precision", "recall", "f1", "rho_hat"]].median().reset_index()
    g.columns = ["$\\rho$", "bias (MLE)", "bias (mixture)", "MSE (MLE)",
                 "MSE (mixture)", "prec.", "rec.", "$F_1$", "$\\hat\\rho$"]
    return md(g)


def e7():
    p = os.path.join(T, "e7_redundancy.csv")
    if not os.path.exists(p):
        return "(pending)"
    d = pd.read_csv(p)
    d = d[d.n_struct.isin([12, 39])]
    g = (d.groupby(["n_struct", "overdet", "rate"])
         [["bias", "mse"]].median().reset_index()
         .sort_values(["n_struct", "rate"]))
    g["plan"] = g["overdet"].map(lambda v: f"{v:.0f}x")
    g = g[["plan", "n_struct", "rate", "bias", "mse"]]
    g.columns = ["Plan", "$|\\mathcal{S}_\\mathrm{S}|$", "$\\rho$", "bias", "MSE"]
    return md(g)


def e8():
    p = os.path.join(T, "e8_cost_aware.csv")
    if not os.path.exists(p):
        return "(pending)"
    d = pd.read_csv(p)
    names = {"density": "Density (ours)",
             "cardinality-feasible": "Cardinality, truncated",
             "cardinality": "Cardinality, ignoring cost"}
    g = (d.groupby(["budget", "method"])
         [["n_sel", "cost", "gain", "gain_per_cost", "ratio_bound"]].mean()
         .reset_index())
    g["design"] = g["method"].map(names)
    g["pct"] = g["ratio_bound"] * 100
    g = g.sort_values(["budget", "design"], ascending=[True, False])
    g = g[["budget", "design", "n_sel", "cost", "gain", "gain_per_cost", "pct"]]
    g.columns = ["$W$", "Design", "$|\\mathcal{S}|$", "cost", "gain (nats)",
                 "gain/cost", "% of bound"]
    out = md(g, floatfmt="{:.3f}")
    out = out.replace("|\n", "|\n")
    return out


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e1_fig", "e2", "e3", "e4", "e5", "e6", "e7", "e8"]
    for w in which:
        print(f"### {w}\n")
        print(globals()[w]())
        print()
