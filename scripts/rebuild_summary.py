"""Rebuild results/summary.json from the CSV tables (no re-computation)."""
import json
import os

import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
T = os.path.join(RES, "tables")


def main() -> None:
    summary = {}

    p = os.path.join(T, "e1_crlb.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        import numpy as np
        g = (df.assign(CRLB=np.sqrt(df.crlb_var_data), RMSE=np.sqrt(df.emp_mse),
                       mse_ratio=df.emp_mse / df.crlb_var_data)
               .groupby(["family", "modalities", "budget"])
               [["CRLB", "RMSE", "mse_ratio", "bias", "ratio"]].median().reset_index())
        summary["e1"] = {f"{r.family}|{r.modalities}|{int(r.budget)}":
                         {c: float(getattr(r, c))
                          for c in ("CRLB", "RMSE", "mse_ratio", "bias", "ratio")}
                         for r in g.itertuples(index=False)}

    p = os.path.join(T, "e2_selection.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        g = (df.groupby(["method", "budget"])[["gain", "ratio_to_greedy"]]
               .mean().round(4).reset_index())
        summary["e2"] = {m: {str(int(b)): {"gain": float(gn),
                                           "ratio": float(rt)}
                             for b, gn, rt in zip(d.budget, d.gain, d.ratio_to_greedy)}
                         for m, d in g.groupby("method")}

    p = os.path.join(T, "e3_modality.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        g = (df.pivot_table(index="subset", columns="budget", values="gain",
                            aggfunc="mean").round(3))
        n = df[df.budget == df.budget.max()].groupby("subset")[["n_cand", "n_obs"]].mean()
        summary["e3"] = {s: {**{f"B={int(b)}": float(g.loc[s, b]) for b in g.columns},
                             "n_cand": float(n.loc[s, "n_cand"]),
                             "n_obs": float(n.loc[s, "n_obs"])}
                         for s in g.index}

    p = os.path.join(T, "e4_robust.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        cols = ["bias_naive", "bias_rob", "mse_naive", "mse_rob",
                "precision", "recall", "f1", "rho_hat"]
        g = df.groupby("rate")[cols].median().round(4).reset_index()
        summary["e4"] = {f"{r.rate:.2f}": {c: float(getattr(r, c)) for c in cols}
                         for r in g.itertuples(index=False)}

    p = os.path.join(T, "e5_scalability.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        summary["e5"] = df[["topology", "n_nodes", "n_candidates", "t_fim",
                            "t_select", "gain"]].round(4).to_dict("records")

    p = os.path.join(T, "e6_discrimination.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        cols = ["delta_design", "delta_disc", "kl_design", "kl_disc",
                "kl_ratio", "delta_ratio", "overlap"]
        g = df.groupby("pair")[cols].mean().round(4)
        summary["e6"] = {k: {c: float(v[c]) for c in cols} for k, v in g.iterrows()}

    p = os.path.join(T, "e7_redundancy.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        cols = ["bias", "mse", "crlb_var"]
        g = df.groupby(["n_struct", "overdet", "rate"])[cols].median().round(4).reset_index()
        summary["e7"] = {f"{int(r.n_struct)}|{float(r.rate):.1f}":
                         {c: float(getattr(r, c)) for c in cols}
                         for r in g.itertuples(index=False)}

    p = os.path.join(T, "e8_cost_aware.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        cols = ["n_sel", "cost", "gain", "gain_per_cost", "frac_bound", "ratio_bound"]
        g = df.groupby(["budget", "method"])[cols].mean().round(4).reset_index()
        summary["e8"] = {f"{int(r.budget)}|{r.method}":
                         {c: float(getattr(r, c)) for c in cols}
                         for r in g.itertuples(index=False)}

    out = os.path.join(RES, "summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("wrote", out, "blocks:", list(summary))


if __name__ == "__main__":
    main()
