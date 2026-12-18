"""Publication-quality figures for the multimodal observability paper.

The module renders both the English and the Chinese edition of the figures from
the same CSV tables: ``set_lang("zh")`` switches every label through ``_t`` and
redirects the output to ``figures_zh/`` so the two editions never overwrite each
other.  No data or layout parameter changes between languages, which keeps the
two documents numerically identical.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})

METHOD_ORDER = ["Ours (submodular)", "Greedy + swap", "Stochastic greedy",
                "A-optimal greedy", "Stratified", "Betweenness", "Degree", "Random"]
MARKERS = {"Ours (submodular)": "o", "Greedy + swap": "s", "Stochastic greedy": "^",
           "A-optimal greedy": "D", "Stratified": "v", "Betweenness": "P",
           "Degree": "X", "Random": "x"}
METHOD_ZH = {"Ours (submodular)": "本文（次模）", "Greedy + swap": "贪心+交换",
             "Stochastic greedy": "随机贪心", "A-optimal greedy": "A-最优贪心",
             "Stratified": "分层", "Betweenness": "介数", "Degree": "度数",
             "Random": "随机"}

_LANG = "en"


def set_lang(lang: str) -> None:
    """Switch the figure language between ``en`` and ``zh``."""
    global _LANG
    _LANG = lang
    if lang == "zh":
        # Times for latin glyphs, SimHei for CJK; explicit fallback keeps the
        # math italic digits from turning into boxes.
        plt.rcParams["font.family"] = ["Times New Roman", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
        plt.rcParams["axes.unicode_minus"] = True


def _t(en: str, zh: str) -> str:
    return zh if _LANG == "zh" else en


def _fdir(res: str) -> str:
    d = os.path.join(res, "figures_zh" if _LANG == "zh" else "figures")
    os.makedirs(d, exist_ok=True)
    return d


def _save(fig, path):
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"))
    plt.close(fig)


def fig_crlb(res: str):
    """Efficiency of the MLE against the data-only bound.

    Panel (a) draws both the bound (open circles, dashed) and the empirical
    variance (filled squares, solid) in the family colour, so the two objects
    being compared are distinguishable without an eight-entry legend; the
    budget axis is ticked at the sampled budgets because a default log locator
    prints clustered labels such as 2x10^1, 3x10^1, 4x10^1.
    """
    from matplotlib.ticker import NullLocator

    df = pd.read_csv(os.path.join(res, "tables", "e1_crlb.csv"))
    bcol = "crlb_var_data" if "crlb_var_data" in df.columns else "crlb_var"
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.85))
    fig.subplots_adjust(wspace=0.30)
    fam_color = {"additive-linear": "#4C72B0", "log-affine": "#C44E52",
                 "composite-utilisation": "#55A868", "power-law": "#8172B3"}
    budgets = sorted(int(b) for b in df["budget"].unique())

    mle_handles = []
    for (fam, mod), g in df.groupby(["family", "modalities"]):
        m = g.groupby("budget")[[bcol, "emp_var"]].mean()
        c = fam_color.get(fam, "#333333")
        tag = "S" if mod == "struct" else "S+P+M"
        ax[0].loglog(m.index, m[bcol], ls="--", color=c, marker="o", ms=3.4,
                     mfc="white", mew=0.9, lw=1.0, label=f"{fam}/{tag} CRLB")
        h, = ax[0].loglog(m.index, m["emp_var"], ls="-", color=c, marker="s", ms=3.0,
                          lw=1.0, label=f"{fam}/{tag}")
        mle_handles.append(h)
    ax[0].set_xticks(budgets)
    ax[0].set_xticklabels([str(b) for b in budgets])
    ax[0].xaxis.set_minor_locator(NullLocator())
    ax[0].set_xlim(budgets[0] / 1.6, budgets[-1] * 1.6)
    ax[0].set_ylim(1.1e-2, 14.0)
    ax[0].set_xlabel(_t("observation budget $B$", "观测预算 B"))
    ax[0].set_ylabel(_t("mean variance of $\\hat{\\theta}$", "参数 θ 的平均方差"))
    ax[0].legend(handles=mle_handles, fontsize=5.8, ncol=2, loc="lower left",
                 framealpha=0.94, edgecolor="0.75", handlelength=2.2,
                 columnspacing=0.9, borderpad=0.35, labelspacing=0.28)
    ax[0].set_title(_t("(a) empirical vs. Cramer-Rao bound\n(dashed: CRLB, solid: MLE)",
                       "(a) 经验方差与 Cramér–Rao 界\n（虚线为 CRLB，实线为 MLE）"))

    df["tag"] = df["family"] + "/" + df["modalities"].map(
        lambda m: "S" if m == "struct" else "S+P+M")
    r = df.groupby(["tag", "budget"])["ratio"].mean().unstack(0)
    for tag in r.columns:
        fam = tag.split("/")[0]
        ax[1].plot(r.index, r[tag], marker="o", ms=3.2, lw=1.0,
                   color=fam_color.get(fam, "#333333"),
                   ls="--" if tag.endswith("/S") else "-", label=tag)
    ax[1].axhline(1.0, color="k", lw=0.8, ls=":")
    ax[1].set_xticks(budgets)
    ax[1].set_xticklabels([str(b) for b in budgets])
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].set_xlim(budgets[0] / 6.0, budgets[-1] * 1.6)
    ax[1].set_ylim(0.4, 60)
    ax[1].set_xlabel(_t("observation budget $B$", "观测预算 B"))
    ax[1].set_ylabel(_t("empirical variance / CRLB", "经验方差 / CRLB"))
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=5.8, ncol=2, loc="upper right", framealpha=0.94,
                 edgecolor="0.75", handlelength=2.2, columnspacing=0.9,
                 borderpad=0.35, labelspacing=0.28)
    ax[1].set_title(_t("(b) statistical efficiency", "(b) 统计效率"))
    _save(fig, os.path.join(_fdir(res), "fig_crlb.pdf"))


def fig_selection(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e2_selection.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    piv = df.groupby(["method", "budget"])["ratio_to_greedy"].mean().unstack(0)
    for m in METHOD_ORDER:
        if m not in piv.columns:
            continue
        ax[0].plot(piv.index, piv[m], marker=MARKERS[m], ms=3.2, lw=1.0,
                   label=_t(m, METHOD_ZH[m]))
    ax[0].set_xlabel(_t("budget $B$", "预算 B"))
    ax[0].set_ylabel(_t("log-det gain relative to ours", "相对本文的 log-det 增益"))
    ax[0].set_ylim(0, 1.05)
    ax[0].legend(fontsize=6, ncol=2)
    ax[0].set_title(_t("(a) achieved D-optimality", "(a) D-最优性达成率"))

    comp = df[df.method == "Ours (submodular)"].groupby("budget")[["n_struct", "n_phys", "n_sem"]].mean()
    ax[1].bar(comp.index, comp["n_struct"], width=2.2,
              label=_t("structural", "结构"), color="#4C72B0")
    ax[1].bar(comp.index, comp["n_phys"], width=2.2, bottom=comp["n_struct"],
              label=_t("physical", "物理"), color="#DD8452")
    ax[1].bar(comp.index, comp["n_sem"], width=2.2, bottom=comp["n_struct"] + comp["n_phys"],
              label=_t("semantic", "语义"), color="#55A868")
    ax[1].set_xlabel(_t("budget $B$", "预算 B"))
    ax[1].set_ylabel(_t("observations selected", "所选观测数"))
    ax[1].legend(fontsize=6)
    ax[1].set_title(_t("(b) modality composition", "(b) 模态构成"))
    _save(fig, os.path.join(_fdir(res), "fig_selection.pdf"))


def fig_modality(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e3_modality.csv"))
    order = [c for c in ["S", "P", "M", "S+P", "S+M", "P+M", "S+P+M"]
             if c in set(df["subset"])]
    colors = {"S": "#4C72B0", "P": "#DD8452", "M": "#55A868", "S+P": "#8172B3",
              "S+M": "#937860", "P+M": "#DA8BC3", "S+P+M": "#333333"}
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    g = df.groupby(["subset", "budget"])["gain"].agg(["mean", "std"])
    for s in order:
        m = g.loc[s]
        ax.errorbar(m.index, m["mean"], yerr=m["std"], marker="o", ms=2.8,
                    lw=1.0, capsize=1.5, color=colors[s], label=s)
    ax.set_xlabel(_t("observation budget $B$", "观测预算 B"))
    ax.set_ylabel(_t("$\\Delta\\log\\det J$ (nats)", "Δlog det J（nat）"))
    ax.set_xlim(3, 42)
    ax.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, title=_t("modalities", "模态"), title_fontsize=6.5)
    ax.set_title(_t("Modality ablation (E3)", "模态消融（E3）"))
    _save(fig, os.path.join(_fdir(res), "fig_modality.pdf"))


def fig_robust(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e4_robust.csv"))
    cols = [c for c in ["bias_naive", "bias_rob", "mse_naive", "mse_rob",
                        "precision", "recall", "f1", "rho_hat"] if c in df.columns]
    g = df.groupby("rate")[cols].median()
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35))
    fig.subplots_adjust(wspace=0.42)
    l_naive = _t("plain MLE", "朴素 MLE")
    l_ours = _t("ours (mixture)", "本文（混合）")
    if "bias_naive" in g.columns:
        ax[0].plot(g.index, g["bias_naive"], marker="o", ms=3, label=l_naive)
        ax[0].plot(g.index, g["bias_rob"], marker="s", ms=3, label=l_ours)
        ax[0].set_ylabel(_t("mean absolute bias", "平均绝对偏差"))
        ax[0].legend(fontsize=6.5)
    ax[0].set_xlabel(_t("gross-error rate $\\rho$", "粗差率 ρ"))
    ax[0].set_title(_t("(a) bias", "(a) 偏差"))

    ax[1].plot(g.index, g["mse_naive"], marker="o", ms=3, label=l_naive)
    ax[1].plot(g.index, g["mse_rob"], marker="s", ms=3, label=l_ours)
    ax[1].set_yscale("log")
    ax[1].set_xlabel(_t("gross-error rate $\\rho$", "粗差率 ρ"))
    ax[1].set_ylabel("MSE")
    ax[1].legend(fontsize=6.5)
    ax[1].set_title(_t("(b) mean squared error", "(b) 均方误差"))

    if "f1" in g.columns:
        ax[2].plot(g.index, g["f1"], marker="^", ms=3, color="#C44E52",
                   label=_t("detection $F_1$", "检测 F₁"))
    if "rho_hat" in g.columns:
        ax[2].plot(g.index, g["rho_hat"], marker="v", ms=3, color="#4C72B0",
                   ls="--", label=_t("estimated $\\hat{\\rho}$", "估计污染率 ρ"))
    ax[2].plot(g.index, g.index, color="k", lw=0.8, ls=":",
               label=_t("ideal", "理想值"))
    ax[2].set_xlabel(_t("gross-error rate $\\rho$", "粗差率 ρ"))
    ax[2].set_ylabel(_t("value", "数值"))
    ax[2].set_ylim(0, 1.05)
    ax[2].legend(fontsize=6.2, loc="upper left", framealpha=0.94,
                 edgecolor="0.75", borderpad=0.35, labelspacing=0.28)
    ax[2].set_title(_t("(c) detection", "(c) 检测"))
    _save(fig, os.path.join(_fdir(res), "fig_robust.pdf"))


def fig_scalability(res: str):
    df = pd.read_csv(os.path.join(res, "tables", "e5_scalability.csv")).sort_values("n_nodes")
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.loglog(df["n_nodes"], df["t_fim"] * 1e3, marker="o", ms=3,
              label=_t("Fisher-matrix construction", "Fisher 矩阵构造"))
    ax.loglog(df["n_nodes"], df["t_select"] * 1e3, marker="s", ms=3,
              label=_t("submodular selection", "次模选择"))
    ax.set_xlabel(_t("network size $|V|$", "网络规模 |V|"))
    ax.set_ylabel(_t("wall-clock time (ms)", "运行耗时（ms）"))
    ax.legend(fontsize=6.5)
    _save(fig, os.path.join(_fdir(res), "fig_scalability.pdf"))


def fig_cost(res: str):
    """E8: density rule vs cardinality greedy under per-modality costs."""
    df = pd.read_csv(os.path.join(res, "tables", "e8_cost_aware.csv"))
    methods = ["density", "cardinality-feasible", "cardinality"]
    names = {"density": _t("density (ours)", "密度准则（本文）"),
             "cardinality-feasible": _t("cardinality, truncated", "基数贪心（截断）"),
             "cardinality": _t("cardinality, ignoring cost", "基数贪心（忽略代价）")}
    colors = {"density": "#4C72B0", "cardinality-feasible": "#55A868",
              "cardinality": "#C44E52"}
    g = df.groupby(["budget", "method"])[["gain_per_cost", "ratio_bound"]].mean()
    budgets = sorted(df["budget"].unique())
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    fig.subplots_adjust(wspace=0.32)
    x = np.arange(len(budgets))
    w = 0.26
    for k, m in enumerate(methods):
        vals = [g.loc[(b, m), "gain_per_cost"] for b in budgets]
        ax[0].bar(x + (k - 1) * w, vals, width=w, color=colors[m],
                  label=names[m], hatch="//" if m == "cardinality" else None)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([str(int(b)) for b in budgets])
    ax[0].set_xlabel(_t("cost budget $W$", "代价预算 W"))
    ax[0].set_ylabel(_t("gain per unit cost (nats)", "单位代价增益（nat）"))
    ax[0].set_title(_t("(a) cost efficiency", "(a) 代价效率"))
    ax[0].legend(fontsize=5.6, loc="upper right", framealpha=0.94,
                 edgecolor="0.75", handlelength=1.6, borderpad=0.3, labelspacing=0.25)

    for k, m in enumerate(["density", "cardinality-feasible"]):
        vals = [100.0 * g.loc[(b, m), "ratio_bound"] for b in budgets]
        ax[1].bar(x + (k - 0.5) * 0.34, vals, width=0.34, color=colors[m],
                  label=names[m])
    ax[1].axhline(100.0, color="k", lw=0.8, ls=":")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([str(int(b)) for b in budgets])
    ax[1].set_ylim(80, 103)
    ax[1].set_xlabel(_t("cost budget $W$", "代价预算 W"))
    ax[1].set_ylabel(_t("% of fractional bound", "占分数松弛界（%）"))
    ax[1].set_title(_t("(b) distance to the relaxation bound",
                       "(b) 与松弛界的距离"))
    ax[1].legend(fontsize=5.6, loc="lower right", framealpha=0.94,
                 edgecolor="0.75", handlelength=1.6, borderpad=0.3, labelspacing=0.25)
    _save(fig, os.path.join(_fdir(res), "fig_cost.pdf"))


def fig_redundancy(res: str):
    """E7: bias and MSE against contamination for 4x and 13x over-determination."""
    df = pd.read_csv(os.path.join(res, "tables", "e7_redundancy.csv"))
    g = df.groupby(["n_struct", "rate"])[["bias", "mse"]].median()
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    fig.subplots_adjust(wspace=0.34)
    for ns, col, mk in ((12, "#C44E52", "o"), (39, "#4C72B0", "s")):
        if (ns, 0.0) not in g.index:
            continue
        gg = g.loc[ns]
        lab = _t(f"{ns} structural obs ({ns // 3}x)",
                 f"{ns} 条结构观测（{ns // 3}×）")
        ax[0].plot(gg.index, gg["bias"], marker=mk, ms=3.2, color=col, lw=1.0, label=lab)
        ax[1].plot(gg.index, gg["mse"], marker=mk, ms=3.2, color=col, lw=1.0, label=lab)
    ax[0].set_xlabel(_t("gross-error rate $\\rho$", "粗差率 ρ"))
    ax[0].set_ylabel(_t("median absolute bias", "中位绝对偏差"))
    ax[0].legend(fontsize=6.2)
    ax[0].set_title(_t("(a) bias", "(a) 偏差"))
    ax[1].set_xlabel(_t("gross-error rate $\\rho$", "粗差率 ρ"))
    ax[1].set_ylabel("MSE")
    ax[1].legend(fontsize=6.2)
    ax[1].set_title(_t("(b) mean squared error", "(b) 均方误差"))
    _save(fig, os.path.join(_fdir(res), "fig_redundancy.pdf"))


def make_figures(res: str) -> None:
    os.makedirs(os.path.join(res, "figures"), exist_ok=True)
    for f in (fig_crlb, fig_selection, fig_cost, fig_modality, fig_robust,
              fig_redundancy, fig_scalability):
        try:
            f(res)
        except FileNotFoundError as exc:
            print(f"skip {f.__name__}: {exc}")
        except Exception as exc:                      # pragma: no cover
            print(f"failed {f.__name__}: {exc}")
