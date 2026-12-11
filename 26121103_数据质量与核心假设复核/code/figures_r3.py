"""Round-03 figures (data behind each figure saved next to it as CSV).
fig1: fault-channel DiD (Both, event window, MSE, % of Frozen Clean) per independent unit, by method and data
fig2: Clean gain vs fault-channel DiD per method (independent-unit means with 95% CI where n >= 2)
fig3: single-component decomposition after the actual drain (online continuation 4H on clean streams, Both)"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR  # noqa: E402

FAM = ["ETTh1", "WeatherClean", "SynVAR"]
FAM_T = {"ETTh1": "ETTh1 (1 block)", "WeatherClean": "Weather, cleaned (4 blocks)", "SynVAR": "Synthetic VAR (10 series)"}
METH = ["Naive", "Huber", "TAFAS-Full", "COSA-Full"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # categorical slots 1-4, fixed order
PRIM = "primary: one event per independent unit"
S = pd.read_csv(os.path.join(RES_DIR, "C_summary_independent_units.csv"))
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def row(value, fam, m, scen="Both", window="event", group="fault", sset=PRIM):
    d = S[(S.value == value) & (S.family == fam) & (S.method == m) & (S.scenario == scen) & (S.window == window)
          & (S.group == group) & (S.metric == "mse") & (S.set == sset)]
    return d.iloc[0] if len(d) else None


# ---- fig1
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
recs = []
for ax, fam in zip(axes, FAM):
    for i, m in enumerate(METH):
        r = row("DiD_pct", fam, m)
        if r is None:
            continue
        units = [(u.split(":")[0], float(u.split(":")[1])) for u in r["units"].split(";")]
        xs = i + np.linspace(-0.15, 0.15, len(units)) if len(units) > 1 else [i]
        ax.scatter(xs, [v for _, v in units], s=14, color="#9c9c9c", zorder=2, linewidths=0)
        ax.plot([i - 0.25, i + 0.25], [r["mean"], r["mean"]], color=INK, lw=2, zorder=3)
        if r["n_units"] > 1:
            ax.plot([i, i], [r["ci_lo"], r["ci_hi"]], color=INK, lw=1.2, zorder=3)
        for u, v in units:
            recs.append(dict(family=fam, method=m, unit=u, DiD_fault_pct=v, mean=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"]))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(METH)))
    ax.set_xticklabels(["Naive", "Huber", "TAFAS", "COSA"])
    ax.set_title(FAM_T[fam], fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
axes[0].set_ylabel("Fault-channel DiD, Both, event window\n(% of Frozen Clean MSE)")
fig.suptitle("Extra contamination risk on the faulted channel, per independent unit (dots), mean and 95% CI (bar)",
             fontsize=9.5, color=INK)
fig.text(0.01, 0.005, "Gray dot = one independent unit (seeds averaged). ETTh1 has a single unit: no interval. Weather n=4: interval unstable.",
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(os.path.join(FIG_DIR, "fig1_fault_channel_DiD_units.png"), dpi=200)
pd.DataFrame(recs).to_csv(os.path.join(FIG_DIR, "fig1_data.csv"), index=False)
plt.close(fig)

# ---- fig2
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
recs = []
for ax, fam in zip(axes, FAM):
    for i, m in enumerate(METH):
        g = row("gain_clean_pct", fam, m, group="all")
        d = row("DiD_pct", fam, m, group="fault")
        if g is None or d is None:
            continue
        ax.scatter([g["mean"]], [d["mean"]], s=36, color=SERIES[i], zorder=3, edgecolors="white", linewidths=1.5, label=m)
        if g["n_units"] > 1:
            ax.plot([g["ci_lo"], g["ci_hi"]], [d["mean"]] * 2, color=SERIES[i], lw=1, zorder=2)
            ax.plot([g["mean"]] * 2, [d["ci_lo"], d["ci_hi"]], color=SERIES[i], lw=1, zorder=2)
        recs.append(dict(family=fam, method=m, clean_gain_all_pct=g["mean"], gain_ci_lo=g["ci_lo"], gain_ci_hi=g["ci_hi"],
                         DiD_fault_pct=d["mean"], DiD_ci_lo=d["ci_lo"], DiD_ci_hi=d["ci_hi"]))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(FAM_T[fam], fontsize=9, color=INK)
    ax.set_xlabel("Clean gain, event window, all channels (%)")
    ax.grid(color=GRID, lw=0.6)
axes[0].set_ylabel("Fault-channel DiD, Both (%)")
axes[0].legend(frameon=False, fontsize=8, loc="best")
fig.suptitle("Normal-stream gain versus extra contamination risk (independent-unit means; lines = 95% CI where n >= 2)",
             fontsize=9.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(FIG_DIR, "fig2_gain_vs_fault_DiD.png"), dpi=200)
pd.DataFrame(recs).to_csv(os.path.join(FIG_DIR, "fig2_data.csv"), index=False)
plt.close(fig)

# ---- fig3
p = os.path.join(RES_DIR, "D_probe_summary.csv")
if os.path.exists(p):
    P = pd.read_csv(p)
    parts = [("K_total", "total (contaminated − clean)"), ("K_param_part", "parameters"), ("K_opt_part", "optimizer"),
             ("K_mem_part", "memory / context")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    recs = []
    for ax, fam in zip(axes, FAM):
        for i, m in enumerate(METH):
            for j, (v, lab) in enumerate(parts):
                x = P[(P.value == v) & (P.family == fam) & (P.method == m) & (P.scenario == "Both") & (P.window == "actual")
                      & (P.group == "all") & (P.set == "primary")]
                if not len(x):
                    continue
                x = x.iloc[0]
                pos = i + (j - 1.5) * 0.19
                ax.bar(pos, x["mean"], width=0.17, color=SERIES[j], label=lab if (i == 0 and fam == "ETTh1") else None,
                       edgecolor="white", linewidth=0.5)
                if x["n_units"] > 1:
                    ax.plot([pos, pos], [x["ci_lo"], x["ci_hi"]], color=INK, lw=0.8)
                recs.append(dict(family=fam, method=m, part=v, mean=x["mean"], ci_lo=x["ci_lo"], ci_hi=x["ci_hi"], n=x["n_units"]))
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(METH)))
        ax.set_xticklabels(["Naive", "Huber", "TAFAS", "COSA"])
        ax.set_title(FAM_T[fam], fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Residual after actual drain, 4H online\n(% of Frozen Clean MSE, all channels)")
    fig.legend(frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.suptitle("Where the post-drain residual sits: change when one state component is swapped back to the Clean run (Both)",
                 fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(os.path.join(FIG_DIR, "fig3_post_drain_component_swap.png"), dpi=200)
    pd.DataFrame(recs).to_csv(os.path.join(FIG_DIR, "fig3_data.csv"), index=False)
    plt.close(fig)
print("figures done")
