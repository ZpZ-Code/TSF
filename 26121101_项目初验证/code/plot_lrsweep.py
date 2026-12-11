"""Figure 2 (diagnostic): clean-stream gain vs. supervision-contamination effect on the faulty
channel, ETTh1, across learning rates. Validation-selected settings from the main grid are
marked with a ring. Reads results/unit_contrasts_lrsweep_ETTh1.csv.gz."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR  # noqa: E402
from analyze import COLORS  # noqa: E402

S = pd.read_csv(os.path.join(RES_DIR, "unit_contrasts_lrsweep_ETTh1.csv.gz"))
HP = json.load(open(os.path.join(RES_DIR, "hp_selected.json")))["ETTh1"]
d = S[S.group == "fault_ch"]
agg = d.groupby(["method", "variant"]).agg(gain=("clean_gain_whole_pct", "mean"), sup=("supervision", "mean"),
                                           sup_sd=("supervision", "std")).reset_index()
agg["lr"] = agg.variant.str.extract(r"lr([0-9.e-]+)")[0].astype(float)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, ax = plt.subplots(figsize=(6.4, 4.0))
labels = {"Huber": "Huber (δ=0.1)"}
rows = []
for m in ["Naive", "Huber", "Naive-indep", "TAFAS-Full", "COSA-Full"]:
    x = agg[agg.method == m].sort_values("lr")
    ax.plot(x.gain, x.sup, "-o", color=COLORS[m], lw=1.6, ms=5, label=labels.get(m, m),
            markeredgecolor="white", markeredgewidth=1.0)
    for r in x.itertuples():
        ax.annotate(f"{r.lr:g}", (r.gain, r.sup), textcoords="offset points", xytext=(4, 3), fontsize=6,
                    color="#666666")
        rows.append(dict(method=m, lr=r.lr, clean_gain_pct=r.gain, supervision_fault_ch=r.sup, sd=r.sup_sd))
    if m != "Huber":
        sel = x[x.lr == HP[m]["lr"]]
        ax.plot(sel.gain, sel.sup, "o", ms=11, mfc="none", mec=COLORS[m], mew=1.2)
ax.axhline(0, color="#999999", lw=0.6)
ax.axvline(0, color="#999999", lw=0.6)
ax.set_xlabel("Clean-stream MSE gain vs Frozen, whole test split (%)")
ax.set_ylabel("Faulty-channel MSE(Both) − MSE(Input-only)")
ax.set_title("ETTh1 learning-rate sweep (diagnostic, n=9 units/point; ring = validation-selected lr)",
             fontsize=8, loc="left")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_lrsweep_gain_vs_supervision_ETTh1.png"), dpi=160)
pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "fig2_lrsweep_data.csv"), index=False)
