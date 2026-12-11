"""Round 01 analysis: recompute every reported number from the raw per-origin errors.

  python analyze.py main     # tables T1-T6 + figures from run_manifest_main.csv
  python analyze.py sens     # sensitivity table from run_manifest_sens.csv (+ Clean of each fault tag)

Statistical unit = one (model seed, event) pair; 3 seeds x 3 pre-registered events = 9
paired units per stream. Overlapping forecast windows are NOT treated as replicates: each
unit contributes one number per metric (a mean over its segment).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from common import CFG, FIG_DIR, H, L, RAW_DIR, RES_DIR, origins
from tsf.faults import Event, phase_ranges

O0 = origins("test")[0]
METHODS = CFG["methods"]
ADAPT = [m for m in METHODS if m != "Frozen"]
SCEN = CFG["scenarios"]


def load(kind):
    man = pd.read_csv(os.path.join(RES_DIR, f"run_manifest_{kind}.csv"))
    ev = pd.read_csv(os.path.join(RES_DIR, "events.csv"))
    cache = {}
    for r in man.itertuples():
        d = np.load(os.path.join(RAW_DIR, r.raw_file))
        cache[(r.stream, r.seed, r.method, r.scenario, r.fault, r.event)] = {
            "mse": d["mse"], "mae": d["mae"], **{k: d[k] for k in d.files if k.startswith("diag_")}}
    return man, ev, cache


def events_of(ev, stream, fault):
    d = ev[(ev.stream == stream) & (ev.fault_tag == fault)].sort_values("event_id")
    return [Event(int(r.event_id), int(r.event_seed), int(r.channel), int(r.start), int(r.duration), int(r.sign),
                  float(r.magnitude), r.operator) for r in d.itertuples()]


def seg(arr, rng, chans):
    a, b = rng
    return arr[a - O0:b - O0 + 1][:, chans]


def groups(C, c):
    return {"all": list(range(C)), "fault_ch": [c], "healthy": [k for k in range(C) if k != c]}


def unit_metrics(cache, ev, kind_fault, streams):
    """Long table: one row per (stream, seed, event, method, segment, group, scenario) risk."""
    rows = []
    for st in streams:
        for e in events_of(ev, st, kind_fault):
            ph = phase_ranges(e, L, H)
            for seed in CFG["model_seeds"]:
                for m in METHODS:
                    for sc in SCEN:
                        key = (st, seed, m, sc, kind_fault, -1 if sc == "Clean" else e.event_id)
                        if key not in cache:
                            continue
                        r = cache[key]
                        C = r["mse"].shape[1]
                        for gname, ch in groups(C, e.channel).items():
                            for pname in ("event", "fault", "drain", "post", "pre"):
                                rows.append(dict(stream=st, seed=seed, event=e.event_id, method=m, scenario=sc,
                                                 segment=pname, group=gname,
                                                 mse=float(seg(r["mse"], ph[pname], ch).mean()),
                                                 mae=float(seg(r["mae"], ph[pname], ch).mean()),
                                                 cum_mse=float(seg(r["mse"], ph[pname], ch).mean(1).sum())))
                            # offline diagnosis: snapshot states evaluated on identical clean inputs
                            for lab, t in (("diag_e+H", e.end + H), ("diag_e+L+H", e.end + L + H)):
                                k = f"diag_{t}"
                                if k in r:
                                    rows.append(dict(stream=st, seed=seed, event=e.event_id, method=m, scenario=sc,
                                                     segment=lab, group=gname, mse=float(r[k][:, ch].mean()),
                                                     mae=np.nan, cum_mse=float(r[k][:, ch].mean(1).sum())))
    return pd.DataFrame(rows)


def contrasts(U):
    """Per unit: the five quantities of the instruction, for every segment/group."""
    P = U.pivot_table(index=["stream", "seed", "event", "segment", "group", "method"], columns="scenario",
                      values=["mse", "cum_mse"]).reset_index()
    P.columns = ["_".join([c for c in col if c]).replace("-", "_") for col in P.columns]
    fz = P[P.method == "Frozen"].set_index(["stream", "seed", "event", "segment", "group"])
    out = []
    for r in P.itertuples(index=False):
        k = (r.stream, r.seed, r.event, r.segment, r.group)
        f = fz.loc[k]
        g = r._asdict()
        cl, bo = g.get("mse_Clean"), g.get("mse_Both")
        ii, fb = g.get("mse_Input_only"), g.get("mse_Feedback_only")
        out.append(dict(
            stream=r.stream, seed=r.seed, event=r.event, segment=r.segment, group=r.group, method=r.method,
            R_clean=cl, R_both=bo, R_input=ii, R_feedback=fb,
            gain_clean=f["mse_Clean"] - cl,
            vs_frozen_both=bo - f["mse_Both"],
            excess=(bo - cl) - (f["mse_Both"] - f["mse_Clean"]),
            supervision=bo - ii if ii is not None else np.nan,
            interaction=bo - ii - fb + cl if (ii is not None and fb is not None) else np.nan,
            both_minus_clean=bo - cl,
            cum_both_minus_clean=g.get("cum_mse_Both") - g.get("cum_mse_Clean"),
        ))
    return pd.DataFrame(out)


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def fmt(m, s, n_pos=None, n=None, d=4):
    t = f"{m:+.{d}f} ± {s:.{d}f}"
    if n_pos is not None:
        t += f" ({n_pos}/{n})"
    return t


def table(D, value, segment, group, methods, streams, with_pos=True):
    d = D[(D.segment == segment) & (D.group == group)]
    lines = ["| Method | " + " | ".join(streams) + " |", "|---|" + "---|" * len(streams)]
    for m in methods:
        cells = []
        for st in streams:
            x = d[(d.method == m) & (d.stream == st)][value].dropna()
            cells.append(fmt(x.mean(), x.std(ddof=1), int((x > 0).sum()), len(x)) if with_pos else fmt(x.mean(), x.std(ddof=1)))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def clean_whole_stream(cache, streams):
    rows = []
    for st in streams:
        for seed in CFG["model_seeds"]:
            fr = cache[(st, seed, "Frozen", "Clean", "main_bias0.5_D4H", -1)]
            for m in METHODS:
                r = cache[(st, seed, m, "Clean", "main_bias0.5_D4H", -1)]
                rows.append(dict(stream=st, seed=seed, method=m, mse=r["mse"].mean(), mae=r["mae"].mean(),
                                 gain_mse=fr["mse"].mean() - r["mse"].mean(),
                                 rel_gain_pct=100 * (fr["mse"].mean() - r["mse"].mean()) / fr["mse"].mean()))
    return pd.DataFrame(rows)


def whole_stream_both(cache, ev, streams, fault):
    rows = []
    for st in streams:
        for e in events_of(ev, st, fault):
            for seed in CFG["model_seeds"]:
                for m in METHODS:
                    b = cache[(st, seed, m, "Both", fault, e.event_id)]["mse"].mean()
                    c = cache[(st, seed, m, "Clean", fault, -1)]["mse"].mean()
                    rows.append(dict(stream=st, seed=seed, event=e.event_id, method=m, R_both=b, R_clean=c))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
COLORS = {"Frozen": "#666666", "Naive": "#257de0", "Huber": "#f47230", "TAFAS-Full": "#00b894",
          "COSA-Full": "#f2a600", "Naive-indep": "#ee7fac"}


def curves(cache, ev, streams, fault, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    fig, axes = plt.subplots(len(streams), 2, figsize=(9, 2.4 * len(streams)), sharex=True)
    rows = []
    for i, st in enumerate(streams):
        evs = events_of(ev, st, fault)
        for j, gname in enumerate(["fault_ch", "healthy"]):
            ax = axes[i, j]
            for m in METHODS:
                traces = []
                for e in evs:
                    ph = phase_ranges(e, L, H)
                    a, b = ph["pre"][0], ph["post"][1]
                    for seed in CFG["model_seeds"]:
                        C = cache[(st, seed, m, "Clean", fault, -1)]["mse"].shape[1]
                        ch = groups(C, e.channel)[gname]
                        bo = cache[(st, seed, m, "Both", fault, e.event_id)]["mse"][a - O0:b - O0 + 1][:, ch].mean(1)
                        cl = cache[(st, seed, m, "Clean", fault, -1)]["mse"][a - O0:b - O0 + 1][:, ch].mean(1)
                        traces.append(bo - cl)
                tr = np.mean(traces, 0)
                rel = np.arange(len(tr)) + (ph["pre"][0] - e.start)
                for rr, v in zip(rel, tr):
                    rows.append(dict(stream=st, group=gname, method=m, t_minus_s=int(rr), both_minus_clean_mse=float(v)))
                ax.plot(rel, tr, color=COLORS[m], lw=1.6 if m != "Frozen" else 1.2,
                        ls="--" if m == "Frozen" else "-", label=m)
            e = evs[0]
            D = e.duration
            for x0, lab, ha in ((-H, "s−H", "right"), (0, "s", "left"), (D - 1, "e", "center"),
                                (D - 1 + L + H, "e+L+H", "center")):
                ax.axvline(x0, color="#bbbbbb", lw=0.8, ls=":")
                ax.text(x0 + (-2 if ha == "right" else 2 if ha == "left" else 0), 1.0, lab,
                        transform=ax.get_xaxis_transform(), fontsize=7, color="#666666", ha=ha, va="bottom")
            ax.axhline(0, color="#999999", lw=0.6)
            ax.set_title(f"{st} · {'faulty channel' if gname == 'fault_ch' else 'healthy channels'}", fontsize=8,
                         loc="left", color="#191919")
            if j == 0:
                ax.set_ylabel("MSE(Both) − MSE(Clean)")
    for ax in axes[-1]:
        ax.set_xlabel("prediction origin − fault start s")
    axes[0, 1].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Per-origin MSE(Both) − MSE(Clean), mean of 9 seed×event units; bias 0.5σ, D=4H, H=24, L=96. "
                 "Note: healthy-channel panels use a ~100× smaller y-scale.", fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    pd.DataFrame(rows).to_csv(path.replace(".png", "_data.csv").replace(FIG_DIR, RES_DIR), index=False)


# --------------------------------------------------------------------------------------
def main_analysis():
    man, ev, cache = load("main")
    streams = CFG["streams"]
    fault = "main_bias0.5_D4H"
    U = unit_metrics(cache, ev, fault, streams)
    U.to_csv(os.path.join(RES_DIR, "unit_risks_main.csv.gz"), index=False)
    D = contrasts(U)
    D.to_csv(os.path.join(RES_DIR, "unit_contrasts_main.csv.gz"), index=False)

    out = []
    # T1 normal adaptation (whole test stream, Clean)
    W = clean_whole_stream(cache, streams)
    W.to_csv(os.path.join(RES_DIR, "T1_clean_whole_stream_per_seed.csv"), index=False)
    out.append("## T1 Clean stream, whole test split: MSE / MAE (mean ± std over 3 model seeds) and gain vs Frozen\n")
    lines = ["| Method | " + " | ".join(f"{s} MSE | {s} MAE | {s} gain% (n>0)" for s in streams) + " |",
             "|---|" + "---|---|---|" * len(streams)]
    for m in METHODS:
        cells = []
        for st in streams:
            x = W[(W.method == m) & (W.stream == st)]
            cells += [f"{x.mse.mean():.4f} ± {x.mse.std(ddof=1):.4f}", f"{x.mae.mean():.4f} ± {x.mae.std(ddof=1):.4f}",
                      f"{x.rel_gain_pct.mean():+.2f}% ({int((x.gain_mse > 0).sum())}/3)"]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    out.append("\n".join(lines))

    # T2 four-scenario risks on the event window (all channels)
    out.append("\n\n## T2 Event-window risk (origins s−H … e+L+H+4H−1), all channels, mean ± std over 9 units\n")
    d = D[(D.segment == "event") & (D.group == "all")]
    lines = ["| Stream | Method | Clean | Input-only | Feedback-only | Both |", "|---|---|---|---|---|---|"]
    for st in streams:
        for m in METHODS:
            x = d[(d.stream == st) & (d.method == m)]
            lines.append(f"| {st} | {m} | " + " | ".join(f"{x[c].mean():.4f} ± {x[c].std(ddof=1):.4f}"
                                                         for c in ["R_clean", "R_input", "R_feedback", "R_both"]) + " |")
    out.append("\n".join(lines))

    for title, val, segm, grp in [
        ("T3a Contamination-specific excess risk [R_m(Both)−R_m(Clean)]−[R_F(Both)−R_F(Clean)], event window, ALL channels", "excess", "event", "all"),
        ("T3b same, FAULTY channel", "excess", "event", "fault_ch"),
        ("T3c same, HEALTHY channels", "excess", "event", "healthy"),
        ("T3d Risk vs Frozen under Both, R_m(Both)−R_F(Both), event window, all channels", "vs_frozen_both", "event", "all"),
        ("T4a Supervision-contamination effect R_m(Both)−R_m(Input-only), event window, all channels", "supervision", "event", "all"),
        ("T4b Interaction Both−Input−Feedback+Clean, event window, all channels", "interaction", "event", "all"),
        ("T5a Post-drain damage: mean per-origin MSE(Both)−MSE(Clean), origins e+L+H … +4H−1, ALL channels", "both_minus_clean", "post", "all"),
        ("T5b same, FAULTY channel", "both_minus_clean", "post", "fault_ch"),
        ("T5c same, HEALTHY channels", "both_minus_clean", "post", "healthy"),
        ("T5d Cumulative post-drain excess (sum over 4H origins), all channels", "cum_both_minus_clean", "post", "all"),
        ("T5e Fault-phase excess (origins s−H … e), HEALTHY channels: Both−Clean", "both_minus_clean", "fault", "healthy"),
        ("T5f Drain-phase excess (origins e+1 … e+L+H−1), HEALTHY channels: Both−Clean", "both_minus_clean", "drain", "healthy"),
        ("T6a Offline state diagnosis at t=e+H: same clean inputs (4H origins), state(Both)−state(Clean), all channels", "both_minus_clean", "diag_e+H", "all"),
        ("T6b same at t=e+H, HEALTHY channels", "both_minus_clean", "diag_e+H", "healthy"),
        ("T6c Offline state diagnosis at t=e+L+H, all channels", "both_minus_clean", "diag_e+L+H", "all"),
        ("T6d same at t=e+L+H, HEALTHY channels", "both_minus_clean", "diag_e+L+H", "healthy"),
    ]:
        methods = ADAPT if val in ("excess", "vs_frozen_both") else METHODS
        out.append(f"\n\n## {title}\nmean ± std over 9 units (n>0 / n)\n")
        out.append(table(D, val, segm, grp, methods, streams))

    # whole-stream dilution
    WB = whole_stream_both(cache, ev, streams, fault)
    WB["diff"] = WB.R_both - WB.R_clean
    out.append("\n\n## T7 Whole test split MSE(Both)−MSE(Clean) (one 4H event in ~2857 origins)\n")
    lines = ["| Method | " + " | ".join(streams) + " |", "|---|" + "---|" * len(streams)]
    for m in METHODS:
        lines.append(f"| {m} | " + " | ".join(fmt(WB[(WB.method == m) & (WB.stream == s)]["diff"].mean(),
                                                  WB[(WB.method == m) & (WB.stream == s)]["diff"].std(ddof=1), d=5)
                                              for s in streams) + " |")
    out.append("\n".join(lines))

    # complexity
    cx = man[man.scenario == "Clean"].groupby(["stream", "method"]).agg(
        n_trainable=("n_trainable", "first"), n_feedback=("n_feedback", "mean"), n_optimizer_steps=("n_updates", "mean"),
        update_ms_per_feedback=("update_ms_per_feedback", "mean"), wall_s=("wall_s", "mean"),
        block_sizes=("block_sizes", "first")).reset_index()
    cx.to_csv(os.path.join(RES_DIR, "T8_complexity.csv"), index=False)
    out.append("\n\n## T8 Complexity (Clean runs, mean over seeds; CPU, 1 thread)\n")
    out.append(md(cx.round(3)))

    with open(os.path.join(RES_DIR, "tables_main.md"), "w") as f:
        f.write("# Round 01 main tables (auto-generated by code/analyze.py)\n\n"
                "Scale: train-standardized. Unit = (model seed, event), 3×3 = 9 per stream. "
                "Positive excess/damage = worse than the matched reference.\n\n" + "\n".join(out) + "\n")
    os.makedirs(FIG_DIR, exist_ok=True)
    curves(cache, ev, streams, fault, os.path.join(FIG_DIR, "fig1_both_minus_clean_curves.png"))
    print(open(os.path.join(RES_DIR, "tables_main.md")).read())


def lrsweep_analysis():
    """Diagnostic dose-response; Frozen reference taken from the main runs (same seeds/events)."""
    _, ev, cmain = load("main")
    man = pd.read_csv(os.path.join(RES_DIR, "run_manifest_lrsweep.csv"))
    fault = "main_bias0.5_D4H"
    evs = events_of(ev, "ETTh1", fault)
    rows = []
    for (meth, var), g in man.groupby(["method", "variant"]):
        R = {(r.seed, r.scenario, r.event): np.load(os.path.join(RAW_DIR, r.raw_file)) for r in g.itertuples()}
        for seed in CFG["model_seeds"]:
            fz_cl = cmain[("ETTh1", seed, "Frozen", "Clean", fault, -1)]["mse"]
            cl = R[(seed, "Clean", -1)]["mse"]
            whole_gain = 100 * (fz_cl.mean() - cl.mean()) / fz_cl.mean()
            for e in evs:
                ph = phase_ranges(e, L, H)
                fz_bo = cmain[("ETTh1", seed, "Frozen", "Both", fault, e.event_id)]["mse"]
                bo = R[(seed, "Both", e.event_id)]["mse"]
                ii = R[(seed, "Input-only", e.event_id)]["mse"]
                for gname, ch in groups(cl.shape[1], e.channel).items():
                    ev_ = lambda a, p="event": seg(a, ph[p], ch).mean()
                    rows.append(dict(method=meth, variant=var, seed=seed, event=e.event_id, group=gname,
                                     clean_gain_whole_pct=whole_gain,
                                     excess=(ev_(bo) - ev_(cl)) - (ev_(fz_bo) - ev_(fz_cl)),
                                     supervision=ev_(bo) - ev_(ii),
                                     input_only_minus_clean=ev_(ii) - ev_(cl),
                                     frozen_both_minus_clean=ev_(fz_bo) - ev_(fz_cl),
                                     post_both_minus_clean=ev_(bo, "post") - ev_(cl, "post")))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(RES_DIR, "unit_contrasts_lrsweep_ETTh1.csv.gz"), index=False)
    out = ["# DIAGNOSTIC learning-rate sweep on ETTh1 (not used for selection or ranking)\n",
           "Main fault (bias 0.5σ, D=4H). Unit = (seed, event), n=9; mean ± std (n>0/9). "
           "clean_gain = whole-test-split relative MSE gain vs Frozen on the Clean stream (per seed, n=3).\n"]
    cols = ["excess", "supervision", "post_both_minus_clean"]
    for gname in ["all", "fault_ch", "healthy"]:
        out.append(f"\n## channel group: {gname}\n")
        out.append("| method | variant | clean gain % | excess | supervision (Both−Input) | post-drain Both−Clean | ratio supervision / Frozen input damage |")
        out.append("|---|---|---|---|---|---|---|")
        d = S[S.group == gname]
        for (meth, var), x in d.groupby(["method", "variant"], sort=False):
            cg = x.groupby("seed").clean_gain_whole_pct.first()
            den = x.frozen_both_minus_clean.mean()
            ratio = x.supervision.mean() / den if abs(den) > 1e-9 else float("nan")
            out.append(f"| {meth} | {var.replace('__lr', '')} | {cg.mean():+.2f} ± {cg.std(ddof=1):.2f} | " +
                       " | ".join(fmt(x[c].mean(), x[c].std(ddof=1), int((x[c] > 0).sum()), len(x)) for c in cols) +
                       (f" | {ratio:+.2f} |" if np.isfinite(ratio) else " | n/a (Frozen input damage = 0) |"))
    with open(os.path.join(RES_DIR, "tables_lrsweep_ETTh1.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


def sens_analysis():
    man, ev, cache = load("sens")
    rows = []
    tags = [f["tag"] for f in CFG["sensitivity_faults_ETTh1"]]
    U = pd.concat([unit_metrics(cache, ev, tag, ["ETTh1"]).assign(fault=tag) for tag in tags])
    out = ["# ETTh1 sensitivity (auto-generated). Unit = (seed, event), 9 per setting; mean ± std (n>0/n)\n"]
    for tag in tags:
        u = U[U.fault == tag].drop(columns="fault")
        P = u.pivot_table(index=["stream", "seed", "event", "segment", "group", "method"], columns="scenario",
                          values="mse").reset_index()
        fz = P[P.method == "Frozen"].set_index(["stream", "seed", "event", "segment", "group"])
        P = P.join(fz[["Clean", "Both"]].rename(columns={"Clean": "F_clean", "Both": "F_both"}),
                   on=["stream", "seed", "event", "segment", "group"])
        P["excess"] = (P["Both"] - P["Clean"]) - (P["F_both"] - P["F_clean"])
        P["supervision"] = P["Both"] - P["Input-only"]
        P["both_minus_clean"] = P["Both"] - P["Clean"]
        P["fault"] = tag
        rows.append(P)
    S = pd.concat(rows)
    S.to_csv(os.path.join(RES_DIR, "unit_contrasts_sens.csv.gz"), index=False)
    for val, segm, grp, title in [("excess", "event", "all", "Contamination-specific excess, event window, all channels"),
                                  ("excess", "event", "healthy", "Contamination-specific excess, event window, healthy channels"),
                                  ("supervision", "event", "all", "Supervision effect Both−Input-only, event window, all channels"),
                                  ("both_minus_clean", "post", "all", "Post-drain Both−Clean, all channels")]:
        out.append(f"\n## {title}\n")
        d = S[(S.segment == segm) & (S.group == grp)]
        methods = ADAPT if val == "excess" else METHODS
        lines = ["| Method | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
        for m in methods:
            cells = []
            for tag in tags:
                x = d[(d.method == m) & (d.fault == tag)][val].dropna()
                cells.append(fmt(x.mean(), x.std(ddof=1), int((x > 0).sum()), len(x)))
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        out.append("\n".join(lines))
    with open(os.path.join(RES_DIR, "tables_sensitivity_ETTh1.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    {"main": main_analysis, "sens": sens_analysis, "lrsweep": lrsweep_analysis}[sys.argv[1]]()
