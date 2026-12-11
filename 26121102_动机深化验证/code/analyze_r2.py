"""Round-02 analysis -> results/*.csv(.gz), results/tables_r2.md, figures/*.png

Statistical unit: one (model seed, event) pair; events are the independent units for
consistency claims (per-event mean over the 3 seeds, then mean / sd / #positive over the 6
events). Seeds of the same event are never counted as independent samples.

Per window w and channel group g (fault channel / healthy channels / all), E_m[S] is the mean
per-origin, per-channel MSE vs z of method m in scenario S. Contrasts (method m, Frozen F):
  clean_risk   = E_m[Clean] - E_F[Clean]                      (< 0: normal-stream gain)
  both_risk    = E_m[Both]  - E_F[Both]
  DiD          = both_risk - clean_risk = (E_m[Both]-E_m[Clean]) - (E_F[Both]-E_F[Clean])
  both_m_input = E_m[Both] - E_m[Input-only]                  (supervision-contamination effect)
  inter        = E_m[Both] - E_m[Input-only] - E_m[Feedback-only] + E_m[Clean]
  fb_only      = E_m[Feedback-only] - E_m[Clean]
Relative versions divide by E_F[Clean] on the same window/group (x100, %).
Windows: pre [s-H-96, s-H-1], fault [s-H, e], drain_nom [e+1, e+L+H-1], post_nom [e+L+H, +4H-1],
event [s-H, e+L+H+4H-1]; post_act [T_act, T_act+4H-1] with T_act the audited actual drain of the
scenario run (censored when it does not fit in the test split).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from common import CFG, FIG_DIR, H, L, RAW_DIR, RES_DIR, origins
from tsf.audit import drain_audit

MAIN = "main_bias0.5_D4H"
SENS = CFG["sensitivity_fault"]["tag"]
SC = ["Clean", "Input-only", "Feedback-only", "Both"]
ORDER = ["Frozen", "Naive", "Huber-sameLR", "Huber-indepLR", "Naive-indep", "TAFAS-Full", "TAFAS-Partial",
         "TAFAS-Full2x", "COSA-Full", "COSA-Partial", "COSA-Full2x", "Frozen-filter", "Naive-filter"]
EV = pd.read_csv(os.path.join(RES_DIR, "events.csv"))
MAN = None


def manifest():
    global MAN
    if MAN is None:
        MAN = pd.read_csv(os.path.join(RES_DIR, "run_manifest_main.csv"))
    return MAN


class Runs:
    """Lazy cache of per-origin errors / audits of one config."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.m = manifest()[manifest().cfg == cfg]
        self.ds = self.m.dataset.iloc[0]
        self.O0 = origins(self.ds, "test")[0]
        self.last = origins(self.ds, "test")[-1]
        self._c = {}

    def get(self, seed, method, scen, fault, ev):
        key = (seed, method, scen, fault if scen != "Clean" else MAIN, ev if scen != "Clean" else -1)
        if key not in self._c:
            r = self.m[(self.m.seed == seed) & (self.m.method == method) & (self.m.scenario == key[2]) &
                       (self.m.fault == key[3]) & (self.m.event == key[4])]
            if len(r) != 1:
                self._c[key] = None
            else:
                d = np.load(os.path.join(RAW_DIR, r.raw_file.iloc[0]))
                self._c[key] = {"mse": d["mse"], **{k[6:]: d[k] for k in d.files if k.startswith("audit_")}}
        return self._c[key]

    def seg(self, run, a, b, chans):
        a, b = max(a, self.O0), min(b, self.last)
        if run is None or b < a:
            return np.nan
        return float(run["mse"][a - self.O0:b - self.O0 + 1][:, chans].mean())


def ev_rows(ds, fault):
    return EV[(EV.dataset == ds) & (EV.fault_tag == fault)].sort_values("event_id")


def windows(r, T_act=None):
    s, e = int(r.start), int(r.end)
    w = {"pre": (s - H - 96, s - H - 1), "fault": (s - H, e), "drain_nom": (e + 1, e + L + H - 1),
         "post_nom": (e + L + H, e + L + H + 4 * H - 1), "event": (s - H, e + L + H + 4 * H - 1)}
    if T_act is not None:
        w["post_act"] = (T_act, T_act + 4 * H - 1)
        w["drain_act"] = (e + 1, T_act - 1)
    return w


# --------------------------------------------------------------------------------------
def units(cfg, fault=MAIN):
    """Unit-level table: one row per (seed, method, event, window, group)."""
    R = Runs(cfg)
    C = R.get(0, "Frozen", "Clean", fault, -1)["mse"].shape[1]
    methods = [m for m in ORDER if m in set(R.m.method)]
    rows, drains = [], []
    for _, r in ev_rows(R.ds, fault).iterrows():
        k = int(r.event_id)
        groups = {"fault_ch": [int(r.channel)], "healthy": [c for c in range(C) if c != int(r.channel)],
                  "all": list(range(C))}
        for seed in CFG["model_seeds"]:
            for m in methods:
                runs = {s: R.get(seed, m, s, fault, k) for s in SC}
                base = "Frozen-filter" if m.endswith("-filter") else "Frozen"
                fr = {s: R.get(seed, base, s, fault, k) for s in SC}
                if runs["Both"] is None:
                    continue
                # actual drain (per scenario run) from its own use-log
                tact = {}
                for s in SC[1:]:
                    if runs[s] is None:
                        continue
                    e_eff = int(r.end) + (2 if m.endswith("-filter") else 0)   # median3 spreads contamination to e+2
                    da = drain_audit(runs[s], int(r.start), e_eff, s, L, H, first_origin=R.O0, last_origin=R.last,
                                     clean_paas=runs["Clean"]["paas"])
                    tact[s] = da["actual_drain"]
                    drains.append(dict(cfg=cfg, fault=fault, seed=seed, method=m, scenario=s, event=k, **{
                        kk: v for kk, v in da.items()}))
                T_b = tact.get("Both")
                for wn, (a, b) in windows(r, T_b).items():
                    complete = (a >= R.O0) and (b <= R.last) and (b >= a)
                    for gn, ch in groups.items():
                        E = {s: R.seg(runs[s], a, b, ch) for s in SC}
                        F = {s: R.seg(fr[s], a, b, ch) for s in SC}
                        rows.append(dict(cfg=cfg, fault=fault, seed=seed, method=m, event=k, window=wn, group=gn,
                                         n_origins=max(0, min(b, R.last) - max(a, R.O0) + 1), complete=complete,
                                         **{f"E_{s}": E[s] for s in SC}, **{f"F_{s}": F[s] for s in SC}))
    U = pd.DataFrame(rows)
    U["clean_risk"] = U.E_Clean - U.F_Clean
    U["both_risk"] = U.E_Both - U.F_Both
    U["DiD"] = U.both_risk - U.clean_risk
    U["both_m_input"] = U.E_Both - U["E_Input-only"]
    U["inter"] = U.E_Both - U["E_Input-only"] - U["E_Feedback-only"] + U.E_Clean
    U["fb_only"] = U["E_Feedback-only"] - U.E_Clean
    U["both_m_clean"] = U.E_Both - U.E_Clean
    for c in ["clean_risk", "both_risk", "DiD", "both_m_input", "inter", "both_m_clean"]:
        U[c + "_pct"] = 100 * U[c] / U.F_Clean
    return U, pd.DataFrame(drains)


def event_level(U, value, window, group):
    d = U[(U.window == window) & (U.group == group)]
    e = d.groupby(["cfg", "method", "event"])[value].mean().reset_index()     # mean over seeds per event
    g = e.groupby(["cfg", "method"])[value]
    out = g.agg(mean="mean", sd="std", min="min", max="max", n="count").reset_index()
    out["n_pos"] = g.apply(lambda x: int((x > 0).sum())).values
    return out


def fmt(mean, sd=None, npos=None, n=None, d=4):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "n/a"
    s = f"{mean:+.{d}f}"
    if sd is not None and not np.isnan(sd):
        s += f" ± {sd:.{d}f}"
    if npos is not None:
        s += f" ({npos}/{n})"
    return s


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
def clean_table():
    """Task B: Clean val (seed 0, selected hp) and test (3 seeds) MSE/MAE, gains, budgets."""
    M = manifest()
    tv = pd.read_csv(os.path.join(RES_DIR, "hp_tuning_validation.csv"))
    HP = json.load(open(os.path.join(RES_DIR, "hp_selected.json")))
    c = M[M.scenario == "Clean"]
    rows = []
    for cfg in CFG["configs"]:
        d = c[c.cfg == cfg]
        if not len(d):
            continue
        fz = d[d.method == "Frozen"].set_index("seed")
        vz = tv[(tv.cfg == cfg) & (tv.method == "Frozen")].mse.iloc[0]
        for m in [x for x in ORDER if x in set(d.method)]:
            x = d[d.method == m].set_index("seed").sort_index()
            base = "Frozen-filter" if m.endswith("-filter") else "Frozen"
            g = 100 * (fz.mse - x.mse) / fz.mse
            vm = tv[(tv.cfg == cfg) & (tv.method == m) & (tv.hp.apply(lambda h: json.loads(h) == HP[cfg].get(m)))]
            if m == "Huber-sameLR":
                vm = tv[(tv.cfg == cfg) & (tv.method == "Huber-indepLR") & (tv.hp.apply(lambda h: json.loads(h) == HP[cfg][m]))]
            if m == "Frozen":
                vm = tv[(tv.cfg == cfg) & (tv.method == "Frozen")]
            val = vm.mse.iloc[0] if len(vm) else np.nan
            vmae = vm.mae.iloc[0] if len(vm) else np.nan
            rows.append(dict(cfg=cfg, method=m, hp=json.dumps(HP[cfg].get(m, {})), val_mse_s0=val, val_mae_s0=vmae,
                             val_gain_pct_s0=100 * (vz - val) / vz if m != "Frozen-filter" else np.nan,
                             test_mse=x.mse.mean(), test_mse_sd=x.mse.std(), test_mae=x.mae.mean(),
                             test_gain_pct=g.mean(), test_gain_pct_sd=g.std(), gain_pos_seeds=int((g > 0).sum()),
                             n_updates=x.n_updates.mean(), n_update_calls=x.n_update_calls.mean(), n_sup=x.n_sup.mean(),
                             rms_vs_frozen=x.rms_vs_frozen.mean(), rel_rms_vs_frozen_err=(x.rms_vs_frozen / x.frozen_rmse).mean(),
                             param_change_l2=x.param_change_l2.mean(), param_init_l2=x.param_init_l2.mean(),
                             update_ms_per_origin=x.update_ms_per_origin.mean(), wall_s=x.wall_s.mean(),
                             n_trainable=int(x.n_trainable.iloc[0]), base=base))
    return pd.DataFrame(rows)


def schedule_and_drain_table(D):
    g = D.groupby(["cfg", "fault", "method", "scenario"])
    out = g.agg(nominal_delay_mean=("drain_delay_vs_nominal", "mean"), delay_min=("drain_delay_vs_nominal", "min"),
                delay_max=("drain_delay_vs_nominal", "max"), n=("event", "count"),
                n_post_act_complete=("post_actual_complete", "sum")).reset_index()
    out["binding_uses"] = g.binding_use.agg(lambda x: ", ".join(f"{k}:{v}" for k, v in x.value_counts().items())).values
    if "schedule_diverged" in D:
        out["schedule_diverged"] = g.schedule_diverged.agg(lambda x: int(np.nansum(x.astype(float)))).values
        out["schedule_realigned"] = g.schedule_realign.agg(lambda x: int(x.notna().sum())).values
    return out


# --------------------------------------------------------------------------------------
def probe_table():
    p = os.path.join(RES_DIR, "run_manifest_probe.csv")
    if not os.path.exists(p):
        return None, None
    P = pd.read_csv(p)
    rows = []
    for r in P.itertuples():
        d = np.load(os.path.join(RAW_DIR, r.raw_file))
        ch = int(r.channel)
        times = json.loads(r.probe_times)
        for tn in times:
            base = d.get(f"{tn}__P_clean")
            if base is None:
                continue
            C = base.shape[1]
            hl = [c for c in range(C) if c != ch]
            for vn in ["P_scen", "P_scenParams_cleanMem", "P_cleanParams_scenMem", "K_scen", "K_scenParams"]:
                key = f"{tn}__{vn}"
                if key not in d.files:
                    continue
                ref = d[f"{tn}__K_clean"] if vn.startswith("K_") else base
                diff = d[key] - ref
                rows.append(dict(cfg=r.cfg, seed=r.seed, method=r.method, scenario=r.scenario, event=r.event, time=tn,
                                 variant=vn, n=len(diff), all=float(diff.mean()), fault_ch=float(diff[:, ch].mean()),
                                 healthy=float(diff[:, hl].mean()), cum_all=float(diff.mean(1).sum()),
                                 ref_all=float(ref.mean())))
    return pd.DataFrame(rows), P


# --------------------------------------------------------------------------------------
COL = {"Frozen": "#666666", "Naive": "#257de0", "Huber-sameLR": "#f47230", "Huber-indepLR": "#f47230",
       "Naive-indep": "#ee7fac", "TAFAS-Full": "#00b894", "TAFAS-Partial": "#00b894", "TAFAS-Full2x": "#00b894",
       "COSA-Full": "#f2a600", "COSA-Partial": "#f2a600", "COSA-Full2x": "#f2a600", "Naive-filter": "#8e6bd1",
       "Frozen-filter": "#8e6bd1"}
MRK = {"Frozen": "o", "Naive": "o", "Huber-sameLR": "o", "Huber-indepLR": "D", "Naive-indep": "o",
       "TAFAS-Full": "o", "TAFAS-Partial": "^", "TAFAS-Full2x": "s", "COSA-Full": "o", "COSA-Partial": "^",
       "COSA-Full2x": "s", "Naive-filter": "o", "Frozen-filter": "o"}


def _style(plt):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666"})


def fig_gain_risk(CT, EL, path, csv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    cfgs = [c for c in CFG["configs"] if CFG["configs"][c]["task_C"] and c in set(EL.cfg)]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(4.0 * len(cfgs), 4.2), squeeze=False)
    rows = []
    for ax, cfg in zip(axes[0], cfgs):
        for m in ORDER:
            if m in ("Frozen", "Frozen-filter", "Naive-filter"):     # filter control: see T6 (its -11..-13 % Clean loss would squeeze the axis)
                continue
            ct = CT[(CT.cfg == cfg) & (CT.method == m)]
            el = EL[(EL.cfg == cfg) & (EL.method == m)]
            if not len(ct) or not len(el):
                continue
            x, y, ye = ct.test_gain_pct.iloc[0], el["mean"].iloc[0], el["sd"].iloc[0]
            failed = x <= 0
            ax.errorbar(x, y, yerr=ye, fmt=MRK[m], color=COL[m], mfc="white" if failed else COL[m], ms=6,
                        mew=1.3, elinewidth=0.8, capsize=0, label=m, alpha=0.9)
            rows.append(dict(cfg=cfg, method=m, clean_gain_pct=x, DiD_event_all_pct=y, sd_over_events=ye,
                             n_pos=int(el.n_pos.iloc[0]), n_events=int(el.n.iloc[0]), clean_failed=bool(failed)))
        ax.axhline(0, color="#999999", lw=0.6)
        ax.axvline(0, color="#999999", lw=0.6)
        ax.set_title(cfg, fontsize=8, loc="left")
        ax.set_xlabel("Clean gain vs Frozen, whole test (%)")
    axes[0][0].set_ylabel("Contamination DiD, event window, all channels\n(% of Frozen Clean MSE; ±sd over 6 events)")
    fig.suptitle("Normal-stream gain vs. extra contamination risk (hollow = no Clean gain; colour = family, "
                 "marker: ● Full/base  ▲ Partial  ■ Full2x  ◆ Huber-indepLR)", fontsize=8, x=0.01, ha="left")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=160)
    pd.DataFrame(rows).to_csv(csv, index=False)


def fig_events(U, path, csv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    d = U[(U.window == "event") & (U.group == "all") & (U.fault == MAIN)]
    e = d.groupby(["cfg", "method", "event"]).DiD_pct.agg(["mean", "min", "max"]).reset_index()
    cfgs = [c for c in CFG["configs"] if c in set(e.cfg)]
    fig, axes = plt.subplots(len(cfgs), 1, figsize=(7.5, 2.2 * len(cfgs)), squeeze=False)
    for ax, cfg in zip(axes[:, 0], cfgs):
        ms = [m for m in ORDER if m in set(e[e.cfg == cfg].method) and m not in ("Frozen", "Frozen-filter")]
        for i, m in enumerate(ms):
            x = e[(e.cfg == cfg) & (e.method == m)]
            jitter = np.linspace(-0.25, 0.25, len(x))
            ax.vlines(i + jitter, x["min"], x["max"], color=COL[m], lw=0.8, alpha=0.6)
            ax.plot(i + jitter, x["mean"], MRK[m], color=COL[m], ms=4)
        ax.axhline(0, color="#999999", lw=0.6)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=25, ha="right", fontsize=7)
        ax.set_title(f"{cfg}: per-event DiD (dot = mean of 3 seeds, bar = seed range), event window, all channels",
                     fontsize=7, loc="left")
        ax.set_ylabel("DiD (% of Frozen Clean)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    e.to_csv(csv, index=False)


def fig_drain(cfg, method_list, path, csv, event=0):
    """Per-origin Both - Clean (mean over seeds, all channels) around one event, with nominal and
    audited actual drains."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    R = Runs(cfg)
    r = ev_rows(R.ds, MAIN).iloc[event]
    s, e = int(r.start), int(r.end)
    a, b = s - 2 * H, min(R.last, e + L + H + CFG["main_fault"]["drain_margin_mult_H"][R.ds] * H + 4 * H)
    fig, axes = plt.subplots(len(method_list), 1, figsize=(7.5, 1.6 * len(method_list)), sharex=True, squeeze=False)
    rows = []
    for ax, m in zip(axes[:, 0], method_list):
        tr, ta = [], []
        for seed in CFG["model_seeds"]:
            xb, xc = R.get(seed, m, "Both", MAIN, event), R.get(seed, m, "Clean", MAIN, event)
            tr.append((xb["mse"] - xc["mse"])[a - R.O0:b - R.O0 + 1].mean(1))
            ta.append(drain_audit(xb, s, e, "Both", L, H, first_origin=R.O0, last_origin=R.last,
                                  clean_paas=xc["paas"])["actual_drain"])
        tr = np.mean(tr, 0)
        xs = np.arange(a, b + 1) - s
        ax.plot(xs, tr, color=COL[m], lw=1.0)
        ax.axhline(0, color="#999999", lw=0.5)
        for x0, lab, yy, ha in ((0, "s", 1.0, "center"), (e - s, "e", 1.0, "center"), (e + L + H - s, "nominal e+L+H", 1.0, "right"),
                                (max(ta) - s, "actual (max over seeds)", 0.82, "left")):
            ax.axvline(x0, color="#bbbbbb" if lab != "nominal e+L+H" else "#888888", lw=0.8, ls=":" if "actual" not in lab else "--")
            ax.text(x0 + (3 if ha == "left" else -3 if ha == "right" else 0), yy, lab, transform=ax.get_xaxis_transform(),
                    fontsize=6, color="#666666", ha=ha, va="bottom")
        ax.set_title(f"{m}", fontsize=7, loc="left")
        rows += [dict(method=m, origin_minus_s=int(x), both_minus_clean_all=float(v)) for x, v in zip(xs, tr)]
        rows.append(dict(method=m, origin_minus_s=None, both_minus_clean_all=None, actual_drains=json.dumps(ta)))
    axes[-1, 0].set_xlabel(f"origin − s  ({cfg}, event {event}, Both − Clean MSE, mean of 3 seeds, all channels)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    pd.DataFrame(rows).to_csv(csv, index=False)


# --------------------------------------------------------------------------------------
def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    CT = clean_table()
    CT.to_csv(os.path.join(RES_DIR, "T1_clean_test_and_val.csv"), index=False)
    Us, Ds = [], []
    for cfg, c in CFG["configs"].items():
        if not c["task_C"] or cfg not in set(manifest().cfg):
            continue
        U, D = units(cfg, MAIN)
        Us.append(U); Ds.append(D)
        if c["dataset"] == CFG["sensitivity_fault"]["dataset"] and c["priority"] == "P0":
            U2, D2 = units(cfg, SENS)
            Us.append(U2); Ds.append(D2)
        print("units", cfg, flush=True)
    U = pd.concat(Us, ignore_index=True)
    D = pd.concat(Ds, ignore_index=True)
    U.to_csv(os.path.join(RES_DIR, "unit_contrasts.csv.gz"), index=False)
    D.to_csv(os.path.join(RES_DIR, "drain_audit_runs.csv.gz"), index=False)
    DT = schedule_and_drain_table(D)
    DT.to_csv(os.path.join(RES_DIR, "T4_drain_nominal_vs_actual.csv"), index=False)
    # event-level summaries
    summ = []
    for fault in (MAIN, SENS):
        Uf = U[U.fault == fault]
        if not len(Uf):
            continue
        for w in ["fault", "drain_nom", "post_nom", "post_act", "event"]:
            for gname in ["fault_ch", "healthy", "all"]:
                for v in ["clean_risk", "both_risk", "DiD", "both_m_input", "inter", "fb_only", "both_m_clean",
                          "DiD_pct", "both_m_input_pct", "both_m_clean_pct", "clean_risk_pct", "both_risk_pct"]:
                    Uw = Uf if w != "post_act" else Uf[Uf.complete | (Uf.window != "post_act")]
                    el = event_level(Uw, v, w, gname)
                    el["fault"], el["window"], el["group"], el["value"] = fault, w, gname, v
                    summ.append(el)
    S = pd.concat(summ, ignore_index=True)
    S.to_csv(os.path.join(RES_DIR, "T2_event_level_summary.csv"), index=False)
    PT, P = probe_table()
    if PT is not None:
        PT.to_csv(os.path.join(RES_DIR, "T5_state_probes_units.csv.gz"), index=False)
        pe = PT.groupby(["cfg", "method", "scenario", "time", "variant", "event"])[["all", "fault_ch", "healthy", "cum_all"]].mean().reset_index()
        pg = pe.groupby(["cfg", "method", "scenario", "time", "variant"])
        PS = pg[["all", "fault_ch", "healthy", "cum_all"]].mean().reset_index()
        PS["n_events"] = pg.size().values
        PS["n_pos_all"] = pg["all"].apply(lambda x: int((x > 0).sum())).values
        PS["sd_all"] = pg["all"].std().values
        PS.to_csv(os.path.join(RES_DIR, "T5_state_probes_summary.csv"), index=False)
        if "K_scen_equals_main_run" in P:
            print("K_scen == main run:", P.K_scen_equals_main_run.value_counts(dropna=False).to_dict())
    EL = S[(S.fault == MAIN) & (S.window == "event") & (S.group == "all") & (S.value == "DiD_pct")]
    fig_gain_risk(CT, EL, os.path.join(FIG_DIR, "fig1_gain_vs_contamination_risk.png"),
                  os.path.join(RES_DIR, "fig1_data.csv"))
    fig_events(U, os.path.join(FIG_DIR, "fig2_event_level_DiD.png"), os.path.join(RES_DIR, "fig2_data.csv"))
    for cfg in [c for c in CFG["configs"] if CFG["configs"][c]["task_C"] and c in set(manifest().cfg)]:
        ms = [m for m in ["Naive", "TAFAS-Full", "TAFAS-Partial", "COSA-Full", "COSA-Partial"] if m in set(manifest()[manifest().cfg == cfg].method)]
        fig_drain(cfg, ms, os.path.join(FIG_DIR, f"fig3_drain_trace_{cfg}.png"), os.path.join(RES_DIR, f"fig3_data_{cfg}.csv"))
    print("done")


if __name__ == "__main__":
    main()
