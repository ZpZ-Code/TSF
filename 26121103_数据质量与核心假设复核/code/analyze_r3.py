"""Round-03 analysis (Task B statistics, Task C contrasts, Task D probes).

Per run (method m, scenario S, event k, model seed) and the paired runs of the same (cfg, seed):
  E_m[S], E_m[Clean], E_F[S], E_F[Clean]   (F = Frozen; same window, same channel group)
  windows (prediction origins):
    event    [s-H, e+L+H+4H-1]           (Round-02 'event' window; primary)
    fault    [s-H, e]
    post_act [T_act, T_act+4H-1]         (T_act = audited actual drain of the m/S run; also used for F)
    block    [s-H, last origin of the pre-registered span]
  groups: fault channel, healthy channels (mean), all channels; metrics MSE / MAE (valid labels only)
  DiD_S = (E_m[S]-E_m[Clean]) - (E_F[S]-E_F[Clean]); all relative values are % of E_F[Clean].
Statistical unit: an independent unit = one non-overlapping block of a real dataset or one synthetic
series. Model seeds and events are nested: they are AVERAGED inside a unit first. Across units:
mean, sd, t-based 95% CI (n >= 2; flagged 'unstable' for n < 5), number of positive units and an exact
sign-flip p-value. Nothing is tested at the level of prediction windows.
Outputs: results/C_*.csv, results/D_*.csv, results/tables_r3.md (via make_tables_r3.py), figures/."""
import json
import os
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from common import FIG_DIR, H, L, RAW_DIR, RES_DIR
from tsf.audit import drain_audit

M = pd.read_csv(os.path.join(RES_DIR, "run_manifest_main_r3.csv"))
EV = pd.read_csv(os.path.join(RES_DIR, "events_r3.csv"))
METHODS = ["Frozen", "Naive", "Huber", "TAFAS-Full", "COSA-Full"]
ADAPT = METHODS[1:]
SC = ["Input-only", "Feedback-only", "Both"]
GROUPS = ["fault", "healthy", "all"]


def load(tag):
    d = np.load(os.path.join(RAW_DIR, tag + ".npz"))
    cnt = d["cnt"].astype(np.float64) if "cnt" in d.files else None
    return d["mse"].astype(np.float64), d["mae"].astype(np.float64), cnt, {k[6:]: d[k] for k in d.files if k.startswith("audit_")}


def seg(arr, cnt, O0, a, b, c):
    """cnt-weighted means over origins a..b for the fault channel c, healthy channels, all channels."""
    x = arr[a - O0:b - O0 + 1]
    w = np.full(x.shape, float(H)) if cnt is None else cnt[a - O0:b - O0 + 1]
    x = np.nan_to_num(x) * w
    hl = [j for j in range(x.shape[1]) if j != c]
    return {"fault": x[:, c].sum() / w[:, c].sum(), "healthy": x[:, hl].sum() / w[:, hl].sum(), "all": x.sum() / w.sum()}


def unit_table():
    rows, drains = [], []
    T = M[M.split == "test"]
    for cfg, Tc in T.groupby("cfg"):
        evs = EV[EV.dataset == cfg]
        for seed in sorted(Tc.seed.unique()):
            cache = {}

            def get(meth, scen, k):
                key = (meth, scen, k)
                if key not in cache:
                    r = Tc[(Tc.seed == seed) & (Tc.method == meth) & (Tc.scenario == scen) & (Tc.event == k)]
                    assert len(r) == 1, (cfg, seed, key, len(r))
                    cache[key] = load(r.iloc[0].tag)
                return cache[key]

            O0 = int(evs.iloc[0].first_test_origin)
            last = int(evs.iloc[0].last_test_origin)
            for e in evs.itertuples():
                s, en, c = int(e.start), int(e.end), int(e.channel)
                for meth in METHODS:
                    mC = get(meth, "Clean", -1)
                    FC = get("Frozen", "Clean", -1)
                    for scen in SC:
                        mS = get(meth, scen, e.event_id)
                        FS = get("Frozen", scen, e.event_id)
                        da = drain_audit(mS[3], s, en, scen, L, H, first_origin=O0, last_origin=last)
                        Tact = da["actual_drain"]
                        drains.append(dict(cfg=cfg, unit=e.unit, design=e.design, event=e.event_id, seed=seed, method=meth,
                                           scenario=scen, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in da.items()},
                                           span_last_origin=int(e.span_last_origin)))
                        win = {"event": (s - H, en + L + H + 4 * H - 1), "fault": (s - H, en),
                               "block": (s - H, int(e.span_last_origin))}
                        cens = None
                        if Tact is not None:
                            cens = Tact + 4 * H - 1 > int(e.span_last_origin)
                            if Tact + 4 * H - 1 <= last:
                                win["post_act"] = (Tact, Tact + 4 * H - 1)
                        for wn, (a, b) in win.items():
                            for mi, metric in enumerate(("mse", "mae")):
                                v = {nm: seg(R[mi], R[2], O0, a, b, c) for nm, R in (("mS", mS), ("mC", mC), ("FS", FS), ("FC", FC))}
                                for g in GROUPS:
                                    rows.append(dict(cfg=cfg, family="SynVAR" if cfg.startswith("SynVAR") else cfg, unit=e.unit,
                                                     design=e.design, event=e.event_id, seed=seed, method=meth, scenario=scen,
                                                     window=wn, group=g, metric=metric, mS=v["mS"][g], mC=v["mC"][g],
                                                     FS=v["FS"][g], FC=v["FC"][g], T_act=Tact, post_censored=cens))
    U = pd.DataFrame(rows)
    U["DiD"] = (U.mS - U.mC) - (U.FS - U.FC)
    U["DiD_pct"] = 100 * U.DiD / U.FC
    U["risk_m_pct"] = 100 * (U.mS - U.mC) / U.FC
    U["risk_F_pct"] = 100 * (U.FS - U.FC) / U.FC
    U["gain_clean_pct"] = 100 * (U.FC - U.mC) / U.FC
    U["vsFrozen_S_pct"] = 100 * (U.FS - U.mS) / U.FC          # >0: method still better than Frozen under contamination
    U["abs_mS"], U["abs_mC"] = U.mS, U.mC
    return U, pd.DataFrame(drains)


def ci_stats(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    out = dict(n_units=n, mean=x.mean() if n else np.nan, sd=x.std(ddof=1) if n > 1 else np.nan,
               n_pos=int((x > 0).sum()), ci_lo=np.nan, ci_hi=np.nan, p_signflip=np.nan,
               stability="no CI (n=1)" if n == 1 else ("unstable (n<5)" if n < 5 else "ok"))
    if n > 1:
        h = stats.t.ppf(0.975, n - 1) * out["sd"] / np.sqrt(n)
        out["ci_lo"], out["ci_hi"] = out["mean"] - h, out["mean"] + h
        if n <= 16:
            signs = np.array(list(product([-1, 1], repeat=n)))
            null = np.abs((signs * x).mean(1))
            out["p_signflip"] = float((null >= abs(x.mean()) - 1e-15).mean())
    return out


def aggregate(U, value, designs, by=("family", "method", "scenario", "window", "group", "metric")):
    d = U[U.design.isin(designs)]
    per_unit = d.groupby(list(by) + ["unit"])[value].mean().reset_index()
    out = []
    for key, g in per_unit.groupby(list(by)):
        r = dict(zip(by, key))
        r.update(value=value, designs="+".join(designs))
        r.update(ci_stats(g[value].values))
        r["units"] = ";".join(f"{u}:{v:.4g}" for u, v in zip(g.unit, g[value]))
        out.append(r)
    return pd.DataFrame(out), per_unit


def interaction(U, designs):
    d = U[U.design.isin(designs) & (U.window == "event")]
    p = d.pivot_table(index=["family", "unit", "design", "event", "seed", "method", "group", "metric"], columns="scenario", values="DiD_pct").reset_index()
    p["interaction_pct"] = p["Both"] - p["Input-only"] - p["Feedback-only"]
    p["scenario"], p["window"] = "Both-In-Fb", "event"
    return p


def clean_gain_whole():
    d = M[(M.split == "test") & (M.scenario == "Clean")].copy()
    d["gain_pct"] = 100 * (d.frozen_mse - d.mse) / d.frozen_mse
    d["family"] = np.where(d.cfg.str.startswith("SynVAR"), "SynVAR", d.cfg)
    d["unit"] = d.cfg
    rows = []
    for (fam, meth), g in d.groupby(["family", "method"]):
        u = g.groupby("unit").gain_pct.mean()
        r = dict(family=fam, method=meth, value="clean_gain_whole_test_pct", seeds=json.dumps(g.groupby("seed").gain_pct.mean().round(3).to_dict()))
        r.update(ci_stats(u.values) if fam == "SynVAR" else dict(n_units=1, mean=u.mean(), stability="whole test of one stream"))
        rows.append(r)
    return pd.DataFrame(rows), d


# --------------------------------------------------------------------------------------
# Task D
# --------------------------------------------------------------------------------------
def probe_table():
    P = pd.read_csv(os.path.join(RES_DIR, "run_manifest_probe_r3.csv"))
    rows = []
    for r in P.itertuples():
        if isinstance(getattr(r, "error", None), str):
            continue
        d = np.load(os.path.join(RAW_DIR, r.raw_file))
        e = EV[(EV.dataset == r.cfg) & (EV.event_id == r.event)].iloc[0]
        c = int(e.channel)
        times = json.loads(r.probe_times)
        for tn in times:
            Op = d[f"{tn}__origins"]
            fr = d[f"{tn}__frozen"].astype(np.float64)

            def g(a):
                a = np.nan_to_num(a.astype(np.float64))
                hl = [j for j in range(a.shape[1]) if j != c]
                return {"fault": a[:, c].mean(), "healthy": a[:, hl].mean(), "all": a.mean()}

            F = g(fr)
            V = {k.split("__", 1)[1]: g(d[k]) for k in d.files if k.startswith(tn + "__") and not k.endswith(("origins", "frozen"))}
            base = dict(cfg=r.cfg, family="SynVAR" if r.cfg.startswith("SynVAR") else r.cfg, unit=e.unit, design=e.design,
                        event=r.event, seed=r.seed, method=r.method, scenario=r.scenario, time=tn, T=int(times[tn]),
                        n_origins=len(Op), complete=len(Op) == 4 * H)
            for grp in GROUPS:
                q = dict(base, group=grp, frozen=F[grp])
                pc = lambda a, b: 100 * (V[a][grp] - V[b][grp]) / F[grp]  # noqa: E731
                q["P_total"] = pc("P_S", "P_C")
                q["P_param_part"] = pc("P_S", "P_S_params<-C")
                q["P_mem_part"] = pc("P_S", "P_S_mem<-C")
                q["P_rest_after_params"] = pc("P_S_params<-C", "P_C")
                if "K_S" in V:
                    q["K_total"] = pc("K_S", "K_C")
                    q["K_param_part"] = pc("K_S", "K_S_params<-C")
                    q["K_opt_part"] = pc("K_S", "K_S_opt<-C")
                    q["K_mem_part"] = pc("K_S", "K_S_mem<-C")
                    q["K_total_after_opt_reset"] = pc("K_S_opt<-reset", "K_C_opt<-reset")
                rows.append(q)
    D = pd.DataFrame(rows)
    st = P[[c for c in P.columns if c.startswith(("nominal__", "actual__")) or c in
            ("cfg", "seed", "method", "scenario", "event", "K_S_equals_main_run", "K_C_equals_clean_run")]].copy()
    return D, st, P


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    U, DR = unit_table()
    U.to_csv(os.path.join(RES_DIR, "C_unit_rows.csv.gz"), index=False)
    DR.to_csv(os.path.join(RES_DIR, "D_drain_audit_runs_r3.csv.gz"), index=False)
    PRIMARY = ["block"]
    ALL = {"ETTh1": ["block"], "WeatherClean": ["block"], "SynVAR": ["block", "nested"]}
    outs = []
    for val in ["DiD_pct", "risk_m_pct", "risk_F_pct", "gain_clean_pct", "vsFrozen_S_pct", "abs_mS", "abs_mC"]:
        a, _ = aggregate(U, val, PRIMARY)
        a["set"] = "primary: one event per independent unit"
        outs.append(a)
        b, _ = aggregate(U[U.family == "SynVAR"], val, ["block", "nested"])
        b["set"] = "SynVAR: block + 3 nested events averaged per series"
        outs.append(b)
        c, _ = aggregate(U[U.family == "ETTh1"], val, ["nested_r2"])
        c["set"] = "ETTh1: six Round-02 events, ONE correlated cluster (descriptive)"
        outs.append(c)
    I = interaction(U, PRIMARY)
    ia, _ = aggregate(I, "interaction_pct", PRIMARY, by=("family", "method", "scenario", "window", "group", "metric"))
    ia["set"] = "primary: one event per independent unit"
    outs.append(ia)
    S = pd.concat(outs, ignore_index=True)
    S.to_csv(os.path.join(RES_DIR, "C_summary_independent_units.csv"), index=False)
    # event-level (seeds averaged) and seed-level DiD tables for the record
    ev = U[(U.metric == "mse")].groupby(["family", "cfg", "unit", "design", "event", "method", "scenario", "window", "group"])[
        ["mS", "mC", "FS", "FC", "DiD_pct", "gain_clean_pct", "vsFrozen_S_pct"]].mean().reset_index()
    ev.to_csv(os.path.join(RES_DIR, "C_event_level.csv.gz"), index=False)
    CG, CGd = clean_gain_whole()
    CG.to_csv(os.path.join(RES_DIR, "C_clean_gain_whole_test.csv"), index=False)
    # censoring of the post-actual window inside the pre-registered span
    DR["post_censored"] = DR.actual_drain + 4 * H - 1 > DR.span_last_origin
    cen = DR[DR.actual_drain.notna()].groupby(["design", "method", "scenario"]).post_censored.agg(["size", "sum"]).reset_index()
    cen.to_csv(os.path.join(RES_DIR, "D_post_window_censoring.csv"), index=False)
    if os.path.exists(os.path.join(RES_DIR, "run_manifest_probe_r3.csv")):
        D, st, P = probe_table()
        D.to_csv(os.path.join(RES_DIR, "D_probe_rows.csv.gz"), index=False)
        outs = []
        for v in ["P_total", "P_param_part", "P_mem_part", "P_rest_after_params", "K_total", "K_param_part", "K_opt_part",
                  "K_mem_part", "K_total_after_opt_reset"]:
            dd = D.dropna(subset=[v])
            for designs, nm in ((PRIMARY, "primary"), (["block", "nested"], "SynVAR block+nested")):
                x = dd if nm == "primary" else dd[dd.family == "SynVAR"]
                a, _ = aggregate(x.assign(window=x.time, metric="mse"), v, designs)
                a["set"] = nm
                outs.append(a)
        DS = pd.concat(outs, ignore_index=True)
        DS.to_csv(os.path.join(RES_DIR, "D_probe_summary.csv"), index=False)
        st.to_csv(os.path.join(RES_DIR, "D_state_distances.csv.gz"), index=False)
    print("analysis done")


if __name__ == "__main__":
    main()
