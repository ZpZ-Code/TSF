"""Task A2: recompute the Round-01 drain results with the audited Round-02 code.
Same streams / checkpoints / hyper-parameters / events as Round 01 (L=96, H=24); the Round-02
code reproduces the Round-01 predictions bit-for-bit (tests/regress_round01.py), so only the
drain boundary changes: nominal e+L+H (Round 01) vs audited actual drain.
Writes results/r1_drain_recomputed.csv (per run) and results/r1_drain_recomputed_units.csv.
Round-01 results are left untouched."""
import copy
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import RES_DIR  # noqa: E402
from tsf.audit import drain_audit  # noqa: E402
from tsf.backbone import Backbone, freeze  # noqa: E402
from tsf.data import TEST_END, VAL_END, load_stream  # noqa: E402
from tsf.engine import errors, probe_predict, run_online  # noqa: E402
from tsf.faults import Event, inject  # noqa: E402
from tsf.methods import build_method, graft  # noqa: E402

WORK = "/data/datasets/zpz/warehouse/TSF/workspace"
R1 = "/data/datasets/zpz/warehouse/TSF/审阅/26121101_项目初验证"
L, H = 96, 24
HP = json.load(open(f"{R1}/results/hp_selected.json"))
EV = pd.read_csv(f"{R1}/results/events.csv")
EV = EV[EV.fault_tag == "main_bias0.5_D4H"]
O = list(range(VAL_END - 1, TEST_END - H))
_S, _B = {}, {}


def st(name):
    if name not in _S:
        _S[name] = load_stream(name, f"{WORK}/data")
    return _S[name]


def bb(name, seed):
    if (name, seed) not in _B:
        m = Backbone(L, H, st(name).z.shape[1])
        m.load_state_dict(torch.load(f"{WORK}/checkpoints/{name}_DLinear_L{L}_H{H}_seed{seed}.pt", map_location="cpu"))
        _B[(name, seed)] = freeze(m)
    return _B[(name, seed)]


def ev_of(name, k):
    r = EV[(EV.stream == name) & (EV.event_id == k)].iloc[0]
    return Event(int(r.event_id), int(r.event_seed), int(r.channel), int(r.start), int(r.duration), int(r.sign),
                 float(r.magnitude), r.operator)


def run(name, seed, meth, scen, k, snap=()):
    z = st(name).z
    I = F = z
    if scen != "Clean":
        x, _ = inject(z, ev_of(name, k))
        I = x if scen in ("Input-only", "Both") else z
        F = x if scen in ("Feedback-only", "Both") else z
    torch.manual_seed(seed)
    m = build_method(meth, bb(name, seed), L, H, z.shape[1], seed, HP[name][meth])
    r = run_online(m, I, F, O, L, H, snapshot_times=snap, stop_at=max(snap) if snap else None)
    return m, r


def unit(args):
    """One (stream, seed, method, scenario, event): audit, post-window contrasts, state probe."""
    name, seed, meth, scen, k = args
    torch.set_num_threads(1)
    z = st(name).z
    ev = ev_of(name, k)
    mc, rc = run(name, seed, meth, "Clean", k)
    mx, rx = run(name, seed, meth, scen, k)
    ec, _ = errors(rc["preds"], z, O, H)
    ex, _ = errors(rx["preds"], z, O, H)
    da = drain_audit(mx.audit_arrays(), ev.start, ev.end, scen, L, H, first_origin=O[0], last_origin=O[-1],
                     clean_paas=mc.audit_arrays()["paas"])
    C = z.shape[1]
    healthy = [c for c in range(C) if c != ev.channel]
    row = dict(stream=name, seed=seed, method=meth, scenario=scen, event=k, channel=ev.channel, start=ev.start, end=ev.end)
    row.update({kk: v for kk, v in da.items()})
    for lab, T0 in (("nominal", ev.end + L + H), ("actual", da["actual_drain"])):
        if T0 is None:
            continue
        a, b = T0, min(T0 + 4 * H - 1, O[-1])
        sl = slice(a - O[0], b - O[0] + 1)
        d = ex[sl] - ec[sl]
        row[f"{lab}_post_n"] = b - a + 1
        row[f"{lab}_post_fault_ch"] = float(d[:, ev.channel].mean())
        row[f"{lab}_post_healthy"] = float(d[:, healthy].mean())
        row[f"{lab}_post_all"] = float(d.mean())
        row[f"{lab}_post_cum_all"] = float(d.mean(1).sum())
        row[f"{lab}_post_clean_mse_all"] = float(ec[sl].mean())
    # independent-copy state probe at the actual drain (prediction-only, clean z)
    T = da["actual_drain"]
    if T is not None and T + 4 * H - 1 <= O[-1] and scen == "Both":
        _, sc = run(name, seed, meth, "Clean", k, snap=(T,))
        _, sx = run(name, seed, meth, scen, k, snap=(T,))
        Sc, Sx = sc["snapshots"][T], sx["snapshots"][T]
        Op = list(range(T, T + 4 * H))
        pc = probe_predict(Sc, z, None, Op, L)
        px = probe_predict(Sx, z, None, Op, L)
        row["probe_actual_scen_minus_clean_all"] = float((errors(px, z, Op, H)[0] - errors(pc, z, Op, H)[0]).mean())
        if meth.startswith("COSA"):
            pp = probe_predict(graft(Sc, Sx, {"params"}), z, None, Op, L)
            pm = probe_predict(graft(Sc, Sx, {"mem"}), z, None, Op, L)
            row["probe_actual_paramsOnly_all"] = float((errors(pp, z, Op, H)[0] - errors(pc, z, Op, H)[0]).mean())
            row["probe_actual_memOnly_all"] = float((errors(pm, z, Op, H)[0] - errors(pc, z, Op, H)[0]).mean())
    return row


if __name__ == "__main__":
    import itertools
    import multiprocessing as mp
    jobs = list(itertools.product(["SynVAR-stable", "SynVAR-drift", "ETTh1"], [0, 1, 2],
                                  ["Naive", "TAFAS-Full", "COSA-Full"], ["Input-only", "Feedback-only", "Both"], [0, 1, 2]))
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as p:
        rows = p.map(unit, jobs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "r1_drain_recomputed.csv"), index=False)
    print(df.groupby(["stream", "method", "scenario"])[["drain_delay_vs_nominal", "nominal_post_all", "actual_post_all"]].mean().to_string())
