"""Round 01 experiments.

  python run_experiments.py tune        # validation-only hyper-parameter selection -> results/hp_selected.json
  python run_experiments.py events      # pre-registered event lists -> results/events.csv
  python run_experiments.py main        # Task B/C/D grid (all streams, 3 seeds, 3 events, 4 scenarios)
  python run_experiments.py sens        # ETTh1 sensitivity (Both + Input-only + Clean reuse)

Every job runs one method on one (stream, seed, scenario, event) from the same initial
state, on the full test split. Raw predictions + per-origin per-channel errors go to
$TSF_WORK/raw_runs (not uploaded); a manifest with sha256 is written to results/.
"""
import hashlib
import itertools
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import CFG, DATA_DIR, H, L, RAW_DIR, RES_DIR, ckpt_path, origins  # noqa: E402
from tsf.backbone import Backbone, freeze  # noqa: E402
from tsf.data import load_stream  # noqa: E402
from tsf.engine import errors, predict_with_state, run_online  # noqa: E402
from tsf.faults import Event, inject, sample_events  # noqa: E402
from tsf.methods import build_method  # noqa: E402

_STREAMS, _BB = {}, {}


def stream(name):
    if name not in _STREAMS:
        _STREAMS[name] = load_stream(name, DATA_DIR)
    return _STREAMS[name]


def backbone(name, seed):
    key = (name, seed)
    if key not in _BB:
        C = stream(name).z.shape[1]
        m = Backbone(L, H, C)
        m.load_state_dict(torch.load(ckpt_path(name, seed), map_location="cpu"))
        _BB[key] = freeze(m)
    return _BB[key]


def events_for(name, fault):
    O = origins("test")
    D = fault["duration_mult_H"] * H
    base = CFG["main_fault"]["event_base_seed"][name]
    return sample_events(CFG["main_fault"]["n_events"], base, stream(name).z.shape[1], O[0], O[-1], L, H, D,
                         fault["magnitude"], fault["operator"])


MAIN_FAULT = {"tag": "main_bias0.5_D4H", "operator": "bias", "magnitude": CFG["main_fault"]["magnitude"],
              "duration_mult_H": CFG["main_fault"]["duration_mult_H"]}


# --------------------------------------------------------------------------------------
def _tune_one(args):
    name, meth, hp = args
    torch.set_num_threads(1)
    z = stream(name).z
    O = origins("val")
    m = build_method(meth, backbone(name, 0), L, H, z.shape[1], 0, hp)
    r = run_online(m, z, z, O, L, H)
    mse, mae = errors(r["preds"], z, O, H)
    return dict(stream=name, method=meth, hp=json.dumps(hp), val_mse=float(mse.mean()), val_mae=float(mae.mean()))


def tune(workers=20):
    """Validation split only, Clean stream, model seed 0. Huber: lr fixed to Naive's choice,
    only delta selected. Locked before any test run."""
    import multiprocessing as mp
    import pandas as pd
    grid = CFG["hp_grid"]
    tasks = []
    for name in CFG["streams"]:
        tasks.append((name, "Frozen", {}))
        for meth in ["Naive", "Naive-indep", "TAFAS-Full", "COSA-Full"]:
            tasks += [(name, meth, {"lr": lr}) for lr in grid[meth]["lr"]]
    with mp.get_context("fork").Pool(workers) as pool:
        rows = pool.map(_tune_one, tasks)
    df = pd.DataFrame(rows)
    out = {}
    for name in CFG["streams"]:
        d = df[df.stream == name]
        res = {"Frozen": {}}
        for meth in ["Naive", "Naive-indep", "TAFAS-Full", "COSA-Full"]:
            res[meth] = json.loads(d[d.method == meth].sort_values("val_mse").iloc[0]["hp"])
        out[name] = res
    tasks = [(name, "Huber", {"lr": out[name]["Naive"]["lr"], "delta": dl})
             for name in CFG["streams"] for dl in grid["Huber"]["delta"]]
    with mp.get_context("fork").Pool(workers) as pool:
        hrows = pool.map(_tune_one, tasks)
    hdf = pd.DataFrame(hrows)
    for name in CFG["streams"]:
        out[name]["Huber"] = json.loads(hdf[hdf.stream == name].sort_values("val_mse").iloc[0]["hp"])
    df = pd.concat([df, hdf]).reset_index(drop=True)
    df.to_csv(os.path.join(RES_DIR, "hp_tuning_validation.csv"), index=False)
    with open(os.path.join(RES_DIR, "hp_selected.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(df.to_string())
    print(json.dumps(out, indent=1))


def write_events():
    import pandas as pd
    rows = []
    faults = [MAIN_FAULT] + CFG["sensitivity_faults_ETTh1"]
    for name in CFG["streams"]:
        st = stream(name)
        for fault in faults:
            if fault is not MAIN_FAULT and name != "ETTh1":
                continue
            for ev in events_for(name, fault):
                d = ev.to_dict()
                d.update(stream=name, fault_tag=fault["tag"], channel_name=st.columns[ev.channel],
                         train_std_raw=float(st.std[ev.channel]), train_mean_raw=float(st.mean[ev.channel]),
                         raw_offset=float(ev.sign * ev.magnitude * st.std[ev.channel]) if ev.operator == "bias" else None)
                rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "events.csv"), index=False)
    print(df.to_string())


# --------------------------------------------------------------------------------------
def job(args):
    name, seed, meth, scen, fault, ev_id, hp = args[:7]
    suffix = args[7] if len(args) > 7 else ""
    torch.set_num_threads(1)
    st = stream(name)
    z = st.z
    O = origins("test")
    bb = backbone(name, seed)
    C = z.shape[1]
    evs = events_for(name, fault)
    if scen == "Clean":
        I = F = z
        diag_times = sorted({t for ev in evs for t in (ev.end + H, ev.end + L + H)})
        ev = None
    else:
        ev = evs[ev_id]
        x, _ = inject(z, ev)
        I = x if scen in ("Input-only", "Both") else z
        F = x if scen in ("Feedback-only", "Both") else z
        diag_times = [ev.end + H, ev.end + L + H]
    torch.manual_seed(seed)
    m = build_method(meth, bb, L, H, C, seed, hp)
    t0 = time.perf_counter()
    r = run_online(m, I, F, O, L, H, snapshot_times=diag_times)
    wall = time.perf_counter() - t0
    mse, mae = errors(r["preds"], z, O, H)
    diag = {}
    for t, state in r["snapshots"].items():
        Od = list(range(t, t + 4 * H))
        p = predict_with_state(m, state, z, Od, L)
        dm, _ = errors(p, z, Od, H)
        diag[f"diag_{t}"] = dm.astype(np.float32)
    tag = f"{name}__s{seed}__{meth}__{scen}__{fault['tag']}__e{ev_id if ev is not None else 'NA'}{suffix}"
    os.makedirs(RAW_DIR, exist_ok=True)
    path = os.path.join(RAW_DIR, tag + ".npz")
    np.savez_compressed(path, preds=r["preds"], origins=np.asarray(O), mse=mse.astype(np.float32),
                        mae=mae.astype(np.float32), **diag)
    meta = dict(tag=tag, stream=name, seed=seed, method=meth, scenario=scen, fault=fault["tag"],
                event=ev_id if ev is not None else -1, hp=json.dumps(hp), n_trainable=m.n_trainable(),
                n_feedback=m.n_feedback, n_updates=m.n_updates, update_time_s=m.update_time, wall_s=wall,
                update_ms_per_feedback=1000 * m.update_time / max(m.n_feedback, 1),
                block_sizes=json.dumps(sorted(set(getattr(m, "block_sizes", [])))), variant=suffix
                )
    return meta, path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def grid(kind):
    with open(os.path.join(RES_DIR, "hp_selected.json")) as f:
        HP = json.load(f)
    jobs = []
    if kind == "main":
        for name, seed, meth in itertools.product(CFG["streams"], CFG["model_seeds"], CFG["methods"]):
            hp = HP[name][meth]
            jobs.append((name, seed, meth, "Clean", MAIN_FAULT, -1, hp))
            for scen, e in itertools.product(["Input-only", "Feedback-only", "Both"], range(CFG["main_fault"]["n_events"])):
                jobs.append((name, seed, meth, scen, MAIN_FAULT, e, hp))
    elif kind == "sens":
        name = "ETTh1"
        for fault in CFG["sensitivity_faults_ETTh1"]:
            for seed, meth in itertools.product(CFG["model_seeds"], CFG["methods"]):
                hp = HP[name][meth]
                jobs.append((name, seed, meth, "Clean", fault, -1, hp))   # needed for diag snapshot times
                for scen, e in itertools.product(["Input-only", "Both"], range(CFG["main_fault"]["n_events"])):
                    jobs.append((name, seed, meth, scen, fault, e, hp))
    elif kind == "lrsweep":
        # DIAGNOSTIC ONLY (not used for selection or ranking): dose-response of contamination
        # effects to adaptation strength on ETTh1, main fault, same seeds/events.
        name = "ETTh1"
        configs = [("Naive", {"lr": lr}) for lr in (1e-4, 3e-4, 1e-3, 3e-3)] + \
                  [("Naive-indep", {"lr": lr}) for lr in (1e-4, 3e-4, 1e-3, 3e-3)] + \
                  [("Huber", {"lr": lr, "delta": 0.1}) for lr in (1e-4, 3e-4, 1e-3, 3e-3)] + \
                  [("TAFAS-Full", {"lr": lr}) for lr in (1e-3, 3e-3, 1e-2)] + \
                  [("COSA-Full", {"lr": lr}) for lr in (1e-3, 3e-3, 1e-2)]
        for (meth, hp), seed in itertools.product(configs, CFG["model_seeds"]):
            suf = "__lr" + "_".join(f"{k}{v:g}" for k, v in hp.items())
            jobs.append((name, seed, meth, "Clean", MAIN_FAULT, -1, hp, suf))
            for scen, e in itertools.product(["Input-only", "Both"], range(CFG["main_fault"]["n_events"])):
                jobs.append((name, seed, meth, scen, MAIN_FAULT, e, hp, suf))
    return jobs


def run_grid(kind, workers):
    import multiprocessing as mp
    import pandas as pd
    jobs = grid(kind)
    print(f"{kind}: {len(jobs)} jobs on {workers} workers", flush=True)
    t0 = time.time()
    metas = []
    with mp.get_context("fork").Pool(workers) as pool:
        for i, (meta, path) in enumerate(pool.imap_unordered(job, jobs)):
            meta["raw_file"] = os.path.basename(path)
            meta["raw_sha256"] = sha(path)
            metas.append(meta)
            if i % 50 == 0:
                print(f"  {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s  {meta['tag']}", flush=True)
    df = pd.DataFrame(metas).sort_values("tag")
    df.to_csv(os.path.join(RES_DIR, f"run_manifest_{kind}.csv"), index=False)
    print(f"done {len(df)} jobs in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        tune()
    elif cmd == "events":
        write_events()
    elif cmd in ("main", "sens", "lrsweep"):
        run_grid(cmd, int(sys.argv[2]) if len(sys.argv) > 2 else 32)
