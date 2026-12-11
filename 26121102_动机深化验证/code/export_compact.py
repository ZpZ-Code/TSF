"""Compact, uploadable evidence (full per-origin x channel errors stay in $TSF_WORK/raw_runs_r2):
  results/per_origin_event_windows.npz   per main/sens run with an event (and the Clean run of
      the same method/seed cut at each event): per-origin MSE on [s-H-96, T_end] where T_end =
      e+L+H+margin+4H, two columns: faulty channel, mean of healthy channels (float32)
  results/per_origin_clean_whole_test.npz  per Clean test run: per-origin MSE averaged over channels
  results/update_trajectories_TAFAS_COSA.npz  use-logs (train / paas / hist) of every TAFAS/COSA
      test run (Naive-type methods update once per origin at t = s + H, rule verified by test t06)
  results/representative_raw_predictions_P0-ETTh1.npz  seed 0, event 0, Clean and Both, origins
      s-H..e+L+H: raw predictions of Frozen/Naive/TAFAS-Full/COSA-Full + reference targets
  results/raw_checksums.csv  sha256 of data / checkpoints / y0 caches (not uploaded)
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd

from common import CFG, CKPT_DIR, DATA_DIR, H, L, RAW_DIR, RES_DIR, WORK, origins, stream


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


M = pd.read_csv(os.path.join(RES_DIR, "run_manifest_main.csv"))
EV = pd.read_csv(os.path.join(RES_DIR, "events.csv"))
arr, idx = {}, []
for r in M[M.split == "test"].itertuples():
    O0 = origins(r.dataset, "test")[0]
    last = origins(r.dataset, "test")[-1]
    d = None
    evs = EV[(EV.dataset == r.dataset) & (EV.fault_tag == ("main_bias0.5_D4H" if r.scenario == "Clean" else r.fault))]
    if r.scenario != "Clean":
        evs = evs[evs.event_id == r.event]
    for e in evs.itertuples():
        a = e.start - H - 96
        b = min(last, e.end + L + H + e.drain_margin + 4 * H)
        if d is None:
            d = np.load(os.path.join(RAW_DIR, r.raw_file))["mse"]
        seg = d[a - O0:b - O0 + 1]
        hl = [c for c in range(seg.shape[1]) if c != e.channel]
        key = f"{r.tag}|e{e.event_id}"
        arr[key] = np.stack([seg[:, e.channel], seg[:, hl].mean(1)], 1).astype(np.float32)
        idx.append(dict(key=key, tag=r.tag, cfg=r.cfg, seed=r.seed, method=r.method, scenario=r.scenario, fault=r.fault,
                        event=e.event_id, first_origin=a, last_origin=b, fault_channel=e.channel))
np.savez_compressed(os.path.join(RES_DIR, "per_origin_event_windows.npz"), **arr)
pd.DataFrame(idx).to_csv(os.path.join(RES_DIR, "per_origin_event_windows_index.csv.gz"), index=False)

clean, traj = {}, {}
for r in M[(M.split == "test")].itertuples():
    if r.scenario == "Clean" or r.method.startswith(("TAFAS", "COSA")):
        d = np.load(os.path.join(RAW_DIR, r.raw_file))
        if r.scenario == "Clean":
            clean[r.tag] = d["mse"].mean(1).astype(np.float32)
        if r.method.startswith(("TAFAS", "COSA")):
            for k in ("train", "paas", "hist"):
                traj[f"{r.tag}|{k}"] = d[f"audit_{k}"].astype(np.int32)
np.savez_compressed(os.path.join(RES_DIR, "per_origin_clean_whole_test.npz"), **clean)
np.savez_compressed(os.path.join(RES_DIR, "update_trajectories_TAFAS_COSA.npz"), **traj)

# representative raw predictions + reference (P0-ETTh1, seed 0, event 0)
st = stream("ETTh1")
e = EV[(EV.dataset == "ETTh1") & (EV.fault_tag == "main_bias0.5_D4H") & (EV.event_id == 0)].iloc[0]
a, b = int(e.start) - H, int(e.end) + L + H
rep = {"origins": np.arange(a, b + 1), "reference_targets_z": np.stack([st.z[t + 1:t + H + 1] for t in range(a, b + 1)]),
       "event": np.array([e.channel, e.start, e.end, e.sign])}
for m in ["Frozen", "Naive", "TAFAS-Full", "COSA-Full"]:
    for sc in ["Clean", "Both"]:
        r = M[(M.cfg == "P0-ETTh1-DLinear") & (M.seed == 0) & (M.method == m) & (M.scenario == sc) &
              ((M.event == 0) | (sc == "Clean")) & (M.fault == "main_bias0.5_D4H")].iloc[0]
        d = np.load(os.path.join(RAW_DIR, r.raw_file))
        p0 = int(d["preds_first_origin"])
        rep[f"{m}|{sc}"] = d["preds"][a - p0:b - p0 + 1].astype(np.float32)
        rep[f"{m}|{sc}|mse_check"] = d["mse"][a - origins("ETTh1", "test")[0]:b - origins("ETTh1", "test")[0] + 1]
np.savez_compressed(os.path.join(RES_DIR, "representative_raw_predictions_P0-ETTh1.npz"), **rep)
# self-check: stored mse equals the recomputed error of the stored predictions
for m in ["Frozen", "Naive", "TAFAS-Full", "COSA-Full"]:
    for sc in ["Clean", "Both"]:
        mse = ((rep[f"{m}|{sc}"] - rep["reference_targets_z"]) ** 2).mean(1)
        assert np.allclose(mse, rep[f"{m}|{sc}|mse_check"], atol=1e-6), (m, sc)

rows = [dict(kind="data", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p))
        for p in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))]
rows += [dict(kind="checkpoint", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p))
         for p in sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))]
rows += [dict(kind="y0_cache", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p))
         for p in sorted(glob.glob(os.path.join(WORK, "y0_cache_r2", "*.npy")))]
raw = sorted(glob.glob(os.path.join(RAW_DIR, "*.npz")))
rows.append(dict(kind="raw_runs_dir", file=f"{len(raw)} npz files (sha256 per file in run_manifest_*.csv)", sha256="",
                 bytes=sum(os.path.getsize(p) for p in raw)))
pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "raw_checksums.csv"), index=False)
for f in ["per_origin_event_windows.npz", "per_origin_clean_whole_test.npz", "update_trajectories_TAFAS_COSA.npz",
          "representative_raw_predictions_P0-ETTh1.npz"]:
    print(f, os.path.getsize(os.path.join(RES_DIR, f)) // 1024, "KB")
