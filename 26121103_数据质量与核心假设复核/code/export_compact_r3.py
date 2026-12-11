"""Compact uploadable evidence (full per-origin x channel errors stay in $TSF_WORK/raw_runs_r3):
  results/per_origin_block_events.npz : every test run of a 'block' event (+ the Clean run of the same
      method / seed cut to the same span): per-origin MSE over the pre-registered span, columns
      [fault channel, mean of healthy channels] (float32); index in per_origin_block_events_index.csv.gz
  results/per_origin_clean_whole_test.npz : per Clean test run, per-origin MSE averaged over channels
  results/update_trajectories_TAFAS_COSA_block.npz : use-logs (train / paas / hist) of TAFAS / COSA block-event runs
  results/raw_checksums_r3.csv : sha256 of data / checkpoints / y0 caches (not uploaded)"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd

from common import CKPT_DIR, DATA_DIR, H, RAW_DIR, RES_DIR, WORK


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


M = pd.read_csv(os.path.join(RES_DIR, "run_manifest_main_r3.csv"))
EV = pd.read_csv(os.path.join(RES_DIR, "events_r3.csv"))
B = EV[EV.design == "block"]
arr, idx, clean, traj = {}, [], {}, {}
for r in M.itertuples():
    d = None
    evs = B[B.dataset == r.cfg] if r.scenario == "Clean" else B[(B.dataset == r.cfg) & (B.event_id == r.event)]
    for e in evs.itertuples():
        d = d if d is not None else np.load(os.path.join(RAW_DIR, r.raw_file))
        O0 = int(e.first_test_origin)
        a, b = int(e.span_first_origin), int(e.span_last_origin)
        seg = d["mse"][a - O0:b - O0 + 1]
        hl = [c for c in range(seg.shape[1]) if c != e.channel]
        key = f"{r.tag}|e{e.event_id}"
        arr[key] = np.stack([seg[:, e.channel], np.nanmean(seg[:, hl], 1)], 1).astype(np.float32)
        idx.append(dict(key=key, tag=r.tag, cfg=r.cfg, unit=e.unit, seed=r.seed, method=r.method, scenario=r.scenario,
                        event=e.event_id, first_origin=a, last_origin=b, fault_channel=e.channel))
        if r.method in ("TAFAS-Full", "COSA-Full") and r.scenario != "Clean":
            for k in ("train", "paas", "hist"):
                traj[f"{r.tag}|{k}"] = d[f"audit_{k}"].astype(np.int32)
    if r.scenario == "Clean":
        d = d if d is not None else np.load(os.path.join(RAW_DIR, r.raw_file))
        clean[r.tag] = np.nanmean(d["mse"], 1).astype(np.float32)
        if r.method in ("TAFAS-Full", "COSA-Full"):
            for k in ("train", "paas", "hist"):
                traj[f"{r.tag}|{k}"] = d[f"audit_{k}"].astype(np.int32)
np.savez_compressed(os.path.join(RES_DIR, "per_origin_block_events.npz"), **arr)
pd.DataFrame(idx).to_csv(os.path.join(RES_DIR, "per_origin_block_events_index.csv.gz"), index=False)
np.savez_compressed(os.path.join(RES_DIR, "per_origin_clean_whole_test.npz"), **clean)
np.savez_compressed(os.path.join(RES_DIR, "update_trajectories_TAFAS_COSA_block.npz"), **traj)
rows = [dict(kind="data", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p)) for p in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))]
rows += [dict(kind="checkpoint", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p)) for p in sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))]
rows += [dict(kind="y0_cache", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p)) for p in sorted(glob.glob(os.path.join(WORK, "y0_cache_r3", "*.npy")))]
raw = sorted(glob.glob(os.path.join(RAW_DIR, "*.npz")))
rows.append(dict(kind="raw_runs_dir", file=f"{len(raw)} npz files (sha256 per file in run_manifest_*_r3.csv)", sha256="",
                 bytes=sum(os.path.getsize(p) for p in raw)))
pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "raw_checksums_r3.csv"), index=False)
for f in ["per_origin_block_events.npz", "per_origin_clean_whole_test.npz", "update_trajectories_TAFAS_COSA_block.npz"]:
    print(f, os.path.getsize(os.path.join(RES_DIR, f)) // 1024, "KB")
