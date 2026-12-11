"""Compact, uploadable per-origin evidence (the full raw predictions stay in $TSF_WORK/raw_runs):
  results/per_origin_event_windows_main.npz : for every main run with an event (and the Clean run
      cut at each event), per-origin per-channel MSE over the event window
      [s-H-96, e+L+H+4H-1]  (pre + fault + drain + post), float32.
  results/per_origin_clean_whole_test.npz   : per-origin per-channel MSE/MAE of every Clean run on the
      whole test split (normal-adaptation gain).
  results/raw_checksums.csv                 : sha256 of checkpoints / data / raw files not uploaded.
"""
import glob
import hashlib
import os

import numpy as np
import pandas as pd

from common import CKPT_DIR, DATA_DIR, H, L, RAW_DIR, RES_DIR, origins
from tsf.faults import phase_ranges
from analyze import events_of

O0 = origins("test")[0]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


man = pd.read_csv(os.path.join(RES_DIR, "run_manifest_main.csv"))
ev = pd.read_csv(os.path.join(RES_DIR, "events.csv"))
arrs, index = {}, []
for r in man.itertuples():
    d = np.load(os.path.join(RAW_DIR, r.raw_file))
    evs = events_of(ev, r.stream, r.fault)
    targets = evs if r.scenario == "Clean" else [evs[int(r.event)]]
    for e in targets:
        ph = phase_ranges(e, L, H)
        a, b = ph["pre"][0], ph["post"][1]
        key = f"{r.stream}|s{r.seed}|{r.method}|{r.scenario}|e{e.event_id}"
        arrs[key] = d["mse"][a - O0:b - O0 + 1].astype(np.float32)
        index.append(dict(key=key, stream=r.stream, seed=r.seed, method=r.method, scenario=r.scenario,
                          event=e.event_id, first_origin=a, last_origin=b, fault_channel=e.channel,
                          start=e.start, end=e.end))
np.savez_compressed(os.path.join(RES_DIR, "per_origin_event_windows_main.npz"), **arrs)
pd.DataFrame(index).to_csv(os.path.join(RES_DIR, "per_origin_event_windows_main_index.csv"), index=False)

clean = {}
for r in man[man.scenario == "Clean"].itertuples():
    d = np.load(os.path.join(RAW_DIR, r.raw_file))
    clean[f"{r.stream}|s{r.seed}|{r.method}|mse"] = d["mse"].astype(np.float32)
    clean[f"{r.stream}|s{r.seed}|{r.method}|mae"] = d["mae"].astype(np.float32)
clean["origins"] = np.asarray(origins("test"))
np.savez_compressed(os.path.join(RES_DIR, "per_origin_clean_whole_test.npz"), **clean)

rows = [dict(kind="data", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p))
        for p in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))]
rows += [dict(kind="checkpoint", file=os.path.basename(p), sha256=sha(p), bytes=os.path.getsize(p))
         for p in sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt")))]
raw = sorted(glob.glob(os.path.join(RAW_DIR, "*.npz")))
rows.append(dict(kind="raw_runs_dir", file=f"{len(raw)} npz files (sha256 per file in run_manifest_*.csv)",
                 sha256="", bytes=sum(os.path.getsize(p) for p in raw)))
pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, "raw_checksums.csv"), index=False)
for f in ["per_origin_event_windows_main.npz", "per_origin_clean_whole_test.npz"]:
    print(f, os.path.getsize(os.path.join(RES_DIR, f)) // 1024, "KB")
