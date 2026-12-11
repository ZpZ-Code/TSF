"""Task A: Weather missing-value audit, cleaning rule, before/after statistics, mask and checksums,
new checkpoint record. Writes results/A_*.csv / .json / .npz."""
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

from common import CKPT_DIR, DATA_DIR, LOG_DIR, RES_DIR, H, L, origins, stream
from tsf.data import MISSING_CODE, load_weather, sha256_file

p = os.path.join(DATA_DIR, "weather.csv")
df = pd.read_csv(p)
W0 = load_weather(p)                 # Round-02 processing (the -9999 code treated as a measurement)
W = stream("WeatherClean")
cols = W.columns
raw = df[cols].values.astype(np.float64)
N, tr, va = len(df), W.train_end, W.val_end
dates = pd.to_datetime(df["date"].values)
split = np.where(np.arange(N) < tr, "train", np.where(np.arange(N) < va, "val", "test"))

# ---- A.1 audit per channel
rows = []
for c, name in enumerate(cols):
    m = raw[:, c] == MISSING_CODE
    idx = np.where(m)[0]
    runs = []
    if len(idx):
        b = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        runs = [(int(r[0]), int(r[-1])) for r in b]
    rows.append(dict(channel=c, name=name, n_missing=int(m.sum()), frac_missing=float(m.mean()),
                     n_missing_train=int(m[:tr].sum()), n_missing_val=int(m[tr:va].sum()), n_missing_test=int(m[va:].sum()),
                     n_runs=len(runs), longest_run=max([b - a + 1 for a, b in runs], default=0),
                     first_missing=str(dates[idx[0]]) if len(idx) else "", last_missing=str(dates[idx[-1]]) if len(idx) else "",
                     missing_rows=";".join(f"{a}-{b}" if a != b else f"{a}" for a, b in runs),
                     other_codes_le_minus900=int(((raw[:, c] <= -900) & ~m).sum())))
A = pd.DataFrame(rows)
A.to_csv(os.path.join(RES_DIR, "A_weather_missing_audit.csv"), index=False)

# ---- before / after statistics (raw units, training split, the quantities used for standardization)
st = []
for c, name in enumerate(cols):
    v0 = raw[:tr, c]
    v1 = v0[v0 != MISSING_CODE]
    st.append(dict(channel=c, name=name, r2_train_mean=W0.mean[c], r2_train_std=W0.std[c], r2_train_min=v0.min(),
                   r3_train_mean=W.mean[c], r3_train_std=W.std[c], r3_train_min=v1.min(), r3_train_max=v1.max(),
                   std_ratio_r2_over_r3=W0.std[c] / W.std[c], fill_init_train_median_z=float(W.fill_init[c]),
                   r2_bias_0p5sigma_raw=0.5 * W0.std[c], r3_bias_0p5sigma_raw=0.5 * W.std[c]))
S = pd.DataFrame(st)
S.to_csv(os.path.join(RES_DIR, "A_weather_stats_before_after.csv"), index=False)

# ---- valid labels per split / channel (label = target row of some origin of the split)
lab = []
for sp in ("train", "val", "test"):
    O = origins("WeatherClean", sp)
    rows_ = np.arange(O[0] + 1, O[-1] + H + 1)
    win = np.stack([W.valid[t + 1:t + H + 1] for t in O]).sum((0, 1))
    for c, name in enumerate(cols):
        lab.append(dict(split=sp, channel=c, name=name, n_label_rows=len(rows_), n_valid_label_rows=int(W.valid[rows_, c].sum()),
                        n_window_label_elems=len(O) * H, n_valid_window_label_elems=int(win[c])))
pd.DataFrame(lab).to_csv(os.path.join(RES_DIR, "A_weather_valid_labels.csv"), index=False)

# ---- mask + checksums
miss = np.argwhere(~W.valid)
np.savez_compressed(os.path.join(RES_DIR, "A_weather_missing_mask.npz"), missing_row_col=miss.astype(np.int32),
                    shape=np.array(W.valid.shape), columns=np.array(cols))
info = dict(W.info)
info.update(rule="-9999 -> missing (NaN); train mean/std from valid train observations; model input = causal forward fill "
                 "of standardized observations, leading gaps = median of valid training values (standardized); no back-fill / "
                 "interpolation; training loss, validation early stopping, online adaptation losses and evaluation only on valid labels",
            split=dict(train=[0, tr], val=[tr, va], test=[va, N]),
            sha256_obs_standardized_nan=hashlib.sha256(np.nan_to_num(W.obs, nan=-1e30).tobytes()).hexdigest(),
            r2_sha256_z=hashlib.sha256(W0.z.tobytes()).hexdigest(),
            missing_in_val_or_test=int((~W.valid[tr:]).sum()))
ck = []
for f in sorted(glob.glob(os.path.join(CKPT_DIR, "*.pt"))):
    nm = os.path.basename(f)
    ds = nm.split("_DLinear")[0]
    seed = int(nm.split("seed")[1][:-3])
    rec = os.path.join(LOG_DIR, "backbone_training", f"{ds}_DLinear_seed{seed}.json")
    r = json.load(open(rec)) if os.path.exists(rec) else {}
    ck.append(dict(dataset=ds, seed=seed, file=nm, sha256=sha256_file(f), epochs=r.get("epochs"), best_val_mse=r.get("best_val_mse"),
                   test_mse_batch=r.get("test_mse_batch"), test_mae_batch=r.get("test_mae_batch"),
                   origin="Round-02 checkpoint re-used (ETTh1 unchanged)" if ds == "ETTh1" else "trained in Round 03"))
pd.DataFrame(ck).to_csv(os.path.join(RES_DIR, "A_checkpoints_r3.csv"), index=False)
with open(os.path.join(RES_DIR, "A_weather_clean_info.json"), "w") as f:
    json.dump(info, f, indent=1)
print(A[A.n_missing > 0].drop(columns=["missing_rows"]).to_string())
print(S[S.std_ratio_r2_over_r3 > 1.0001][["name", "r2_train_mean", "r2_train_std", "r3_train_mean", "r3_train_std", "std_ratio_r2_over_r3"]].to_string())
