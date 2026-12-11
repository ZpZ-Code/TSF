"""Regression: Round-03 ETTh1 runs on the six Round-02 events (design nested_r2, event ids 100+k) must equal
the Round-02 P0-ETTh1-DLinear runs bit for bit (same data, checkpoints, hyper-parameters; Round-03 'Huber'
selected the same (lr, delta) as Round-02 'Huber-indepLR'). Compares the stored per-origin per-channel MSE.
Writes logs/regression_round02.csv."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RAW_DIR, RES_DIR  # noqa: E402

R2RAW = "/data/datasets/zpz/warehouse/TSF/workspace/raw_runs_r2"
M = pd.read_csv(os.path.join(RES_DIR, "run_manifest_main_r3.csv"))
M = M[(M.cfg == "ETTh1") & ((M.event >= 100) | (M.scenario == "Clean"))]
name2 = {"Huber": "Huber-indepLR"}
rows = []
for r in M.itertuples():
    k = r.event - 100 if r.scenario != "Clean" else "NA"
    t2 = f"P0-ETTh1-DLinear__s{r.seed}__{name2.get(r.method, r.method)}__{r.scenario}__main_bias0.5_D4H__e{k}__test.npz"
    a = np.load(os.path.join(RAW_DIR, r.tag + ".npz"))["mse"]
    b = np.load(os.path.join(R2RAW, t2))["mse"]
    rows.append(dict(r3=r.tag, r2=t2, max_abs_diff=float(np.abs(a - b).max()), identical=bool(np.array_equal(a, b))))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs", "regression_round02.csv"), index=False)
print(len(df), "runs compared;", "ALL IDENTICAL" if df.identical.all() else f"MISMATCH {int((~df.identical).sum())}")
print(df.max_abs_diff.max())
