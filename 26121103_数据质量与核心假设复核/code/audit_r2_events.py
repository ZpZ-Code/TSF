"""Task B.1: overlap audit of the Round-02 event list (read-only use of Round-02 result files).
For every pair of Round-02 events of the same dataset (main fault), the overlap of
  fault rows        [s, e]
  evaluation window [s-H, e+L+H+4H-1]                (origins; Round-02 'event' window)
  analysis span     [s-H-96, e+L+H+M+4H-1]           (origins incl. pre window and drain margin)
  nominal drain     [e+1, e+L+H-1]                   (origins)
  actual drain      [e+1, max T_act - 1]             (origins; max over every Round-02 run of the event)
  data rows         rows touched by the evaluation window (inputs t-L+1 .. targets t+H)
Writes results/B_r2_event_overlap_pairs.csv and results/B_r2_event_overlap_matrix_<ds>.csv (fraction of
the evaluation window of the row event shared with the column event)."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.join(HERE, "..", "..", "26121102_动机深化验证", "results")
RES = os.path.join(HERE, "..", "results")
L = H = 96
E = pd.read_csv(os.path.join(R2, "events.csv"))
E = E[E.fault_tag == "main_bias0.5_D4H"]
D = pd.read_csv(os.path.join(R2, "drain_audit_runs.csv.gz"))
D = D[D.fault == "main_bias0.5_D4H"]
D["dataset"] = np.where(D.cfg.str.contains("ETTh1"), "ETTh1", "Weather")
act = D.groupby(["dataset", "event"]).actual_drain.max()


def iv(r, kind):
    s, e = int(r.start), int(r.end)
    if kind == "fault_rows":
        return s, e
    if kind == "eval_window":
        return s - H, e + L + H + 4 * H - 1
    if kind == "analysis_span":
        return s - H - 96, e + L + H + int(r.drain_margin) + 4 * H - 1
    if kind == "nominal_drain":
        return e + 1, e + L + H - 1
    if kind == "actual_drain":
        return e + 1, int(act[(r.dataset, r.event_id)]) - 1
    if kind == "eval_data_rows":
        return s - H - L + 1, e + L + H + 4 * H - 1 + H
    raise KeyError(kind)


KINDS = ["fault_rows", "eval_window", "analysis_span", "nominal_drain", "actual_drain", "eval_data_rows"]
rows = []
for ds, d in E.groupby("dataset"):
    d = d.sort_values("event_id")
    M = np.zeros((len(d), len(d)))
    for i, a in enumerate(d.itertuples()):
        for j, b in enumerate(d.itertuples()):
            if j <= i:
                if i == j:
                    M[i, j] = 1.0
                continue
            row = dict(dataset=ds, event_a=a.event_id, event_b=b.event_id)
            for k in KINDS:
                a0, a1 = iv(a, k)
                b0, b1 = iv(b, k)
                ov = max(0, min(a1, b1) - max(a0, b0) + 1)
                row[f"{k}_overlap"] = ov
                row[f"{k}_frac_of_a"] = round(ov / (a1 - a0 + 1), 3)
            rows.append(row)
            a0, a1 = iv(a, "eval_window")
            b0, b1 = iv(b, "eval_window")
            ov = max(0, min(a1, b1) - max(a0, b0) + 1)
            M[i, j] = ov / (a1 - a0 + 1)
            M[j, i] = ov / (b1 - b0 + 1)
    pd.DataFrame(M, index=[f"e{k}" for k in d.event_id], columns=[f"e{k}" for k in d.event_id]).round(3).to_csv(
        os.path.join(RES, f"B_r2_event_overlap_matrix_{ds}.csv"))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(RES, "B_r2_event_overlap_pairs.csv"), index=False)
summ = P.groupby("dataset").agg(
    pairs=("event_a", "size"),
    pairs_eval_window_overlap=("eval_window_overlap", lambda x: int((x > 0).sum())),
    pairs_data_rows_overlap=("eval_data_rows_overlap", lambda x: int((x > 0).sum())),
    pairs_fault_rows_overlap=("fault_rows_overlap", lambda x: int((x > 0).sum())),
    pairs_actual_drain_overlap=("actual_drain_overlap", lambda x: int((x > 0).sum())),
    mean_eval_window_frac=("eval_window_frac_of_a", "mean"))
summ.to_csv(os.path.join(RES, "B_r2_event_overlap_summary.csv"))
print(summ.to_string())
# eval-window extent of each event and how many non-overlapping windows exist (greedy, by start)
for ds, d in E.groupby("dataset"):
    w = sorted(iv(r, "eval_data_rows") for r in d.itertuples())
    k, last = 0, -10 ** 9
    for a, b in w:
        if a > last:
            k += 1
            last = b
    print(ds, "max set of mutually data-disjoint Round-02 events (greedy):", k)
