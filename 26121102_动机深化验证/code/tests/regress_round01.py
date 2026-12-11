"""Regression: the Round-02 engine/methods reproduce Round-01 stored predictions bit-for-bit
(lazy per-window backbone calls, same checkpoints / hyper-parameters / events, H=24)."""
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tsf.backbone import Backbone, freeze  # noqa: E402
from tsf.data import load_stream, VAL_END, TEST_END  # noqa: E402
from tsf.engine import run_online  # noqa: E402
from tsf.faults import Event, inject  # noqa: E402
from tsf.methods import build_method  # noqa: E402

WORK = "/data/datasets/zpz/warehouse/TSF/workspace"
R1 = "/data/datasets/zpz/warehouse/TSF/审阅/26121101_项目初验证"
L, H = 96, 24
HP = json.load(open(f"{R1}/results/hp_selected.json"))
import pandas as pd  # noqa: E402
EV = pd.read_csv(f"{R1}/results/events.csv")


def check(stream, seed, meth, scen, ev_id):
    torch.set_num_threads(1)
    st = load_stream(stream, f"{WORK}/data")
    z = st.z
    bb = Backbone(L, H, z.shape[1])
    bb.load_state_dict(torch.load(f"{WORK}/checkpoints/{stream}_DLinear_L{L}_H{H}_seed{seed}.pt", map_location="cpu"))
    freeze(bb)
    O = list(range(VAL_END - 1, TEST_END - H))
    I = Fb = z
    if scen != "Clean":
        r = EV[(EV.stream == stream) & (EV.fault_tag == "main_bias0.5_D4H") & (EV.event_id == ev_id)].iloc[0]
        ev = Event(int(r.event_id), int(r.event_seed), int(r.channel), int(r.start), int(r.duration), int(r.sign),
                   float(r.magnitude), r.operator)
        x, _ = inject(z, ev)
        I = x if scen in ("Input-only", "Both") else z
        Fb = x if scen in ("Feedback-only", "Both") else z
    torch.manual_seed(seed)
    m = build_method(meth, bb, L, H, z.shape[1], seed, HP[stream][meth])
    res = run_online(m, I, Fb, O, L, H)
    tag = f"{stream}__s{seed}__{meth}__{scen}__main_bias0.5_D4H__e{ev_id if scen != 'Clean' else 'NA'}"
    old = np.load(f"{WORK}/raw_runs/{tag}.npz")["preds"]
    d = float(np.abs(old - res["preds"]).max())
    return dict(tag=tag, max_abs_diff=d, identical=bool(d == 0.0), n_updates=m.n_updates)


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(s, 0, m, sc, 0) for s in ["SynVAR-drift", "SynVAR-stable", "ETTh1"]
            for m in ["Naive", "TAFAS-Full", "COSA-Full"] for sc in ["Clean", "Both"]]
    with mp.get_context("fork").Pool(18) as p:
        out = p.starmap(check, jobs)
    df = pd.DataFrame(out)
    print(df.to_string())
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs"), exist_ok=True)
    df.to_csv(os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs", "regression_round01.csv"), index=False)
    print("ALL IDENTICAL" if df.identical.all() else "MISMATCH")
