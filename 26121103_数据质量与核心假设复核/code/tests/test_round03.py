"""Round-03 tests (data quality, masks, independent blocks, single-component probes).
Run:  python tests/test_round03.py   -> logs/test_round03.log
The Round-02 suite (tests/test_round02.py) and the Round-01 regression (tests/regress_round01.py) are
also run unchanged against the Round-03 code. Uses the Round-01 SynVAR-drift checkpoint (L=96, H=24)
for the fast online checks."""
import copy
import json
import os
import sys
import traceback

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tsf.backbone import Backbone, freeze, state_hash  # noqa: E402
from tsf.data import VAL_END, causal_ffill, load_stream  # noqa: E402
from tsf.engine import errors, probe_predict, run_online  # noqa: E402
from tsf.faults import Event, block_span, inject  # noqa: E402
from tsf.methods import build_method, graft, masked_loss, reset_opt, state_distance  # noqa: E402

torch.set_num_threads(4)
WORK = "/data/datasets/zpz/warehouse/TSF/workspace"
R1 = "/data/datasets/zpz/warehouse/TSF/审阅/26121101_项目初验证"
RES = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results")
L, H = 96, 24
ST = load_stream("SynVAR-drift", f"{WORK}/data")
Z = ST.z
C = Z.shape[1]
BB = Backbone(L, H, C)
BB.load_state_dict(torch.load(f"{WORK}/checkpoints/SynVAR-drift_DLinear_L{L}_H{H}_seed0.pt", map_location="cpu"))
freeze(BB)
HP = json.load(open(f"{R1}/results/hp_selected.json"))["SynVAR-drift"]
HP["Huber"] = HP.get("Huber", {"lr": 1e-3, "delta": 0.5})
O = list(range(VAL_END - 1, VAL_END - 1 + 600))
EV = Event(0, 0, 2, O[0] + 150, 4 * H, 1, 0.5, "bias")
RESULTS = []


def test(fn):
    def w():
        try:
            fn()
            RESULTS.append((fn.__name__, "PASS", ""))
        except Exception as ex:  # noqa: BLE001
            RESULTS.append((fn.__name__, "FAIL", f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}"))
    w.__name__ = fn.__name__
    return w


def mk(name):
    torch.manual_seed(0)
    return build_method(name, BB, L, H, C, 0, HP[name])


@test
def t01_weather_cleaning_and_causal_ffill():
    raw = pd.read_csv(f"{WORK}/data/weather.csv")
    W = load_stream("WeatherClean", f"{WORK}/data")
    cols = [c for c in raw.columns if c not in ("date", "OT")] + ["OT"]
    rv = raw[cols].values
    assert np.array_equal(~W.valid, rv == -9999.0)
    assert not np.isnan(W.z).any() and np.isnan(W.obs).sum() == (rv == -9999.0).sum()
    tr = W.train_end
    for c in range(len(cols)):
        v = rv[:tr, c][rv[:tr, c] != -9999.0]
        assert np.isclose(W.mean[c], v.mean()) and np.isclose(W.std[c], v.std())
    # valid positions: z is exactly the standardized observation
    assert np.allclose(W.z[W.valid], ((rv - W.mean) / W.std)[W.valid], atol=1e-5)
    # causal: filled value at a missing row equals the last valid value before it
    for c, t in zip(*np.where(~W.valid.T)):
        prev = np.where(W.valid[:t, c])[0]
        exp = W.z[prev[-1], c] if len(prev) else W.fill_init[c]
        assert W.z[t, c] == exp
    # no future use: perturbing rows > t never changes filled rows <= t
    rng = np.random.default_rng(0)
    a = rng.normal(size=(300, 3)).astype(np.float32)
    a[rng.random(a.shape) < 0.2] = np.nan
    a[:5, 1] = np.nan
    init = np.array([9., 8., 7.], dtype=np.float32)
    f1 = causal_ffill(a, init)
    assert np.all(f1[:5, 1] == 8.0)
    for t in (10, 100, 250):
        b = a.copy()
        b[t + 1:] = rng.normal(size=b[t + 1:].shape)
        assert np.array_equal(causal_ffill(b, init)[:t + 1], f1[:t + 1])


@test
def t02_masked_loss():
    torch.manual_seed(0)
    p = torch.randn(3, H, C, requires_grad=True)
    y = torch.randn(3, H, C)
    assert torch.equal(masked_loss(p, y, None), F.mse_loss(p, y))
    assert torch.equal(masked_loss(p, y, None, "huber", 0.5), F.huber_loss(p, y, delta=0.5))
    assert torch.allclose(masked_loss(p, y, torch.ones(3, H, C, dtype=torch.bool)), F.mse_loss(p, y))
    m = torch.rand(3, H, C) > 0.3
    y2 = y.clone()
    y2[~m] = 1e6                                   # values at invalid labels must not matter
    for kind in ("mse", "huber"):
        l1, l2 = masked_loss(p, y, m, kind, 0.5), masked_loss(p, y2, m, kind, 0.5)
        g1 = torch.autograd.grad(l1, p)[0]
        g2 = torch.autograd.grad(l2, p)[0]
        assert torch.allclose(l1, l2) and torch.equal(g1, g2) and torch.all(g1[~m] == 0)


@test
def t03_masked_errors():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(500, C)).astype(np.float32)
    Oo = list(range(100, 300))
    P = rng.normal(size=(len(Oo), H, C)).astype(np.float32)
    m0, a0 = errors(P, z, Oo, H)
    m1, a1, c1 = errors(P, z, Oo, H, valid=np.ones_like(z, dtype=bool), with_count=True)
    assert np.array_equal(m0, m1) and np.array_equal(a0, a1) and (c1 == H).all()
    v = rng.random(z.shape) > 0.1
    z2 = z.copy()
    z2[~v] = 1e6
    mA, _, cA = errors(P, z, Oo, H, valid=v, with_count=True)
    mB, _, cB = errors(P, z2, Oo, H, valid=v, with_count=True)
    assert np.allclose(mA, mB, equal_nan=True) and np.array_equal(cA, cB)
    k, c = 7, 3
    vv = v[Oo[k] + 1:Oo[k] + H + 1, c]
    assert np.isclose(mA[k, c], ((P[k, :, c] - z[Oo[k] + 1:Oo[k] + H + 1, c]) ** 2)[vv].mean())


@test
def t04_online_feedback_mask_hides_invalid_labels():
    """Every method: changing feedback VALUES at invalid (missing) positions changes nothing."""
    rng = np.random.default_rng(2)
    v = np.ones_like(Z, dtype=bool)
    v[O[0]:O[-1] + H] = rng.random((O[-1] + H - O[0], C)) > 0.05
    F2 = Z.copy()
    F2[~v] = 50.0
    for name in ["Naive", "Huber", "TAFAS-Full", "COSA-Full"]:
        r1 = run_online(mk(name), Z, Z, O, L, H, fb_valid=v)
        r2 = run_online(mk(name), Z, F2, O, L, H, fb_valid=v)
        r0 = run_online(mk(name), Z, Z, O, L, H)
        assert np.array_equal(r1["preds"], r2["preds"]), name
        assert not np.array_equal(r1["preds"], r0["preds"]), name      # the mask is actually used
        r3 = run_online(mk(name), Z, Z, O, L, H, fb_valid=np.ones_like(Z, dtype=bool))
        assert np.array_equal(r3["preds"], r0["preds"]), name           # all-valid == Round-02 numerics


@test
def t05_fault_on_observed_stream_with_missing():
    W = load_stream("WeatherClean", f"{WORK}/data")
    c = int(np.where((~W.valid).any(0))[0][0])
    t_m = int(np.where(~W.valid[:, c])[0][0])
    ev = Event(0, 0, c, t_m - 5, 20, 1, 0.5, "bias")
    xo, mask = inject(W.obs, ev)
    assert np.isnan(xo[t_m, c]) and mask[t_m, c]
    x = W.to_input(xo)
    prev = t_m - 1
    while not W.valid[prev, c]:
        prev -= 1
    assert x[t_m, c] == xo[prev, c] == np.float32(W.z[prev, c] + np.float32(0.5))   # filled from the (biased) last observation
    assert np.array_equal(x[:ev.start], W.z[:ev.start])


@test
def t06_event_blocks_are_disjoint_and_maximal():
    E = pd.read_csv(os.path.join(RES, "events_r3.csv"))
    cap = pd.read_csv(os.path.join(RES, "B_block_capacity.csv"))
    for ds, d in E[E.design == "block"].groupby("dataset"):
        d = d.sort_values("start")
        assert (d.span_first_origin >= d.first_test_origin).all() and (d.span_last_origin <= d.last_test_origin).all()
        assert (d.data_row_lo.values[1:] > d.data_row_hi.values[:-1]).all(), ds
        c = cap[cap.dataset == ds].iloc[0]
        assert c.n_blocks == len(d)
        assert (c.n_test_origins + c.gap) < (c.n_blocks + 1) * (c.block_span + c.gap), ds   # one more would not fit
        b, a = block_span(96, 96, 384, int(c.M))
        assert (d.span_last_origin - d.span_first_origin + 1 == b + a + 1).all()


@test
def t07_single_component_probes_are_independent():
    T = EV.end + L + H
    X, _ = inject(Z, EV)
    for name in ["Naive", "TAFAS-Full", "COSA-Full"]:
        ms = mk(name)
        rs = run_online(ms, X, X, O, L, H, snapshot_times=[T])
        r_plain = run_online(mk(name), X, X, O, L, H)
        assert rs["seq_hash"] == r_plain["seq_hash"]
        mc = mk(name)
        rc = run_online(mc, Z, Z, O, L, H, snapshot_times=[T])
        S, Cl = rs["snapshots"][T], rc["snapshots"][T]
        hS = [state_hash(m) for m in S.modules()]
        optS = copy.deepcopy(S.opt.state_dict())
        dist0 = state_distance(S, S)
        assert dist0["param_l2"] == 0 and dist0.get("opt_exp_avg_l2", 0) == 0
        assert state_distance(S, Cl)["param_l2"] > 0
        variants = [graft(S, Cl, {"params"}), graft(S, Cl, {"opt"}), graft(S, Cl, {"mem"}), reset_opt(S)]
        Op = list(range(T, T + 2 * H))
        for v in variants:
            vv = copy.deepcopy(v)
            vv.audit_enabled = False
            run_online(vv, Z, Z, Op, L, H, resume=True)
            probe_predict(v, Z, None, Op, L)
        assert [state_hash(m) for m in S.modules()] == hS                  # snapshot untouched
        assert str(S.opt.state_dict()) == str(optS)
        g = variants[0]
        assert state_distance(g, Cl)["param_l2"] == 0 and [state_hash(m) for m in g.modules()] != hS
        r = reset_opt(S)
        assert len(r.opt.state) == 0 and state_distance(r, S)["param_l2"] == 0
        if name == "COSA-Full":
            assert r.current_lr == r.base_lr and len(r.loss_history) == 0
            gm = variants[2]
            assert list(gm.history) == list(Cl.history) and state_distance(gm, S)["param_l2"] == 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("t") and k[1:3].isdigit()]
    for t in tests:
        t()
        print(RESULTS[-1][0], RESULTS[-1][1], flush=True)
        if RESULTS[-1][1] == "FAIL":
            print(RESULTS[-1][2])
    n = sum(r[1] == "PASS" for r in RESULTS)
    log = os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs", "test_round03.log")
    with open(log, "w") as f:
        for r in RESULTS:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
        f.write(f"{n}/{len(RESULTS)} passed\n")
    print(f"{n}/{len(RESULTS)} passed")
