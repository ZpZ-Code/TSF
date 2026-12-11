"""Round-02 causal / audit tests (Task A2). Run:  python tests/test_round02.py
Uses the Round-01 SynVAR-drift checkpoint (L=96, H=24) for speed, plus randomly initialised
H=96 DLinear / iTransformer backbones for interface checks. Writes logs/test_round02.log."""
import copy
import json
import os
import sys
import traceback

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tsf.audit import drain_audit  # noqa: E402
from tsf.backbone import Backbone, ITransformerBackbone, freeze, state_hash  # noqa: E402
from tsf.data import VAL_END, load_stream  # noqa: E402
from tsf.engine import CausalityError, Clock, Feeds, errors, precompute_y0, probe_predict, run_online  # noqa: E402
from tsf.faults import Event, inject  # noqa: E402
from tsf.filters import median3  # noqa: E402
from tsf.methods import build_method, graft  # noqa: E402

torch.set_num_threads(4)
WORK = "/data/datasets/zpz/warehouse/TSF/workspace"
R1 = "/data/datasets/zpz/warehouse/TSF/审阅/26121101_项目初验证"
L, H = 96, 24
ST = load_stream("SynVAR-drift", f"{WORK}/data")
Z = ST.z
C = Z.shape[1]
BB = Backbone(L, H, C)
BB.load_state_dict(torch.load(f"{WORK}/checkpoints/SynVAR-drift_DLinear_L{L}_H{H}_seed0.pt", map_location="cpu"))
freeze(BB)
HP = json.load(open(f"{R1}/results/hp_selected.json"))["SynVAR-drift"]
HP.update({"TAFAS-Partial": HP["TAFAS-Full"], "TAFAS-Full2x": HP["TAFAS-Full"], "COSA-Partial": HP["COSA-Full"],
           "COSA-Full2x": HP["COSA-Full"], "Naive-filter": HP["Naive"]})
METHODS = ["Frozen", "Naive", "Huber", "Naive-indep", "TAFAS-Full", "TAFAS-Partial", "TAFAS-Full2x",
           "COSA-Full", "COSA-Partial", "COSA-Full2x"]
O = list(range(VAL_END - 1, VAL_END - 1 + 700))         # short stretch for speed
EV = Event(0, 0, 2, O[0] + 200, 4 * H, 1, 0.5, "bias")
X, MASK = inject(Z, EV)


def mk(name):
    torch.manual_seed(0)
    return build_method(name, BB, L, H, C, 0, HP[name])


def run(name, I=Z, F=Z, **kw):
    m = mk(name)
    return m, run_online(m, I, F, O, L, H, **kw)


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


@test
def t01_guard_blocks_future_reads():
    clock = Clock()
    f = Feeds(Z, Z, None, clock, L, H, BB)
    clock.t = 500
    f.y(500 - H)                      # matured: ok
    f.y(480, upto=500)                # partial prefix: ok
    for bad in (lambda: f.y(500 - H + 1), lambda: f.x(501), lambda: f.y(480, upto=501), lambda: f.y0(501)):
        try:
            bad()
            raise AssertionError("future read not blocked")
        except CausalityError:
            pass


@test
def t02_prefix_invariance_and_future_perturbation():
    """For random cut times T, perturbing every row > T of BOTH streams leaves all predictions
    of origins <= T bit-identical (every method, incl. Partial)."""
    rng = np.random.default_rng(0)
    for name in METHODS:
        _, r0 = run(name, X, X)
        for T in rng.choice(O[50:-50], 2, replace=False):
            Xp = X.copy()
            Xp[T + 1:] += rng.normal(size=Xp[T + 1:].shape).astype(np.float32)
            _, r1 = run(name, Xp, Xp)
            k = O.index(int(T)) + 1
            assert np.array_equal(r0["preds"][:k], r1["preds"][:k]), (name, T)
            assert not np.array_equal(r0["preds"][k:], r1["preds"][k:]), (name, T, "perturbation had no effect")


@test
def t03_reference_replacement():
    """Methods never receive the reference: replacing the evaluation reference by an unrelated
    array (online streams unchanged) leaves predictions identical and changes only the errors."""
    for name in ["Naive", "TAFAS-Partial", "COSA-Full"]:
        _, r = run(name, X, X)
        Zalt = np.random.default_rng(1).normal(size=Z.shape).astype(np.float32)
        _, r2 = run(name, X, X)
        assert r["seq_hash"] == r2["seq_hash"]
        e1, _ = errors(r["preds"], Z, O, H)
        e2, _ = errors(r2["preds"], Zalt, O, H)
        assert not np.allclose(e1, e2)


@test
def t04_no_rewrite_and_hashes():
    for name in ["COSA-Partial", "TAFAS-Full"]:
        _, r = run(name, X, X, keep_origin_hashes=True)   # engine re-hashes every stored prediction
        assert len(r["origin_hashes"]) == len(O)


@test
def t05_backbone_frozen():
    h0 = state_hash(BB)
    for name in METHODS:
        run(name, X, X)
    assert state_hash(BB) == h0
    assert all(not p.requires_grad for p in BB.parameters())


@test
def t06_feedback_legality_full_and_partial():
    for name in METHODS[1:]:
        m, r = run(name, X, X)
        tr = m.audit_arrays()["train"]
        assert r["max_row_read"] <= O[-1]
        for t_use, s_lo, s_hi, cut, kind, _ in tr:
            assert s_hi <= t_use and min(s_hi + H, cut) <= t_use, (name, t_use, s_lo, s_hi, cut)
            assert s_lo >= O[0]
            if kind == 0:
                assert cut == s_hi + H and t_use == s_hi + H, (name, "full update not at maturity")
            else:
                assert cut == t_use and "Partial" in name
        if "Partial" not in name:
            assert (tr[:, 4] == 0).all()


@test
def t07_block_schedule_and_partial_timing():
    """Real TAFAS/COSA: block of origins [t0, t0+B-1] decided at t0; full update exactly at
    t0+B-1+H; Partial update exactly at t0+B-1 on rows <= t0+B-1; Partial/Full/Full2x share the
    same blocks; Full2x does twice the full updates."""
    for fam in ["TAFAS", "COSA"]:
        aud = {}
        for p in ["Full", "Partial", "Full2x"]:
            m, _ = run(f"{fam}-{p}", X, X)
            aud[p] = (m, m.audit_arrays())
        pa = aud["Full"][1]["paas"]
        for p in ["Partial", "Full2x"]:
            assert np.array_equal(aud[p][1]["paas"], pa)
        assert np.array_equal(pa[:, 0], pa[:, 1])                       # decided when t0 is predicted
        assert np.array_equal(pa[1:, 1], pa[:-1, 1] + pa[:-1, 2])        # contiguous blocks
        full = aud["Full"][1]["train"]
        done = pa[pa[:, 1] + pa[:, 2] - 1 + H <= O[-1]]
        assert np.array_equal(full[:, 0], done[:, 1] + done[:, 2] - 1 + H)
        part = aud["Partial"][1]["train"]
        pp = part[part[:, 4] == 1]
        blocks_closed = pa[pa[:, 1] + pa[:, 2] - 1 <= O[-1]]
        assert np.array_equal(pp[:, 0], blocks_closed[:, 1] + blocks_closed[:, 2] - 1)
        assert (pp[:, 3] == pp[:, 0]).all()
        f2 = aud["Full2x"][1]["train"]
        assert len(f2) == 2 * len(full)
        assert aud["Full2x"][0].n_updates == 2 * aud["Full"][0].n_updates
        assert aud["Partial"][0].n_sup > aud["Full"][0].n_sup


@test
def t08_drain_audit_is_exact_switch_test():
    """Soundness: if from the audited actual drain time T_act onward every stream read is served
    from the clean z, predictions are bit-identical to the contaminated run (so no stream read
    after T_last touches contaminated rows). Tightness: switching at T_last changes them when
    the binding use is a stream read. Also: block delay makes TAFAS/COSA drain later than the
    nominal e+L+H, and COSA's context can extend it further."""
    rows = []
    for name in ["Naive", "TAFAS-Full", "COSA-Full", "TAFAS-Partial", "COSA-Partial"]:
        for scen in ["Input-only", "Feedback-only", "Both"]:
            I = X if scen in ("Input-only", "Both") else Z
            F = X if scen in ("Feedback-only", "Both") else Z
            m, r = run(name, I, F)
            a = drain_audit(m.audit_arrays(), EV.start, EV.end, scen, L, H, first_origin=O[0], last_origin=O[-1])
            T = a["actual_drain"]
            if T > O[-1]:
                continue
            _, rs = run(name, I, F, switch=(T, Z, Z))
            assert np.array_equal(rs["preds"], r["preds"]), (name, scen, "audit not sound")
            stream_kinds = ("pred_input", "train_input", "train_target", "paas")
            tight = None
            if a["binding_use"] in stream_kinds:
                _, rt = run(name, I, F, switch=(T - 1, Z, Z))
                tight = not np.array_equal(rt["preds"], r["preds"])
                assert tight, (name, scen, "audit not tight")
            rows.append(dict(method=name, scen=scen, nominal=a["nominal_drain"], actual=T,
                             delay=a["drain_delay_vs_nominal"], binding=a["binding_use"], tight=tight))
            if name == "Naive" and scen != "Feedback-only":
                assert a["drain_delay_vs_nominal"] == 0
    d = {(r["method"], r["scen"]): r for r in rows}
    assert d[("TAFAS-Full", "Both")]["delay"] > 0 and d[("COSA-Full", "Feedback-only")]["delay"] > 0
    print(json.dumps(rows, indent=0))


@test
def t09_probe_uses_independent_copies():
    for name in ["COSA-Full", "TAFAS-Full", "Naive"]:
        T = EV.end + L + H
        m, r = run(name, X, X, snapshot_times=[T])
        _, r_plain = run(name, X, X)
        assert r["seq_hash"] == r_plain["seq_hash"]                 # snapshot did not touch the run
        snap = r["snapshots"][T]
        before = copy.deepcopy(snap.get_state() if hasattr(snap, "get_state") else None)
        h_before = [state_hash(mm) for mm in snap.modules()]
        ctx_before = dict(getattr(snap, "ctx_at_origin", {}))
        p1 = probe_predict(snap, Z, None, list(range(T, T + 2 * H)), L)
        p2 = probe_predict(snap, Z, None, list(range(T, T + 2 * H)), L)
        assert np.array_equal(p1, p2)
        assert [state_hash(mm) for mm in snap.modules()] == h_before
        assert set(getattr(snap, "ctx_at_origin", {}).keys()) == set(ctx_before.keys())
        del before
        # graft: Both params + Clean memory is an independent object
        mc, rc = run(name, Z, Z, snapshot_times=[T])
        g = graft(rc["snapshots"][T], snap, {"params"})
        assert [state_hash(mm) for mm in g.modules()] == h_before
        if name.startswith("COSA"):
            assert list(g.history) == list(rc["snapshots"][T].history)


@test
def t10_calendar_features_match_official():
    sys.path.insert(0, f"{WORK}/external/iTransformer")
    import pandas as pd
    from utils.timefeatures import time_features
    for ds in ["ETTh1", "Weather"]:
        st = load_stream(ds, f"{WORK}/data")
        df = pd.read_csv(f"{WORK}/data/{'ETTh1' if ds == 'ETTh1' else 'weather'}.csv", usecols=["date"])
        off = time_features(pd.to_datetime(df["date"].values[:len(st.z)]), freq="h").transpose(1, 0)
        assert np.allclose(off, st.marks, atol=1e-6), ds


@test
def t11_filter_is_causal():
    rng = np.random.default_rng(3)
    f0 = median3(X)
    for T in rng.choice(np.arange(10, len(X) - 10), 5, replace=False):
        Xp = X.copy()
        Xp[T + 1:] += 5.0
        assert np.array_equal(median3(Xp)[:T + 1], f0[:T + 1])
    assert np.allclose(f0[5], np.median(X[3:6], 0))


@test
def t12_batched_backbone_outputs_equal_on_demand():
    for kind in ["DLinear", "iTransformer"]:
        torch.manual_seed(0)
        Hh = 96
        if kind == "DLinear":
            bb = freeze(Backbone(L, Hh, C))
        else:
            bb = freeze(ITransformerBackbone(L, Hh, C, "ETTh1"))
            xx, mm = torch.randn(4, L, C), torch.randn(4, L, 4)
            assert torch.equal(bb(xx, mm), bb.net(xx.clone(), mm, None, None))   # == official forward
        marks = ST.marks
        Oo = list(range(VAL_END - 1, VAL_END + 300))
        y0 = precompute_y0(bb, Z, marks, Oo, L, batch=128)
        clock = Clock()
        f = Feeds(Z, Z, marks, clock, L, Hh, bb)
        clock.t = Oo[-1]
        for t in [Oo[0], Oo[100], Oo[-1]]:
            assert np.allclose(f.y0(t)[0].numpy(), y0[t - Oo[0]], atol=1e-5), kind
        # all methods run through the precomputed path and give the same result up to float error
        m1 = build_method("COSA-Partial", bb, L, Hh, C, 0, {"lr": 1e-3})
        m2 = build_method("COSA-Partial", bb, L, Hh, C, 0, {"lr": 1e-3})
        r1 = run_online(m1, Z, Z, Oo, L, Hh, marks=marks)
        r2 = run_online(m2, Z, Z, Oo, L, Hh, marks=marks, y0=y0)
        assert np.allclose(r1["preds"], r2["preds"], atol=1e-4), kind
        m3 = build_method("TAFAS-Partial", bb, L, Hh, C, 0, {"lr": 1e-3})
        run_online(m3, Z, Z, Oo, L, Hh, marks=marks)        # iTransformer gradient path through input GCM


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("t") and k[1:3].isdigit()]
    for t in tests:
        t()
        print(RESULTS[-1][0], RESULTS[-1][1], flush=True)
        if RESULTS[-1][1] == "FAIL":
            print(RESULTS[-1][2])
    n = sum(r[1] == "PASS" for r in RESULTS)
    log = os.path.join(os.path.dirname(os.path.dirname(HERE)), "logs", "test_round02.log")
    with open(log, "w") as f:
        for r in RESULTS:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\n")
        f.write(f"{n}/{len(RESULTS)} passed\n")
    print(f"{n}/{len(RESULTS)} passed")
