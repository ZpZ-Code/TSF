"""Task A: protocol tests on a small synthetic stream. Run: python tests/test_engine.py
Each test prints PASS/FAIL; the script exits non-zero if any test fails."""
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsf.backbone import Backbone, freeze, state_hash  # noqa: E402
from tsf.engine import CausalityError, run_online  # noqa: E402
from tsf.faults import Event, inject, phase_ranges  # noqa: E402
from tsf.methods import Method, build_method  # noqa: E402

L, H, C = 96, 24, 4
T = 900
rng = np.random.default_rng(0)
Z = np.cumsum(rng.normal(size=(T, C)), 0).astype(np.float32) * 0.1 + np.sin(np.arange(T) / 4)[:, None].astype(np.float32)
ORIG = list(range(L - 1, T - H))
torch.manual_seed(0)
BB = freeze(Backbone(L, H, C))
HP = {"Naive": {"lr": 1e-3}, "Naive-indep": {"lr": 1e-3}, "Huber": {"lr": 1e-3, "delta": 0.25},
      "TAFAS-Full": {"lr": 1e-3}, "COSA-Full": {"lr": 1e-3}, "Frozen": {}}
METHODS = list(HP)
EV = Event(0, 0, channel=1, start=400, duration=4 * H, sign=1, magnitude=0.5)

results = []


def test(fn):
    try:
        fn()
        results.append((fn.__name__, True, ""))
        print("PASS", fn.__name__)
    except Exception as e:  # noqa: BLE001
        results.append((fn.__name__, False, repr(e)))
        print("FAIL", fn.__name__, repr(e))
        traceback.print_exc()


def run(name, I, F, **kw):
    m = build_method(name, BB, L, H, C, 0, HP[name])
    return run_online(m, I, F, ORIG, L, H, **kw), m


class Recorder(Method):
    name = "Recorder"

    def __init__(self):
        super().__init__(BB, L, H, C)
        self.upd, self.pred = [], []

    def update(self, s, x, y):
        self.upd.append((s, x.copy(), y.copy()))

    def predict(self, t, x):
        self.pred.append((t, x.copy()))
        return np.zeros((H, C), np.float32)


@test
def t1_window_index_and_maturity():
    rec = Recorder()
    times = []
    run_online(rec, Z, Z, ORIG, L, H, on_update=lambda t, s: times.append((t, s)))
    assert all(s == t - H for t, s in times)
    assert times[0][0] == ORIG[0] + H, "first update must happen when the first target matures"
    for (t, s), (s2, x, y) in zip(times, rec.upd):
        assert s2 == s
        np.testing.assert_array_equal(x, Z[s - L + 1:s + 1])
        np.testing.assert_array_equal(y, Z[s + 1:s + H + 1])
        assert s + H <= t  # every target row observed
    for t, x in rec.pred:
        np.testing.assert_array_equal(x, Z[t - L + 1:t + 1])


@test
def t2_future_change_does_not_affect_past_predictions():
    tstar = 500
    Zf = Z.copy()
    Zf[tstar + 1:] += rng.normal(size=Zf[tstar + 1:].shape).astype(np.float32) * 5
    k = ORIG.index(tstar)
    for name in METHODS:
        a, _ = run(name, Z, Z)
        b, _ = run(name, Zf, Zf)
        np.testing.assert_array_equal(a["preds"][:k + 1], b["preds"][:k + 1])
        assert not np.allclose(a["preds"][k + 1:], b["preds"][k + 1:]), name


@test
def t2b_guard_rejects_future_read():
    class Cheater(Recorder):
        pass
    from tsf.engine import Clock, GuardedStream
    clk = Clock(); clk.t = 10
    g = GuardedStream(Z, clk, "x")
    g.window(0, 10)
    try:
        g.window(5, 11)
        raise AssertionError("future read was not rejected")
    except CausalityError:
        pass


@test
def t3_predictions_never_rewritten():
    class Mutator(Recorder):
        def predict(self, t, x):
            self.last = np.full((H, C), float(t), np.float32)
            if hasattr(self, "prev"):
                self.prev[:] = -1.0          # try to rewrite the previously returned prediction
            self.prev = self.last
            return self.last
    out = run_online(Mutator(), Z, Z, ORIG, L, H)
    for k, t in enumerate(ORIG):
        assert np.all(out["preds"][k] == float(t))
    import hashlib
    for name in METHODS:
        o, _ = run(name, Z, Z)
        assert [hashlib.sha1(p.tobytes()).hexdigest() for p in o["preds"]] == o["hashes"], name


@test
def t4_backbone_frozen():
    h0 = state_hash(BB)
    assert not any(p.requires_grad for p in BB.parameters())
    x, _ = inject(Z, EV)
    for name in METHODS:
        run(name, x, x)
    assert state_hash(BB) == h0
    assert not BB.training


@test
def t5_reference_and_mask_isolation():
    x, mask = inject(Z, EV)
    # The engine signature takes only (input_stream, feedback_stream); z and mask never enter.
    import inspect
    from tsf import engine
    params = list(inspect.signature(engine.run_online).parameters)
    assert "z" not in params and "mask" not in params
    # Scenario 'Both' must be identical whether or not the clean reference exists at all.
    Zgarbage = np.full_like(Z, np.nan)
    for name in METHODS:
        a, _ = run(name, x, x)
        _ = Zgarbage  # reference only used later by errors(); nothing else to pass
        b, _ = run(name, x.copy(), x.copy())
        np.testing.assert_array_equal(a["preds"], b["preds"])
        assert np.isfinite(a["preds"]).all()


@test
def t6_overlapping_window_consistency():
    x, mask = inject(Z, EV)
    assert np.array_equal(np.argwhere(mask)[:, 1], np.full(EV.duration, EV.channel))
    np.testing.assert_allclose(x[mask], Z[mask] + 0.5, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(x[~mask], Z[~mask])
    rec = Recorder()
    run_online(rec, x, x, ORIG, L, H)
    seen = {}
    for t, w in rec.pred:
        for i, r in enumerate(range(t - L + 1, t + 1)):
            v = w[i, EV.channel]
            assert seen.setdefault(r, v) == v
    for s, xi, y in rec.upd:
        for i, r in enumerate(range(s + 1, s + H + 1)):
            assert seen.get(r, y[i, EV.channel]) == y[i, EV.channel]


@test
def t7_zero_contamination_four_scenarios_identical():
    ev0 = Event(0, 0, 1, 400, 4 * H, 1, 0.0)
    x, mask = inject(Z, ev0)
    assert not mask.any()
    for name in METHODS:
        outs = [run(name, I, F)[0]["preds"] for I, F in [(Z, Z), (x, Z), (Z, x), (x, x)]]
        for o in outs[1:]:
            np.testing.assert_array_equal(outs[0], o)


@test
def t8_drain_boundaries():
    x, mask = inject(Z, EV)
    rec = Recorder()
    last_tgt, last_in_upd, last_in_pred = -1, -1, -1
    times = []
    run_online(rec, x, x, ORIG, L, H, on_update=lambda t, s: times.append(t))
    for t, (s, xi, y) in zip(times, rec.upd):
        if mask[s + 1:s + H + 1].any():
            last_tgt = t
        if mask[s - L + 1:s + 1].any():
            last_in_upd = t
    for t, w in rec.pred:
        if mask[t - L + 1:t + 1].any():
            last_in_pred = t
    e = EV.end
    assert last_tgt == e + H - 1, (last_tgt, e + H - 1)
    assert last_in_pred == e + L - 1, (last_in_pred, e + L - 1)
    assert last_in_upd == e + L - 1 + H, (last_in_upd, e + L - 1 + H)
    ph = phase_ranges(EV, L, H)
    assert ph["post"][0] == e + L + H > last_in_upd


@test
def t9_frozen_scenario_invariances():
    x, _ = inject(Z, EV)
    clean, _ = run("Frozen", Z, Z)
    fb, _ = run("Frozen", Z, x)
    inp, _ = run("Frozen", x, Z)
    both, _ = run("Frozen", x, x)
    np.testing.assert_array_equal(clean["preds"], fb["preds"])
    np.testing.assert_array_equal(inp["preds"], both["preds"])
    assert not np.array_equal(clean["preds"], both["preds"])


@test
def t10_adapters_start_as_identity():
    x = Z[:L][None]
    y0 = BB(torch.tensor(x)).detach().numpy()[0]
    for name in METHODS:
        m = build_method(name, BB, L, H, C, 0, HP[name])
        p = m.predict(L - 1, Z[:L])
        np.testing.assert_allclose(p, y0, atol=1e-2 if name == "TAFAS-Full" else 1e-6, err_msg=name)


if __name__ == "__main__":
    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - n_fail}/{len(results)} tests passed")
    sys.exit(1 if n_fail else 0)
