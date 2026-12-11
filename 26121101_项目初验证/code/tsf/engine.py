"""Strictly causal online evaluation engine.

At every prediction origin t (stride 1), in this order:
  1. the observation of row t becomes available (clock.t = t);
  2. the target of origin s = t - H has fully matured (rows s+1..s+H <= t): the method
     receives (input window of s, target window of s) and may update its state;
     the input window is re-read from the cached input stream (re-forward allowed);
  3. the method issues the prediction for origin t from rows t-L+1..t; a copy is stored
     and its hash recorded, it is never rewritten.
Streams are wrapped by GuardedStream which raises on any access beyond the clock.
The reference z and the fault mask are NOT passed here; evaluation happens afterwards.
"""
from __future__ import annotations

import hashlib

import numpy as np


class CausalityError(RuntimeError):
    pass


class Clock:
    t = -1


class GuardedStream:
    def __init__(self, arr: np.ndarray, clock: Clock, name: str):
        self._a, self._clock, self.name = arr, clock, name
        self.max_index_read = -1

    def window(self, a: int, b: int) -> np.ndarray:
        """Rows a..b inclusive, as a copy."""
        if b > self._clock.t:
            raise CausalityError(f"{self.name}: read row {b} at time {self._clock.t}")
        if a < 0:
            raise IndexError(a)
        self.max_index_read = max(self.max_index_read, b)
        return self._a[a:b + 1].copy()


def run_online(method, input_stream: np.ndarray, feedback_stream: np.ndarray, origins, L: int, H: int,
               snapshot_times=(), on_update=None):
    """input_stream : rows used for prediction inputs AND cached training inputs (z or x)
       feedback_stream: rows used as matured targets (z or x)
       origins: increasing consecutive integers
    Returns dict(preds (N,H,C) float32, hashes, snapshots{t: state taken right after the
    update at t and before the prediction at t})."""
    origins = np.asarray(origins)
    assert np.all(np.diff(origins) == 1), "stride must be 1"
    clock = Clock()
    gi = GuardedStream(input_stream, clock, "input")
    gf = GuardedStream(feedback_stream, clock, "feedback")
    N, C = len(origins), input_stream.shape[1]
    preds = np.empty((N, H, C), dtype=np.float32)
    hashes = []
    snaps = {}
    first = int(origins[0])
    snapshot_times = set(int(x) for x in snapshot_times)
    for k, t in enumerate(origins):
        t = int(t)
        clock.t = t
        s = t - H
        if s >= first:
            xs = gi.window(s - L + 1, s)
            ys = gf.window(s + 1, s + H)
            if on_update is not None:
                on_update(t, s)
            method.update(s, xs, ys)
        if t in snapshot_times:
            snaps[t] = method.get_state()
        xt = gi.window(t - L + 1, t)
        p = np.array(method.predict(t, xt), dtype=np.float32, copy=True)
        preds[k] = p
        hashes.append(hashlib.sha1(p.tobytes()).hexdigest())
    return {"preds": preds, "hashes": hashes, "snapshots": snaps}


def predict_with_state(method, state, stream: np.ndarray, origins, L: int):
    """Offline diagnosis only: load a snapshot state and predict for the given origins
    WITHOUT any update (does not touch any online trajectory)."""
    saved = method.get_state()
    method.set_state(state)
    out = np.stack([method.predict(int(t), stream[int(t) - L + 1:int(t) + 1]) for t in origins]).astype(np.float32)
    method.set_state(saved)
    return out


def targets(z: np.ndarray, origins, H: int) -> np.ndarray:
    return np.stack([z[int(t) + 1:int(t) + H + 1] for t in origins])


def errors(preds, z, origins, H):
    """Per-origin, per-channel MSE and MAE vs. the reference z (averaged over horizon)."""
    Y = targets(z, origins, H)
    d = preds - Y
    return (d ** 2).mean(1), np.abs(d).mean(1)
