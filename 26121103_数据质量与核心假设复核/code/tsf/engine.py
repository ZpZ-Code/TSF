"""Strictly causal online evaluation engine (Round 02; Round 03 adds feedback validity masks).

At every prediction origin t (stride 1), in this order:
  1. the observation of row t becomes available (clock.t = t);
  2. method.on_time(t, feeds): the method may read, through `feeds`, ONLY rows <= t of the
     input stream, the feedback stream, the calendar features and the backbone outputs of
     origins <= t. Full-feedback methods update with the window of origin s = t - H whose
     target rows s+1..s+H have all arrived; partial-feedback methods may use target rows
     s+1..t of earlier origins s < t (never a row > t);
  3. method.predict(t, feeds) issues the prediction of origin t; a copy is stored and its
     hash recorded. Stored predictions are never rewritten (re-hashed at the end).
Every read goes through GuardedStream, which raises CausalityError beyond the clock. The
reference z, the fault mask and the event list are never passed to a method; evaluation and
the contamination audit happen offline afterwards.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch


class CausalityError(RuntimeError):
    pass


class Clock:
    t = -1


class GuardedStream:
    def __init__(self, arr: np.ndarray, clock: Clock, name: str, offset: int = 0, alt=None):
        """Row r of the underlying array is index r + offset of the stream (offset is used for
        arrays indexed by prediction origin). alt=(t_switch, arr2): reads made at clock times
        >= t_switch are served from arr2 (TEST ONLY: verifies the drain audit)."""
        self._a, self._clock, self.name, self._off = arr, clock, name, offset
        self._alt = alt
        self.max_index_read = -1

    def rows(self, a: int, b: int) -> np.ndarray:
        """Rows a..b inclusive, as a copy."""
        if b > self._clock.t:
            raise CausalityError(f"{self.name}: read row {b} at time {self._clock.t}")
        if a - self._off < 0:
            raise IndexError(a)
        self.max_index_read = max(self.max_index_read, b)
        src = self._a if (self._alt is None or self._clock.t < self._alt[0]) else self._alt[1]
        return src[a - self._off:b - self._off + 1].copy()

    window = rows  # Round-01 name


def _t(a):
    return torch.as_tensor(a, dtype=torch.float32).unsqueeze(0)


class Feeds:
    """Everything an online method may read at the current time."""

    def __init__(self, inp, fb, marks, clock, L, H, backbone, y0=None, y0_first=None, switch=None, fb_valid=None):
        self.clock, self.L, self.H, self.backbone = clock, L, H, backbone
        # validity of feedback rows (missing observations); None or all-True -> no masking at all
        self._v = None
        if fb_valid is not None and not np.all(fb_valid):
            self._v = GuardedStream(fb_valid, clock, "feedback_valid")
        alt_x = alt_y = None
        if switch is not None:
            assert y0 is None, "switch test uses on-demand backbone outputs"
            alt_x, alt_y = (switch[0], switch[1]), (switch[0], switch[2])
        self._x = GuardedStream(inp, clock, "input", alt=alt_x)
        self._y = GuardedStream(fb, clock, "feedback", alt=alt_y)
        self._switch = switch
        self._m = GuardedStream(marks, clock, "marks") if marks is not None else None
        self._y0 = GuardedStream(y0, clock, "y0", offset=y0_first) if y0 is not None else None
        self._y0_cache = {}

    @property
    def t(self):
        return self.clock.t

    def x(self, s):
        """(1, L, C) input window of origin s (rows s-L+1..s)."""
        return _t(self._x.rows(s - self.L + 1, s))

    def mark(self, s):
        return None if self._m is None else _t(self._m.rows(s - self.L + 1, s))

    def y(self, s, upto=None):
        """(1, h, C) target rows s+1..min(s+H, upto) of the feedback stream."""
        b = s + self.H if upto is None else min(s + self.H, upto)
        return _t(self._y.rows(s + 1, b))

    def yvalid(self, s, upto=None):
        """(1, h, C) bool validity of the same rows as y(s, upto), or None if every row is valid
        (then losses are computed exactly as in Round 02)."""
        if self._v is None:
            return None
        b = s + self.H if upto is None else min(s + self.H, upto)
        v = self._v.rows(s + 1, b)
        return None if v.all() else torch.as_tensor(v).unsqueeze(0)

    @torch.no_grad()
    def y0(self, s):
        """(1, H, C) frozen-backbone output of origin s from the INPUT stream. Either a
        precomputed (batched) array, which is a causal function of rows <= s and is read
        through the guard, or computed on demand from the guarded input window."""
        if self._y0 is not None:
            return _t(self._y0.rows(s, s)[0])
        if self._switch is not None and self.clock.t >= self._switch[0] and not getattr(self, "_flushed", False):
            self._y0_cache.clear()
            self._flushed = True
        if s not in self._y0_cache:
            if len(self._y0_cache) > 4 * self.H + 64:
                for k in sorted(self._y0_cache)[: len(self._y0_cache) // 2]:
                    del self._y0_cache[k]
            self._y0_cache[s] = self.backbone(self.x(s), self.mark(s))
        return self._y0_cache[s]

    def max_rows_read(self):
        return max(self._x.max_index_read, self._y.max_index_read)


@torch.no_grad()
def precompute_y0(backbone, inp, marks, origins, L, batch=512, device="cpu"):
    """Batched frozen-backbone outputs for every origin (row k <-> origin origins[0]+k).
    Each row only depends on input rows <= its origin."""
    origins = np.asarray(origins)
    bb = backbone.to(device)
    out = []
    for i in range(0, len(origins), batch):
        o = origins[i:i + batch]
        X = torch.as_tensor(np.stack([inp[t - L + 1:t + 1] for t in o]), dtype=torch.float32, device=device)
        M = None
        if marks is not None:
            M = torch.as_tensor(np.stack([marks[t - L + 1:t + 1] for t in o]), dtype=torch.float32, device=device)
        out.append(bb(X, M).float().cpu().numpy())
    backbone.to("cpu")
    return np.concatenate(out).astype(np.float32)


def seq_hash(preds: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(preds).tobytes()).hexdigest()


def run_online(method, input_stream, feedback_stream, origins, L, H, marks=None, y0=None,
               snapshot_times=(), stop_at=None, keep_origin_hashes=False, switch=None, resume=False,
               y0_first=None, fb_valid=None, snapshot_fn=None):
    """input_stream : rows used for prediction inputs AND cached training inputs (z, x or filtered)
       feedback_stream: rows used as targets (z, x or filtered)
       y0 : optional precomputed backbone outputs over `origins` from input_stream
       snapshot_times: origins t at which a deep copy of the method is taken right after the
                       updates at t and before the prediction at t (independent copies: an
                       offline probe can never write into the online state)
       stop_at: stop after the prediction of this origin (used by deterministic replays)
       fb_valid: (T, C) bool validity of the feedback rows (missing observations are masked)
       snapshot_fn: optional f(t, method) called at every origin after the updates (read-only
                    monitoring for the offline audit; it receives the live object and must copy)
    Returns dict(preds (N,H,C) float32, origin_hashes?, seq_hash, snapshots)."""
    import copy
    origins = np.asarray(origins)
    assert np.all(np.diff(origins) == 1), "stride must be 1"
    clock = Clock()
    feeds = Feeds(input_stream, feedback_stream, marks, clock, L, H, method.backbone,
                  y0=y0, y0_first=(y0_first if y0_first is not None else int(origins[0])) if y0 is not None else None,
                  switch=switch, fb_valid=fb_valid)
    if not resume:          # resume: continue a snapshot taken after the updates at origins[0]
        method.first = int(origins[0])
    N, C = len(origins), input_stream.shape[1]
    preds = np.empty((N, H, C), dtype=np.float32)
    hashes = []
    snaps = {}
    snapshot_times = set(int(x) for x in snapshot_times)
    n_done = 0
    for k, t in enumerate(origins):
        t = int(t)
        clock.t = t
        if not (resume and k == 0):
            method.on_time(t, feeds)
        if t in snapshot_times:
            snaps[t] = copy.deepcopy(method)
        if snapshot_fn is not None:
            snapshot_fn(t, method)
        p = np.array(method.predict(t, feeds), dtype=np.float32, copy=True)
        preds[k] = p
        if keep_origin_hashes:
            hashes.append(hashlib.sha1(p.tobytes()).hexdigest())
        n_done = k + 1
        if stop_at is not None and t >= stop_at:
            break
    preds = preds[:n_done]
    if keep_origin_hashes:  # stored predictions were never rewritten
        assert all(hashlib.sha1(preds[k].tobytes()).hexdigest() == h for k, h in enumerate(hashes))
    return {"preds": preds, "origin_hashes": hashes, "seq_hash": seq_hash(preds), "snapshots": snaps,
            "max_row_read": feeds.max_rows_read()}


def probe_predict(method_copy, stream, marks, origins, L, y0=None, y0_first=None, fb_valid=None):
    """Offline state probe: prediction-only (no update) from an INDEPENDENT copy of a method,
    on the given (clean) stream. The copy is deep-copied again so that predict-side caches
    (e.g. COSA's context log) can never leak anywhere."""
    import copy
    m = copy.deepcopy(method_copy)
    m.audit_enabled = False
    clock = Clock()
    feeds = Feeds(stream, stream, marks, clock, L, m.H, m.backbone, y0=y0, y0_first=y0_first, fb_valid=fb_valid)
    out = []
    for t in origins:
        clock.t = int(t)
        out.append(np.asarray(m.predict(int(t), feeds), dtype=np.float32))
    return np.stack(out)


def targets(z: np.ndarray, origins, H: int) -> np.ndarray:
    return np.stack([z[int(t) + 1:int(t) + H + 1] for t in origins])


def errors(preds, z, origins, H, valid=None, with_count=False):
    """Per-origin, per-channel MSE and MAE vs. the reference z, averaged over the horizon steps
    whose reference is a real observation (valid). Without missing values this is exactly the
    Round-02 computation. with_count: also return the number of valid steps (origin, channel)."""
    Y = targets(z, origins[:len(preds)], H)
    d = preds - Y
    if valid is None or np.all(valid):
        mse, mae = (d ** 2).mean(1), np.abs(d).mean(1)
        cnt = np.full(mse.shape, H, dtype=np.int16)
    else:
        V = targets(valid, origins[:len(preds)], H).astype(np.float32)
        cnt = V.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mse = (d ** 2 * V).sum(1) / cnt
            mae = (np.abs(d) * V).sum(1) / cnt
        cnt = cnt.astype(np.int16)
    return (mse, mae, cnt) if with_count else (mse, mae)
