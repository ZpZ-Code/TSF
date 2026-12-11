"""Offline contamination / drain audit (Task A1). Uses only the integer use-logs written by the
online methods (methods.py docstring) and the event definition; nothing here is visible online.

For an event contaminating rows [a, e] (one channel) and a scenario:
  input-contaminated   (Input-only, Both):    window s has contaminated INPUT  iff s in [a, e+L-1]
  feedback-contaminated (Feedback-only, Both): window s has contaminated TARGET rows
                                               s+1..min(s+H, cut) iff s+1 <= e and min(s+H, cut) >= a
Direct uses of contaminated data / memory (time of use):
  pred_input  : prediction of origin t reads input rows t-L+1..t                -> t
  train_input : update at t_use on a window with contaminated input           -> t_use
  train_target: update at t_use on a window with contaminated target rows      -> t_use
  paas        : block size decided at t_dec from a contaminated input window   -> t_dec
  ctx_pred    : COSA prediction at t whose context holds a contaminated entry  -> t
  ctx_train   : COSA update at t_use on a window whose stored context held a contaminated entry
  hist_push   : COSA memory entry built from contaminated targets              -> t_push
T_last = max over all of them; actual drain T_act = T_last + 1: from T_act on, no prediction and
no update reads a contaminated row, buffer or context; what remains are PARAMETER / OPTIMIZER /
(unused) MEMORY residues and, for input contamination, a possibly shifted block schedule.
Nominal drain = e + L + H (Round 01).
"""
from __future__ import annotations

import numpy as np

USE_KINDS = ("pred_input", "train_input", "train_target", "paas", "ctx_pred", "ctx_train", "hist_push")


def _overlap(lo1, hi1, lo2, hi2):
    return (lo1 <= hi2) & (lo2 <= hi1)


def drain_audit(aud: dict, a: int, e: int, scenario: str, L: int, H: int, K: int = 10,
                first_origin: int = None, last_origin: int = None, clean_paas=None):
    inp = scenario in ("Input-only", "Both")
    fb = scenario in ("Feedback-only", "Both")
    last = {k: -1 for k in USE_KINDS}
    first = {k: -1 for k in USE_KINDS}
    n_uses = {k: 0 for k in USE_KINDS}

    if inp and first_origin is not None:
        lo, hi = max(a, first_origin), min(e + L - 1, last_origin)
        if hi >= lo:
            last["pred_input"] = hi
            first["pred_input"] = lo
            n_uses["pred_input"] = hi - lo + 1

    tr = aud.get("train", np.zeros((0, 6), dtype=np.int64))
    # contaminated memory entries (COSA)
    hist = aud.get("hist", np.zeros((0, 4), dtype=np.int64))
    bad_entry = np.zeros(len(hist), dtype=bool)
    if fb and len(hist):
        bad_entry = _overlap(hist[:, 2] + 1, hist[:, 3] + H, a, e)
        if bad_entry.any():
            last["hist_push"] = int(hist[bad_entry, 1].max())
            first["hist_push"] = int(hist[bad_entry, 1].min())
            n_uses["hist_push"] = int(bad_entry.sum())
    bad_ids = set(hist[bad_entry, 0].tolist()) if len(hist) else set()

    ctx = aud.get("ctx", np.zeros((0, 2), dtype=np.int64))
    ctx_bad_at = {}
    if len(ctx) and bad_ids:
        bad_sorted = np.array(sorted(bad_ids))
        lid = ctx[:, 1]
        # context = ids max(0, lid-K+1)..lid (padding repeats the oldest -> same set)
        lo_id = np.maximum(lid - K + 1, 0)
        idx = np.searchsorted(bad_sorted, lo_id, side="left")
        has = (idx < len(bad_sorted)) & (bad_sorted[np.minimum(idx, len(bad_sorted) - 1)] <= lid) & (lid >= 0)
        if has.any():
            last["ctx_pred"] = int(ctx[has, 0].max())
            first["ctx_pred"] = int(ctx[has, 0].min())
            n_uses["ctx_pred"] = int(has.sum())
        ctx_bad_at = dict(zip(ctx[:, 0].tolist(), has.tolist()))

    if len(tr):
        t_use, s_lo, s_hi, cut = tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 3]
        if inp:
            m = _overlap(s_lo, s_hi, a, e + L - 1)
            if m.any():
                last["train_input"] = int(t_use[m].max())
                first["train_input"] = int(t_use[m].min())
                n_uses["train_input"] = int(m.sum())
        if fb:
            # some window s in [s_lo, s_hi] with s+1 <= e and min(s+H, cut) >= a
            m = _overlap(s_lo, s_hi, a - H, e - 1) & (cut >= a)
            if m.any():
                last["train_target"] = int(t_use[m].max())
                first["train_target"] = int(t_use[m].min())
                n_uses["train_target"] = int(m.sum())
        if ctx_bad_at:
            bad_origins = np.array(sorted(t for t, b in ctx_bad_at.items() if b))
            if len(bad_origins):
                i = np.searchsorted(bad_origins, s_lo, side="left")
                m = (i < len(bad_origins)) & (bad_origins[np.minimum(i, len(bad_origins) - 1)] <= s_hi)
                if m.any():
                    last["ctx_train"] = int(t_use[m].max())
                    first["ctx_train"] = int(t_use[m].min())
                    n_uses["ctx_train"] = int(m.sum())

    pa = aud.get("paas", np.zeros((0, 3), dtype=np.int64))
    if inp and len(pa):
        m = (pa[:, 1] >= a) & (pa[:, 1] <= e + L - 1)
        if m.any():
            last["paas"] = int(pa[m, 0].max())
            first["paas"] = int(pa[m, 0].min())
            n_uses["paas"] = int(m.sum())

    T_last = max(last.values())
    out = {f"last_{k}": last[k] for k in USE_KINDS}
    out.update({f"n_{k}": n_uses[k] for k in USE_KINDS})
    out.update({f"first_{k}": first[k] for k in USE_KINDS})
    # COSA: contaminated memory entries stay in the history deque (maxlen 200) after they left the
    # K-entry context; time at which the last contaminated entry is evicted (-1: not within the run)
    if len(hist) and bad_entry.any():
        jmax = int(hist[bad_entry, 0].max())
        ids = hist[:, 0]
        ev_ctx = hist[ids == jmax + K, 1]
        ev_deq = hist[ids == jmax + 200, 1]
        out["mem_bad_entries"] = [int(v) for v in hist[bad_entry, 0]]
        out["mem_bad_left_context_at"] = int(ev_ctx[0]) if len(ev_ctx) else -1
        out["mem_bad_evicted_at"] = int(ev_deq[0]) if len(ev_deq) else -1
    out["T_last_use"] = T_last
    out["nominal_drain"] = e + L + H
    out["actual_drain"] = T_last + 1 if T_last >= 0 else None
    out["drain_delay_vs_nominal"] = (T_last + 1 - (e + L + H)) if T_last >= 0 else None
    out["binding_use"] = max(last, key=lambda k: last[k]) if T_last >= 0 else None
    if last_origin is not None and T_last >= 0:
        out["post_actual_available"] = int(max(0, min(4 * H, last_origin - T_last)))
        out["post_actual_complete"] = bool(T_last + 4 * H <= last_origin)
    # block schedule (input contamination can change PAAS block sizes and shift later blocks)
    if clean_paas is not None and len(pa):
        sx, sc = pa[:, 1], clean_paas[:, 1]
        common = np.intersect1d(sx, sc)
        uni = np.union1d(sx, sc)
        diff = np.setxor1d(sx, sc)
        if len(diff) == 0:
            out["schedule_diverged"] = False
            out["schedule_realign"] = None
        else:
            d0 = int(diff.min())
            cand = common[(common >= d0) & (common >= e + L)]
            out["schedule_diverged"] = True
            out["schedule_diverge_at"] = d0
            out["schedule_realign"] = int(cand.min()) if len(cand) else None
        del uni
    return out
