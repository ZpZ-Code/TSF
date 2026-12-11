"""Raw-stream fault injection, adapted from SensorFault-Bench (awindmann/SensorFault-Bench,
commit f8f99f57d98e0f4780003a3c5512370e185b2aa6, file data/perturbations.py).

Upstream operators corrupt one *input window* at a time with randomly chosen channels,
and keep the forecast target unchanged. Protocol adaptation used here (documented change):
  * the channel c, start s, duration D and sign q are fixed per event by an event seed;
  * the fault is injected ONCE on the raw (standardized) time axis, rows [s, e], e = s+D-1;
  * all overlapping history windows AND all feedback targets are then sliced from that one
    contaminated stream x, so the same corrupted observation is seen consistently.
Numeric logic reused from upstream:
  * Drift (upstream class `Drift`, actually a constant offset): x[:, ch] += offset.
    Here offset = q * magnitude in train-standard-deviation units.
  * LinearDrift: offset grows linearly from 0 to q*magnitude over the event
    (upstream: (max_drift / (len-1)) * arange(len)).
  * StuckSensor: x[s:e+1, ch] = x[s-1, ch] (value of the last observation before the event).
These are protocol adaptations of public fault definitions, not field fault labels and
not official SensorFault-Bench benchmark results.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

OPERATORS = ("bias", "linear_drift", "stuck")


@dataclass(frozen=True)
class Event:
    event_id: int
    event_seed: int
    channel: int
    start: int          # s, first contaminated row
    duration: int       # D
    sign: int           # q in {-1, +1}
    magnitude: float    # in train-std units (standardized scale)
    operator: str = "bias"

    @property
    def end(self) -> int:  # e, last contaminated row (inclusive)
        return self.start + self.duration - 1

    def to_dict(self):
        d = asdict(self)
        d["end"] = self.end
        return d


def inject(z: np.ndarray, ev: Event):
    """Return (x, mask). z is never modified."""
    x = z.copy()
    mask = np.zeros_like(z, dtype=bool)
    s, e, c = ev.start, ev.end, ev.channel
    if ev.magnitude == 0 and ev.operator != "stuck":
        return x, mask
    if ev.operator == "bias":
        x[s:e + 1, c] = z[s:e + 1, c] + ev.sign * ev.magnitude
    elif ev.operator == "linear_drift":
        ramp = (ev.magnitude / max(ev.duration - 1, 1)) * np.arange(ev.duration)
        x[s:e + 1, c] = z[s:e + 1, c] + ev.sign * ramp
    elif ev.operator == "stuck":
        x[s:e + 1, c] = z[s - 1, c]
    else:
        raise KeyError(ev.operator)
    mask[s:e + 1, c] = True
    return x, mask


def valid_start_range(first_origin: int, last_origin: int, L: int, H: int, D: int):
    """Start positions s that leave
         >= max(L,H) fully clean prediction origins before the fault (origins t with t+H < s), and
         >= 4H complete post-drain origins t in [e+L+H, e+L+H+4H-1] <= last_origin.
    """
    lo = first_origin + max(L, H) + H
    hi = last_origin - (L + H + 4 * H) - (D - 1)
    assert hi > lo, (lo, hi)
    return lo, hi


def sample_events(n: int, base_seed: int, C: int, first_origin: int, last_origin: int,
                  L: int, H: int, D: int, magnitude: float, operator: str = "bias"):
    """Pre-registered events: each event k has its own seed base_seed + k.
    Channels are drawn without replacement (as long as n <= C) so events differ.
    Signs alternate (first sign drawn from base_seed) so both directions are covered;
    this rule was fixed before any test-split run.
    Starts are drawn inside equal-width sub-ranges of the valid range so that events
    are spread across the test period and do not overlap."""
    lo, hi = valid_start_range(first_origin, last_origin, L, H, D)
    edges = np.linspace(lo, hi, n + 1).astype(int)
    used = set()
    events = []
    q0 = int(np.random.default_rng(base_seed).choice([-1, 1]))   # signs alternate q0, -q0, q0, ...
    for k in range(n):
        rng = np.random.default_rng(base_seed + k)
        choices = [c for c in range(C) if c not in used] or list(range(C))
        c = int(rng.choice(choices))
        used.add(c)
        s = int(rng.integers(edges[k], edges[k + 1] - (D + L + H) if k < n - 1 else edges[k + 1]))
        q = q0 * (-1) ** k
        events.append(Event(k, base_seed + k, c, s, D, q, float(magnitude), operator))
    return events


def phase_ranges(ev: Event, L: int, H: int):
    """Origin ranges (inclusive) of the analysis phases for one event (no replay).
    pre      : last max(L,H)=96 fully clean origins before any contamination is visible
    fault    : t in [s-H, e]           target and/or input windows contain contaminated rows
    drain    : t in [e+1, e+L+H-1]     direct contamination still reaches inputs / updates
    post     : t in [e+L+H, e+L+H+4H-1] clean inputs and every update so far after the last
                                        contaminated update -> residual state damage only
    Boundary facts (asserted in tests):
      last contaminated target window matures at e+H-1;
      prediction inputs clean from origin e+L;
      last training window with contaminated input matures at e+L-1+H.
    """
    s, e = ev.start, ev.end
    W = max(L, H)
    return {
        "pre": (s - H - W, s - H - 1),
        "fault": (s - H, e),
        "drain": (e + 1, e + L + H - 1),
        "post": (e + L + H, e + L + H + 4 * H - 1),
        "event": (s - H, e + L + H + 4 * H - 1),
    }


def sample_events_r2(n: int, base_seed: int, C: int, first_origin: int, last_origin: int,
                     L: int, H: int, D: int, M: int, magnitude: float, operator: str = "bias"):
    """Round-02 pre-registration rule (fixed before any test run).
    Valid starts leave max(L,H)+H clean origins before the fault and, after the nominal drain
    e+L+H, an extra drain margin M (block delay / COSA context) plus 4H post origins:
        lo = first + max(L,H) + H,   hi = last - (L + H + M + 4H) - (D - 1).
    Event k draws its start uniformly in the k-th of n equal sub-ranges of [lo, hi] (events are
    run independently, one per run; their analysis windows may overlap), its channel without
    replacement, and signs alternate q0, -q0, ... (q0 from base_seed)."""
    lo = first_origin + max(L, H) + H
    hi = last_origin - (L + H + M + 4 * H) - (D - 1)
    assert hi > lo, (lo, hi)
    edges = np.linspace(lo, hi, n + 1).astype(int)
    used, events = set(), []
    q0 = int(np.random.default_rng(base_seed).choice([-1, 1]))
    for k in range(n):
        rng = np.random.default_rng(base_seed + k)
        choices = [c for c in range(C) if c not in used] or list(range(C))
        c = int(rng.choice(choices))
        used.add(c)
        s = int(rng.integers(edges[k], edges[k + 1]))
        events.append(Event(k, base_seed + k, c, s, D, q0 * (-1) ** k, float(magnitude), operator))
    return events


# --------------------------------------------------------------------------------------
# Round 03: independent (non-overlapping) event blocks
# --------------------------------------------------------------------------------------
def block_span(L: int, H: int, D: int, M: int, W: int = None, post: int = None):
    """Origins of one event block relative to the fault start s, and its data-row footprint.
      analysis span (origins): [s - H - W, s + D - 1 + L + H + M + post - 1]
        pre W | fault-visible H + D | nominal drain L + H | drain margin M | post post(=4H)
      data rows touched (inputs of the first origin .. targets of the last origin):
        [s - H - W - L + 1, s + D - 1 + L + H + M + post - 1 + H]"""
    W = max(L, H) if W is None else W
    post = 4 * H if post is None else post
    before = H + W                       # s - first origin of the span
    after = (D - 1) + L + H + M + post - 1   # last origin of the span - s
    return before, after


def sample_blocks_r3(base_seed: int, C: int, first_origin: int, last_origin: int, L: int, H: int, D: int, M: int,
                     magnitude: float, operator: str = "bias"):
    """Round-03 pre-registration rule (uses only split lengths; fixed before any Round-03 run).
    An event block is the analysis span of `block_span`; consecutive blocks may not share any data
    row (inputs or targets): first origin of block k+1 >= last origin of block k + H + L.
    n = the largest number of such blocks that fit in [first_origin, last_origin]. The test range is
    split into n equal segments; block k is placed uniformly at random (seed base_seed + k) inside
    segment k with the remaining slack; channel drawn without replacement; signs alternate q0, -q0, ...
    Returns (events, n, span_len)."""
    before, after = block_span(L, H, D, M)
    span = before + after + 1
    gap = H + L
    N = last_origin - first_origin + 1
    n = (N + gap) // (span + gap)
    if n < 1:
        return [], 0, span
    seg = (N + gap) / n
    q0 = int(np.random.default_rng(base_seed).choice([-1, 1]))
    used, evs = set(), []
    for k in range(n):
        rng = np.random.default_rng(base_seed + k)
        a_lo = first_origin + int(np.ceil(k * seg))
        a_hi = first_origin + int(np.floor((k + 1) * seg)) - (span + gap)
        a_hi = max(a_lo, min(a_hi, last_origin - span + 1))
        a = int(rng.integers(a_lo, a_hi + 1))
        choices = [c for c in range(C) if c not in used] or list(range(C))
        c = int(rng.choice(choices))
        used.add(c)
        evs.append(Event(k, base_seed + k, c, a + before, D, q0 * (-1) ** k, float(magnitude), operator))
    return evs, n, span
