"""Simple causal filter control (not a new algorithm): per-channel median of the last 3
observations including the current one, f[t] = median(o[t-2], o[t-1], o[t]); the first rows
use the observations available so far. Applied to the OBSERVED stream (z or x); prediction
inputs and supervision are both built from the same filtered stream; evaluation uses raw z."""
import numpy as np


def median3(o: np.ndarray) -> np.ndarray:
    f = np.empty_like(o)
    f[0] = o[0]
    if len(o) > 1:
        f[1] = np.median(o[0:2], 0)
    if len(o) > 2:
        st = np.stack([o[:-2], o[1:-1], o[2:]], 0)
        f[2:] = np.median(st, 0)
    return f.astype(o.dtype)
