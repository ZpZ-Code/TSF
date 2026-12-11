"""Reference streams z (Round 03: adds the cleaned Weather stream with validity masks and
independent Synthetic VAR series; Round-02 loaders are kept unchanged for the control runs).

All streams are returned already standardized with *training-split* statistics
(per channel mean / std computed on the train rows only). Contamination is later
injected on this standardized scale, where +0.5 == +0.5 * sigma_c in raw units.

Splits (row indices, half-open):
  ETTh1 standard Informer split: train [0, 8640), val [8640, 11520), test [11520, 14400)
  (12/4/4 months of hourly data; rows >= 14400 of the csv are unused, as in the
  standard protocol).
  Synthetic VAR uses the same lengths so that both datasets share the protocol.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np

TRAIN_END = 8640
VAL_END = 11520
TEST_END = 14400


@dataclass
class Stream:
    name: str
    z: np.ndarray            # (T, C) standardized reference stream
    mean: np.ndarray         # (C,) training mean (raw units)
    std: np.ndarray          # (C,) training std (raw units)
    columns: list
    train_end: int = TRAIN_END
    val_end: int = VAL_END
    test_end: int = TEST_END
    info: dict = None
    marks: np.ndarray = None  # (T, 4) calendar features (iTransformer timeenc=1, freq='h'); not observations
    valid: np.ndarray = None  # (T, C) bool: True where a real observation exists (Round 03)
    obs: np.ndarray = None    # (T, C) standardized observations, NaN where missing (Round 03)
    fill_init: np.ndarray = None  # (C,) value used before the first observation of a channel

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.ones(self.z.shape, dtype=bool)
        if self.obs is None:
            self.obs = self.z

    def to_input(self, x_obs: np.ndarray) -> np.ndarray:
        """Model input from (possibly faulted) observations: causal forward fill (rows <= t only)."""
        if not np.isnan(x_obs).any():
            return x_obs
        return causal_ffill(x_obs, self.fill_init)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _standardize(raw: np.ndarray, train_end: int = TRAIN_END):
    mean = raw[:train_end].mean(0)
    std = raw[:train_end].std(0)
    return ((raw - mean) / std).astype(np.float32), mean, std


def calendar_features(dates) -> np.ndarray:
    """Same values as iTransformer utils/timefeatures.time_features(dates, freq='h')
    (HourOfDay, DayOfWeek, DayOfMonth, DayOfYear, each scaled to [-0.5, 0.5]); the official
    scripts use freq='h' for both ETTh1 and Weather. Timestamps are calendar facts, not sensor
    observations, so they are never contaminated."""
    import pandas as pd
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    f = [idx.hour / 23.0 - 0.5, idx.dayofweek / 6.0 - 0.5, (idx.day - 1) / 30.0 - 0.5,
         (idx.dayofyear - 1) / 365.0 - 0.5]
    return np.stack([np.asarray(a, dtype=np.float64) for a in f], 1).astype(np.float32)


def causal_ffill(a: np.ndarray, init: np.ndarray) -> np.ndarray:
    """Forward fill along time using only past values; a channel that is missing before its first
    observation takes `init`. No back-fill, no interpolation, no future value is ever used."""
    import pandas as pd
    out = pd.DataFrame(a).ffill().values
    lead = np.isnan(out)
    if lead.any():
        out = np.where(lead, np.broadcast_to(init, out.shape), out)
    return out.astype(np.float32)


MISSING_CODE = -9999.0


def load_weather_clean(csv_path: str) -> Stream:
    """Round-03 Weather: identical split / column order to `load_weather`, but the -9999 code is a
    missing value, never a measurement:
      * missing -> NaN; training mean / std from the VALID training observations only;
      * model input: causal forward fill of the standardized observations; a channel missing at the
        start of the series is initialised with the median of its valid training values;
      * targets / evaluation: validity mask `valid` (filled values are never ground truth)."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    cols = [c for c in df.columns if c not in ("date", "OT")] + ["OT"]
    raw = df[cols].values.astype(np.float64)
    N = len(df)
    tr, te = int(N * 0.7), int(N * 0.2)
    va_end = N - te
    miss = raw == MISSING_CODE
    obs = np.where(miss, np.nan, raw)
    mean = np.nanmean(obs[:tr], 0)
    std = np.nanstd(obs[:tr], 0)
    zobs = ((obs - mean) / std).astype(np.float32)
    init = np.nanmedian(zobs[:tr], 0).astype(np.float32)
    z = causal_ffill(zobs, init)
    info = {"csv_sha256": sha256_file(csv_path), "rows_used": N, "missing_code": MISSING_CODE,
            "n_missing": int(miss.sum()),
            "sha256_z_filled": hashlib.sha256(z.tobytes()).hexdigest(),
            "sha256_valid_mask": hashlib.sha256(np.packbits(~miss).tobytes()).hexdigest()}
    return Stream("WeatherClean", z, mean, std, cols, train_end=tr, val_end=va_end, test_end=N, info=info,
                  marks=calendar_features(df["date"].values), valid=~miss, obs=zobs, fill_init=init)


def load_etth1(csv_path: str) -> Stream:
    import pandas as pd
    df = pd.read_csv(csv_path)
    cols = list(df.columns[1:])
    raw = df[cols].values[:TEST_END].astype(np.float64)
    z, mean, std = _standardize(raw)
    return Stream("ETTh1", z, mean, std, cols,
                  info={"csv_sha256": sha256_file(csv_path), "rows_used": TEST_END},
                  marks=calendar_features(df["date"].values[:TEST_END]))


def load_weather(csv_path: str) -> Stream:
    """THUML weather.csv, standard Dataset_Custom protocol: num_train=int(0.7N),
    num_test=int(0.2N), val = remainder; target 'OT' moved to the last column (as the official
    loader does); all 21 numeric channels predicted (M-to-M); train-split statistics."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    cols = [c for c in df.columns if c not in ("date", "OT")] + ["OT"]
    raw = df[cols].values.astype(np.float64)
    N = len(df)
    tr, te = int(N * 0.7), int(N * 0.2)
    va_end = N - te
    z, mean, std = _standardize(raw, tr)
    return Stream("Weather", z, mean, std, cols, train_end=tr, val_end=va_end, test_end=N,
                  info={"csv_sha256": sha256_file(csv_path), "rows_used": N},
                  marks=calendar_features(df["date"].values))


# --------------------------------------------------------------------------------------
# Synthetic VAR
# --------------------------------------------------------------------------------------

def _companion_radius(A1, A2):
    C = A1.shape[0]
    comp = np.zeros((2 * C, 2 * C))
    comp[:C, :C] = A1
    comp[:C, C:] = A2
    comp[C:, :C] = np.eye(C)
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def _random_var2(rng, C, target_rho):
    A1 = np.diag(rng.uniform(0.3, 0.7, C)) + 0.15 * rng.normal(size=(C, C)) * (rng.random((C, C)) < 0.4)
    A2 = np.diag(rng.uniform(-0.2, 0.2, C)) + 0.05 * rng.normal(size=(C, C)) * (rng.random((C, C)) < 0.3)
    rho = _companion_radius(A1, A2)
    a = target_rho / rho                      # eigenvalues of companion scale by a when (A1,A2)->(aA1,a^2A2)
    return a * A1, a * a * A2


def make_synthetic(drift: bool, seed: int = 2026, C: int = 7, name: str = None) -> Stream:
    """VAR(2) + daily/weekly seasonality.

    drift=False: stationary stable VAR, fixed seasonality -> no real change in z.
    drift=True : identical innovations, but from the start of the validation split the
                 data-generating process changes *in the reference itself*:
                 VAR coefficients interpolate A_a -> A_b (both stable, radius checked
                 along the whole path), per-channel level ramps, and the daily
                 seasonal amplitude/phase drifts. This is real change that should be
                 learned, unlike sensor contamination which only affects x.
    """
    T = TEST_END
    rng = np.random.default_rng(seed)
    A1a, A2a = _random_var2(rng, C, 0.85)
    for _ in range(100):
        A1b, A2b = _random_var2(rng, C, 0.85)
        radii = [_companion_radius((1 - w) * A1a + w * A1b, (1 - w) * A2a + w * A2b)
                 for w in np.linspace(0, 1, 51)]
        if max(radii) < 0.95:
            break
    else:
        raise RuntimeError("could not find a stable VAR path")
    load = rng.normal(size=(C, 1))
    Bmix = 0.8 * np.eye(C) + 0.3 * (load @ load.T) / C          # correlated innovations
    eps = rng.normal(size=(T, C)) @ Bmix.T
    amp_d = rng.uniform(0.5, 1.5, C)
    ph_d = rng.uniform(0, 2 * np.pi, C)
    amp_w = rng.uniform(0.1, 0.5, C)
    ph_w = rng.uniform(0, 2 * np.pi, C)
    level_end = rng.uniform(-1.5, 1.5, C)
    amp_mult_end = rng.uniform(0.6, 1.6, C)
    phase_end = rng.uniform(-np.pi / 3, np.pi / 3, C)

    t = np.arange(T)
    w = np.zeros(T)
    if drift:
        w = np.clip((t - TRAIN_END) / (TEST_END - TRAIN_END), 0, 1)   # 0 during training, ramps to 1
    s = np.zeros((T, C))
    radii_used = []
    for k in range(2, T):
        A1 = (1 - w[k]) * A1a + w[k] * A1b
        A2 = (1 - w[k]) * A2a + w[k] * A2b
        s[k] = A1 @ s[k - 1] + A2 @ s[k - 2] + eps[k]
    for wk in np.linspace(0, w.max() if drift else 0, 11):
        radii_used.append(_companion_radius((1 - wk) * A1a + wk * A1b, (1 - wk) * A2a + wk * A2b))
    amp = amp_d[None, :] * (1 + w[:, None] * (amp_mult_end[None, :] - 1))
    ph = ph_d[None, :] + w[:, None] * phase_end[None, :]
    season = amp * np.sin(2 * np.pi * t[:, None] / 24 + ph) + amp_w * np.sin(2 * np.pi * t[:, None] / 168 + ph_w)
    level = w[:, None] * level_end[None, :]
    raw = s + season + level
    z, mean, std = _standardize(raw)
    name = name or ("SynVAR-drift" if drift else "SynVAR-stable")
    marks = calendar_features(np.datetime64("2016-07-01T00:00") + np.arange(T) * np.timedelta64(1, "h"))
    return Stream(name, z, mean, std, [f"v{i}" for i in range(C)], marks=marks,
                  info={"seed": seed, "C": C, "drift": drift,
                        "max_companion_radius_on_path": float(max(radii_used)),
                        "sha256_z": hashlib.sha256(z.tobytes()).hexdigest()})


def load_stream(name: str, data_dir: str) -> Stream:
    if name == "ETTh1":
        return load_etth1(os.path.join(data_dir, "ETTh1.csv"))
    if name == "Weather":
        return load_weather(os.path.join(data_dir, "weather.csv"))
    if name == "SynVAR-stable":
        return make_synthetic(drift=False)
    if name == "SynVAR-drift":
        return make_synthetic(drift=True)
    if name == "WeatherClean":
        return load_weather_clean(os.path.join(data_dir, "weather.csv"))
    if name.startswith("SynVAR-drift-g"):           # Round-03 independent series, data seed g
        return make_synthetic(drift=True, seed=int(name.split("-g")[1]), name=name)
    raise KeyError(name)
