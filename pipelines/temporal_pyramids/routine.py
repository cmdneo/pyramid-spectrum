"""Remove the routine (expected profile) from a (T, ...) series before building a pyramid, and mark where a pyramid's bands are unreliable.

The routine of load, traffic or trips (hour of week, season) sits in the 3 h to 1 week rows and hides events; subtracting a profile fitted on a reference
period turns the band size into "departure from routine". The profile is a per-series median per key (hour of week, month x hour of week, day of year, ...)
over the fitted steps, so excluded dates (holidays, the event itself) are not learned as routine. It is a median of values, so it is valid on the signal, not on band energies.
"""

import numpy as np
import pandas as pd

KEYS = ("hour", "how", "month_how", "doy", "month")


def routine_keys(index: pd.DatetimeIndex, key: str = "how") -> np.ndarray:
    """Integer routine key per time step: 'hour' (0-23), 'how' (hour of week), 'month_how', 'doy' (day of year), 'month'."""
    how = index.dayofweek * 24 + index.hour
    return np.asarray({"hour": index.hour, "how": how, "month_how": index.month * 1000 + how, "doy": index.dayofyear, "month": index.month}[key])


def fit_profile(x: np.ndarray, keys: np.ndarray, fit=None, chunk: int = 4096, stat: str = "median") -> tuple[np.ndarray, np.ndarray]:
    """Median (or `stat`="mean", better for sparse counts whose median is 0) of x per key over the steps selected by boolean `fit` (default all). Returns (unique keys, profile (n_keys, ...)).
    Works over blocks of `chunk` series so a (T, cells) array never needs a second full copy."""
    fit = np.ones(len(x), bool) if fit is None else np.asarray(fit, bool)
    uk = np.unique(keys[fit])
    flat = x.reshape(len(x), -1)
    out = np.empty((len(uk), flat.shape[1]), np.float32)
    for a in range(0, flat.shape[1], chunk):
        out[:, a:a + chunk] = pd.DataFrame(flat[fit, a:a + chunk]).groupby(keys[fit]).agg(stat).loc[uk].values
    return uk, out.reshape((len(uk),) + x.shape[1:])


def expected(keys: np.ndarray, uk: np.ndarray, prof: np.ndarray) -> np.ndarray:
    """Profile per time step; steps whose key was never fitted get the series' median profile."""
    pos = np.searchsorted(uk, keys).clip(0, len(uk) - 1)
    hit = uk[pos] == keys
    e = prof[pos]
    if not hit.all():
        e[~hit] = np.median(prof, axis=0)
    return e


def _fit_mask(n: int, index: pd.DatetimeIndex, fit, exclude) -> np.ndarray:
    """Boolean mask of the steps the profile is fitted on: `fit` (default all) minus the whole days in `exclude`."""
    ok = np.ones(n, bool) if fit is None else np.asarray(fit, bool).copy()
    if len(exclude):
        ok &= ~index.normalize().isin(pd.DatetimeIndex(exclude)).astype(bool)
    return ok


def remove_routine(x: np.ndarray, index: pd.DatetimeIndex, key: str = "how", fit=None, exclude=(), mode: str = "additive", chunk: int = 4096, stat: str = "median", scale: str | None = None) -> np.ndarray:
    """Residual of x (T, ...) against its routine. `fit`: boolean mask of reference steps (default all); `exclude`: dates (whole days) left out of the fit.
    mode 'additive': x - expected; 'multiplicative': x / expected - 1 (zeros where expected <= 0). `scale`='poisson' divides the additive residual by sqrt(expected + 1) (Pearson residual) so counting noise has unit size at every level of activity.
    Output is float32, same shape."""
    keys = routine_keys(index, key)
    ok = _fit_mask(len(x), index, fit, exclude)
    uk, prof = fit_profile(x, keys, ok, chunk, stat)
    out = np.empty(x.shape, np.float32)
    for a in range(0, len(x), 1 << 14):                              # blocks of time steps keep the expected array small
        sl = slice(a, a + (1 << 14))
        e = expected(keys[sl], uk, prof)
        if mode == "additive":
            out[sl] = (x[sl] - e) / (np.sqrt(np.maximum(e, 0) + 1) if scale == "poisson" else 1)
        elif mode == "multiplicative":
            out[sl] = np.where(e > 0, x[sl] / np.where(e > 0, e, 1) - 1, 0)
        else:
            raise ValueError(mode)
    return out


def edge_zones(strides: list[int], factor: float = 1.0) -> list[int]:
    """Width (input steps) at each end of the record where band i is unreliable: about one step of the next-coarser level, factor * prod(strides[:i+1]).
    Measured on ocean SST (strides 7, 13, 4, 4) the band differs by more than 10% within 6, 77, 364, 1456 days; padding does not shrink it, so mask it."""
    return [int(np.ceil(factor * np.prod(strides[:i + 1]))) for i in range(len(strides))]


def remove_routine_scaled(x: np.ndarray, index: pd.DatetimeIndex, level: np.ndarray, key: str = "how", fit=None, exclude=(), chunk: int = 4096, stat: str = "median", scale: str | None = None) -> np.ndarray:
    """For series that grow or shrink (a bike system adding stations): the routine is fitted on x / level, where `level` (T, ...) is a slow local level such as a
    4-week mean, and removed as x - level * profile. Steps with level <= 0 are treated as 0 in the fit and keep x in the residual."""
    pos = level > 0
    z = np.where(pos, x / np.where(pos, level, 1), 0).astype(np.float32)
    keys = routine_keys(index, key)
    ok = _fit_mask(len(x), index, fit, exclude)
    uk, prof = fit_profile(z, keys, ok, chunk, stat)
    del z
    out = np.empty(x.shape, np.float32)
    for a in range(0, len(x), 1 << 14):
        sl = slice(a, a + (1 << 14))
        e = level[sl] * expected(keys[sl], uk, prof)
        out[sl] = (x[sl] - e) / (np.sqrt(np.maximum(e, 0) + 1) if scale == "poisson" else 1)
    return out


def climatology_anomaly(x, index: pd.DatetimeIndex, fit=None, half_days: int = 15, out=None, block: int = 8) -> np.ndarray:
    """x (T, R, ...) minus its seasonal climatology: mean per (day of year, hour) over the steps selected by `fit`, smoothed circularly over the year by +-half_days
    (20 years of one calendar day are too noisy raw). Works on blocks of `block` rows of axis 1 so x can be a memmap; writes into `out` (default a new array)."""
    from scipy.ndimage import uniform_filter1d
    fit = np.ones(len(x), bool) if fit is None else np.asarray(fit, bool)
    doy = np.minimum(index.dayofyear.values, 365) - 1                  # 29 Feb joins 31 Dec
    hours = np.unique(index.hour.values)
    hk = np.searchsorted(hours, index.hour.values)
    key = doy * len(hours) + hk
    out = np.empty(x.shape, np.float32) if out is None else out
    for a in range(0, x.shape[1], block):
        xb = np.asarray(x[:, a:a + block], np.float32)
        flat = xb.reshape(len(xb), -1)
        g = pd.DataFrame(flat[fit]).groupby(key[fit]).mean().reindex(range(365 * len(hours))).values.reshape(365, len(hours), -1)
        g = uniform_filter1d(g, 2 * half_days + 1, axis=0, mode="wrap")
        out[:, a:a + block] = (flat - g[doy, hk]).reshape(xb.shape)
    return out
