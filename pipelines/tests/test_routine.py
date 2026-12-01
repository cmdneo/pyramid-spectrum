import numpy as np
import pandas as pd

from temporal_pyramids.pyramid import build
from temporal_pyramids.routine import edge_zones, fit_profile, remove_routine, routine_keys


def _series(n_days=120, seed=0):
    idx = pd.date_range("2019-01-01", periods=n_days * 24, freq="h")
    how = idx.dayofweek * 24 + idx.hour
    routine = np.asarray(10 + 3 * np.sin(2 * np.pi * np.asarray(how) / 168) + 2 * np.asarray(idx.dayofweek >= 5))
    noise = np.random.default_rng(seed).normal(0, 0.1, (len(idx), 3))
    return idx, routine[:, None] * np.array([1, 2, 5]) + noise


def test_keys_cover_hour_of_week():
    idx = pd.date_range("2019-01-01", periods=24 * 14, freq="h")
    k = routine_keys(idx, "how")
    assert k.min() == 0 and k.max() == 167 and (k[:168] == k[168:]).all()


def test_exact_periodic_signal_leaves_nothing():
    idx = pd.date_range("2019-01-01", periods=24 * 70, freq="h")
    x = (np.sin(2 * np.pi * np.arange(len(idx)) / 168) * 4 + 7)[:, None]
    for mode in ("additive", "multiplicative"):
        assert np.abs(remove_routine(x, idx, "how", mode=mode)).max() < 1e-5


def test_event_survives_and_is_not_learned_when_excluded():
    idx, x = _series()
    day = pd.Timestamp("2019-03-06")                                      # a Wednesday: halve the load
    m = np.asarray(idx.normalize() == day)
    x2 = x.copy(); x2[m] *= 0.5
    kept = remove_routine(x2, idx, "how", exclude=[day])
    assert np.allclose(kept[m], x2[m] - x[m], atol=0.6)                   # residual is the removed half, to within noise
    assert np.abs(kept[~m]).max() < 0.6


def test_fit_window_only_uses_reference_steps():
    idx, x = _series()
    x = x.copy(); x[idx >= "2019-04-01"] += 100                           # level shift after the reference period
    r = remove_routine(x, idx, "how", fit=np.asarray(idx < "2019-04-01"))
    assert r[np.asarray(idx >= "2019-04-01")].mean() > 90 and abs(r[np.asarray(idx < "2019-04-01")].mean()) < 0.1


def test_chunked_profile_matches_unchunked():
    idx, x = _series()
    keys = routine_keys(idx, "how")
    a = fit_profile(x, keys, chunk=1)[1]
    b = fit_profile(x, keys, chunk=100)[1]
    assert np.allclose(a, b)


def test_multiplicative_is_relative_and_handles_nd_input():
    idx, x = _series()
    x4 = x.reshape(len(x), 3, 1) * np.ones((1, 1, 2))
    r = remove_routine(x4, idx, "how", mode="multiplicative")
    assert r.shape == x4.shape and np.abs(r).max() < 0.1


def test_routine_removal_shrinks_weekly_band():
    idx, x = _series(200)
    before = build(x.astype(np.float32), [3, 8, 7]).rms_activity()[1].mean()
    after = build(remove_routine(x, idx, "how"), [3, 8, 7]).rms_activity()[1].mean()
    assert after < 0.1 * before


def test_edge_zones_grow_with_the_level_and_match_the_measured_ocean_widths():
    assert edge_zones([7, 13, 4, 4]) == [7, 91, 364, 1456]
    assert edge_zones([4, 6, 7, 4], 0.5) == [2, 12, 84, 336]


def test_scaled_removal_handles_growth():
    from temporal_pyramids.routine import remove_routine_scaled
    idx, x = _series(100)
    growth = np.linspace(1, 4, len(idx))[:, None]
    r = remove_routine_scaled(x * growth, idx, level=growth * x.mean(0), key="how")
    assert np.abs(r).max() < 0.15 * 4 * x.max() * 0.5
    plain = remove_routine(x * growth, idx, "how")
    assert np.abs(r).mean() < np.abs(plain).mean()


def test_climatology_anomaly_removes_season_and_keeps_a_heatwave():
    from temporal_pyramids.routine import climatology_anomaly
    idx = pd.date_range("2000-01-01", "2009-12-31 18:00", freq="6h")
    doy = np.minimum(idx.dayofyear.values, 365)
    x = (15 * np.sin(2 * np.pi * doy / 365) + 3 * np.cos(2 * np.pi * idx.hour.values / 24))[:, None, None] * np.ones((1, 4, 2))
    x = x.astype(np.float32)
    x[np.asarray((idx.year == 2005) & (idx.month == 7))] += 8
    a = climatology_anomaly(x, idx, fit=np.asarray(idx.year != 2005), block=3)
    assert a.shape == x.shape
    assert np.abs(a[np.asarray(idx.year != 2005)]).max() < 0.5
    assert abs(a[np.asarray((idx.year == 2005) & (idx.month == 7) & (idx.day > 8) & (idx.day < 24))].mean() - 8) < 0.5


def test_poisson_scaling_gives_unit_noise_at_any_rate():
    idx = pd.date_range("2019-01-01", periods=24 * 200, freq="h")
    rng = np.random.default_rng(3)
    rate = np.array([0.5, 4.0, 40.0])
    x = rng.poisson(np.outer(1 + 0.5 * np.sin(2 * np.pi * np.asarray(idx.hour) / 24), rate)).astype(np.float32)
    plain = remove_routine(x, idx, "how", stat="mean").std(0)
    pearson = remove_routine(x, idx, "how", stat="mean", scale="poisson").std(0)
    assert pearson.max() / pearson.min() < 0.25 * plain.max() / plain.min()           # the +1 keeps near-empty cells from blowing up, so low rates stay a bit below 1
