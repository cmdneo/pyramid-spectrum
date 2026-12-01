"""The daily band size of every day at every timescale, for each dataset, from the raw data: taxi (1 h, 4 h, 1 day, 1 week bands, 100 m grid), OISST (three regions), ECCO (signed mean over
Nino 3.4) and ERA5 (global RMS), with the days of their named events. Each dataset function hands its series to `emit` (see below); the callers (events_found.py, oisst_elnino_signed_mean.py)
use the series and the helpers `robust_z` and `ocean_x`."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = Path(__file__).resolve().parent
for d in ("", "../ocean", "../era5", "../traffic"):
    sys.path.insert(0, str(HERE / d))
from temporal_pyramids.pyramid import build  # noqa: E402
from temporal_pyramids.routine import edge_zones  # noqa: E402


def robust_z(y, lo, hi):
    c = y[lo:hi]
    m = np.median(c)
    return (y - m) / (1.4826 * np.median(np.abs(c - m)) + 1e-12)


def emit(name, title, dates, bands, labels, zones, events, unit_z=True, notes=()):
    """Hook: the callers set `bands.emit` to receive each dataset's series: bands (nb, T) daily values, zones the edge-zone width in days per band,
    events {label: boolean mask over days}, notes [(date, text)] named events."""


def hours_to_days(zw):
    return [int(np.ceil(w / 24)) for w in zw]


def taxi():
    from taxi_calendar import CALENDAR
    z = np.load("data/tlc/spectrogram_100m_bands.npz")["raw_100_m"]
    dates = pd.date_range("2009-01-01", periods=730)
    cal = {pd.Timestamp(d): v[0] for d, v in CALENDAR.items()}
    fed = USFederalHolidayCalendar().holidays("2009-01-01", "2010-12-31")
    hol = np.isin(dates, fed.union(pd.DatetimeIndex([d for d, n in cal.items() if n in ("Christmas Eve", "New Year's Eve", "Black Friday")])))
    storms = {d: n for d, n in cal.items() if n in ("Snowstorm", "Blizzard")}
    emit("taxi", "NYC taxi pickups (100 m grid)", dates, z, ["1 h", "4 h", "1 day", "1 week"], hours_to_days(edge_zones([4, 6, 7, 4])),
         {"holidays": hol, "snowstorms": np.isin(dates, pd.DatetimeIndex(list(storms)))}, notes=[(d, n) for d, n in storms.items()])


def ocean_x(parts):
    lat, lon = np.arange(180) - 89.5, np.arange(360) + 0.5
    sub = np.zeros((180, 360), bool)
    sub[::2, ::2] = True
    ocean = np.isfinite(np.asarray(parts[0][0])) & sub
    x = np.concatenate([np.asarray(p[:, ocean]) for p in parts]).astype(np.float32)
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], ocean.shape)[ocean].astype(np.float64)
    from ocean_common import region_masks
    return x, w, {k: v[0] for k, v in region_masks(lat, lon, ocean).items()}


def oisst():
    from ocean_common import LABELS, STRIDES, WINDOWS
    D = Path("data/ocean")
    meta = json.loads((D / "meta.json").read_text())
    sst = np.load(D / "sst_daily_1deg.npy", mmap_mode="r")
    x, w, regs = ocean_x([sst[i:i + 500] for i in range(0, sst.shape[0], 500)])
    T = len(x)
    t0 = datetime.fromisoformat(meta["start"])
    dts = pd.DatetimeIndex([t0 + timedelta(days=i) for i in range(T)])
    pyr = build(x, STRIDES)
    for reg, tag in (("NE Pacific (the Blob)", "oisst_blob"), ("Mediterranean", "oisst_mediterranean"), ("Nino 3.4", "oisst_nino34")):
        m = np.zeros(T, bool)
        for s0, s1 in WINDOWS[reg]:
            m |= (dts >= s0) & (dts <= s1)
        emit(tag, f"NOAA OISST sea surface temperature, {reg}", dts, pyr.rms_activity(w, regs[reg]), LABELS, edge_zones(STRIDES), {"event windows": m})


def ecco():
    from ocean_common import LABELS, STRIDES
    P = Path("data/ocean/ecco_ssh/parts")
    ys = sorted(int(p.stem) for p in P.glob("*.npy"))
    ys = [y for i, y in enumerate(ys) if y == ys[0] + i]
    x, w, regs = ocean_x([np.load(P / f"{y}.npy", mmap_mode="r") for y in ys])
    T = len(x)
    dts = pd.DatetimeIndex([datetime(ys[0], 1, 1) + timedelta(days=i) for i in range(T)])
    pyr = build(x, STRIDES)
    nino, ww = regs["Nino 3.4"], w[regs["Nino 3.4"]]
    rows = []
    for b in range(len(STRIDES)):
        m = (pyr.laplacian[b][:, nino] * ww).sum(axis=1) / ww.sum()
        rows.append(m[np.minimum(np.arange(T) // pyr.step_size(b), len(m) - 1)])
    ev = {}
    for nm, years in (("El Nino", (1997, 2002, 2004, 2006, 2009, 2015)), ("La Nina", (1998, 1999, 2007, 2010))):
        ev[nm] = np.zeros(T, bool)
        for y in years:
            ev[nm] |= (dts >= datetime(y, 11, 15)) & (dts <= datetime(y + 1, 1, 31))
    emit("ecco", f"ECCO sea surface height {ys[0]}-{ys[-1]}, signed area mean of each band over Nino 3.4 (m)", dts, np.array(rows), LABELS, edge_zones(STRIDES), ev, unit_z=False)


def era5():
    import era5_pyramid as ep
    meta = json.loads((ep.D / "meta.json").read_text())
    lat, lon = np.array(meta["lat"]), np.array(meta["lon"])
    wsum = float(np.broadcast_to(np.cos(np.radians(lat))[:, None], (len(lat), len(lon))).sum())
    e = np.load(ep.D / "pyr/energy.npz")
    raw = ep.band_rows([e[f"arr_{i}"] for i in range(5)], wsum, meta["steps"] // 4)
    dates = pd.date_range(ep.T0, periods=raw.shape[1])
    days = lambda ds, half: np.isin(dates, pd.DatetimeIndex(sorted({pd.Timestamp(d) + pd.Timedelta(days=k) for d in ds for k in range(-half, half + 1)})))
    wx = [("2012-10-29", "Sandy"), ("2014-01-07", "polar vortex"), ("2018-03-01", "Beast from the East"), ("2021-02-15", "Texas freeze"), ("2019-07-25", "European heatwave"),
          ("2021-06-28", "heat dome"), ("2010-07-29", "Russian heatwave")]
    emit("era5", "ERA5 2 m temperature (global RMS)", dates, raw, list(ep.LABELS), [int(np.ceil(w / 4)) for w in edge_zones(ep.STRIDES)],
         {"weather events": days([d for d, _ in wx], 3), "ENSO peaks": days(["2009-12-15", "2010-12-15", "2015-12-15", "2020-12-15", "2021-12-15"], 30)}, notes=wx)


RUN = {"taxi": taxi, "oisst": oisst, "ecco": ecco, "era5": era5}
