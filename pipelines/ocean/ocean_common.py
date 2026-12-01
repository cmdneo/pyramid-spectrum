"""Shared settings of the ocean data (NOAA OISST 1 degree daily 2000-2023, ECCO height): strides 7, 13, 4, 4 on daily data -> bands 1 day, 1 week, 13 weeks, 52 weeks; the named regions and events;
the public event windows used by the evaluation; the daily climatology; and the region masks. The pyramid itself runs in the viewer and in `temporal_pyramids`."""
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from temporal_pyramids.labels import timescale_labels

D = Path("data/ocean")
# Rows follow the natural periods of ocean surface temperature, not the calendar ladder used for hourly data: weather (days to a week), intraseasonal
# (a week to about 3 months: storm mixing, Madden-Julian oscillation), the seasons' departures (3 months to a year), ENSO and slower (52 weeks).
STRIDES = [7, 13, 4, 4]                                                         # levels at 1 day, 7 days, 91 days, 364 days, 1456 days
LABELS = timescale_labels(STRIDES, 24)[:-1]
# name: (lat0, lat1, lon0, lon1) with longitude in 0-360
REGIONS = {"Global ocean": (-90, 90, 0, 360), "Nino 3.4": (-5, 5, 190, 240), "NE Pacific (the Blob)": (40, 50, 210, 230),
           "Mediterranean": (30, 46, 0, 36), "North Atlantic": (0, 60, 280, 360), "Gulf Stream": (35, 45, 285, 305),
           "Southern Ocean": (-65, -50, 0, 360)}
EVENTS = [("2002-12-01", "2002-03 El Nino"), ("2010-01-15", "2009-10 El Nino"), ("2014-12-01", "Blob peak"), ("2015-12-15", "2015-16 El Nino"),
          ("2022-07-01", "Med heatwave"), ("2023-08-20", "record global SST")]


def climatology(anom_src, dates, years=(2000, 2019)):
    """Daily climatology on a (month, day) calendar, averaged over `years` and smoothed over 31 days (circular)."""
    key = np.array([d.month * 100 + d.day for d in dates])
    keys = sorted(set(key))
    yr = np.array([d.year for d in dates])
    use = (yr >= years[0]) & (yr <= years[1])
    clim = np.stack([anom_src[use & (key == k)].mean(axis=0) for k in keys])
    n = len(keys)
    pad = np.concatenate([clim[-15:], clim, clim[:15]])
    k = np.ones(31) / 31
    sm = np.stack([np.convolve(pad[:, j], k, "valid") for j in range(clim.shape[1])], axis=1) if clim.shape[1] < 64 else None
    if sm is None:                                                                   # large: smooth with a cumulative sum
        c = np.cumsum(np.concatenate([np.zeros((1, pad.shape[1]), pad.dtype), pad]), axis=0, dtype=np.float64)
        sm = ((c[31:] - c[:-31]) / 31).astype(np.float32)
    lookup = {k: i for i, k in enumerate(keys)}
    return sm[np.array([lookup[k] for k in key])]


def ev(a, b):
    return (datetime.fromisoformat(a), datetime.fromisoformat(b))


# Independent public events (not computed from this data): (region, window start, end, label). ONI-based El Nino / La Nina peaks (NOAA CPC),
# the NE Pacific marine heatwave "the Blob" (2014-16), Mediterranean marine heatwaves 2003, 2022, 2023 (summers).
WINDOWS = {
    "Nino 3.4": [ev(f"{y}-11-15", f"{y + 1}-01-31") for y in (2002, 2004, 2006, 2009, 2015, 2018, 2023)] +
                [ev(f"{y}-11-15", f"{y + 1}-01-31") for y in (2007, 2010, 2011, 2020, 2021, 2022)],
    "NE Pacific (the Blob)": [ev("2014-09-01", "2016-02-28")],
    "Mediterranean": [ev("2003-06-01", "2003-08-31"), ev("2022-06-01", "2022-07-31"), ev("2023-07-01", "2023-08-31")],
}


def region_masks(lat, lon, ocean):
    out = {}
    for name, (a, b, c, d) in REGIONS.items():
        m = ((lat[:, None] >= a) & (lat[:, None] < b) & (lon[None, :] >= c) & (lon[None, :] < d))
        out[name] = (m[ocean] , m.sum(), m[ocean].sum())                           # mask over ocean cells, cells in box, ocean cells in box
    return out
