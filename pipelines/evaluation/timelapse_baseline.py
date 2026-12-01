"""Timelapse baseline: how much flicker does a plain timelapse add compared with a pyramid level, in every dataset?

For a frame step of k samples three sequences of frames are made from the same data x (time, cells):
  timelapse  x[o::k]                         every k-th frame (what a plain timelapse shows); flicker averaged over 8 starting phases o
  box mean   mean of each block of k frames  (an averaged timelapse)
  pyramid    blur_subsample(x, k)            the pyramid's Gaussian level (triangle blur, then subsample)
Measures (area or article weighted, per-cell mean removed):
  flicker  = RMS frame-to-frame change of the timelapse / RMS frame-to-frame change of the pyramid level
             (above 1: the plain timelapse jumps around more; the excess is change at timescales shorter than the frame step, aliased into the film)
  noise    = share of the timelapse's variance that is not in the pyramid level, Var(timelapse - pyramid) / Var(timelapse)
Datasets: ERA5 2 m temperature (6-hourly, 2000-2022), ocean SST anomaly (daily, 2000-2023),
Taxi pickups (hourly, 2009-2010, 1 km blocks with at least 5 pickups an hour, relative to each block's mean).

Usage: uv run python pipelines/evaluation/timelapse_baseline.py
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocean"))
from temporal_pyramids.pyramid import blur_subsample                           # noqa: E402


def dsq(f, w):
    d = np.diff(f, axis=0).astype(np.float64)
    return float((d ** 2 * w).sum() / (w.sum() * len(d)))


def var(f, w):
    f = f.astype(np.float64)
    return float(((f - f.mean(axis=0)) ** 2 * w).sum() / (w.sum() * len(f)))


def measure(x, w, k):
    """Sums needed to combine chunks: returns dict of weighted sums so chunked datasets can be merged."""
    tl = x[::k]
    offs = range(0, k, max(1, k // 8))                                         # the timelapse depends on which frame you start from: average over 8 phases
    tl_flicker = float(np.mean([dsq(x[o::k], w) for o in offs]))
    pyr = blur_subsample(x, k)
    n = min(len(tl), len(pyr))
    nb = len(x) // k
    box = x[: nb * k].reshape(nb, k, *x.shape[1:]).mean(axis=1)
    tl, pyr = tl[:n], pyr[:n]
    return dict(tl=tl_flicker, box=dsq(box, w), pyr=dsq(pyr, w), v_tl=var(tl, w), v_diff=var(tl - pyr, w), wsum=float(w.sum()))


def combine(parts):
    ws = np.array([p["wsum"] for p in parts])
    avg = lambda key: float(np.average([p[key] for p in parts], weights=ws))
    return dict(flicker_tl=np.sqrt(avg("tl") / avg("pyr")), flicker_box=np.sqrt(avg("box") / avg("pyr")), noise=avg("v_diff") / avg("v_tl"))


def era5(steps):
    meta = json.loads(Path("data/era5/meta.json").read_text())
    lat = np.array(meta["lat"])
    t = np.load("data/era5/t2m_6h.npy", mmap_mode="r")
    wl = np.cos(np.deg2rad(lat))[None, :]
    out = {k: [] for k in steps}
    for a in range(0, t.shape[1], 40):
        x = np.asarray(t[:, a:a + 40, :]).reshape(len(t), -1)
        w = np.broadcast_to(wl, (min(40, t.shape[1] - a), len(lat))).reshape(-1)
        for k in steps:
            out[k].append(measure(x, w, k))
    return {k: combine(v) for k, v in out.items()}


def ocean(steps):
    from ocean_common import climatology
    meta = json.loads(Path("data/ocean/meta.json").read_text())
    sst = np.load("data/ocean/sst_daily_1deg.npy", mmap_mode="r")
    t0 = datetime.fromisoformat(meta["start"])
    dates = [t0 + timedelta(days=i) for i in range(len(sst))]
    ocean_mask = np.isfinite(np.asarray(sst[0]))
    x = np.asarray(sst)[:, ocean_mask].astype(np.float32)
    x = x - climatology(x, dates)
    w = np.broadcast_to(np.cos(np.deg2rad(np.arange(180) - 89.5))[:, None], ocean_mask.shape)[ocean_mask]
    return {k: combine([measure(x, w, k)]) for k in steps}


def taxi(steps):
    import xarray as xr
    ds = xr.open_dataset("data/tlc/yellow_grid_hour.nc")
    x = np.nan_to_num(ds["pickups"].values.astype(np.float32))                # (hours, ~100 m cells); no pickups = NaN
    blk = (ds["row"].values // 10) * 1000 + (ds["col"].values // 10)           # 1 km blocks
    order = np.argsort(blk)
    _, start = np.unique(blk[order], return_index=True)
    xb = np.add.reduceat(x[:, order], start, axis=1)
    xb = xb[:, xb.mean(axis=0) >= 5]
    xb = xb / xb.mean(axis=0)
    return {k: combine([measure(xb, np.ones(xb.shape[1]), k)]) for k in steps}


RUNS = [("ERA5 2 m temperature (6 h)", era5, {"daily": 4, "weekly": 28, "4-weekly": 112}),
        ("Ocean SST anomaly (daily)", ocean, {"weekly": 7, "4-weekly": 28}),
        ("Taxi pickups (hourly)", taxi, {"daily": 24, "weekly": 168})]


def main():
    rows = [("dataset", "frame step", "timelapse flicker vs pyramid", "box-mean flicker vs pyramid", "share of timelapse variance not in the pyramid level")]
    for name, fn, steps in RUNS:
        res = fn(list(steps.values()))
        for lab, k in steps.items():
            r = res[k]
            rows.append((name, lab, round(r["flicker_tl"], 2), round(r["flicker_box"], 2), round(r["noise"], 2)))
            print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
