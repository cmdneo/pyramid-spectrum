"""Area-wise event detection: split the ocean into lat/lon tiles, take each tile's band size per timescale (pyramid on the SST anomaly, land-aware cos-lat RMS over the
tile's ocean cells), flag unusual stretches against the tile's own history, and compare with detecting on the whole ocean only.

Per tile and band: s(t) = band size, z(t) = robust z of log s (median / MAD over the valid part of the record, the cone-of-influence zones at both ends are excluded),
alarm = a run of days with |z| > 3 (gaps shorter than the band's frame spacing are merged), scored by its peak |z|. For each band the K highest-scoring alarms over all tiles are kept.
Score variants: rms = log band size vs the tile's own median/MAD; rms_season = the same against the same time of year (day-of-year median, MAD of the residual);
mean_season = the signed area mean of the band (warm and cool both flagged) against the same time of year. Sea-ice cells (SST below -1 C at any time) are excluded in the masked runs.
A known event is HIT when a kept alarm overlaps its window (+-30 days) and its tile intersects the event box (for the whole-ocean baseline the box test is skipped, which favours it).
Known events (public record, dates and boxes from the literature as remembered, not computed from this data): ONI El Nino / La Nina peaks, the NE Pacific "Blob" 2014-16 and 2019-20,
Mediterranean marine heatwaves 2003, 2022, 2023, Ningaloo Nina 2010-11 (Western Australia), Tasman Sea 2015-16. Precision is a lower bound: unlisted alarms may be real events.
Memory: 2-degree subsample, about 2 GB peak.

Usage: uv run pipelines/evaluation/tile_events_ocean.py
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocean"))
from ocean_common import climatology  # noqa: E402
from temporal_pyramids.pyramid import build  # noqa: E402

D = Path("data/ocean")
STRIDES = [7, 13, 4, 4]
LABELS = ["1 day", "1 week", "13 weeks", "52 weeks"]
EDGE = [6, 90, 363, 1455]                                                        # cone-of-influence widths in days
OUT = []


def log(s=""):
    print(s, flush=True)
    OUT.append(s)


def ev(a, b):
    return (datetime.fromisoformat(a), datetime.fromisoformat(b))


NINO = (-5, 5, 190, 240)                                                         # (south, north, west, east), degrees east 0-360
EVENTS = [("El Nino 2002-03", NINO, ev("2002-11-15", "2003-01-31")), ("El Nino 2006-07", NINO, ev("2006-11-15", "2007-01-31")),
          ("El Nino 2009-10", NINO, ev("2009-11-15", "2010-01-31")), ("El Nino 2015-16", NINO, ev("2015-11-15", "2016-01-31")),
          ("El Nino 2023", NINO, ev("2023-11-15", "2023-12-31")), ("La Nina 2007-08", NINO, ev("2007-11-15", "2008-01-31")),
          ("La Nina 2010-11", NINO, ev("2010-11-15", "2011-01-31")), ("La Nina 2020-21", NINO, ev("2020-11-15", "2021-01-31")),
          ("La Nina 2021-22", NINO, ev("2021-11-15", "2022-01-31")), ("La Nina 2022-23", NINO, ev("2022-11-15", "2023-01-31")),
          ("Blob 2014-16", (40, 50, 210, 230), ev("2014-09-01", "2016-02-28")), ("Blob 2019-20", (40, 50, 210, 230), ev("2019-08-01", "2020-01-31")),
          ("Med 2003", (30, 46, 0, 36), ev("2003-06-01", "2003-08-31")), ("Med 2022", (30, 46, 0, 36), ev("2022-06-01", "2022-07-31")),
          ("Med 2023", (30, 46, 0, 36), ev("2023-07-01", "2023-08-31")), ("Ningaloo 2011", (-32, -22, 108, 116), ev("2010-12-15", "2011-03-31")),
          ("Tasman 2015-16", (-45, -30, 150, 175), ev("2015-11-01", "2016-03-31"))]


def tiles(size):
    return [(-90, 90, 0, 360)] if not size else [(a, a + size, b, b + size) for a in range(-90, 90, size) for b in range(0, 360, size)]


def zscore(v, doy, valid, seasonal):
    """Robust z of series v; seasonal=True compares with the same time of year (day-of-year median smoothed over 31 days, MAD of what is left)."""
    if seasonal:
        med = np.array([np.median(v[valid & (doy == d)]) if (valid & (doy == d)).any() else np.nan for d in range(1, 367)])
        med = np.where(np.isnan(med), np.nanmedian(med), med)
        sm = np.convolve(np.concatenate([med[-15:], med, med[:15]]), np.ones(31) / 31, "valid")
        base = sm[doy - 1]
    else:
        base = np.median(v[valid])
    r = v - base
    mad = np.median(np.abs(r[valid] - np.median(r[valid]))) * 1.4826
    return r / max(mad, 1e-6)


def alarms(z, valid, gap, thr=3.0):
    """Runs of |z| > thr inside the valid mask, gaps up to `gap` days merged; returns [start, end, peak |z|]."""
    runs = []
    for i in np.where((np.abs(z) > thr) & valid)[0]:
        if runs and i - runs[-1][1] <= gap:
            runs[-1][1] = i
            runs[-1][2] = max(runs[-1][2], abs(z[i]))
        else:
            runs.append([i, i, abs(z[i])])
    return runs


def intersects(t, box):
    return not (t[1] <= box[0] or t[0] >= box[1] or t[3] <= box[2] or t[2] >= box[3])


def main():
    meta = json.loads((D / "meta.json").read_text())
    sst = np.load(D / "sst_daily_1deg.npy", mmap_mode="r")
    T = sst.shape[0]
    t0 = datetime.fromisoformat(meta["start"])
    dates = [t0 + timedelta(days=i) for i in range(T)]
    doy = np.array([d.timetuple().tm_yday for d in dates])
    lat, lon = np.arange(180) - 89.5, np.arange(360) + 0.5
    sub = np.zeros((180, 360), bool)
    sub[::2, ::2] = True
    ocean = np.isfinite(np.asarray(sst[0])) & sub
    x = np.concatenate([np.asarray(sst[i:i + 500])[:, ocean] for i in range(0, T, 500)]).astype(np.float32)   # chunked read
    ice = x.min(axis=0) < -1.0
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], ocean.shape)[ocean].astype(np.float64)
    LAT = np.broadcast_to(lat[:, None], ocean.shape)[ocean]
    LON = np.broadcast_to(lon[None, :], ocean.shape)[ocean]
    anom = x - climatology(x, dates)
    del x
    pyr = build(anom, STRIDES)
    log(f"{T} days, {ocean.sum()} ocean cells (2-degree subsample), {ice.sum()} sea-ice cells, bands {LABELS}\n")
    ev_days = [(n, b, (w0 - t0).days, (w1 - t0).days) for n, b, (w0, w1) in EVENTS]
    steps = [int(np.prod(STRIDES[:i])) for i in range(4)]
    rng = np.random.default_rng(0)

    def series(t, masked):
        """(rms (4,T), mean (4,T)) of the bands over the tile's ocean cells (cos-lat weighted)."""
        cells = (LAT >= t[0]) & (LAT < t[1]) & (LON >= t[2]) & (LON < t[3]) & (~ice if masked else True)
        if cells.sum() < 5:
            return None
        ww = w[cells]
        rms = pyr.rms_activity(w, cells)
        mean = np.stack([np.repeat(((b[:, cells] * ww).sum(axis=1) / ww.sum()), steps[i])[:T] for i, b in enumerate(pyr.laplacian)])
        return rms, mean

    log("## Hit rate: known events (17) with a kept alarm overlapping the window +-30 d and the event box (whole ocean: box test skipped, favours it); K = 100 alarms per band")
    log(f"  {'variant':30s} {'tiles':>7s} " + " ".join(f"{l:>9s}" for l in LABELS) + "   any band | chance (random alarms, same durations)")
    best = None
    for masked in (False, True):
        for size in (0, 30, 20, 10):
            tl = tiles(size)
            ser = [(t, series(t, masked)) for t in tl]
            ser = [(t, r) for t, r in ser if r is not None]
            for variant in ("rms", "rms_season", "mean_season"):
                res = {}
                for bi in range(4):
                    valid = np.zeros(T, bool)
                    valid[EDGE[bi]:T - EDGE[bi]] = True
                    cand = []
                    for t, (rms, mean) in ser:
                        v = np.log(rms[bi] + 1e-9) if variant.startswith("rms") else mean[bi]
                        z = zscore(v, doy, valid, seasonal=variant.endswith("season"))
                        for a, b, pk in alarms(z, valid, gap=steps[bi]):
                            cand.append((pk, a, b, t))
                    cand.sort(key=lambda c: -c[0])
                    res[bi] = cand[:100]
                per_band, hit_any = [], np.zeros(len(ev_days), bool)
                for bi in range(4):
                    h = np.zeros(len(ev_days), bool)
                    for pk, a, b, t in res[bi]:
                        for i, (n, box, d0, d1) in enumerate(ev_days):
                            if a <= d1 + 30 and b >= d0 - 30 and (size == 0 or intersects(t, box)):
                                h[i] = True
                    per_band.append(int(h.sum()))
                    hit_any |= h
                ch = []
                for _ in range(100):
                    h = np.zeros(len(ev_days), bool)
                    for bi in range(4):
                        for pk, a, b, t in res[bi]:
                            r = int(rng.integers(EDGE[bi], T - EDGE[bi] - (b - a)))
                            tt = tl[int(rng.integers(len(tl)))]
                            for i, (n, box, d0, d1) in enumerate(ev_days):
                                if r <= d1 + 30 and r + (b - a) >= d0 - 30 and (size == 0 or intersects(tt, box)):
                                    h[i] = True
                    ch.append(h.sum())
                name = ("ice-masked " if masked else "") + variant
                log(f"  {name:30s} {'ocean' if size == 0 else str(size) + ' deg':>7s} " + " ".join(f"{p:5d}/17 " for p in per_band) + f"   {hit_any.sum():2d}/17 | {np.mean(ch):.1f}")
                if masked and size == 20 and variant == "mean_season":
                    best = (res, hit_any)
    res, hit_any = best
    log("\n## Per-event detail, ice-masked mean_season, 20 degree tiles, K=100 per band (band: peak |z|, tile south..north, west..east)")
    for n, box, d0, d1 in ev_days:
        parts = []
        for bi in range(4):
            b_ = max(((pk, t) for pk, a, b, t in res[bi] if a <= d1 + 30 and b >= d0 - 30 and intersects(t, box)), default=None, key=lambda c: c[0])
            if b_:
                parts.append(f"{LABELS[bi]}: |z|={b_[0]:.1f} ({b_[1][0]}..{b_[1][1]}N, {b_[1][2]}..{b_[1][3]}E)")
        log(f"  {n:16s} " + ("; ".join(parts) if parts else "not detected"))
    log("\n## Top 12 alarms overall, same variant, band 13 weeks (dates, tile, peak |z|, known event)")
    for pk, a, b, t in res[2][:12]:
        known = [n for n, box, d0, d1 in ev_days if a <= d1 + 30 and b >= d0 - 30 and intersects(t, box)]
        log(f"  {dates[a]:%Y-%m-%d}..{dates[b]:%Y-%m-%d}  {t[0]:4d}..{t[1]:4d}N {t[2]:3d}..{t[3]:3d}E  |z|={pk:5.1f}  {', '.join(known) or '-'}")


if __name__ == "__main__":
    main()
