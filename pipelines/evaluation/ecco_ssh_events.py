"""ECCO V4r4 sea surface height (daily, 1 degree, the years downloaded so far): do ENSO events show at the expected timescale, and does the signed band mean tell El Nino from La Nina?

Pyramid (strides 7, 13, 4, 4) on the raw sea surface height (no climatology removed, as in the viewer) of a 2-degree subsample. For the Nino 3.4 box:
  AUC of the band's size (cos-latitude weighted RMS) and of |signed area mean| on El Nino and on La Nina windows (15 Nov - 31 Jan of ONI peak years, from the published index, not recomputed)
  against all other days, one band period trimmed from each end; and the signed band mean during El Nino against La Nina windows (sea level in the east Pacific rises in El Nino).
Memory: about 0.7 GB.

Usage: uv run pipelines/evaluation/ecco_ssh_events.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocean"))
from evalutil import auc, keep_mask, logger  # noqa: E402
from ocean_common import LABELS, STRIDES, region_masks  # noqa: E402
from temporal_pyramids.pyramid import build  # noqa: E402
from temporal_pyramids.routine import edge_zones  # noqa: E402

PARTS = Path("data/ocean/ecco_ssh/parts")
EL_NINO, LA_NINA = (1997, 2002, 2004, 2006, 2009, 2015), (1998, 1999, 2007, 2010)          # ONI peak years (December)


def downloaded_years():
    """First year to the last consecutive year that has a finished part file."""
    ys = sorted(int(p.stem) for p in PARTS.glob("*.npy"))
    return [y for i, y in enumerate(ys) if y == ys[0] + i]


def main():
    log, out = logger()
    years = downloaded_years()
    sub = np.zeros((180, 360), bool)
    sub[::2, ::2] = True
    first = np.load(PARTS / f"{years[0]}.npy", mmap_mode="r")[0]
    ocean = np.isfinite(first) & sub
    x = np.concatenate([np.load(PARTS / f"{y}.npy", mmap_mode="r")[:, ocean] for y in years]).astype(np.float32)
    T = len(x)
    t0 = datetime(years[0], 1, 1)
    dates = [t0 + timedelta(days=i) for i in range(T)]
    lat, lon = np.arange(180) - 89.5, np.arange(360) + 0.5
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], ocean.shape)[ocean].astype(np.float64)
    nino = region_masks(lat, lon, ocean)["Nino 3.4"][0]  # mask over the ocean cells
    pyr = build(x, STRIDES)
    zw = edge_zones(STRIDES)
    log(f"{T} days ({years[0]}-{years[-1]}), {ocean.sum()} ocean cells (2-degree subsample), Nino 3.4: {nino.sum()} cells, bands {LABELS}\n")
    pos = {}
    for name, ys in (("El Nino", EL_NINO), ("La Nina", LA_NINA)):
        p = np.zeros(T, bool)
        for y in ys:
            a, b = datetime(y, 11, 15), datetime(y + 1, 1, 31)
            if b <= dates[-1]:
                p |= np.array([a <= d <= b for d in dates])
        pos[name] = p
        log(f"{name} windows: {p.sum()} days")
    size = pyr.rms_activity(w, nino)
    ww = w[nino]
    log("\n## AUC of the daily band (1.0 = every event day above every other day; 0.5 = chance; below 0.5 = event days are quieter / lower)")
    log(f"  {'event, measure':28s} " + " ".join(f"{l:>9s}" for l in LABELS))
    means = []
    for b in range(len(STRIDES)):
        m = (pyr.laplacian[b][:, nino] * ww).sum(axis=1) / ww.sum()
        means.append(m[np.minimum(np.arange(T) // pyr.step_size(b), len(m) - 1)])
    keep = [keep_mask(T, zw[b]) for b in range(len(STRIDES))]
    for name, p in pos.items():
        for label, rows in (("band size", size), ("|signed mean|", [np.abs(m) for m in means]), ("signed mean", means)):
            log(f"  {name + ', ' + label:28s} " + " ".join(f"{auc(rows[b][keep[b]], p[keep[b]]):9.2f}" for b in range(len(STRIDES))))
    log("\n## Signed mean of the band over Nino 3.4 (m): average during El Nino windows, La Nina windows, and all other days")
    log(f"  {'':28s} " + " ".join(f"{l:>9s}" for l in LABELS))
    for name, sel in (("El Nino windows", pos["El Nino"]), ("La Nina windows", pos["La Nina"]), ("other days", ~(pos["El Nino"] | pos["La Nina"]))):
        log(f"  {name:28s} " + " ".join(f"{means[b][keep[b] & sel].mean():+9.3f}" for b in range(len(STRIDES))))


if __name__ == "__main__":
    main()
