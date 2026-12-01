"""ERA5 2 m temperature (global, 1.5 degree, 6-hourly, 2000-2022): band energies of the temporal pyramid.

Pyramid (pipelines/temporal_pyramids/pyramid.py), strides 4, 7, 4, 13 -> 6 h, 1 day, 1 week, 4 weeks, 52 weeks. Bands: 6 h (day/night), 1 day
(weather systems), 1 week, 4 weeks (seasons and anomalies), plus the yearly level. Band size = area-weighted L2 norm.

Usage: uv run pipelines/era5/era5_pyramid.py      (needs pipelines/download/download_era5.py first)
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_pyramids.tiling import tiled_pyramid
from temporal_pyramids.labels import timescale_labels

D = Path("data/era5")
T0 = datetime(2000, 1, 1)
STRIDES = [4, 7, 4, 13]
STEPS_H = [6, 24, 168, 672, 8736]
LABELS = timescale_labels(STRIDES, 6)[:-1]                       # one timescale per row (frame spacing of the level)


def band_rows(en, wsum, nd):
    """Global RMS (kelvin) of each band, one value per day, from the summed squared band energies `en`."""
    rows = []
    for i in range(4):
        r = np.sqrt(en[i] / wsum)
        per = max(24 // STEPS_H[i], 1)
        rows.append(np.array([r[int(d * 24 / STEPS_H[i]):int(d * 24 / STEPS_H[i]) + per].mean() if STEPS_H[i] < 24 else r[min(int(d * 24 / STEPS_H[i]), len(r) - 1)] for d in range(nd)]))
    return np.array(rows)


def main():
    """Band energies of the whole record (tiled; the pyramid acts along time only) -> data/era5/pyr/energy.npz."""
    meta = json.loads((D / "meta.json").read_text())
    lat, lon = np.array(meta["lat"]), np.array(meta["lon"])
    x = np.load(D / "t2m_6h.npy", mmap_mode="r")
    wts = np.tile(np.cos(np.radians(lat))[None, :], (len(lon), 1)).astype(np.float32)        # array axes are (time, lon, lat)
    en = tiled_pyramid(x, STRIDES, save=[], outdir=D / "pyr", tile_rows=10, procs=4, weights=wts)
    np.savez(D / "pyr" / "energy.npz", *en)


if __name__ == "__main__":
    main()
