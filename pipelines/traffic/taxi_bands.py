"""Daily band sizes of the Manhattan taxi pickups on the 100 m grid (data/tlc/yellow_grid_hour.nc, hourly 2009-2010), for the evaluation.

Pyramid strides 4, 6, 7, 4 -> bands 1 h, 4 h, 1 day, 1 week. The size of a band is the L2 norm over cells; the hourly values of each day are averaged. The two missing hours
are the mean of their neighbours.

Usage: uv run pipelines/traffic/taxi_bands.py [out.npz]      Output: data/tlc/spectrogram_100m_bands.npz (key raw_100_m, shape (4, 730))
"""
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

from temporal_pyramids.pyramid import build

STRIDES = [4, 6, 7, 4]
DAYS = 730


def daily_bands(x):
    p = build(x, STRIDES)
    out = np.zeros((len(STRIDES), DAYS))
    for i, lap in enumerate(p.laplacian):
        a = np.linalg.norm(lap.reshape(len(lap), -1).astype(np.float64), axis=1)
        a = a[np.minimum(np.arange(DAYS * 24) // p.step_size(i), len(a) - 1)]
        out[i] = a.reshape(DAYS, 24).mean(1)
    return out


if __name__ == "__main__":
    x = xr.open_dataset("data/tlc/yellow_grid_hour.nc").pickups.values.astype(np.float32)
    for m in json.loads(Path("data/tlc/yellow_10m_meta.json").read_text())["missing_hours"]:
        x[m] = 0.5 * (x[m - 1] + x[m + 1])
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "data/tlc/spectrogram_100m_bands.npz", raw_100_m=daily_bands(x))
