"""NOAA OISST sea surface temperature (daily, 1 degree, land masked) for the Rust viewer: raw field. Output app/data/oisst.

Usage: uv run python pipelines/export/export_oisst.py      (needs data/ocean/sst_daily_1deg.npy)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocean"))
from export_lib import export  # noqa: E402
from ocean_common import EVENTS, REGIONS, STRIDES  # noqa: E402

meta = json.loads(Path("data/ocean/meta.json").read_text())
sst = np.load("data/ocean/sst_daily_1deg.npy", mmap_mode="r")
flat = sst.reshape(len(sst), -1)
mask = np.isfinite(np.asarray(sst[0]))
idx = np.flatnonzero(mask.ravel())
export("oisst", dataset="NOAA OISST v2.1 sea surface temperature", resolution="1 degree grid, land masked", unit="C", start=meta["start"], step_hours=24,
       extent=(-90, 90, 0, 360), aspect=2.0, graticule=(30, 60), mask=mask, read=lambda a, b: np.asarray(flat[:, idx[a:b]], np.float32),
       strides=STRIDES, events=EVENTS, regions=REGIONS, raw_dtype="i16", raw_range=(-5, 40), ladders=[("default", [7, 13, 4, 4]), ("coarse", [7, 4, 13])])
