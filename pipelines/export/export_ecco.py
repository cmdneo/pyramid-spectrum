"""ECCO V4r4 sea surface height (daily, 1 degree, land masked) for the Rust viewer, from the yearly files downloaded so far (data/ocean/ecco_ssh/parts, first year to the last
consecutive year; run again after the download has finished to extend it). Output app/data/ecco.

Usage: uv run python pipelines/export/export_ecco.py
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocean"))
from export_lib import export  # noqa: E402
from ocean_common import REGIONS, STRIDES  # noqa: E402

PARTS = Path("data/ocean/ecco_ssh/parts")
ys = sorted(int(p.stem) for p in PARTS.glob("*.npy"))
years = [y for i, y in enumerate(ys) if y == ys[0] + i]                      # consecutive years from the first one
parts = [np.load(PARTS / f"{y}.npy", mmap_mode="r") for y in years]
mask = np.isfinite(np.asarray(parts[0][0]))
idx = np.flatnonzero(mask.ravel())
lo, hi = min(float(np.nanmin(p)) for p in parts), max(float(np.nanmax(p)) for p in parts)
last = datetime(years[-1], 12, 31)
EV = [("1997-12-01", "1997-98 El Nino"), ("1998-12-01", "1998-99 La Nina"), ("2002-12-01", "2002-03 El Nino"), ("2007-12-01", "2007-08 La Nina"),
      ("2009-12-15", "2009-10 El Nino"), ("2010-12-01", "2010-11 La Nina"), ("2015-12-15", "2015-16 El Nino")]
print(f"years {years[0]}-{years[-1]}, {len(idx)} ocean cells, range {lo:.2f} to {hi:.2f} m", flush=True)
export("ecco", dataset="ECCO V4r4 sea surface height", resolution="1 degree grid, land masked", unit="m", start=f"{years[0]}-01-01T00", step_hours=24,
       extent=(-90, 90, 0, 360), aspect=2.0, graticule=(30, 60), mask=mask,
       read=lambda a, b: np.concatenate([np.asarray(p.reshape(len(p), -1)[:, idx[a:b]], np.float32) for p in parts]),
       strides=STRIDES, events=[e for e in EV if datetime.fromisoformat(e[0]) <= last], regions=REGIONS, raw_dtype="i16", raw_range=(np.floor(lo), np.ceil(hi)),
       ladders=[("default", [7, 13, 4, 4]), ("coarse", [7, 4, 13])])
