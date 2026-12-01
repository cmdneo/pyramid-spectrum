"""Citi Bike trip starts per hour on a 10 m grid (cells with at least one station), 2013-06 to 2022-12, for the Rust viewer. Output app/data/citibike.

Usage: uv run python pipelines/export/export_citibike.py      (needs data/citibike/station_hour.parquet and station_day.parquet)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_lib import export  # noqa: E402

BOX, CELL = (40.64, 40.84, -74.09, -73.86), 10
dlat, dlon = CELL / 111_200, CELL / 84_300
H, W = int(np.ceil((BOX[1] - BOX[0]) / dlat)), int(np.ceil((BOX[3] - BOX[2]) / dlon))
sd = pd.read_parquet("data/citibike/station_day.parquet").dropna(subset=["lat", "lon"])
sd = sd.astype({"lat": float, "lon": float})
loc = sd[(sd.lat > BOX[0]) & (sd.lat < BOX[1]) & (sd.lon > BOX[2]) & (sd.lon < BOX[3])].groupby("sid")[["lat", "lon"]].median()
cell = ((loc.lat - BOX[0]) / dlat).astype(int) * W + ((loc.lon - BOX[2]) / dlon).astype(int)
idx = np.unique(cell)
mask = np.zeros(H * W, bool)
mask[idx] = True
sh = pd.read_parquet("data/citibike/station_hour.parquet")
sh = sh[sh.sid.isin(loc.index)]
T0 = pd.Timestamp("2013-06-01")
T = int((pd.Timestamp("2023-01-01") - T0).total_seconds() // 3600)
h = ((sh.hour - T0).dt.total_seconds() // 3600).astype(int).values
col = np.searchsorted(idx, cell.loc[sh.sid].values)
ok = (h >= 0) & (h < T)
x = np.bincount(h[ok] * len(idx) + col[ok], weights=sh.trips.values[ok], minlength=T * len(idx)).astype(np.float32).reshape(T, len(idx))
EV = [("2015-01-27", "Blizzard Juno"), ("2016-01-23", "Blizzard Jonas"), ("2018-01-04", "Bomb cyclone"), ("2019-07-13", "Manhattan blackout"),
      ("2020-03-22", "NYC PAUSE"), ("2020-08-04", "Isaias"), ("2021-09-01", "Ida")]
REG = {"Midtown": (40.74, 40.77, -74.0, -73.97), "Downtown": (40.70, 40.74, -74.02, -73.98), "Brooklyn": (40.64, 40.72, -73.99, -73.90)}
export("citibike", dataset="Citi Bike trip starts", resolution="10 m cells", unit="trips/h", start="2013-06-01T00", step_hours=1,
       extent=(BOX[0], BOX[0] + H * dlat, BOX[2], BOX[2] + W * dlon), aspect=W * dlon * 84.3 / (H * dlat * 111.2), graticule=(0.05, 0.05), mask=mask.reshape(H, W),
       read=lambda a, b: x[:, a:b], strides=[4, 6, 7, 4], events=EV, regions=REG,
       weighting="uniform", raw_dtype="f16", chunk=400, ladders=[("default", [4, 6, 7, 4]), ("coarse", [24, 7, 4])])
