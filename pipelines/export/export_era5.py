"""ERA5 2 m temperature (6-hourly, 1.5 degree, 2000-2022) for the Rust viewer. Output app/data/era5.

Usage: uv run python pipelines/export/export_era5.py      (needs data/era5/t2m_6h.npy, shape (time, lon, lat))
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_lib import export  # noqa: E402

a = np.load("data/era5/t2m_6h.npy", mmap_mode="r")
NLON, NLAT = a.shape[1:]
CH = 6000


def read(c0, c1):
    la0, la1 = c0 // NLON, (c1 - 1) // NLON + 1
    blk = np.asarray(a[:, :, la0:la1], np.float32).transpose(0, 2, 1).reshape(len(a), -1)
    return blk[:, c0 - la0 * NLON:c1 - la0 * NLON]


EV = [("2010-07-29", "Russian heatwave"), ("2012-10-29", "Sandy"), ("2014-01-07", "Polar vortex"), ("2015-12-20", "El Nino"),
      ("2018-03-01", "Beast from the East"), ("2019-07-25", "Europe heatwave"), ("2021-02-15", "Texas freeze"), ("2021-06-28", "Heat dome")]
REG = {"Nino 3.4": (-5, 5, 190, 240), "Europe": (35, 70, 0, 40), "Contiguous US": (25, 50, 235, 295), "Arctic": (66, 91, 0, 360), "Tropics": (-23, 23, 0, 360)}
export("era5", dataset="ERA5 2 m temperature", resolution="1.5 degree grid", unit="K", start="2000-01-01T00", step_hours=6,
       extent=(-90.75, 90.75, -0.75, 359.25), aspect=360 / 181.5, graticule=(30, 60), mask=np.ones((NLAT, NLON), bool), read=read, strides=[4, 7, 4, 13],
       events=EV, regions=REG, chunk=CH, raw_dtype="i16", raw_range=(170, 340), ladders=[("default", [4, 7, 4, 13]), ("coarse", [4, 28, 13])])
