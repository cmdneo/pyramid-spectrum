# /// script
# dependencies = ["xarray", "h5netcdf", "h5py", "numpy", "requests"]
# ///
"""NOAA OISST v2.1 daily sea surface temperature (AVHRR, 0.25 degree, 1981-now), anonymous on AWS Open Data.

Downloads one netCDF per day (about 1.6 MB), averages 4 x 4 blocks to 1 degree (a block is ocean if at least 8 of its 16 cells are), and writes one
float32 file per year to data/ocean/parts/, so an interrupted run resumes. Land and unobserved cells are NaN (the mask is the same every day).
Finally stacks the years into data/ocean/sst_daily_1deg.npy (T, lat 180, lon 360) and writes data/ocean/meta.json.

Usage: uv run pipelines/download/download_oisst.py [first_year] [last_year]      (default 2000 2023)
"""
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests
import xarray as xr

URL = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr/{ym}/oisst-avhrr-v02r01.{ymd}.nc"
OUT = Path("data/ocean")
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "temporal-pyramids-course-project"


def fetch(day):
    ymd = day.strftime("%Y%m%d")
    for attempt in range(5):
        try:
            r = SESSION.get(URL.format(ym=ymd[:6], ymd=ymd), timeout=60)
            r.raise_for_status()
            sst = xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf")["sst"].values[0, 0]       # (720, 1440), NaN on land
            ok = np.isfinite(sst)
            s = np.where(ok, sst, 0).reshape(180, 4, 360, 4).sum(axis=(1, 3))
            n = ok.reshape(180, 4, 360, 4).sum(axis=(1, 3))
            return np.where(n >= 8, s / np.maximum(n, 1), np.nan).astype(np.float32)
        except Exception as e:
            err = e
    raise RuntimeError(f"{ymd}: {err}")


def main(y0, y1):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "parts").mkdir(exist_ok=True)
    for y in range(y0, y1 + 1):
        part = OUT / "parts" / f"{y}.npy"
        if part.exists():
            continue
        days = [date(y, 1, 1) + timedelta(d) for d in range((date(y + 1, 1, 1) - date(y, 1, 1)).days)]
        with ThreadPoolExecutor(16) as ex:
            arr = np.stack(list(ex.map(fetch, days)))
        np.save(part, arr)
        print(y, arr.shape, f"ocean {np.isfinite(arr[0]).mean():.2f}", flush=True)
    x = np.concatenate([np.load(OUT / "parts" / f"{y}.npy") for y in range(y0, y1 + 1)])
    np.save(OUT / "sst_daily_1deg.npy", x)
    (OUT / "meta.json").write_text(json.dumps({"start": f"{y0}-01-01", "step": "1 day", "shape": list(x.shape), "lat0": -89.5, "lon0": 0.5,
                                                "source": "NOAA OISST v2.1 AVHRR, block-averaged 0.25 -> 1 degree"}))
    print("wrote", OUT / "sst_daily_1deg.npy", x.shape)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000, int(sys.argv[2]) if len(sys.argv) > 2 else 2023)
