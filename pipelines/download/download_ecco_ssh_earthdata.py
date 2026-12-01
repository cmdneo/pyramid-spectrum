# /// script
# dependencies = ["earthaccess", "xarray", "h5netcdf", "h5py", "numpy", "requests"]
# ///
"""ECCO V4r4 daily sea surface height (0.5 degree, 1992-2017) from NASA PO.DAAC (Earthdata Cloud).

Needs a free NASA Earthdata Login: put it in ~/.netrc (machine urs.earthdata.nasa.gov login <user> password <password>, chmod 600). One year at a time: the
year's files are downloaded to a temporary folder, regridded to the 1 degree OISST grid (output: data/ocean/ecco_ssh/parts/<year>.npy, years already
there are skipped), the raw files are deleted, and at the end all years are stacked into data/ocean/ecco_ssh_daily_1deg.npy.

Usage: uv run pipelines/download/download_ecco_ssh_earthdata.py [first_year] [last_year] [threads]      (default 1992 2017 8)
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import earthaccess
import numpy as np
import xarray as xr

import json

OUT = Path("data/ocean/ecco_ssh")
SHORT = "ECCO_L4_SSH_05DEG_DAILY_V4R4B"


def regrid(a):
    """(360, 720) SSH, lon -179.75..179.75, land = 0 or NaN -> (180, 360) float32 on the OISST grid (lon 0.5..359.5): 2 x 2 block mean, ocean if at least 2 of 4 cells are."""
    a = np.roll(a, 360, axis=1)
    ok = (np.isfinite(a) & (a != 0)).reshape(180, 2, 360, 2)
    s = np.where(ok, a.reshape(180, 2, 360, 2), 0).sum(axis=(1, 3))
    n = ok.sum(axis=(1, 3))
    return np.where(n >= 2, s / np.maximum(n, 1), np.nan).astype(np.float32)


def stack(y0, y1):
    """Stack the yearly parts into data/ocean/ecco_ssh_daily_1deg.npy (written through a memory map) and its meta file."""
    n = sum(len(np.load(OUT / "parts" / f"{y}.npy", mmap_mode="r")) for y in range(y0, y1 + 1))
    x = np.lib.format.open_memmap(OUT.parent / "ecco_ssh_daily_1deg.npy", "w+", np.float32, (n, 180, 360))
    i = 0
    for y in range(y0, y1 + 1):
        a = np.load(OUT / "parts" / f"{y}.npy")
        x[i:i + len(a)] = a
        i += len(a)
    x.flush()
    (OUT.parent / "ecco_ssh_meta.json").write_text(json.dumps({"start": f"{y0}-01-01", "step": "1 day", "shape": [n, 180, 360], "lat0": -89.5, "lon0": 0.5,
                                                              "source": "ECCO V4r4 SSH daily 0.5 degree (PO.DAAC), 2x2 block mean to 1 degree"}))


def main(y0, y1, threads):
    earthaccess.login(strategy="netrc")
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    for y in range(y0, y1 + 1):
        part = OUT / "parts" / f"{y}.npy"
        if part.exists():
            continue
        t = time.time()
        hits = earthaccess.search_data(short_name=SHORT, temporal=(f"{y}-01-01T12:00:00", f"{y}-12-31T12:00:00"))   # each daily file spans 00:00-24:00; noon avoids the neighbouring year's boundary files
        days = 366 if y % 4 == 0 else 365
        assert len(hits) == days, f"{y}: found {len(hits)} files, expected {days}"
        tmp = Path(tempfile.mkdtemp(prefix=f"ecco_{y}_"))
        files = sorted(earthaccess.download(hits, str(tmp), threads=threads))
        arr = np.stack([regrid(xr.open_dataset(f)["SSH"].values[0]) for f in files])
        np.save(part, arr)
        shutil.rmtree(tmp)
        print(f"{y} {arr.shape} ocean {np.isfinite(arr[0]).mean():.2f} {(time.time() - t) / 60:.1f} min", flush=True)
    stack(y0, y1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 1992, int(a[1]) if len(a) > 1 else 2017, int(a[2]) if len(a) > 2 else 8)
