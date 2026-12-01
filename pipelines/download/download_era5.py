"""ERA5 2 m temperature, global, 6-hourly, 1.5 degree (WeatherBench2 copy on Google Cloud, anonymous access), 2000-2022.

Output: data/era5/t2m_6h.npy (float32, shape (T, 121, 240), kelvin), data/era5/meta.json (time axis, lat, lon).
Usage: uv run pipelines/download/download_era5.py
"""
import json
from pathlib import Path

import numpy as np
import xarray as xr

OUT = Path("data/era5"); OUT.mkdir(parents=True, exist_ok=True)
ds = xr.open_zarr("gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
                  chunks=None, storage_options={"token": "anon"})
v = ds["2m_temperature"].sel(time=slice("2000-01-01", "2022-12-31T18"))
T = v.sizes["time"]
mm = np.lib.format.open_memmap(OUT / "t2m_6h.npy", mode="w+", dtype=np.float32, shape=(T,) + v.shape[1:])
step = 8 * 90                                                        # about 90 zarr chunks at a time
for a in range(0, T, step):
    mm[a:a + step] = v.isel(time=slice(a, a + step)).values.astype(np.float32)
    mm.flush(); print(f"{min(a + step, T)}/{T}", flush=True)
json.dump({"time0": str(v.time.values[0]), "steps": T, "step_hours": 6, "lat": v.latitude.values.tolist(), "lon": v.longitude.values.tolist()},
          open(OUT / "meta.json", "w"))
print("done", mm.shape, float(np.nanmin(mm[::50])), float(np.nanmax(mm[::50])))
