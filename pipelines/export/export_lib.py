"""Shared exporter for the Rust viewer (app/): writes app/data/<name>/ with the raw field (time-major steps x valid cells, f32 / f16 / offset-scaled
int16), a manifest. The viewer computes pyramids itself.
Each dataset script only describes its data (format in app/README.md).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path("app/data")


def write_manifest(out, name, *, t0, step_hours, regions, events, ladders, **fields):
    """manifest.json from the dataset-specific `fields` plus time, regions (name -> bounds), events [(date, label)] and ladder presets [(name, strides)]."""
    m = {**fields, "start": str(np.datetime_as_string(t0, "s")), "step_hours": step_hours, "ladders": [[k, list(v)] for k, v in ladders],
         "regions": [{"name": r, "bounds": list(b)} for r, b in regions.items()],
         "events": [{"step": int((np.datetime64(d, "h") - t0) / np.timedelta64(step_hours, "h")), "label": lab} for d, lab in events]}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print(f"{name}: {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f} MB")


def export(name, *, dataset, resolution, unit, start, step_hours, extent, aspect, graticule, mask, read, strides, events=(), regions=None,
           weighting="cos_lat", chunk=4000, raw_dtype="f32", raw_range=None, ladders=()):
    """mask (H, W) bool valid cells; read(c0, c1) -> (T, c1 - c0) float32 for valid cells c0..c1 in row-major order; start ISO string;
    extent (lat0, lat1, lon0, lon1) of the cell edges, south-west first, row 0 = south; regions {name: (lat0, lat1, lon0, lon1)} boxes of the viewer's region dropdown."""
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    regions = regions or {}
    ladders = ladders or [("default", strides)]
    H, W = mask.shape
    idx = np.flatnonzero(mask.ravel())
    n = len(idx)
    mask.astype(np.uint8).tofile(out / "mask.u8")
    lat0, lat1, lon0, lon1 = extent
    lat = lat0 + (idx // W + 0.5) * (lat1 - lat0) / H
    lon = lon0 + (idx % W + 0.5) * (lon1 - lon0) / W
    w = np.cos(np.deg2rad(lat)) if weighting == "cos_lat" else np.ones(n)
    t0 = np.datetime64(start, "h")
    T = len(read(0, 1))

    lo, hi = raw_range or (0, 1)
    off, sc = (lo + hi) / 2, (hi - lo) / 65534
    dt = {"f32": np.float32, "f16": np.float16, "i16": np.int16}[raw_dtype]
    raw = np.memmap(out / "raw.bin", dt, "w+", shape=(T, n))
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = read(c0, c1)
        raw[:, c0:c1] = np.clip(np.round((x - off) / sc), -32767, 32767) if raw_dtype == "i16" else x
        print(f"{name}: cells {c1}/{n}", flush=True)
    raw.flush()

    write_manifest(out, name, t0=t0, step_hours=step_hours, regions=regions, events=events, dataset=dataset, resolution=resolution, unit=unit, n_steps=T, grid=[H, W], extent=list(extent),
                   aspect=aspect, graticule=list(graticule), weighting=weighting, n_valid=n, ladders=ladders, raw={"file": "raw.bin", "dtype": raw_dtype, "offset": off, "scale": sc})
