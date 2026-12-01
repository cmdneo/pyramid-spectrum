"""NYC yellow taxi pickups per hour (2009-2010) at the full 10 m cells, from data/tlc/yellow_10m_sparse.parquet, as a sparse event store for the viewer
(the data are far too sparse for a dense array; the 29 GB pyramid caches hold only short windows and were not used). Output app/data/taxi:
events_hours.u64 (offset of each hour's events), events_cell.u32 (valid-cell index, sorted within an hour), events_count.f16, mask.u8 (cells with an event),
The two missing hours are the mean of their neighbours.

Usage: uv run python pipelines/export/export_taxi.py
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "traffic"))
from export_lib import ROOT, write_manifest  # noqa: E402
from taxi_calendar import CALENDAR  # noqa: E402
from pandas.tseries.holiday import USFederalHolidayCalendar  # noqa: E402

M = json.loads(Path("data/tlc/yellow_10m_meta.json").read_text())
H, W, T = M["nrow"], M["ncol"], M["n_hours"]
SRC = "data/tlc/yellow_10m_sparse.parquet"
STRIDES = [4, 6, 7, 4]
out = ROOT / "taxi"
out.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute("set memory_limit='2GB'")
con.execute("set threads=4")

if (out / "mask.u8").exists() and "--events" not in sys.argv:
    valid = np.flatnonzero(np.fromfile(out / "mask.u8", np.uint8))
else:
    valid = con.sql(f"select distinct row::BIGINT * {W} + col as g from '{SRC}' order by g").fetchnumpy()["g"]
    mask = np.zeros(H * W, np.uint8)
    mask[valid] = 1
    mask.tofile(out / "mask.u8")
n = len(valid)
print(f"{n:,} cells with at least one pickup", flush=True)


def events(a, b):
    q = con.sql(f"select hour, row::BIGINT * {W} + col as g, n from '{SRC}' where hour >= {a} and hour < {b} order by hour, g").fetchnumpy()
    return q["hour"], q["g"], q["n"].astype(np.float32)


missing = M["missing_hours"]
if "--events" in sys.argv or not (out / "events_hours.u64").exists():                # the conversion takes ~10 minutes; the reference below can be redone alone
    counts = np.zeros(T, np.int64)
    with open(out / "events_cell.u32", "wb") as fk, open(out / "events_count.f16", "wb") as fn:
        for a in range(0, T, 400):
            b = min(T, a + 400)
            h, g, c = events(a, b)
            for m in (m for m in missing if a <= m < b):                                   # fill a missing hour with the mean of its neighbours
                keep = h != m
                nh, ng, nc = events(m - 1, m + 2)
                sel = nh != m
                df = pd.DataFrame({"g": ng[sel], "c": nc[sel] * 0.5}).groupby("g").c.sum()
                h, g, c = np.concatenate([h[keep], np.full(len(df), m)]), np.concatenate([g[keep], df.index.values]), np.concatenate([c[keep], df.values.astype(np.float32)])
                o = np.lexsort((g, h)); h, g, c = h[o], g[o], c[o]
            np.searchsorted(valid, g).astype(np.uint32).tofile(fk)
            c.astype(np.float16).tofile(fn)
            counts[a:b] = np.bincount(h - a, minlength=b - a)
            print(f"events: hours {b}/{T}", flush=True)
    (np.concatenate([[0], np.cumsum(counts)]).astype(np.uint64)).tofile(out / "events_hours.u64")


REG = {"Manhattan": (40.700, 40.880, -74.020, -73.910), "Midtown 300 m": (40.7500, 40.7527, -73.9900, -73.9865), "Upper West 500 m": (40.7900, 40.7945, -73.9750, -73.9691)}   # boxes of the region dropdown
dlat, dlon = M["dlat"], M["dlon"]
EV = [("2009-11-26", "Thanksgiving"), ("2009-12-20", "Blizzard"), ("2009-12-25", "Christmas"), ("2010-02-10", "Snowstorm"), ("2010-02-26", "Snowstorm"), ("2010-07-04", "July 4"), ("2010-12-27", "Blizzard")]
# the holidays of the evaluation (US federal holidays plus Christmas Eve, New Year's Eve and Black Friday), each marked "H"; days that already carry a name keep it
_named = {d for d, _ in EV}
_hol = set(USFederalHolidayCalendar().holidays("2009-01-01", "2010-12-31")) | {pd.Timestamp(d) for d, v in CALENDAR.items() if v[0] in ("Christmas Eve", "New Year's Eve", "Black Friday")}
EV = sorted(EV + [(f"{d:%Y-%m-%d}", "H") for d in _hol if f"{d:%Y-%m-%d}" not in _named])

write_manifest(out, "taxi", t0=np.datetime64("2009-01-01", "h"), step_hours=1, regions=REG, events=EV, ladders=[("default", STRIDES), ("coarse", [24, 7, 4])],
               dataset="NYC yellow taxi pickups", resolution="10 m cells, sparse events", unit="pickups/h", n_steps=T, grid=[H, W],
               extent=[M["lat0"], M["lat0"] + H * dlat, M["lon0"], M["lon0"] + W * dlon], aspect=W * dlon * 84.3 / (H * dlat * 111.2), graticule=[0.05, 0.05],
               weighting="uniform", n_valid=n,
               sparse={"hours": "events_hours.u64", "cell": "events_cell.u32", "count": "events_count.f16"})
