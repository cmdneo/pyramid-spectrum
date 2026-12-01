"""Bin raw TLC yellow taxi GPS pickups (2009-2010) into hourly counts on a lat/lon grid.

Output: data/tlc/yellow_grid_hour.nc with variable `pickups` (time, cell). Only cells that
see at least MIN_TRIPS pickups overall are kept; `row`/`col`/`lat`/`lon` locate each cell.
Usage: uv run pipelines/traffic/aggregate_tlc.py
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import xarray as xr

RAW = Path("data/tlc/raw")
OUT = Path("data/tlc/yellow_grid_hour.nc")
START, END = "2009-01-01", "2011-01-01"  # files contain stray out-of-range timestamps

# NYC bounding box and square-ish cells (1 deg lat = 111.2 km, 1 deg lon = 84.3 km at 40.7N)
CELL_M = 100
LON0, LON1, LAT0, LAT1 = -74.27, -73.68, 40.49, 40.92
DLAT, DLON = CELL_M / 111_200, CELL_M / 84_300
NROW, NCOL = int(np.ceil((LAT1 - LAT0) / DLAT)), int(np.ceil((LON1 - LON0) / DLON))
MIN_TRIPS = 300

# Column names differ between the 2009 and 2010 files
SOURCES = [
    ("2009", "Trip_Pickup_DateTime", "Start_Lon", "Start_Lat"),
    ("2010", "pickup_datetime", "pickup_longitude", "pickup_latitude"),
]
select = " UNION ALL ".join(
    f"""SELECT date_trunc('hour', CAST({t} AS TIMESTAMP)) AS hour,
               CAST(floor(({lat} - {LAT0}) / {DLAT}) AS INTEGER) AS row,
               CAST(floor(({lon} - {LON0}) / {DLON}) AS INTEGER) AS col
        FROM read_parquet('{RAW}/yellow_tripdata_{y}-*.parquet', union_by_name = true)
        WHERE CAST({t} AS TIMESTAMP) >= '{START}' AND CAST({t} AS TIMESTAMP) < '{END}'
          AND {lon} BETWEEN {LON0} AND {LON1} AND {lat} BETWEEN {LAT0} AND {LAT1}"""
    for y, t, lon, lat in SOURCES
)
counts = duckdb.sql(f"""
    SELECT hour, row, col, count(*) AS n FROM ({select})
    WHERE row BETWEEN 0 AND {NROW - 1} AND col BETWEEN 0 AND {NCOL - 1}
    GROUP BY ALL
""").df()
print(f"{len(counts):,} (hour, cell) records, {int(counts['n'].sum()):,} trips, grid {NROW}x{NCOL}")

counts["cell"] = counts["row"] * NCOL + counts["col"]
totals = counts.groupby("cell")["n"].sum()
cells = totals.index[totals >= MIN_TRIPS].to_numpy()
counts = counts[counts["cell"].isin(cells)]

time = pd.date_range(START, END, freq="h", inclusive="left")
grid = np.zeros((len(time), len(cells)), dtype=np.float32)
grid[time.get_indexer(counts["hour"]), np.searchsorted(cells, counts["cell"])] = counts["n"]

# Timestamps are naive local time: the spring-forward 02:00 hour doesn't exist
nonexistent = time.tz_localize("America/New_York", nonexistent="NaT", ambiguous=True).isna()
grid[nonexistent] = np.nan

row, col = cells // NCOL, cells % NCOL
ds = xr.Dataset(
    {"pickups": (("time", "cell"), grid)},
    coords={
        "time": time,
        "cell": cells,
        "row": ("cell", row),
        "col": ("cell", col),
        "lat": ("cell", LAT0 + (row + 0.5) * DLAT),
        "lon": ("cell", LON0 + (col + 0.5) * DLON),
    },
    attrs={
        "source": "NYC TLC yellow taxi trip records 2009-2010 (GPS pickups)",
        "units": "pickups per hour",
        "grid": f"{NROW}x{NCOL} cells, {DLAT:.6f} deg lat x {DLON:.6f} deg lon (~{CELL_M} m)",
        "cell_m": CELL_M,
        "origin_lat_lon": f"{LAT0},{LON0}",
    },
)
ds.to_netcdf(OUT, encoding={"pickups": {"zlib": True, "complevel": 4}})
print(f"wrote {OUT}: {grid.shape} ({len(cells)} of {NROW * NCOL} cells kept)")
