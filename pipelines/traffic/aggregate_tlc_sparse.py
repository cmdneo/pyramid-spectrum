"""Bin raw TLC yellow taxi GPS pickups (2009-2010) onto a CELL_M (10 m) grid, hourly, stored sparsely.

No spatial cutoff: every non-empty (hour, cell) is kept. Dense frames/arrays are built on
demand from this table.

Output (data/tlc/):
  yellow_<CELL_M>m_sparse.parquet columns hour (int32 index from START), row, col (int16), n (int32);
                             sorted by (hour, row, col) so a time window is a contiguous slice
  yellow_<CELL_M>m_meta.json       grid geometry, time axis, and hours that don't exist (DST)
Usage: uv run pipelines/traffic/aggregate_tlc_sparse.py
"""

import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

RAW = Path("data/tlc/raw")
TMP = Path("data/tmp")
START, END = "2009-01-01", "2011-01-01"  # files contain stray out-of-range timestamps

CELL_M = 10  # cell edge in metres
OUT = Path(f"data/tlc/yellow_{CELL_M}m_sparse.parquet")
META = Path(f"data/tlc/yellow_{CELL_M}m_meta.json")

# NYC bounding box; cells are CELL_M metres (1 deg lat = 111.2 km, 1 deg lon = 84.3 km at 40.7N)
LON0, LON1, LAT0, LAT1 = -74.27, -73.68, 40.49, 40.92
DLAT, DLON = CELL_M / 111_200, CELL_M / 84_300
NROW, NCOL = int(np.ceil((LAT1 - LAT0) / DLAT)), int(np.ceil((LON1 - LON0) / DLON))

# Column names differ between the 2009 and 2010 files
SOURCES = [
    ("2009", "Trip_Pickup_DateTime", "Start_Lon", "Start_Lat"),
    ("2010", "pickup_datetime", "pickup_longitude", "pickup_latitude"),
]
select = " UNION ALL ".join(
    f"""SELECT CAST(date_diff('hour', TIMESTAMP '{START}', date_trunc('hour', CAST({t} AS TIMESTAMP))) AS INTEGER) AS hour,
               CAST(floor(({lat} - ({LAT0})) / {DLAT}) AS INTEGER) AS row,
               CAST(floor(({lon} - ({LON0})) / {DLON}) AS INTEGER) AS col
        FROM read_parquet('{RAW}/yellow_tripdata_{y}-*.parquet', union_by_name = true)
        WHERE CAST({t} AS TIMESTAMP) >= '{START}' AND CAST({t} AS TIMESTAMP) < '{END}'
          AND {lon} BETWEEN {LON0} AND {LON1} AND {lat} BETWEEN {LAT0} AND {LAT1}"""
    for y, t, lon, lat in SOURCES
)

TMP.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.sql(f"SET temp_directory = '{TMP}'; SET memory_limit = '8GB'")
con.sql(f"""
    COPY (
        SELECT CAST(hour AS INTEGER) AS hour, CAST(row AS SMALLINT) AS row,
               CAST(col AS SMALLINT) AS col, CAST(count(*) AS INTEGER) AS n
        FROM ({select})
        WHERE row BETWEEN 0 AND {NROW - 1} AND col BETWEEN 0 AND {NCOL - 1}
        GROUP BY ALL
        ORDER BY hour, row, col
    ) TO '{OUT}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
""")
shutil.rmtree(TMP, ignore_errors=True)

time = pd.date_range(START, END, freq="h", inclusive="left")
# Timestamps are naive local time: the spring-forward 02:00 hour doesn't exist
missing = np.flatnonzero(time.tz_localize("America/New_York", nonexistent="NaT", ambiguous=True).isna())
META.write_text(json.dumps({
    "source": "NYC TLC yellow taxi trip records 2009-2010 (GPS pickups)",
    "cell_m": CELL_M, "nrow": NROW, "ncol": NCOL, "dlat": DLAT, "dlon": DLON,
    "lat0": LAT0, "lon0": LON0, "lat1": LAT1, "lon1": LON1,
    "start": START, "end": END, "n_hours": len(time), "missing_hours": missing.tolist(),
}, indent=2))

n, trips, h0, h1 = con.sql(f"SELECT count(*), sum(n), min(hour), max(hour) FROM '{OUT}'").fetchone()
print(f"wrote {OUT}: {n:,} (hour, cell) records, {trips:,} trips, hours {h0}..{h1}, "
      f"grid {NROW}x{NCOL} = {NROW * NCOL:,} cells, {OUT.stat().st_size / 1e9:.2f} GB")
