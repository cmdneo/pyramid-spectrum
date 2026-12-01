#!/bin/sh
# Download NYC TLC yellow taxi trips for 2009-2010 (the only years with GPS pickup
# coordinates) plus the taxi-zone shapefile (used only for map outlines).
# Re-runnable: files already downloaded are skipped.
# Usage: sh pipelines/download/download_tlc.sh [out_dir]
OUT=${1:-data/tlc/raw}
BASE=https://d37ci6vzurychx.cloudfront.net
mkdir -p "$OUT"

{
  echo "$BASE/misc/taxi_zones.zip $OUT/taxi_zones.zip"
  for y in 2009 2010; do
    for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
      echo "$BASE/trip-data/yellow_tripdata_$y-$m.parquet $OUT/yellow_tripdata_$y-$m.parquet"
    done
  done
} | xargs -P 3 -n 2 sh -c '[ -s "$1" ] || { curl -fsSL --retry 8 --retry-delay 30 --retry-all-errors -o "$1.part" "$0" && mv "$1.part" "$1"; }'
