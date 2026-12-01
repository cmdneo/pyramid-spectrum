# Every timescale at once: temporal pyramids and spectrograms beyond video

Temporal Laplacian pyramids, following Swift, Ayers, Pallanck and Wehrwein, [*Visualizing the Passage of Time with Video Temporal Pyramids*](https://arxiv.org/abs/2208.11885) (IEEE TVCG 2022), applied to time-varying data that is not video:
NYC taxi pickups, ERA5 weather, OISST and ECCO ocean fields. An interactive viewer (`app/`) shows the spectrogram linked to a map.

## The viewer

![The viewer on the taxi data: spectrogram (level mean view) above, map of the 4 h band below](app/screenshot.png)

A spectrogram (one row per timescale, here the 1 h, 4 h, 1 day and 1 week bands of the taxi data, Jan to Apr 2010) linked to a map of the selected band at the selected time. The two markers are snowstorms, `H` is a public holiday. Click or drag the spectrogram to move in time and timescale, drag on the map to pick a region, and switch the spectrogram between raw size, size relative to the median, signed mean and level mean.

    cargo run --release --manifest-path app/Cargo.toml -- app/data/taxi

The only argument is a dataset folder written by `pipelines/export/` (see Run order below). Controls, data format and tests are in [`app/README.md`](app/README.md). A **web build** is not supported yet: the steps and what blocks them are in the [Web build section of `app/README.md`](app/README.md#web-build-not-working-yet).

## Setup

```
uv sync                    # Python environment (uv.lock)
uv run pytest -q pipelines/tests     # pyramid tests
```

Everything is run from the project root. Downloads need network access and tens of GB of disk (the taxi data is the largest); they are written to `data/`, which is git-ignored. The viewer is built and run as described in [`app/README.md`](app/README.md).

## Datasets

| name | data | span | step | grid | script |
|---|---|---|---|---|---|
| taxi | NYC yellow taxi pickups (TLC) | 2009-2010 | 1 hour | 10 m cells, sparse events | `download_tlc.sh`, `aggregate_tlc_sparse.py` |
| era5 | ERA5 2 m temperature (WeatherBench2 copy) | 2000-2022 | 6 hours | 1.5 degree, global | `download_era5.py` |
| oisst | NOAA OISST v2.1 sea surface temperature | 2000-2023 | 1 day | 1 degree, land masked | `download_oisst.py` |
| ecco | ECCO V4r4 sea surface height (NASA PO.DAAC) | 1992-2017 | 1 day | 1 degree, land masked | `download_ecco_ssh_earthdata.py` (needs a free Earthdata login in `~/.netrc`) |
| citibike | Citi Bike trip starts | 2013-2022 | 1 hour | cells with a station | `export_citibike.py` (from `data/citibike/`) |

Each dataset keeps the licence of its provider.

## Layout

| Path | What |
|---|---|
| `app/` | the interactive viewer (Rust, see `app/README.md`); reads `app/data/<name>/` |
| `pipelines/download/` | all downloaders: `download_tlc.sh`, `download_era5.py`, `download_oisst.py`, `download_ecco_ssh_earthdata.py` |
| `pipelines/traffic/`, `era5/`, `ocean/` | per-source preparation: taxi aggregation and daily bands, ERA5 band energies, ocean regions, events and climatology (`ocean_common.py`) |
| `pipelines/export/` | writes the viewer's data folders (`export_<name>.py`) |
| `pipelines/evaluation/` | the event evaluation (`events_found.py`, El Nino signed mean, timelapse baseline); `bands.py` builds the daily band series |
| `pipelines/temporal_pyramids/` | the Python library: `pyramid.py` (the method), `routine.py` (edge zones, climatology), `tiling.py` (arrays too big for memory), `labels.py` |
| `pipelines/tests/` | pyramid tests |

## Run order (from the project root, `uv run python ...`)

* **Taxi (TLC 2009-2010):** `pipelines/download/download_tlc.sh`, `pipelines/traffic/aggregate_tlc_sparse.py` (10 m, for the viewer), `aggregate_tlc.py` and `taxi_bands.py` (100 m, for the evaluation).
* **ERA5:** `pipelines/download/download_era5.py`, then `pipelines/era5/era5_pyramid.py`.
* **OISST and ECCO:** `pipelines/download/download_oisst.py`, `download_ecco_ssh_earthdata.py`.
* **Viewer data:** `pipelines/export/export_<oisst|ecco|era5|taxi|citibike>.py`.
* **Evaluation:** `pipelines/evaluation/events_found.py` and the other scripts there. They print their tables.

## Credits

Method: Swift, Ayers, Pallanck and Wehrwein, [*Visualizing the Passage of Time with Video Temporal Pyramids*](https://arxiv.org/abs/2208.11885) (IEEE TVCG 2022, arXiv:2208.11885). Data: NYC TLC, Copernicus ERA5 (via Google Cloud: WeatherBench2 and ARCO-ERA5), NOAA OISST, ECCO V4r4 (NASA PO.DAAC).

## Things worth knowing

* The 2009-2010 taxi records contain week-long glitch plateaus (about 0.47 times the normal level in Feb 1-7, Mar 1-7, Aug 2-4 and Oct 1-3 2010). They and public holidays also darken the 1 hour band, so a dip in that band does not identify a storm. Check the coverage of any source before reading structure into it.
