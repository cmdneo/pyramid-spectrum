# Temporal pyramid viewer

![The viewer on the taxi data](screenshot.png)

Interactive spectrograms linked to a map, for gridded time series (Rust, eframe/egui with the wgpu backend). The exporters write only the raw field plus a
manifest; the viewer computes the temporal Laplacian pyramid itself, on demand: whole-domain rows once (cached on disk), the rows of each selected area on a
background thread (only that area's valid cells), and each map frame lazily from the raw steps inside that band's kernel reach (LRU cache, prefetch while playing).

## Datasets and export

Each command writes `app/data/<name>/` (needs the data under `data/`); all reuse `pipelines/export/export_lib.py`.

| name | data | grid, step | exporter | size |
|---|---|---|---|---|
| oisst | NOAA OISST sea surface temperature, 2000-2023 | 180 x 360 (1 deg), daily, land masked | `export_oisst.py` | 765 MB |
| ecco | ECCO V4r4 sea surface height, 1992 to the last year downloaded | 180 x 360 (1 deg), daily, land masked | `export_ecco.py` | 596 MB |
| era5 | ERA5 2 m temperature, 2000-2022 | 121 x 240 (1.5 deg), 6-hourly | `export_era5.py` | 1.95 GB |
| citibike | trip starts per hour, 2013-06..2022 | 10 m cells with a station, hourly | `export_citibike.py` | 313 MB |
| taxi | yellow taxi pickups per hour, 2009-2010 | 4782 x 4974 cells of 10 m, hourly, sparse events (2.7 M cells with a pickup) | `export_taxi.py` | 1.65 GB |

    uv run python pipelines/export/export_oisst.py

The same for era5, citibike and taxi (`export_<name>.py`).

Taxi stays at the full 10 m resolution as a **sparse event store** (`events_hours.u64` offsets, `events_cell.u32` valid-cell index, `events_count.f16`, 269 M events sorted by
hour and cell, manifest key `sparse`): a dense array would be 400 GB. The viewer never builds one beyond a tile: a map frame scatter-adds the events inside the band's kernel reach with the
cascade's effective weights (the pyramid is linear in time); area rows and the whole-domain rows build dense (steps x cells) blocks of at most 600 MB and stream them through the
pyramid. Citi Bike is re-gridded from its trip table.

## Run

    cargo run --release --manifest-path app/Cargo.toml -- app/data/oisst

The dataset folder (the one holding `manifest.json`) is the only argument and is required: relative to the current directory or absolute. From inside `app/` use `cargo run --release -- data/oisst`. In zsh, do not paste a `# comment` after a command unless `setopt interactive_comments` is on.

`--help` prints the usage; there are no other options.

## Controls

* Three toolbar rows. **Data**: dataset | resolution | sampling, spectrogram colours (raw size / size relative to the row's median / signed mean of the band / mean of the Gaussian level; every row is scaled to its own range, shown in a small colour strip at its right end), a progress
  bar while the whole-domain rows compute. **Map**: layer (band, or the Gaussian level of the selected row), colour map, curve, smooth.
  **Area, time, strides**: the region dropdown (the manifest's named boxes; shows "custom box" for a drawn one), selection size and Clear selection, Play and speed, and
  the stride ladder (presets first, then one box per level with the resulting spacing; changing it recomputes everything). The row wraps in narrow windows.
* **Selection**: one area at a time. Drag on the map to select a box or pick a named region (a new one replaces it); Clear selection, Esc or a double-click on the map returns to the whole
  domain. The spectrogram shows the selection (or the whole domain). Only valid cells (ocean, cells with data) enter the weights: the band size is the weighted RMS
  over the area's valid cells divided by their total weight (cos-latitude weights for geographic grids, uniform otherwise). The pyramid runs on the selected cells only.
* **Map zoom** (all datasets): wheel or pinch zooms around the cursor, right/middle drag pans, R resets. The texture is rendered at screen resolution; where a pixel
  covers several cells it shows the value of largest magnitude, so a 4782 x 4974 grid is usable zoomed out and at single 10 m cells zoomed in.
* **Spectrogram**: click or drag sets time and band for the map; wheel / pinch zooms the time axis around the cursor, horizontal scroll or right/middle drag pans,
  double-click resets; hover shows date, timescale, band size and ratio to median. Date ticks carry the weekday (`Sat 1 Jan`); month and year ticks do not. Hatched zones at the row ends are the edge zones (kernel reach): not reliable.
  Vertical lines are events.
* Keys: Space play/pause, Left/Right one frame of the selected band, Up/Down band, R reset zoom, Esc clear selection. Playback steps in units of the band's step.
* Not implemented: lasso/polygon selection.

## Time resolution

The manifest gives the base step (`step_hours`: 24 for daily data, 6 for ERA5, 1 for hourly data). Row i of the pyramid is the Laplacian level sampled every
`steps[i]` = base step x product of the first i strides, and is labelled by that single timescale ('1 h', '4 h', '1 day', '1 week', '13 weeks', '1 yr'; the largest unit
that divides the spacing exactly), generated from the manifest and the current ladder, so the labels follow the ladder field. A row holds the changes between its
spacing and the next level's. A spectrogram column is one base step; a band's size is held constant over the base steps of one of its own frames. The map shows
one frame of the selected band: frame k covers base steps k x step .. (k + 1) x step.

## Data format (app/data/<name>, little endian)

* `manifest.json`: dataset, resolution, unit, start (ISO), step_hours, n_steps, grid, extent (lat0, lat1, lon0, lon1 of cell edges; linear lat/lon for hover and graticule),
  aspect (drawn width / height), graticule steps, weighting (`cos_lat` | `uniform`), ladder presets (`default` first, then `coarse`), `raw` (file, dtype f32 | f16 | i16 with
  offset and scale) or `sparse`, regions (name, bounds: the region dropdown and the tests), events. Unknown keys are ignored.
* `mask.u8` (H x W, 1 = valid, row 0 = south), and either `raw.bin` (steps x valid cells, time-major, valid cells in grid order) or the sparse event files.
* `cache/`: whole-domain rows per ladder (recreated when the raw file changes).

## Web build (not working yet)

The viewer is a native app today and does **not** compile for the browser as it stands. `cargo check --target wasm32-unknown-unknown` stops at the entry point, which uses
`eframe::run_native` / `NativeOptions` (native only). Behind that, the code relies on things the browser does not give a `wasm32-unknown-unknown` program:

| what the code uses | where | problem in the browser | way out |
|---|---|---|---|
| `eframe::run_native`, command-line folder argument | `main.rs` | no process arguments, no native window | add a `wasm32` entry point with `eframe::WebRunner` and pick the dataset from a fixed URL |
| `memmap2`, `std::fs` (manifest, mask, `raw.bin`, sparse files) | `data/` | no file system, no memory-mapped files | fetch the files over HTTP (range requests for slices of `raw.bin`) and keep them in memory |
| `std::thread::spawn`, `rayon` | `work/`, `pyramid.rs`, `data/`, `view/map.rs` | no threads by default (rayon panics, `spawn` fails) | run the work in web workers (`wasm-bindgen-rayon`, needs cross-origin isolation headers `COOP` / `COEP`) or compute in small slices on the main thread |
| disk cache of whole-domain rows (`cache/`) | `data/mod.rs` | no disk | recompute, or keep it in IndexedDB |
| `x11`, `wayland` features of `eframe` | `Cargo.toml` | native-only | make them target-specific |
| datasets of 0.3 to 2 GB | `app/data/` | 32-bit wasm memory is at most 4 GB, and a page has to download everything it uses | start with the small ones (Citi Bike 313 MB, ECCO 596 MB, OISST 765 MB); ERA5 (1.95 GB) and taxi (1.65 GB) will not be practical |

Once those are changed, the build is the usual egui one with [Trunk](https://trunkrs.dev):

    rustup target add wasm32-unknown-unknown
    cargo install --locked trunk
    cd app
    trunk serve --release            # http://127.0.0.1:8080, rebuilds on change
    trunk build --release            # writes dist/ (index.html, .js, _bg.wasm) to host on any static server

Trunk needs an `app/index.html` that contains a `<canvas id="the_canvas_id">` and `<link data-trunk rel="rust" />`. For the wgpu backend in a browser, enable the WebGPU
or WebGL feature of `wgpu` through `eframe` (check the eframe 0.37 documentation for the exact feature names). If threads are used, the server must send
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.

This section describes what would be needed. Only the failing `cargo check` above was tried; the steps after it have not been run.

## Tests

`cargo test --release -- --test-threads=1` (`PYRAMID_TEST_DATASETS=oisst,taxi` limits the exported datasets used): kernels and reflection, pyramid weights against the cascade, and lazy frames against the full cascade (on generated data and on every exported dataset).
