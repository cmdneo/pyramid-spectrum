"""The temporal pyramid of an array too big for memory (e.g. 17,520 hours x 1.6 M cells), computed in spatial tiles.

The pyramid filters along time only, separately for every cell, so blocks of rows are independent and can run in parallel.
"""

import multiprocessing as mp
from pathlib import Path

import numpy as np

from temporal_pyramids.pyramid import build


def _tile(job):
    src, r0, r1, strides, save, outdir, weights, windows = job
    x = np.asarray(src[:, r0:r1], np.float32)
    shp = x.shape
    pyr = build(x.reshape(shp[0], -1), strides)
    for lev in save:
        for kind, arrs in (("g", pyr.gaussian), ("l", pyr.laplacian)):
            a = arrs[lev]
            f = np.lib.format.open_memmap(Path(outdir) / f"{kind}{lev}.npy", mode="r+")
            f[:, r0:r1] = a.reshape(len(a), r1 - r0, *shp[2:]); f.flush(); del f
    for lev, (a0, n) in windows.items():                              # short windows of levels too long to store whole
        for kind, arrs in (("g", pyr.gaussian), ("l", pyr.laplacian)):
            f = np.lib.format.open_memmap(Path(outdir) / f"w{kind}{lev}.npy", mode="r+")
            f[:, r0:r1] = arrs[lev][a0:a0 + n].reshape(n, r1 - r0, *shp[2:]); f.flush(); del f
    w = np.ones(x.shape[1:], np.float32) if weights is None else weights[r0:r1]
    w = np.broadcast_to(w, shp[1:]).reshape(-1)
    en = [((b.astype(np.float64) ** 2) * w).sum(1) for b in pyr.laplacian] + [((pyr.gaussian[-1].astype(np.float64) ** 2) * w).sum(1)]
    return en


def tiled_pyramid(src, strides, save, outdir, tile_rows, procs=4, weights=None, windows=None):
    """src: array/memmap (T, R, ...). Saves g<i>.npy / l<i>.npy (n_i, R, ...) for i in `save` (and w{g,l}<i>.npy for windows
    {level: (first sample, n)}). Returns band energies [per level: sum over cells of band^2 (weighted) per sample]; the last entry
    is the energy of the top Gaussian level."""
    windows = windows or {}
    Path(outdir).mkdir(parents=True, exist_ok=True)
    T, R = src.shape[:2]; rest = src.shape[2:]
    n = [T]
    for s in strides:
        n.append(-(-n[-1] // s))
    for lev in save:
        for kind in "gl":
            np.lib.format.open_memmap(Path(outdir) / f"{kind}{lev}.npy", mode="w+", dtype=np.float32, shape=(n[lev], R) + rest).flush()
    for lev, (a0, k) in windows.items():
        for kind in "gl":
            np.lib.format.open_memmap(Path(outdir) / f"w{kind}{lev}.npy", mode="w+", dtype=np.float32, shape=(k, R) + rest).flush()
    jobs = [(src, r, min(r + tile_rows, R), strides, save, str(outdir), weights, windows) for r in range(0, R, tile_rows)]
    total = None
    with mp.get_context("fork").Pool(procs) as pool:
        for k, en in enumerate(pool.imap_unordered(_tile, jobs)):
            total = en if total is None else [a + b for a, b in zip(total, en)]
            if k % 10 == 0:
                print(f"  tile {k + 1}/{len(jobs)}", flush=True)
    return total
