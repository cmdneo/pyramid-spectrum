"""Is El Nino visible in the signed band mean over Nino 3.4? Same-season test: for every year, the mean of the signed mean of a band over 15 Nov - 31 Jan (the El Nino season), then the El Nino
winters (public record: 1997 for ECCO, 2002, 2004, 2006, 2009, 2015) against the other winters. Comparing winters with winters removes the seasonal cycle, which dominates the 13- and 52-week bands
of the raw data and hides the signal when El Nino days are compared with every other day of the year. The test is exact: the share of all ways of picking that many winters whose
mean difference is at least as large as the observed one. Winters in a band's edge zone are not judged.

Usage: uv run pipelines/evaluation/elnino_winters.py
"""
import itertools
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "ocean"))
import bands as pb  # noqa: E402
from ocean_common import LABELS, STRIDES  # noqa: E402
from temporal_pyramids.pyramid import build  # noqa: E402
from temporal_pyramids.routine import edge_zones  # noqa: E402

OUT = []


def log(s=""):
    print(s, flush=True)
    OUT.append(s)


def run(name, arr_path, meta_path, el_years, unit):
    meta = json.loads(Path(meta_path).read_text())
    a = np.load(arr_path, mmap_mode="r")
    x, w, regs = pb.ocean_x([a[i:i + 500] for i in range(0, a.shape[0], 500)])
    T = len(x)
    t0 = datetime.fromisoformat(meta["start"])
    dts = pd.DatetimeIndex([t0 + timedelta(days=i) for i in range(T)])
    pyr = build(x, STRIDES)
    sel = regs["Nino 3.4"]
    ww = w[sel]
    zw = edge_zones(STRIDES)
    years = range(dts[0].year, dts[-1].year)
    log(f"\n{name}: winters {years.start}-{years.stop - 1} (15 Nov to 31 Jan), El Nino winters {el_years}")
    for b in (2, 3):
        m = (pyr.laplacian[b][:, sel] * ww).sum(axis=1) / ww.sum()
        m = m[np.minimum(np.arange(T) // pyr.step_size(b), len(m) - 1)]
        vals = {}
        for y in years:
            s = (dts >= datetime(y, 11, 15)) & (dts <= datetime(y + 1, 1, 31))
            i = np.flatnonzero(s)
            if len(i) and i[0] >= zw[b] and i[-1] < T - zw[b]:
                vals[y] = m[s].mean()
        el = [y for y in el_years if y in vals]
        others = [y for y in vals if y not in el]
        stat = lambda S: np.mean([vals[y] for y in S]) - np.mean([vals[y] for y in vals if y not in S])
        obs = stat(el)
        null = np.array([stat(c) for c in itertools.combinations(list(vals), len(el))])
        n_ge = int((null >= obs - 1e-12).sum())
        order = sorted(vals, key=lambda y: -vals[y])
        log(f"  {LABELS[b]:9s} El Nino winters {np.mean([vals[y] for y in el]):+.3f} {unit}, other winters {np.mean([vals[y] for y in others]):+.3f} {unit}, difference {obs:+.3f}")
        log(f"            exact p = {n_ge}/{len(null)} = {n_ge / len(null):.5f} (of all ways to pick {len(el)} of {len(vals)} winters); ranks of the El Nino winters (1 = highest): {{{', '.join(f'{y}: {order.index(y) + 1}' for y in el)}}}")


run("OISST sea surface temperature", "data/ocean/sst_daily_1deg.npy", "data/ocean/meta.json", [2002, 2004, 2006, 2009, 2015], "K")
run("ECCO sea surface height", "data/ocean/ecco_ssh_daily_1deg.npy", "data/ocean/ecco_ssh_meta.json", [1997, 2002, 2004, 2006, 2009, 2015], "m")
