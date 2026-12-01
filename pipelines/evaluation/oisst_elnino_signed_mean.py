"""Does El Nino show in the temperature data the way it does in sea surface height? OISST sea surface temperature (raw, 2-degree subsample), signed mean of each band over Nino 3.4:
average in the El Nino windows (15 Nov - 31 Jan of 2002, 2004, 2006, 2009, 2015) against all other days (edge zones cut), the AUC and p of ecco_ssh_events.py, and how many windows
have a day above +3 robust standard deviations. Same bands and windows as the ECCO analysis, over the years OISST covers.

Usage: uv run pipelines/evaluation/oisst_elnino_signed_mean.py
"""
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
from evalutil import keep_mask, logger, perm_auc  # noqa: E402
from ocean_common import LABELS, STRIDES  # noqa: E402
from temporal_pyramids.pyramid import build  # noqa: E402
from temporal_pyramids.routine import edge_zones  # noqa: E402

log, OUT = logger()
D = Path("data/ocean")
meta = json.loads((D / "meta.json").read_text())
sst = np.load(D / "sst_daily_1deg.npy", mmap_mode="r")
x, w, regs = pb.ocean_x([sst[i:i + 500] for i in range(0, sst.shape[0], 500)])
T = len(x)
t0 = datetime.fromisoformat(meta["start"])
dts = pd.DatetimeIndex([t0 + timedelta(days=i) for i in range(T)])
pyr = build(x, STRIDES)
nino, ww, zw = regs["Nino 3.4"], w[regs["Nino 3.4"]], edge_zones(STRIDES)
pos = np.zeros(T, bool)
for y in (2002, 2004, 2006, 2009, 2015):
    pos |= (dts >= datetime(y, 11, 15)) & (dts <= datetime(y + 1, 1, 31))
log("OISST raw sea surface temperature, signed mean of each band over Nino 3.4 (K); El Nino windows 2002, 2004, 2006, 2009, 2015")
log(f"  {'band':9s} {'El Nino':>8s} {'other days':>11s}  {'AUC':>5s} {'p':>6s}   windows with a day above +3 robust standard deviations")
for b in range(len(STRIDES)):
    m = (pyr.laplacian[b][:, nino] * ww).sum(axis=1) / ww.sum()
    m = m[np.minimum(np.arange(T) // pyr.step_size(b), len(m) - 1)]
    keep = keep_mask(T, zw[b])
    A, p, _, _ = perm_auc(m, pos, zw[b])
    core = m[zw[b]:T - zw[b]]
    z = (m - np.median(core)) / (1.4826 * np.median(np.abs(core - np.median(core))))
    edges = np.diff(np.r_[0, pos.astype(int), 0])
    runs = [(s, e) for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if s >= zw[b] and e <= T - zw[b]]
    log(f"  {LABELS[b]:9s} {m[pos & keep].mean():+8.3f} {m[~pos & keep].mean():+11.3f}  {A:5.2f} {p:6.3f}   {sum((z[s:e] > 3).any() for s, e in runs)} of {len(runs)}")
