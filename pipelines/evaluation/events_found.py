"""How many known events show up? For each dataset, each event (one day, or one window of days) is FOUND if the daily band of the expected timescale goes beyond 3 robust standard deviations
(|z| > 3; for the signed ECCO El Nino mean, z > +3) on at least one day of the event. Events inside the band's edge zone cannot be judged and are left out. 'Chance' is the share of events found when
the same windows are shifted to random places in the record (2000 shifts, circular), i.e. how often an ordinary stretch of that length does the same.

Bands and events are those of bands.py (raw data): taxi holidays and snowstorms (1 h), ERA5 weather events (1 d), OISST Blob (52 wk) and Mediterranean heatwaves (1 wk), ECCO El Nino (13 wk).

p = share of the 2000 random placements (the whole set of windows moved together) that find at least as many events as the real ones. Glitch weeks in the taxi data stay in the null, which makes it conservative.

Usage: uv run pipelines/evaluation/events_found.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bands as pb  # noqa: E402

BAND = {("taxi", "holidays"): 0, ("taxi", "snowstorms"): 0, ("era5", "weather events"): 1, ("oisst_blob", "event windows"): 3,
        ("oisst_mediterranean", "event windows"): 1, ("ecco", "El Nino"): 2}
NAME = {("taxi", "holidays"): "Taxi, holidays", ("taxi", "snowstorms"): "Taxi, snowstorms", ("era5", "weather events"): "ERA5, weather events",
        ("oisst_blob", "event windows"): "OISST, the Blob", ("oisst_mediterranean", "event windows"): "OISST, Mediterranean heatwaves", ("ecco", "El Nino"): "ECCO, El Nino"}
rng = np.random.default_rng(0)
LINES = []


def runs(mask):
    """(start, end) of every run of True days."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def judge(name, title, dates, bands, labels, zones, events, unit_z=True, notes=()):
    T = bands.shape[1]
    for lab, mask in events.items():
        if (name, lab) not in BAND:
            continue
        b = BAND[(name, lab)]
        w = zones[b]
        z = pb.robust_z(bands[b], w, T - w) if unit_z else (bands[b] - np.median(bands[b][w:T - w])) / (1.4826 * np.median(np.abs(bands[b][w:T - w] - np.median(bands[b][w:T - w]))))
        hit = (np.abs(z) > 3) if unit_z else (z > 3)
        ev = [(s, e) for s, e in runs(mask) if s >= w and e <= T - w]                   # events the band can judge
        found = sum(hit[s:e].any() for s, e in ev)
        span = T - 2 * w
        null = []
        for _ in range(2000):
            k = int(rng.integers(0, span))
            null.append(np.mean([hit[w + (s - w + k) % span:w + (s - w + k) % span + (e - s)].any() if w + (s - w + k) % span + (e - s) <= T - w else hit[w + (s - w + k) % span:T - w].any() for s, e in ev]))
        counts = np.rint(np.array(null) * len(ev))                                    # events found in each random placement of the whole set
        pval = (1 + (counts >= found).sum()) / (1 + len(null))                        # share of random placements that find at least as many
        LINES.append(f"  {NAME[(name, lab)]:34s} {labels[b]:9s} found {found:2d} of {len(ev):2d}   chance {100 * np.mean(null):4.0f}%   p = {pval:.4f}")
        print(LINES[-1], flush=True)


if __name__ == "__main__":
    pb.emit = judge                                                                     # reuse the series of the figures, draw nothing
    LINES.append("Events found = the band of the expected timescale goes beyond 3 robust standard deviations on at least one day of the event; chance = same for randomly shifted windows.")
    for f in (pb.taxi, pb.era5, pb.oisst, pb.ecco):
        f()
