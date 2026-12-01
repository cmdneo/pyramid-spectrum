"""Helpers shared by the evaluation scripts: event AUC, record-end trimming, daily hold, a tee logger."""
import numpy as np
from scipy.stats import rankdata


def auc(score, pos):
    """P(score at an event day > score at a non-event day), ties half (rank based; 1.0 = every event day ranks above every other day)."""
    r = rankdata(score)
    n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def keep_mask(n, w):
    """True except for the first and last `w` samples (the cone of influence of a band)."""
    keep = np.ones(n, bool)
    keep[:w] = False
    keep[n - w:] = False
    return keep


def hold_daily(a, step, days):
    """A level sampled every `step` hours, held per hour and averaged to one value per day."""
    return a[np.minimum(np.arange(days * 24) // step, len(a) - 1)].reshape(days, 24).mean(1)


def storm_days(ev):
    """Storm dates of a citibike_pyramid.EV list, plus the day after Jonas (24 Jan 2016)."""
    import pandas as pd
    return pd.DatetimeIndex([pd.Timestamp(d) for d, _, _, k in ev if k == "storm"] + [pd.Timestamp("2016-01-24")])


def logger():
    """(log, lines): log(s) prints and records the line."""
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)
    return log, lines


def perm_auc(score, pos, trim, n=5000, seed=0):
    """(AUC, p, 5th and 95th percentile of the null AUC) of `pos` days against the other days, one band period `trim` cut from each end. The null shifts the event labels
    circularly by random offsets (keeps their clustering and the autocorrelation of the band); p = share of shifts at least as far from 0.5 as the observed AUC."""
    keep = keep_mask(len(score), trim)
    r, p = rankdata(score[keep]), pos[keep]
    n1 = int(p.sum())
    n0 = len(p) - n1
    idx = np.flatnonzero(p)
    a = lambda i: (r[i].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    A = a(p)
    null = np.array([a((idx + k) % len(p)) for k in np.random.default_rng(seed).integers(0, len(p), n)])
    return A, (np.sum(np.abs(null - 0.5) >= abs(A - 0.5) - 1e-12) + 1) / (n + 1), np.percentile(null, 5), np.percentile(null, 95)
