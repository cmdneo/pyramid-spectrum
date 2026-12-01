"""Row labels of a pyramid: the frame spacing of each level."""
import numpy as np


def timescale_labels(strides, step_hours):
    """One label per pyramid level (len(strides) + 1): its frame spacing, base step x product of strides[:i], in the largest unit that divides it exactly
    (h below a day or when not whole days; then day, week = 7 days, yr = 365 days): hourly [4, 6, 7, 4] -> 1 h, 4 h, 1 day, 1 week, 4 weeks. Like the Rust viewer's labels, but without its month unit and its 364-day year (here 364 days = 52 weeks)."""
    out = []
    for i in range(len(strides) + 1):
        h = step_hours * int(np.prod(strides[:i], dtype=int))
        n, u = next(((h // k, name) for k, name in ((8760, "yr"), (168, "week"), (24, "day")) if h % k == 0), (h, "h"))
        out.append(f"{n:g} {u}" + ("s" if n != 1 and u in ("week", "day") else ""))
    return out
