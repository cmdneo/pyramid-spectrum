"""Temporal Laplacian pyramids for any time-varying data, and the tools to look at them.

  pyramid     the method (blur + subsample along time, Laplacian bands, exact reconstruction)
  tiling      the same on arrays too big for memory, in spatial tiles
  routine     edge zones (cone of influence), climatology and routine removal
  labels      row labels of the levels
"""
