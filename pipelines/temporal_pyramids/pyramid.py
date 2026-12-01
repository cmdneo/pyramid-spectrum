"""Temporal Laplacian pyramid for any time-varying array of shape (T, ...).

Follows Swift et al., "Visualizing the Passage of Time with Video Temporal Pyramids":
each level blurs and subsamples along time only; Laplacian level i is the band-pass
G[i-1] - upsample(G[i]), so the input is reconstructed exactly from the bands plus the
top Gaussian level. Missing data (NaN): blur and subsample act on time only, so cells that are missing in every frame (land) can be dropped before
building, and rms_activity then gives a band size over the remaining cells; scattered gaps should be filled first.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d


# Blur kernels the paper lists for strides 2, 3 and 5 (Swift et al., section 3.2.1)
PAPER_KERNELS = {2: [1, 2, 2, 1], 3: [1, 2, 3, 2, 1], 5: [1, 2, 3, 4, 5, 4, 3, 2, 1]}


def kernel(stride: int, paper: bool = False) -> np.ndarray:
    """Symmetric blur for a given subsampling stride. Default: triangle (stride 2 -> [1,2,1]/4). paper=True: the paper's
    kernels for strides 2, 3, 5 (e.g. [1,2,2,1]/6 for stride 2); other strides keep the triangle."""
    if paper and stride in PAPER_KERNELS:
        k = np.array(PAPER_KERNELS[stride], float)
    else:
        k = np.convolve(np.ones(stride), np.ones(stride))
    return k / k.sum()


def blur_subsample(x: np.ndarray, stride: int, paper: bool = False) -> np.ndarray:
    return convolve1d(x, kernel(stride, paper), axis=0, mode="reflect")[::stride]


def upsample(x: np.ndarray, n: int, stride: int, paper: bool = False) -> np.ndarray:
    """Bring x (sampled every `stride` steps) back to length n. Default: linear interpolation. paper=True follows the paper's
    Algorithm 1: repeat every frame `stride` times, then apply the same blur filter."""
    if paper:
        rep = np.repeat(x, stride, axis=0)[:n]
        if len(rep) < n:
            rep = np.concatenate([rep, np.repeat(rep[-1:], n - len(rep), axis=0)])
        return convolve1d(rep, kernel(stride, True), axis=0, mode="reflect")
    pos = np.arange(n) / stride
    i0 = np.minimum(np.floor(pos).astype(int), len(x) - 1)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0).reshape((n,) + (1,) * (x.ndim - 1))
    return x[i0] * (1 - w) + x[i1] * w


@dataclass
class Pyramid:
    strides: list[int]
    gaussian: list[np.ndarray]   # G[0] = input, G[i] = blurred + subsampled G[i-1]
    laplacian: list[np.ndarray]  # L[i] (0-based) = G[i] - upsample(G[i+1]), same length as G[i]
    paper: bool = False          # paper kernels + repeat-then-filter upsampling instead of triangle kernels + linear

    def step_size(self, i: int) -> int:
        """Input steps between samples of gaussian[i]."""
        return int(np.prod(self.strides[:i], dtype=int))

    def band_period(self, i: int) -> int:
        """Rough timescale (in input steps) that laplacian[i] responds to."""
        return self.step_size(i) * self.strides[i]

    def reconstruct(self) -> np.ndarray:
        r = self.gaussian[-1]
        for i in reversed(range(len(self.laplacian))):
            r = self.laplacian[i] + upsample(r, len(self.laplacian[i]), self.strides[i], self.paper)
        return r

    def activity(self, norm: str = "l2") -> np.ndarray:
        """(levels, T) band energy: L2 norm over all cells, held to the input's time resolution."""
        T = len(self.gaussian[0])
        out = np.empty((len(self.laplacian), T))
        for i, band in enumerate(self.laplacian):
            flat = band.reshape(len(band), -1)
            a = np.linalg.norm(flat, axis=1)
            out[i] = a[np.minimum(np.arange(T) // self.step_size(i), len(a) - 1)]
        return out


    def rms_activity(self, weights: np.ndarray | None = None, cells=None) -> np.ndarray:
        """(levels, T) band size as a weighted root-mean-square over cells (axis 1 of a (T, cells) array), held to the input's time resolution.
        Unlike activity() it divides by the total weight, so regions with different numbers of cells compare, and `weights` (for example cos
        latitude) make equal areas count equally. `cells` (index or boolean array) restricts it to a region."""
        T = len(self.gaussian[0])
        out = np.empty((len(self.laplacian), T))
        for i, band in enumerate(self.laplacian):
            flat = band.reshape(len(band), -1)
            w = np.ones(flat.shape[1]) if weights is None else np.asarray(weights, float)
            if cells is not None:
                flat, w = flat[:, cells], w[cells]
            a = np.sqrt((flat.astype(np.float64) ** 2 * w).sum(axis=1) / w.sum())
            out[i] = a[np.minimum(np.arange(T) // self.step_size(i), len(a) - 1)]
        return out


def build(x: np.ndarray, strides: list[int], paper: bool = False) -> Pyramid:
    x = np.asarray(x, dtype=np.float32)
    g, lap = [x], []
    for s in strides:
        nxt = blur_subsample(g[-1], s, paper)
        lap.append(g[-1] - upsample(nxt, len(g[-1]), s, paper))
        g.append(nxt)
    return Pyramid(list(strides), g, lap, paper)
