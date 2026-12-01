import numpy as np

from temporal_pyramids.pyramid import build, kernel


def test_reconstruction_is_exact():
    x = np.random.default_rng(0).normal(size=(1000, 4, 3)).astype(np.float32)
    for strides in ([2] * 8, [2, 3, 2, 5, 2], [4, 4, 4]):
        p = build(x, strides)
        assert np.allclose(p.reconstruct(), x, atol=1e-4)


def test_kernel_normalised_and_symmetric():
    for s in (2, 3, 7):
        k = kernel(s)
        assert np.isclose(k.sum(), 1) and np.allclose(k, k[::-1])


def test_sinusoid_lands_in_matching_band():
    t = np.arange(4096)
    x = np.sin(2 * np.pi * t / 64)[:, None].astype(np.float32)
    act = build(x, [2] * 10).activity().mean(axis=1)
    periods = [2 ** (i + 1) for i in range(10)]
    assert periods[int(np.argmax(act))] in (32, 64, 128)


def test_paper_mode_reconstruction_is_exact():
    x = np.random.default_rng(1).normal(size=(1000, 4, 3)).astype(np.float32)
    for strides in ([2] * 8, [2, 3, 2, 5, 2], [2, 2, 2, 3, 7, 4]):
        p = build(x, strides, paper=True)
        assert np.allclose(p.reconstruct(), x, atol=1e-4)


def test_paper_kernels():
    assert np.allclose(kernel(2, paper=True) * 6, [1, 2, 2, 1])
    assert np.allclose(kernel(3, paper=True) * 9, [1, 2, 3, 2, 1])
    assert np.isclose(kernel(5, paper=True).sum(), 1) and len(kernel(5, paper=True)) == 9
    assert np.allclose(kernel(4, paper=True), kernel(4))                  # strides the paper does not list keep the triangle


def test_rms_activity_is_a_weighted_mean_over_the_chosen_cells():
    t = np.arange(2048)
    sig = np.sin(2 * np.pi * t / 32).astype(np.float32)
    x = np.stack([sig] * 10 + [0 * sig] * 30, axis=1)                    # 10 active cells, 30 silent ones (like land)
    p = build(x, [2] * 8)
    only_active = p.rms_activity(cells=np.arange(10))
    everything = p.rms_activity()
    assert np.allclose(everything, only_active * np.sqrt(10 / 40))       # silent cells dilute the region norm by their share
    w = np.r_[np.full(10, 2.0), np.ones(30)]
    assert (p.rms_activity(weights=w) >= everything - 1e-9).all()        # weighting the active cells up never lowers the norm
