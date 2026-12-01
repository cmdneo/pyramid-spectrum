//! Temporal Laplacian pyramid of one series (port of src/temporal_pyramids/pyramid.py: triangle kernel, reflect edges, linear upsampling),
//! plus lazy evaluation of single frames from the raw rows inside their kernel reach.
use ndarray::{Array2, Axis};
use rayon::prelude::*;

/// Triangle kernel of a stride: np.convolve(ones(s), ones(s)) / s^2.
pub fn kernel(s: usize) -> Vec<f64> {
    (0..2 * s - 1).map(|k| (k.min(2 * s - 2 - k) + 1) as f64 / (s * s) as f64).collect()
}

/// scipy mode="reflect" (half-sample symmetric) index.
pub fn refl(i: isize, n: usize) -> usize {
    let i = i.rem_euclid(2 * n as isize) as usize;
    if i >= n { 2 * n - 1 - i } else { i }
}

pub fn lens(n: usize, strides: &[usize]) -> Vec<usize> {
    let mut v = vec![n];
    for &s in strides {
        v.push(v.last().unwrap().div_ceil(s));
    }
    v
}

pub fn blur_subsample(x: &[f32], s: usize) -> Vec<f32> {
    let (k, n) = (kernel(s), x.len());
    (0..n.div_ceil(s))
        .map(|m| k.iter().enumerate().map(|(o, w)| w * x[refl((m * s + o) as isize - (s as isize - 1), n)] as f64).sum::<f64>() as f32)
        .collect()
}

/// Linear interpolation of x (sampled every `s` steps) to length n.
pub fn upsample(x: &[f32], n: usize, s: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let pos = i as f64 / s as f64;
            let i0 = (pos.floor() as usize).min(x.len() - 1);
            let i1 = (i0 + 1).min(x.len() - 1);
            let w = pos - i0 as f64;
            (x[i0] as f64 * (1.0 - w) + x[i1] as f64 * w) as f32
        })
        .collect()
}

/// Laplacian bands and all Gaussian levels (`levels[0]` is the series itself, the last is the top level), each at its own sampling.
pub fn cascade_all(x: &[f32], strides: &[usize]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (mut g, mut laps, mut levels) = (x.to_vec(), vec![], vec![]);
    for &s in strides {
        let next = blur_subsample(&g, s);
        let up = upsample(&next, g.len(), s);
        laps.push(g.iter().zip(&up).map(|(a, b)| a - b).collect());
        levels.push(std::mem::replace(&mut g, next));
    }
    levels.push(g);
    (laps, levels)
}

/// Laplacian bands (one Vec per band, at that band's own sampling) and the top Gaussian level.
#[cfg(test)]
pub fn cascade(x: &[f32], strides: &[usize]) -> (Vec<Vec<f32>>, Vec<f32>) {
    let (laps, mut levels) = cascade_all(x, strides);
    (laps, levels.pop().unwrap())
}

/// Frame `k` of band `b`, or of the top level when `b == strides.len()`: (level, frame index) pairs it needs.
fn targets(b: usize, k: usize, strides: &[usize], ln: &[usize]) -> Vec<(usize, usize)> {
    if b == strides.len() {
        return vec![(b, k)];
    }
    let m = ln[b + 1];
    let i0 = (k / strides[b]).min(m - 1);
    vec![(b, k), (b + 1, i0), (b + 1, (i0 + 1).min(m - 1))]
}

/// Raw rows (time-major, all cells in `cells` order) needed to evaluate the frame, and a function that turns them into the frame.
/// `rows(t)` must return the preprocessed raw row at step t. Evaluates only the levels' samples inside the kernel reach.
pub fn lazy_frame(b: usize, k: usize, strides: &[usize], n: usize, nc: usize, rows: &(dyn Fn(usize) -> Vec<f32> + Sync)) -> Vec<f32> {
    let ln = lens(n, strides);
    let top = (b + 1).min(strides.len());
    let tg = targets(b, k, strides, &ln);
    let mut need: Vec<Vec<usize>> = vec![vec![]; top + 1];
    for &(l, i) in &tg {
        need[l].push(i);
    }
    for j in (0..top).rev() {
        let s = strides[j];
        let mut v: Vec<usize> = need[j].clone();
        for &m in &need[j + 1] {
            v.extend((0..2 * s - 1).map(|o| refl((m * s + o) as isize - (s as isize - 1), ln[j])));
        }
        v.sort_unstable();
        v.dedup();
        need[j] = v;
    }
    let mut vals: Vec<Vec<Vec<f32>>> = vec![need[0].par_iter().map(|&t| rows(t)).collect()];
    for j in 0..top {
        let (s, ker) = (strides[j], kernel(strides[j]));
        let next = need[j + 1]
            .par_iter()
            .map(|&m| {
                let mut out = vec![0f64; nc];
                for (o, w) in ker.iter().enumerate() {
                    let src = &vals[j][need[j].binary_search(&refl((m * s + o) as isize - (s as isize - 1), ln[j])).unwrap()];
                    out.iter_mut().zip(src).for_each(|(a, v)| *a += w * *v as f64);
                }
                out.into_iter().map(|v| v as f32).collect()
            })
            .collect();
        vals.push(next);
    }
    let get = |l: usize, i: usize| &vals[l][need[l].binary_search(&i).unwrap()];
    if b == strides.len() {
        return get(b, k).clone();
    }
    let pos = k as f64 / strides[b] as f64;
    let w = pos - pos.floor().min(ln[b + 1] as f64 - 1.0);
    let (g, a, c) = (get(b, k), get(b + 1, tg[1].1), get(b + 1, tg[2].1));
    g.iter().zip(a.iter().zip(c)).map(|(g, (a, c))| (*g as f64 - (*a as f64 * (1.0 - w) + *c as f64 * w)) as f32).collect()
}

/// The linear functional behind a frame: (step, weight) pairs such that frame(b, k) = sum of weight * x[step] for any series x (b == strides.len() is the top
/// level). Lets sparse data build a frame by scattering events instead of materialising rows.
pub fn weights(b: usize, k: usize, strides: &[usize], n: usize) -> Vec<(usize, f64)> {
    use std::collections::BTreeMap;
    let ln = lens(n, strides);
    let top = (b + 1).min(strides.len());
    let mut coef: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); top + 1];
    if b == strides.len() {
        coef[b].insert(k, 1.0);
    } else {
        let pos = k as f64 / strides[b] as f64;
        let tg = targets(b, k, strides, &ln);
        let w = pos - pos.floor().min(ln[b + 1] as f64 - 1.0);
        coef[b].insert(k, 1.0);
        *coef[b + 1].entry(tg[1].1).or_default() -= 1.0 - w;
        *coef[b + 1].entry(tg[2].1).or_default() -= w;
    }
    for j in (0..top).rev() {
        let (s, ker) = (strides[j], kernel(strides[j]));
        let upper = std::mem::take(&mut coef[j + 1]);
        for (m, c) in upper {
            for (o, w) in ker.iter().enumerate() {
                *coef[j].entry(refl((m * s + o) as isize - (s as isize - 1), ln[j])).or_default() += c * w;
            }
        }
    }
    coef.swap_remove(0).into_iter().collect()
}

/// Per-cell series gathered into (cells, T) for a tile of cells.
/// Adds each series' weighted values to `sums`: band squares in `sums[..nb]`, plain band values in `sums[nb..2 * nb]`, Gaussian level values in `sums[2 * nb..]`
/// (for the RMS and the signed mean of an area, and the mean of each level).
pub fn tile_stats(series: &Array2<f32>, w: &[f32], strides: &[usize], sums: &mut [Vec<f64>]) {
    for (c, x) in series.axis_iter(Axis(0)).enumerate() {
        let (laps, levels) = cascade_all(x.as_slice().unwrap(), strides);
        let nb = laps.len();
        let w = w[c] as f64;
        for (b, lap) in laps.iter().enumerate() {
            for (t, &v) in lap.iter().enumerate() {
                let v = v as f64;
                sums[b][t] += w * v * v;
                sums[nb + b][t] += w * v;
            }
            for (t, &v) in levels[b].iter().enumerate() {
                sums[2 * nb + b][t] += w * v as f64;
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// 3 cells x 250 steps of deterministic test data.
    pub fn sample() -> Vec<Vec<f32>> {
        (0..3).map(|c| (0..250).map(|t| ((c * 7 + t * 13) % 17) as f32 + (t as f32 * 0.1 * (c + 1) as f32).sin() * 3.0).collect()).collect()
    }
    /// Max abs error relative to the largest reference value.
    pub fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let e = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(e <= tol * m, "max error {e} vs scale {m}");
    }

    #[test]
    fn kernels_and_reflect() {
        assert_eq!(kernel(2), vec![0.25, 0.5, 0.25]);
        let k = kernel(4);
        assert!((k.iter().sum::<f64>() - 1.0).abs() < 1e-12 && k[3] == 4.0 / 16.0);
        assert_eq!([-1, -2, 0, 4, 5, 6].map(|i| refl(i, 5)), [0, 1, 0, 4, 4, 3]);
        assert_eq!(lens(250, &[3, 4, 2]), vec![250, 84, 21, 11]);
    }

    #[test]
    fn weights_reproduce_frames() {
        let strides = [3, 4, 2];
        let x = sample();
        let (laps, top) = cascade(&x[0], &strides);
        for (b, ks) in [(0, vec![0, 100, 249]), (1, vec![0, 20, 83]), (2, vec![0, 10, 20]), (3, vec![0, 5, 10])] {
            for k in ks {
                let v: f64 = weights(b, k, &strides, 250).iter().map(|&(t, w)| w * x[0][t] as f64).sum();
                let want = if b == 3 { top[k] } else { laps[b][k] } as f64;
                assert!((v - want).abs() < 1e-4 * want.abs().max(1.0), "band {b} frame {k}: {v} vs {want}");
            }
        }
    }

    #[test]
    fn lazy_frames_equal_cascade() {
        let strides = [3, 4, 2];
        let x = sample();
        let rows = |t: usize| x.iter().map(|c| c[t]).collect::<Vec<f32>>();
        let casc: Vec<_> = x.iter().map(|c| cascade(c, &strides)).collect();
        for (b, ks) in [(0, vec![0, 1, 100, 249]), (1, vec![0, 20, 83]), (2, vec![0, 10, 20]), (3, vec![0, 5, 10])] {
            for k in ks {
                let f = lazy_frame(b, k, &strides, 250, 3, &rows);
                let want: Vec<f32> = casc.iter().map(|(l, top)| if b == 3 { top[k] } else { l[b][k] }).collect();
                close(&f, &want, 1e-5);
            }
        }
    }
}
