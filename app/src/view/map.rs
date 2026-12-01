//! Map of one band frame (or a Gaussian level): invalid cells greyed, fixed colour scale per band, graticule, hover readout, area outlines and the box brush.
use super::{colormap::Lut, spectro::nice_step};
use crate::{data::Dataset, work::frames::Frames};
use std::sync::Arc;
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Rect, Sense, Stroke, TextureHandle, TextureOptions};

#[derive(Clone, Copy, PartialEq)]
pub enum Layer {
    Band,
    Level, // Gaussian level of the selected row
}

/// (frame-cache band id, frame index) of a layer at a step: bands 0..nb, the Gaussian level of row b is nb + 1 + b.
pub fn frame_id(d: &Dataset, layer: Layer, band: usize, step: usize) -> (usize, usize) {
    match layer {
        Layer::Level => (d.nb() + 1 + band, d.frame_of(band, step)),
        Layer::Band => (band, d.frame_of(band, step)),
    }
}

/// Visible part of the grid in [0, 1] x [0, 1] (u from the west edge, v from the south edge); the wheel zooms, right/middle drag pans.
#[derive(Clone, Copy, PartialEq)]
struct View([f32; 4]);

/// What the cached texture was drawn from: (band, frame, generation, scale, view, pixels, colour map, gamma, smooth, lo) as bits.
type TexKey = (usize, usize, u64, u32, [u32; 4], [usize; 2], Option<usize>, u32, u32, u32);

pub struct MapView {
    tex: Option<TextureHandle>,
    key: TexKey,
    view: View,
    anchor: Option<(usize, usize)>, // brush start cell (row, col), row 0 = south
    shown: Option<Arc<Vec<f32>>>,
}

pub struct MapIn<'a> {
    pub band: usize,
    pub step: usize,
    pub layer: Layer,
    pub selection: Option<[f32; 4]>, // lat0, lat1, lon0, lon1
    pub luts: &'a (Lut, Lut),        // (viridis, diverging)
    pub cmap: Option<(usize, &'a (Lut, Lut))>, // user-picked (one-sided, signed) colormaps (index in Lut::NAMES) replacing the default
    pub frames: &'a Frames,
    pub gen_id: u64,
    pub scale: f32, // colour limit of the band map
    pub lo: f32,    // lower colour limit of the level map
    pub gamma: f32,  // colour-curve exponent
    pub smooth: f32, // display blur, screen pixels (sigma)
}

/// What the user did on the map this frame.
pub enum Pick {
    Box([f32; 4]),
    Clear,
}

const OUTSIDE: Color32 = Color32::from_gray(58);

/// How values map to colour: `t(v)` in [0, 1] on `lut`, plus colorbar ticks.
struct Ramp {
    lut_div: bool,
    log: bool,
    lo: f32,
    hi: f32,
    gamma: f32, // colour-curve exponent: t = |u|^gamma on the scaled value u (1 = linear, < 1 stretches small values)
}

impl Ramp {
    fn t(&self, v: f32) -> f32 {
        match (self.lut_div, self.log) {
            (_, true) => (v.max(self.lo).log10() - self.lo.log10()) / (self.hi.log10() - self.lo.log10()),
            (true, _) => {
                let u = (v / self.hi).clamp(-1.0, 1.0);
                0.5 + 0.5 * u.signum() * u.abs().powf(self.gamma)
            }
            _ => ((v - self.lo) / (self.hi - self.lo)).clamp(0.0, 1.0).powf(self.gamma),
        }
    }
    fn ticks(&self) -> Vec<(f32, String)> {
        if self.log {
            let (a, b) = (self.lo.log10(), self.hi.log10());
            let step = nice_step(b - a, 4.0).max(1.0);
            let mut out = vec![];
            let mut e = (a / step).ceil() * step;
            while e <= b {
                out.push(((e - a) / (b - a), format!("1e{e:.0}")));
                e += step;
            }
            return out;
        }
        let (lo, hi) = if self.lut_div { (-self.hi, self.hi) } else { (self.lo, self.hi) };
        let step = nice_step(hi - lo, 5.0);
        let mut v = (lo / step).ceil() * step;
        let mut out = vec![];
        while v <= hi + 1e-6 {
            out.push((self.t(v), format!("{v:.2}").trim_end_matches('0').trim_end_matches('.').to_string()));
            v += step;
        }
        out
    }
}

fn decimals(step: f32) -> usize {
    if step >= 1.0 { 0 } else { (-step.log10()).ceil() as usize }
}

impl MapView {
    pub fn new() -> Self {
        Self { tex: None, key: (usize::MAX, 0, 0, 0, [0; 4], [0; 2], None, 0, 0, 0), view: View([0.0, 0.0, 1.0, 1.0]), anchor: None, shown: None }
    }
    pub fn reset_view(&mut self) {
        self.view = View([0.0, 0.0, 1.0, 1.0]);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, d: &Arc<Dataset>, a: &MapIn) -> Option<Pick> {
        let (h, w) = (d.h, d.w);
        let outer = ui.available_rect_before_wrap();
        let avail = Rect::from_min_max(outer.min + vec2(50.0, 24.0), outer.max - vec2(86.0, 22.0));
        let View([u0, v0, u1, v1]) = self.view;
        let aspect = d.m.aspect * (u1 - u0) / (v1 - v0);
        let size = if avail.width() / avail.height() > aspect { vec2(avail.height() * aspect, avail.height()) } else { vec2(avail.width(), avail.width() / aspect) };
        let mr = Rect::from_min_size(avail.min, size);
        let resp = ui.allocate_rect(outer, Sense::click_and_drag());
        let [lat0, lat1, lon0, lon1] = d.m.extent;
        let hover = resp.hover_pos().filter(|p| mr.contains(*p));

        if let Some(p) = hover {
            let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
            let f = ((-scroll * 0.004).exp() / zoom).clamp(0.5, 2.0);
            let (au, av) = (u0 + (p.x - mr.left()) / mr.width() * (u1 - u0), v0 + (mr.bottom() - p.y) / mr.height() * (v1 - v0));
            self.view = clamp_view([au - (au - u0) * f, av - (av - v0) * f, au + (u1 - au) * f, av + (v1 - av) * f], d);
        }
        if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
            let (du, dv) = (-resp.drag_delta().x / mr.width() * (u1 - u0), resp.drag_delta().y / mr.height() * (v1 - v0));
            self.view = clamp_view([u0 + du, v0 + dv, u1 + du, v1 + dv], d);
        }
        let View([u0, v0, u1, v1]) = self.view;

        let (band, frame) = frame_id(d, a.layer, a.band, a.step);
        let cached = a.frames.get(d, (a.gen_id, band, frame), true, ui.ctx());
        let ramp = match a.layer {
            Layer::Level => Ramp { lut_div: false, log: false, lo: a.lo, hi: a.scale, gamma: a.gamma },
            Layer::Band => Ramp { lut_div: true, log: false, lo: 0.0, hi: a.scale, gamma: a.gamma },
        };
        let luts = a.cmap.map_or(a.luts, |c| c.1);
        let lut = if ramp.lut_div { &luts.1 } else { &luts.0 };
        let bg = if a.cmap.is_some_and(|c| c.0 == 1) { Color32::BLACK } else { OUTSIDE };   // cells without data are black

        let px = [mr.width().round().max(1.0) as usize, mr.height().round().max(1.0) as usize];
        let key = (band, frame, a.gen_id, a.scale.to_bits(), self.view.0.map(f32::to_bits), px, a.cmap.map(|c| c.0), a.gamma.to_bits(), a.smooth.to_bits(), a.lo.to_bits());
        if let Some(vals) = cached.as_ref().filter(|_| key != self.key || self.tex.is_none()) {
            self.key = key;
            self.shown = cached.clone();
            let img = render(d, vals, self.view, px, bg, a.smooth, |v| lut.at(ramp.t(v)));
            match &mut self.tex {
                Some(t) => t.set(img, TextureOptions::NEAREST),
                None => self.tex = Some(ui.ctx().load_texture("map", img, TextureOptions::NEAREST)),
            }
        }

        let p = ui.painter_at(outer);
        let text = ui.visuals().text_color();
        let dim = Color32::from_gray(150);
        let small = FontId::proportional(12.0);
        let Some(tex) = self.tex.as_ref() else {
            p.text(mr.center(), Align2::CENTER_CENTER, "computing...", FontId::proportional(16.0), text);
            return None;
        };
        p.image(tex.id(), mr, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        let to_screen = |lat: f32, lon: f32| {
            let (u, v) = ((lon - lon0) / (lon1 - lon0), (lat - lat0) / (lat1 - lat0));
            pos2(mr.left() + (u - u0) / (u1 - u0) * mr.width(), mr.bottom() - (v - v0) / (v1 - v0) * mr.height())
        };
        let (vlat0, vlat1, vlon0, vlon1) = (lat0 + v0 * (lat1 - lat0), lat0 + v1 * (lat1 - lat0), lon0 + u0 * (lon1 - lon0), lon0 + u1 * (lon1 - lon0));
        let [gl, go] = if u1 - u0 > 0.99 && v1 - v0 > 0.99 { d.m.graticule } else { [nice_step(vlat1 - vlat0, 5.0), nice_step(vlon1 - vlon0, 5.0)] }; // manifest steps for the whole grid, adaptive when zoomed
        let line = Stroke::new(0.7, Color32::from_white_alpha(60));
        let mut lat = (vlat0 / gl).ceil() * gl;
        while lat <= vlat1 {
            let y = to_screen(lat, lon0).y;
            p.line_segment([pos2(mr.left(), y), pos2(mr.right(), y)], line);
            p.text(pos2(mr.left() - 5.0, y), Align2::RIGHT_CENTER, format!("{:.*}{}", decimals(gl), lat.abs(), if lat < -1e-4 { "S" } else if lat > 1e-4 { "N" } else { "" }), small.clone(), text);
            lat += gl;
        }
        let mut lon = (vlon0 / go).ceil() * go;
        while lon <= vlon1 {
            let x = to_screen(lat0, lon).x;
            p.line_segment([pos2(x, mr.top()), pos2(x, mr.bottom())], line);
            p.text(pos2(x, mr.bottom() + 4.0), Align2::CENTER_TOP, format!("{:.*}{}", decimals(go), lon.abs(), if lon < -1e-4 { "W" } else { "E" }), small.clone(), text);
            lon += go;
        }
        p.rect_stroke(mr, 0.0, Stroke::new(1.0, dim), egui::StrokeKind::Outside);
        if let Some(b) = a.selection {
            p.with_clip_rect(mr).rect_stroke(Rect::from_two_pos(to_screen(b[0], b[2]), to_screen(b[1], b[3])), 0.0, Stroke::new(1.5, Color32::from_rgb(255, 160, 40)), egui::StrokeKind::Middle);
        }

        let cb = Rect::from_min_size(pos2(mr.right() + 16.0, mr.top()), vec2(12.0, mr.height()));
        for i in 0..64 {
            let y0 = cb.top() + cb.height() * i as f32 / 64.0;
            p.rect_filled(Rect::from_min_max(pos2(cb.left(), y0), pos2(cb.right(), y0 + cb.height() / 64.0 + 0.5)), 0.0, lut.at(1.0 - (i as f32 + 0.5) / 64.0));
        }
        for (t, label) in ramp.ticks() {
            let y = cb.bottom() - t * cb.height();
            p.line_segment([pos2(cb.right(), y), pos2(cb.right() + 4.0, y)], Stroke::new(1.0, Color32::from_gray(150)));
            p.text(pos2(cb.right() + 6.0, y), Align2::LEFT_CENTER, label, small.clone(), text);
        }
        p.text(pos2(cb.left(), cb.top() - 4.0), Align2::LEFT_BOTTOM, &d.m.unit, small.clone(), dim);
        let title = if a.layer == Layer::Level {
            format!("level at spacing {} | frame {} of {} ({}){}", d.bands[a.band], frame + 1, d.frames[a.band], d.fmt_time(frame * d.steps[a.band]), if cached.is_none() { "  computing..." } else { "" })
        } else {
            format!("timescale {} | frame {} of {} ({}){}", d.bands[a.band], frame + 1, d.frames[a.band], d.fmt_time(frame * d.steps[a.band]), if cached.is_none() { "  computing..." } else { "" })
        };
        p.text(pos2(mr.left(), outer.top() + 2.0), Align2::LEFT_TOP, title, FontId::proportional(13.0), text);

        let cell = |pos: egui::Pos2| {
            let (u, v) = (u0 + (pos.x - mr.left()) / mr.width() * (u1 - u0), v0 + (mr.bottom() - pos.y) / mr.height() * (v1 - v0));
            ((v * h as f32).floor().clamp(0.0, h as f32 - 1.0) as usize, (u * w as f32).floor().clamp(0.0, w as f32 - 1.0) as usize)
        };
        let bounds = |(r0, c0): (usize, usize), (r1, c1): (usize, usize)| {
            let (dl, dg) = ((lat1 - lat0) / h as f32, (lon1 - lon0) / w as f32);
            [lat0 + r0.min(r1) as f32 * dl, lat0 + (r0.max(r1) + 1) as f32 * dl, lon0 + c0.min(c1) as f32 * dg, lon0 + (c0.max(c1) + 1) as f32 * dg]
        };
        let mut out = None;
        if resp.drag_started_by(egui::PointerButton::Primary) {
            self.anchor = resp.interact_pointer_pos().filter(|p| mr.contains(*p)).map(cell);
        }
        if let Some(anchor) = self.anchor
            && resp.dragged_by(egui::PointerButton::Primary)
            && let Some(pos) = resp.interact_pointer_pos()
        {
            out = Some(Pick::Box(bounds(anchor, cell(pos))));
        }
        if resp.drag_stopped() {
            self.anchor = None;
        }
        if resp.double_clicked() {
            out = Some(Pick::Clear);
        }
        if let Some(hp) = hover {
            let (r, c) = cell(hp);
            let k = d.grid_to_valid[r * w + c];
            let val = if k < 0 { "no data".to_string() } else { self.shown.as_ref().map_or("...".into(), |f| format!("{:+.3} {}", f[k as usize], d.m.unit)) };
            let (la, lo) = (d.lat_of_row(r), d.lon_of_col(c));
            resp.on_hover_text(format!("{:.4}{} {:.4}{}\n{val}", la.abs(), if la < 0.0 { "S" } else { "N" }, lo.abs(), if lo < 0.0 { "W" } else { "E" }));
        }
        out
    }
}

/// Keep the view inside the grid and at least 8 cells wide.
fn clamp_view(v: [f32; 4], d: &Dataset) -> View {
    let fit = |a: f32, b: f32, n: usize| {
        let span = (b - a).clamp(8.0 / n as f32, 1.0);
        let a = a.clamp(0.0, 1.0 - span);
        (a, a + span)
    };
    let (u0, u1) = fit(v[0], v[2], d.w);
    let (v0, v1) = fit(v[1], v[3], d.h);
    View([u0, v0, u1, v1])
}

/// Colours of the visible part at screen resolution: where a pixel covers several cells it shows the value of largest magnitude.
fn render(d: &Dataset, vals: &[f32], View([u0, v0, u1, v1]): View, px: [usize; 2], bg: Color32, smooth: f32, colour: impl Fn(f32) -> Color32 + Sync) -> egui::ColorImage {
    use rayon::prelude::*;
    let (w, h) = (d.w as f32, d.h as f32);
    let mut pix = vec![f32::NAN; px[0] * px[1]];
    pix.par_chunks_mut(px[0]).enumerate().for_each(|(y, row)| {
        let (va, vb) = (v1 - (y + 1) as f32 / px[1] as f32 * (v1 - v0), v1 - y as f32 / px[1] as f32 * (v1 - v0));
        let (r0, r1) = ((va * h).floor() as usize, ((vb * h).ceil() as usize).max((va * h).floor() as usize + 1).min(d.h));
        for (x, out) in row.iter_mut().enumerate() {
            let (ua, ub) = (u0 + x as f32 / px[0] as f32 * (u1 - u0), u0 + (x + 1) as f32 / px[0] as f32 * (u1 - u0));
            let (c0, c1) = ((ua * w).floor() as usize, ((ub * w).ceil() as usize).max((ua * w).floor() as usize + 1).min(d.w));
            let mut best: Option<f32> = None;
            for r in r0..r1 {
                for &k in &d.grid_to_valid[r * d.w + c0..r * d.w + c1] {
                    if k >= 0 && best.is_none_or(|b| vals[k as usize].abs() > b.abs()) {
                        best = Some(vals[k as usize]);
                    }
                }
            }
            if let Some(v) = best {
                *out = v;
            }
        }
    });
    if smooth > 0.05 {
        blur(&mut pix, px, smooth);
    }
    egui::ColorImage::new(px, pix.into_iter().map(|v| if v.is_nan() { bg } else { colour(v) }).collect())
}

/// Gaussian blur of the data pixels only (NaN = no data is neither read nor filled), separable, sigma in pixels.
fn blur(pix: &mut [f32], [w, h]: [usize; 2], sigma: f32) {
    use rayon::prelude::*;
    let r = (3.0 * sigma).ceil() as isize;
    let k: Vec<f32> = (-r..=r).map(|i| (-((i * i) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let pass = |src: &[f32], dst: &mut [f32], len: usize, stride: usize, lines: usize, line_stride: usize| {
        let at = |l: usize, i: usize| src[l * line_stride + i * stride];
        let out: Vec<(usize, Vec<f32>)> = (0..lines).into_par_iter().map(|l| {
            (l, (0..len).map(|i| {
                if at(l, i).is_nan() {
                    return f32::NAN;
                }
                let (mut s, mut ws) = (0.0, 0.0);
                for (j, kw) in (-r..=r).zip(&k) {
                    let q = i as isize + j;
                    if q >= 0 && (q as usize) < len && !at(l, q as usize).is_nan() {
                        s += kw * at(l, q as usize);
                        ws += kw;
                    }
                }
                s / ws
            }).collect())
        }).collect();
        for (l, row) in out {
            for (i, v) in row.into_iter().enumerate() {
                dst[l * line_stride + i * stride] = v;
            }
        }
    };
    let mut tmp = pix.to_vec();
    pass(pix, &mut tmp, w, 1, h, w);
    pass(&tmp, pix, h, w, w, 1);
}
