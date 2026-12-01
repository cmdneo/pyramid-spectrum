//! Spectrogram panels: one band x time heatmap per shown area, stacked, sharing a zoomable time axis with date ticks, events, edge zones and colorbars.
use super::colormap::Lut;
use crate::data::{Dataset, Spec};
use chrono::{Datelike, Duration, NaiveDateTime, Timelike};
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontId, Rect, Sense, Stroke, TextureHandle, TextureOptions};

pub struct Sel {
    pub step: usize,
    pub band: usize,
}

/// What the spectrogram colours show.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Mode {
    #[default]
    Size,     // band size (RMS over the area), log scale, each row scaled to its own range: the raw spectrogram
    Relative, // size relative to the row's median (log2), each row scaled to its own range
    Mean,     // signed mean of the band over the area, each row scaled to its own range
    Level,    // mean of the Gaussian level over the area, each row scaled to its own range
}

pub struct SpectroView {
    pub t0: f64,
    pub t1: f64,
    tex: Option<TextureHandle>,
    key: (u64, u64, usize, Mode, u64),
}

const LEFT: f32 = 118.0;
const RIGHT: f32 = 80.0;
const TOP: f32 = 50.0;
const BOTTOM: f32 = 30.0;
const MIN_SPAN: f64 = 20.0;

/// Round `range / n` to 1, 2 or 5 times a power of ten.
pub fn nice_step(range: f32, n: f32) -> f32 {
    let raw = range / n.max(1.0);
    let p = 10f32.powf(raw.log10().floor());
    p * [1.0, 2.0, 5.0, 10.0].into_iter().find(|m| m * p >= raw).unwrap()
}

#[derive(Clone, Copy)]
enum Unit {
    Hours(i64),
    Days(i64),
    Months(u32),
    Years(i32),
}

/// Tick positions (base steps) and labels for the visible span [t0, t1]; the unit adapts so there are about ten ticks (hours up to decades).
pub fn date_ticks(start: NaiveDateTime, step_hours: i64, t0: f64, t1: f64) -> Vec<(f64, String)> {
    use Unit::*;
    let at = |s: f64| start + Duration::minutes((s * step_hours as f64 * 60.0) as i64);
    let hrs = (t1 - t0) * step_hours as f64;
    let ladder = [Hours(1), Hours(3), Hours(6), Hours(12), Days(1), Days(2), Days(7), Days(14), Months(1), Months(3), Months(6), Years(1), Years(2), Years(5), Years(10), Years(20)];
    let nominal = |u: Unit| match u { Hours(n) => n as f64, Days(n) => 24.0 * n as f64, Months(n) => 730.0 * n as f64, Years(n) => 8766.0 * n as f64 };
    let unit = ladder.into_iter().find(|&u| hrs / nominal(u) <= 10.0).unwrap_or(Years(20));
    let (a, b) = (at(t0.max(0.0)), at(t1));
    let mut times: Vec<(NaiveDateTime, String)> = vec![];
    match unit {
        Hours(n) => {
            let mut t = a.date().and_hms_opt(0, 0, 0).unwrap();
            while t <= b {
                if t.hour() as i64 % n == 0 {
                    times.push((t, if t.hour() == 0 { t.format("%a %-d %b").to_string() } else { t.format("%H:00").to_string() }));
                }
                t += Duration::hours(1);
            }
        }
        Days(n) => {
            let mut t = a.date().and_hms_opt(0, 0, 0).unwrap();
            while t <= b {
                if (t.date().num_days_from_ce() as i64).rem_euclid(n) == 0 {
                    times.push((t, if t.ordinal() == 1 { t.format("%a %-d %b %Y").to_string() } else { t.format("%a %-d %b").to_string() }));
                }
                t += Duration::days(1);
            }
        }
        Months(n) => {
            for y in a.year()..=b.year() {
                for m in (1..=12).filter(|m| (m - 1) % n == 0) {
                    let t = chrono::NaiveDate::from_ymd_opt(y, m, 1).unwrap().and_hms_opt(0, 0, 0).unwrap();
                    times.push((t, if m == 1 { y.to_string() } else { t.format("%b").to_string() }));
                }
            }
        }
        Years(n) => {
            for y in a.year()..=b.year() + 1 {
                if y % n == 0 {
                    times.push((chrono::NaiveDate::from_ymd_opt(y, 1, 1).unwrap().and_hms_opt(0, 0, 0).unwrap(), y.to_string()));
                }
            }
        }
    }
    times.into_iter().map(|(t, l)| ((t - start).num_minutes() as f64 / (60.0 * step_hours as f64), l)).filter(|(x, _)| *x >= t0 && *x <= t1).collect()
}

impl SpectroView {
    pub fn new(n: usize) -> Self {
        Self { t0: 0.0, t1: n as f64, tex: None, key: (0, 0, 0, Mode::Size, 0) }
    }
    pub fn reset(&mut self, n: usize) {
        (self.t0, self.t1) = (0.0, n as f64);
    }
    fn clamp(&mut self, n: f64) {
        let span = (self.t1 - self.t0).clamp(MIN_SPAN.min(n), n);
        self.t0 = self.t0.clamp(0.0, n - span);
        self.t1 = self.t0 + span;
    }

    /// Draws the spectrogram of one area (`None` while it computes); `rev` changes whenever the data does. Returns true if the user clicked or dragged in it.
    #[allow(clippy::too_many_arguments)]
    pub fn ui(&mut self, ui: &mut egui::Ui, d: &Dataset, spec: Option<&Spec>, label: &str, rev: u64, mode: Mode, sel: &mut Sel, lut: &Lut, div: &Lut) -> bool {
        let (n, nb) = (d.m.n_steps, d.nb());
        let spec = spec.filter(|s| s.size.len() == nb * n && s.rel.len() == nb * n && s.mean.len() == nb * n); // rows of another ladder or dataset are not drawn
        let outer = ui.available_rect_before_wrap();
        let pr = Rect::from_min_max(outer.min + vec2(LEFT, TOP), outer.max - vec2(RIGHT, BOTTOM));
        let resp = ui.allocate_rect(outer, Sense::click_and_drag());
        let rowh = pr.height() / nb as f32;
        let to_x = |t: f64, s: &Self| pr.left() + ((t - s.t0) / (s.t1 - s.t0)) as f32 * pr.width();
        let to_t = |x: f32, s: &Self| s.t0 + ((x - pr.left()) / pr.width()) as f64 * (s.t1 - s.t0);
        let band_at = |y: f32| ((y - pr.top()) / rowh).floor().clamp(0.0, nb as f32 - 1.0) as usize;
        let hover = resp.hover_pos().filter(|p| pr.contains(*p));

        if let Some(p) = hover {
            let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let f = (-scroll.y as f64 * 0.004).exp() / zoom as f64;
            let anchor = to_t(p.x, self);
            self.t0 = anchor - (anchor - self.t0) * f;
            self.t1 = anchor + (self.t1 - anchor) * f;
            let dt = -scroll.x as f64 / pr.width() as f64 * (self.t1 - self.t0);
            self.t0 += dt;
            self.t1 += dt;
        }
        if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
            let dt = -resp.drag_delta().x as f64 / pr.width() as f64 * (self.t1 - self.t0);
            self.t0 += dt;
            self.t1 += dt;
        }
        if resp.double_clicked_by(egui::PointerButton::Primary) {
            self.reset(n);
        }
        self.clamp(n as f64);
        let mut clicked = false;
        if resp.is_pointer_button_down_on()
            && ui.input(|i| i.pointer.primary_down())
            && let Some(p) = resp.interact_pointer_pos()
        {
            sel.step = to_t(p.x, self).round().clamp(0.0, n as f64 - 1.0) as usize;
            sel.band = band_at(p.y);
            clicked = true;
        }

        let w = pr.width().round().max(1.0) as usize;
        let key = (self.t0.to_bits(), self.t1.to_bits(), w, mode, rev);
        if key != self.key || self.tex.is_none() {
            self.key = key;
            let px = spec.map_or_else(|| vec![Color32::from_gray(35); w * nb], |sp| self.pixels(sp, n, nb, w, mode, if mode == Mode::Mean { div } else { lut }));
            self.tex = Some(ui.ctx().load_texture("spec", egui::ColorImage::new([w, nb], px), TextureOptions::NEAREST));
        }

        let p = ui.painter_at(outer);
        let text = ui.visuals().text_color();
        let dim = Color32::from_gray(150);
        let small = FontId::proportional(12.0);
        p.image(self.tex.as_ref().unwrap().id(), pr, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        let clip = p.with_clip_rect(pr);
        for (b, &e) in d.edge_steps.iter().enumerate() {
            let e = if mode == Mode::Level { if b == 0 { 0 } else { d.edge_steps[b - 1] } } else { e }; // a level reaches back through the kernels below it only
            for (a, z) in [(0.0, e as f64), ((n - e.min(n)) as f64, n as f64)] {
                let r = Rect::from_min_max(pos2(to_x(a, self), pr.top() + b as f32 * rowh), pos2(to_x(z, self), pr.top() + (b + 1) as f32 * rowh)).intersect(pr);
                if r.width() <= 0.0 { continue; }
                clip.rect_filled(r, 0.0, Color32::from_white_alpha(25));
                let hatch = clip.with_clip_rect(r);
                let mut x = r.left() - r.height();
                while x < r.right() {
                    hatch.line_segment([pos2(x, r.bottom()), pos2(x + r.height(), r.top())], Stroke::new(1.0, Color32::from_white_alpha(45)));
                    x += 7.0;
                }
            }
        }
        for b in 0..=nb {
            let y = pr.top() + b as f32 * rowh;
            p.line_segment([pos2(pr.left(), y), pos2(pr.right(), y)], Stroke::new(1.0, Color32::from_black_alpha(160)));
        }
        for (b, name) in d.bands.iter().enumerate() {
            p.text(pos2(pr.left() - 8.0, pr.top() + (b as f32 + 0.5) * rowh), Align2::RIGHT_CENTER, name, small.clone(), if b == sel.band { Color32::WHITE } else { text });
        }
        p.rect_stroke(pr, 0.0, Stroke::new(1.0, dim), egui::StrokeKind::Outside);
        let tag = p.text(pr.left_top() + vec2(6.0, 4.0), Align2::LEFT_TOP, label, FontId::proportional(12.0), Color32::WHITE);
        p.rect_filled(tag.expand(2.0), 2.0, Color32::from_black_alpha(150));
        p.text(tag.left_top(), Align2::LEFT_TOP, label, FontId::proportional(12.0), Color32::WHITE);
        p.rect_stroke(Rect::from_min_size(pos2(pr.left(), pr.top() + sel.band as f32 * rowh), vec2(pr.width(), rowh)), 0.0, Stroke::new(1.5, Color32::from_rgb(255, 160, 40)), egui::StrokeKind::Inside);

        if let Some(sp) = spec { // every row has its own colour range: a framed colour strip over the full row height, upper end orange, lower end blue
            let bar = if mode == Mode::Mean { div } else { lut };
            let short = |v: f32| if v.abs() < 0.1 { format!("{v:.3}") } else if v.abs() < 100.0 { format!("{v:.2}") } else { format!("{v:.0}") };
            for b in 0..nb {
                let (top, bottom) = (pr.top() + b as f32 * rowh, pr.top() + (b + 1) as f32 * rowh);
                let (hi, mid, lo) = match mode {
                    Mode::Size => (short(10f32.powf(sp.scale.size[b][1])), String::new(), short(10f32.powf(sp.scale.size[b][0]))),
                    Mode::Relative => (format!("x{}", short(sp.scale.rel[b].exp2())), "x1".into(), format!("x{}", short((-sp.scale.rel[b]).exp2()))),
                    Mode::Mean => (format!("+{}", short(sp.scale.mean[b])), "0".into(), format!("-{}", short(sp.scale.mean[b]))),
                    Mode::Level => (short(sp.scale.level[b][1]), String::new(), short(sp.scale.level[b][0])),
                };
                let x = pr.right() + 10.0;
                p.rect(Rect::from_min_max(pos2(x, top + 2.0), pos2(x + 58.0, bottom - 2.0)), 4.0, Color32::from_white_alpha(12), Stroke::new(1.0, Color32::from_white_alpha(45)), egui::StrokeKind::Inside);
                let (y0, y1) = (top + 5.0, bottom - 5.0);
                for k in 0..24 {
                    let (a, c) = (y0 + (y1 - y0) * k as f32 / 24.0, y0 + (y1 - y0) * (k + 1) as f32 / 24.0);
                    p.rect_filled(Rect::from_min_max(pos2(x + 6.0, a), pos2(x + 14.0, c + 0.5)), 0.0, bar.at(1.0 - (k as f32 + 0.5) / 24.0));
                }
                p.text(pos2(x + 20.0, top + 4.0), Align2::LEFT_TOP, hi, FontId::proportional(11.0), Color32::from_rgb(255, 176, 96));
                p.text(pos2(x + 20.0, (top + bottom) / 2.0), Align2::LEFT_CENTER, mid, FontId::proportional(10.0), dim);
                p.text(pos2(x + 20.0, bottom - 4.0), Align2::LEFT_BOTTOM, lo, FontId::proportional(11.0), Color32::from_rgb(120, 180, 255));
            }
            let unit = match mode { Mode::Size => d.m.unit.clone(), Mode::Relative => "x median".into(), Mode::Mean => format!("mean {}", d.m.unit), Mode::Level => format!("level mean {}", d.m.unit) };
            p.text(pos2(outer.right() - 2.0, pr.bottom() + 4.0), Align2::RIGHT_TOP, unit, FontId::proportional(11.0), dim); // right-aligned: long units never run off the window
        }

        for (t, label) in date_ticks(d.start, d.m.step_hours, self.t0, self.t1) {
            let x = to_x(t, self);
            p.line_segment([pos2(x, pr.bottom()), pos2(x, pr.bottom() + 5.0)], Stroke::new(1.0, dim));
            p.text(pos2(x, pr.bottom() + 6.0), Align2::CENTER_TOP, label, small.clone(), text);
        }
        let mut lanes = [f32::MIN; 3];
        for ev in &d.m.events {
            let x = to_x(ev.step as f64, self);
            if x < pr.left() || x > pr.right() { continue; }
            let g = p.layout_no_wrap(ev.label.clone(), FontId::proportional(11.0), text);
            let lane = lanes.iter().position(|&end| end < x - 3.0);
            let top = pr.top() - lane.map_or(0.0, |l| 14.0 * (l + 1) as f32);
            p.line_segment([pos2(x, top), pos2(x, pr.bottom())], Stroke::new(1.0, Color32::from_white_alpha(110)));
            if let Some(l) = lane {
                let wd = g.size().x;
                let lx = if x + 2.0 + wd > outer.right() { x - 2.0 - wd } else { x + 2.0 };
                lanes[l] = lx + wd;
                p.galley(pos2(lx, top), g, text);
            }
        }
        let sx = to_x(sel.step as f64, self);
        if sx >= pr.left() && sx <= pr.right() {
            p.line_segment([pos2(sx, pr.top()), pos2(sx, pr.bottom())], Stroke::new(1.5, Color32::WHITE));
        }

        if let Some(h) = hover {
            let band = band_at(h.y);
            let step = (to_t(h.x, self).floor().max(0.0) as usize).min(n - 1);
            p.line_segment([pos2(h.x, pr.top()), pos2(h.x, pr.bottom())], Stroke::new(1.0, Color32::from_white_alpha(90)));
            if let Some(sp) = spec {
                let i = band * n + step;
                let e = d.edge_steps[band];
                let edge = if step < e || step + e >= n { "\nedge zone: unreliable" } else { "" };
                resp.on_hover_text(format!("{}  |  timescale {}\nband size {:.3} {} ({:.2}x median), signed mean {:+.3}, level mean {:.3}{edge}", d.fmt_time(step), d.bands[band], sp.size[i], d.m.unit, sp.rel[i].exp2(), sp.mean[i], sp.level[i]));
            }
        }
        clicked
    }

    /// One colour per (pixel column, band): the mean of the displayed value over the steps that pixel covers.
    fn pixels(&self, sp: &Spec, n: usize, nb: usize, w: usize, mode: Mode, lut: &Lut) -> Vec<Color32> {
        let sc = &sp.scale;
        let mut px = Vec::with_capacity(w * nb);
        for b in 0..nb {
            for x in 0..w {
                let a = self.t0 + (self.t1 - self.t0) * x as f64 / w as f64;
                let e = self.t0 + (self.t1 - self.t0) * (x + 1) as f64 / w as f64;
                let i0 = (a.floor() as usize).min(n - 1);
                let i1 = (e.ceil() as usize).max(i0 + 1).min(n);
                let (row, cnt) = (b * n, (i1 - i0) as f32);
                let avg = |v: &[f32]| v[row + i0..row + i1].iter().sum::<f32>() / cnt;
                px.push(lut.at(match mode {
                    Mode::Size => (sp.size[row + i0..row + i1].iter().map(|s| s.max(1e-12).log10()).sum::<f32>() / cnt - sc.size[b][0]) / (sc.size[b][1] - sc.size[b][0]),
                    Mode::Relative => (avg(&sp.rel) / sc.rel[b] + 1.0) / 2.0,
                    Mode::Mean => (avg(&sp.mean) / sc.mean[b] + 1.0) / 2.0,
                    Mode::Level => (avg(&sp.level) - sc.level[b][0]) / (sc.level[b][1] - sc.level[b][0]),
                }));
            }
        }
        px
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    fn start() -> NaiveDateTime {
        NaiveDate::from_ymd_opt(2000, 1, 1).unwrap().and_hms_opt(0, 0, 0).unwrap()
    }
    #[test]
    fn nice_steps() {
        assert_eq!(nice_step(1.3, 5.0), 0.5);
        assert_eq!(nice_step(10.0, 5.0), 2.0);
    }
    #[test]
    fn year_ticks_for_daily_data() {
        let t = date_ticks(start(), 24, 0.0, 8766.0);
        assert!((5..=12).contains(&t.len()), "{t:?}");
    }
    #[test]
    fn day_ticks_show_the_weekday() {
        let t = date_ticks(start(), 24, 0.0, 12.0);
        assert!(!t.is_empty() && t.iter().all(|(_, l)| ["Mon ", "Tue ", "Wed ", "Thu ", "Fri ", "Sat ", "Sun "].iter().any(|d| l.starts_with(d))), "{t:?}");
        let hours = date_ticks(start(), 24, 0.0, 3.0); // hour ticks: the midnight tick carries the weekday too (2000-01-01 was a Saturday)
        assert!(hours.iter().any(|(_, l)| l == "Sat 1 Jan"), "{hours:?}");
    }
    #[test]
    fn hourly_ticks_show_hours() {
        let t = date_ticks(start(), 1, 24.0 * 40.0, 24.0 * 42.0);
        assert!(t.iter().any(|(_, l)| l.ends_with(":00")), "{t:?}");
        assert!(t.iter().all(|(x, _)| (24.0 * 40.0..=24.0 * 42.0).contains(x)));
    }
    #[test]
    fn six_hourly_ticks_in_steps() {
        let t = date_ticks(start(), 6, 0.0, 8.0);
        assert_eq!(t[0], (0.0, "Sat 1 Jan".to_string()));
        assert!(t.iter().any(|(x, l)| *x == 2.0 && l == "12:00"), "{t:?}");
    }
}
