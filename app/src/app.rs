//! The viewer: toolbar, spectrogram and map linked by one selected time step and area.
use crate::{data::{self, Dataset, Spec}, view::{colormap, map, play, spectro}, work::{frames, job}};
use eframe::egui::{self, Key};
use std::{path::PathBuf, sync::{atomic::{AtomicUsize, Ordering::Relaxed}, Arc}};

/// "7,13,4" -> [7, 13, 4]; entries that are not numbers are skipped.
fn parse_ladder(s: &str) -> Vec<usize> {
    s.split(',').filter_map(|x| x.trim().parse().ok()).collect()
}

fn join_ladder(l: &[usize]) -> String {
    l.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",")
}

/// Job ids: the whole domain and the selected area.
const DOMAIN: u32 = 0;
const SELECTION: u32 = 1;

/// What the control rows asked for this frame; applied after they are drawn.
#[derive(Default)]
struct Actions {
    pick: Option<Option<[f32; 4]>>, // a new selection (None = whole domain)
    apply: bool,
}

pub struct App {
    d: Arc<Dataset>,
    mode: spectro::Mode,
    layer: map::Layer,
    selection: Option<[f32; 4]>, // lat0, lat1, lon0, lon1; None = whole domain
    cells: usize,                // valid cells in the selection
    spec_all: Option<Spec>,
    spec_sel: Option<Spec>,
    rev: u64,
    sel: spectro::Sel,
    spectro: spectro::SpectroView,
    map: map::MapView,
    play: play::Play,
    jobs: job::Jobs,
    luts: (colormap::Lut, colormap::Lut),
    cmap: (usize, Option<(colormap::Lut, colormap::Lut)>),
    gamma: f32,
    smooth: f32,
    limits: std::collections::HashMap<(u64, usize), (f32, f32)>, // percentile colour limit of each (generation, band) map
    frames: frames::Frames,
    gen_id: u64,
    ladder_text: String,
    ladder_err: Option<String>,
    progress: Arc<AtomicUsize>,
    scales: Vec<f32>,
}

impl App {
    pub fn new(ctx: &egui::Context, dir: PathBuf) -> anyhow::Result<Self> {
        let d = Arc::new(Dataset::load(&dir)?);
        let mut app = Self {
            mode: spectro::Mode::default(), layer: map::Layer::Band,
            selection: None, cells: 0, spec_all: None, spec_sel: None, rev: 1, sel: spectro::Sel { step: 0, band: 0 }, spectro: spectro::SpectroView::new(1), map: map::MapView::new(),
            play: play::Play::new(), jobs: job::Jobs::new(), luts: (colormap::Lut::viridis(), colormap::Lut::diverging()), cmap: (0, colormap::Lut::named(0)), gamma: 0.5, smooth: 1.0, limits: Default::default(), frames: Default::default(), gen_id: 1,
            ladder_text: String::new(), ladder_err: None, progress: Arc::default(), scales: vec![], d,
        };
        app.reset(ctx);
        Ok(app)
    }

    /// Fresh dataset-dependent state: whole domain, time in the middle.
    fn reset(&mut self, ctx: &egui::Context) {
        self.ladder_text = join_ladder(&self.d.strides);
        self.new_generation();
        self.spectro = spectro::SpectroView::new(self.d.m.n_steps);
        self.map = map::MapView::new();
        self.sel = spectro::Sel { step: self.d.m.n_steps / 2, band: 1.min(self.d.nb() - 1) };
        self.scales.clear();
        self.limits.clear();
        self.selection = None;
        self.clear_specs();
        self.recompute_all(ctx);
    }

    /// Rows computed for another ladder or dataset must never be drawn or indexed with the new band count.
    fn clear_specs(&mut self) {
        (self.spec_all, self.spec_sel) = (None, None);
        self.rev += 1;
    }

    fn new_generation(&mut self) {
        self.gen_id += 1;
        self.frames.clear();
    }

    /// The whole domain: disk-cached rows with a progress bar.
    fn recompute_domain(&mut self, ctx: &egui::Context) {
        self.progress.store(0, Relaxed);
        self.jobs.start_domain(DOMAIN, &self.d, self.progress.clone(), ctx);
    }

    /// Colour limits of the current map layer: (1st percentile of the values, 99.9th percentile of the nonzero |value|) over 12 frames spread over the record
    /// (None until those frames are computed).
    fn layer_limits(&mut self, ctx: &egui::Context) -> Option<(f32, f32)> {
        let id = map::frame_id(&self.d, self.layer, self.sel.band, 0).0;
        let key = (self.gen_id, id);
        if let Some(&l) = self.limits.get(&key) {
            return Some(l);
        }
        let nf = self.d.frames[self.sel.band];
        let got: Vec<_> = (0..12).map(|j| self.frames.get(&self.d, (self.gen_id, id, ((j as f32 + 0.5) / 12.0 * nf as f32) as usize), false, ctx)).collect();
        if got.iter().any(Option::is_none) {
            return None;
        }
        let pool: Vec<f32> = got.iter().flatten().flat_map(|f| f.iter().step_by((f.len() / 40_000).max(1)).copied()).collect();
        let nz: Vec<f32> = pool.iter().map(|v| v.abs()).filter(|v| *v > 0.0).collect();
        let hi = if nz.is_empty() { 0.0 } else { data::percentile(&nz, 99.9) };
        (hi > 0.0).then(|| *self.limits.entry(key).or_insert((data::percentile(&pool, 1.0), hi)))
    }

    /// Replace the selection (None = whole domain): the pyramid runs on the selected valid cells only, on a background thread.
    fn select(&mut self, ctx: &egui::Context, bounds: Option<[f32; 4]>) {
        self.selection = bounds;
        self.spec_sel = None;
        self.rev += 1;
        match bounds {
            None => self.jobs.cancel(SELECTION),
            Some(b) => {
                let cells = self.d.cells_in(b);
                self.cells = cells.len();
                if cells.is_empty() { self.jobs.cancel(SELECTION) } else { self.jobs.start(SELECTION, &self.d, cells, ctx) }
            }
        }
    }

    fn recompute_all(&mut self, ctx: &egui::Context) {
        self.recompute_domain(ctx);
        self.select(ctx, self.selection);
    }

    /// Apply the ladder in the text field: new strides, everything recomputed.
    fn apply_ladder(&mut self, ctx: &egui::Context) {
        match self.d.with_ladder(parse_ladder(&self.ladder_text)) {
            Ok(d) => {
                self.ladder_err = None;
                self.replace_dataset(d, ctx);
            }
            Err(e) => self.ladder_err = Some(e.to_string()),
        }
    }

    /// Continue with a variant of the current dataset (other ladder): every cached row and colour limit belongs to the old one.
    fn replace_dataset(&mut self, d: Dataset, ctx: &egui::Context) {
        self.d = Arc::new(d);
        self.scales.clear();
        self.limits.clear();
        self.clear_specs();
        self.sel.band = self.sel.band.min(self.d.nb() - 1);
        self.new_generation();
        self.recompute_all(ctx);
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let mut act = Actions::default();
        ui.horizontal_wrapped(|ui| self.data_row(ui));
        ui.horizontal(|ui| self.map_row(ui));
        ui.horizontal_wrapped(|ui| self.area_row(ui, &mut act));
        if let Some(b) = act.pick {
            self.select(ui.ctx(), b);
        }
        if act.apply {
            self.apply_ladder(ui.ctx());
        }
    }

    /// Row 1, data: dataset description, spectrogram scale, background work.
    fn data_row(&mut self, ui: &mut egui::Ui) {
        ui.strong(&self.d.m.dataset);
        ui.separator();
        ui.label(&self.d.m.resolution);
        ui.separator();
        ui.label(format!("every {}", data::fmt_hours(self.d.m.step_hours)));
        ui.separator();
        ui.label("spectrogram:");
        ui.radio_value(&mut self.mode, spectro::Mode::Size, "raw size").on_hover_text("Band size E_i(t), log scale");
        ui.radio_value(&mut self.mode, spectro::Mode::Relative, "relative to median").on_hover_text("Size relative to the row's median (log2)");
        ui.radio_value(&mut self.mode, spectro::Mode::Mean, "signed mean").on_hover_text("Signed mean of the band: red above, blue below");
        ui.radio_value(&mut self.mode, spectro::Mode::Level, "level mean").on_hover_text("Gaussian level G_i: area mean");
        ui.separator();
        if ui.button(if self.play.playing { "Pause" } else { "Play" }).on_hover_text("Space").clicked() {
            self.play.playing ^= true;
        }
        ui.add(egui::Slider::new(&mut self.play.speed, 0.5..=60.0).logarithmic(true).suffix(" steps/s")).on_hover_text("Playback speed");
        if let Some(f) = self.domain_progress() {
            ui.add(egui::ProgressBar::new(f).desired_width(160.0).text("whole-domain rows"));
        }
        if self.jobs.busy() {
            ui.spinner();
        }
    }

    /// Row 2, map: what the map shows and how it is coloured.
    fn map_row(&mut self, ui: &mut egui::Ui) {
        ui.label("map:");
        ui.radio_value(&mut self.layer, map::Layer::Band, "band").on_hover_text("Laplacian band: L_i = G_i - up(G_(i+1))");
        ui.radio_value(&mut self.layer, map::Layer::Level, "level").on_hover_text("Gaussian level: G_i");
        ui.separator();
        egui::ComboBox::from_id_salt("cmap").selected_text(format!("colours: {}", colormap::Lut::NAMES[self.cmap.0])).show_ui(ui, |ui| {
            for (i, n) in colormap::Lut::NAMES.iter().enumerate() {
                if ui.selectable_label(self.cmap.0 == i, *n).clicked() {
                    self.cmap = (i, colormap::Lut::named(i));
                }
            }
        }).response.on_hover_text("Colours: band / level");
        ui.add(egui::Slider::new(&mut self.gamma, 0.2..=1.5).text("curve")).on_hover_text("Colour curve exponent (1 = linear)");
        ui.add(egui::Slider::new(&mut self.smooth, 0.0..=4.0).text("smooth")).on_hover_text("Map blur in screen pixels");
    }

    /// Row 3, area, time and strides: region and selection, playback, ladder.
    fn area_row(&mut self, ui: &mut egui::Ui, act: &mut Actions) {
        ui.label("area:");
        let current = self.d.m.regions.iter().find(|r| self.selection == Some(r.bounds)).map(|r| r.name.as_str());
        let text = match (self.selection, current) {
            (None, _) => "Whole domain",
            (_, Some(name)) => name,
            _ => "custom box",
        };
        ui.add_enabled_ui(!self.d.m.regions.is_empty(), |ui| {
            egui::ComboBox::from_id_salt("regions").width(150.0).selected_text(text).show_ui(ui, |ui| {
                if ui.selectable_label(self.selection.is_none(), "Whole domain").clicked() {
                    act.pick = Some(None);
                }
                for r in &self.d.m.regions {
                    if ui.selectable_label(current == Some(r.name.as_str()), &r.name).clicked() {
                        act.pick = Some(Some(r.bounds));
                    }
                }
            }).response.on_hover_text("Named areas, or drag a box on the map");
        });
        ui.label(match self.selection {
            Some(_) => format!("{} cells", self.cells),
            None => "all cells".into(),
        });
        if ui.add_enabled(self.selection.is_some(), egui::Button::new("Clear selection")).clicked() {
            act.pick = Some(None);
        }
        ui.separator();
        self.ladder_controls(ui, act);
    }

    fn ladder_controls(&mut self, ui: &mut egui::Ui, act: &mut Actions) {
        ui.label("strides:");
        egui::ComboBox::from_id_salt("ladders").selected_text("presets").show_ui(ui, |ui| {
            for (name, l) in self.d.m.ladders.clone() {
                if ui.selectable_label(false, format!("{name}: {}", join_ladder(&l))).clicked() {
                    self.ladder_text = join_ladder(&l);
                    act.apply = true;
                }
            }
        }).response.on_hover_text("Stride presets");
        ui.weak(data::fmt_hours(self.d.m.step_hours)).on_hover_text("Base time step.");
        let mut st = parse_ladder(&self.ladder_text);
        let (mut changed, mut settled) = (false, false); // the value changed / the edit is finished (drag released, typing confirmed)
        let mut spacing = self.d.m.step_hours;
        for s in st.iter_mut() {
            ui.label("x");
            let r = ui.add(egui::DragValue::new(s).range(2..=999).speed(0.1)).on_hover_text("Stride to the next level");
            changed |= r.changed();
            settled |= r.drag_stopped() || r.lost_focus();
            spacing *= *s as i64;
            ui.weak(format!("= {}", data::fmt_hours(spacing)));
        }
        if ui.small_button("+").on_hover_text("Add a level").clicked() {
            st.push(4);
            (changed, settled) = (true, true);
        }
        if st.len() > 1 && ui.small_button("-").on_hover_text("Remove the last level").clicked() {
            st.pop();
            (changed, settled) = (true, true);
        }
        if changed {
            self.ladder_text = join_ladder(&st); // keep the value while dragging, so the drag accumulates
        }
        act.apply |= settled && st != self.d.strides; // recompute only when the ladder really differs from the applied one
        if let Some(e) = &self.ladder_err {
            ui.colored_label(egui::Color32::LIGHT_RED, e);
        }
    }

    fn domain_progress(&self) -> Option<f32> {
        self.jobs.is_pending(DOMAIN).then(|| self.progress.load(Relaxed) as f32 / self.d.tiles(self.d.m.n_valid) as f32)
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        self.frame_ui(ui);
    }
}

impl App {
    fn frame_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let (n, nb) = (self.d.m.n_steps, self.d.nb());
        let step = self.d.steps[self.sel.band];
        let mut esc = false;
        ctx.input(|i| {
            if i.key_pressed(Key::Space) {
                self.play.playing ^= true;
            }
            let dx = i.key_pressed(Key::ArrowRight) as i64 - i.key_pressed(Key::ArrowLeft) as i64;
            self.sel.step = (self.sel.step as i64 + dx * step as i64).clamp(0, n as i64 - 1) as usize;
            let db = i.key_pressed(Key::ArrowDown) as i64 - i.key_pressed(Key::ArrowUp) as i64;
            self.sel.band = (self.sel.band as i64 + db).clamp(0, nb as i64 - 1) as usize;
            if i.key_pressed(Key::R) {
                self.spectro.reset(n);
                self.map.reset_view();
            }
            esc = i.key_pressed(Key::Escape);
        });
        if esc && self.selection.is_some() {
            self.select(&ctx, None);
        }
        if self.play.playing {
            let dt = ctx.input(|i| i.stable_dt);
            self.sel.step = self.play.advance(self.sel.step, step, n, dt);
            ctx.request_repaint();
            for k in 1..=4 {
                let st = self.sel.step + k * step;
                if st < n {
                    let (band, f) = map::frame_id(&self.d, self.layer, self.sel.band, st);
                    self.frames.get(&self.d, (self.gen_id, band, f), false, &ctx);
                }
            }
        }
        for (id, s) in self.jobs.poll() {
            if s.frames.len() != nb || s.size.len() != nb * n {
                continue; // a result of another ladder
            }
            if id == DOMAIN {
                self.scales = s.frames.iter().map(|f| Dataset::map_scale(f)).collect();
                self.spec_all = Some(s);
            } else {
                self.spec_sel = Some(s);
            }
            self.rev += 1;
        }

        egui::Panel::top("controls").show(ui, |ui| self.controls(ui));
        egui::Panel::top("spec").resizable(true).default_size(300.0).show(ui, |ui| {
            let (spec, label) = match self.selection {
                Some(_) => (self.spec_sel.as_ref(), format!("selection ({} cells)", self.cells)),
                None => (self.spec_all.as_ref(), "whole domain".to_string()),
            };
            self.spectro.ui(ui, &self.d, spec, &label, self.rev, self.mode, &mut self.sel, &self.luts.0, &self.luts.1);
        });
        let limit = self.layer_limits(&ctx);
        let mut pick = None;
        egui::CentralPanel::default().show(ui, |ui| {
            let a = map::MapIn { band: self.sel.band, step: self.sel.step, layer: self.layer, selection: self.selection, luts: &self.luts, cmap: self.cmap.1.as_ref().map(|l| (self.cmap.0, l)),
                                frames: &self.frames, gen_id: self.gen_id, lo: limit.map_or(0.0, |l| l.0), scale: limit.map(|l| l.1).unwrap_or(if self.scales.len() == nb { self.scales[self.sel.band.min(nb - 1)] } else { 1.0 }), gamma: self.gamma, smooth: self.smooth };
            pick = self.map.ui(ui, &self.d, &a);
        });
        match pick {
            Some(map::Pick::Box(b)) if self.selection != Some(b) => self.select(&ctx, Some(b)),
            Some(map::Pick::Clear) => self.select(&ctx, None),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn frames(app: &mut App, ctx: &egui::Context, n: usize) {
        let input = || egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1500.0, 960.0))), ..Default::default() };
        for _ in 0..n {
            let _ = ctx.run_ui(input(), |ui| app.frame_ui(ui));
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    fn settle(app: &mut App, ctx: &egui::Context) {
        for _ in 0..4000 {
            frames(app, ctx, 1);
            if !app.jobs.busy() && !app.frames.busy() {
                break;
            }
        }
        frames(app, ctx, 3);
    }

    /// Regression: switching the ladder (or dataset) while rows of the old one are still shown or in flight used to index them with the new band count.
    #[test]
    fn ladder_and_dataset_switches_never_panic() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("manifest.json").exists()).collect();
        dirs.sort();
        // small datasets only (the test stays well under 2 GB)
        let small = |d: &PathBuf| std::fs::metadata(d.join("raw.bin")).is_ok_and(|m| m.len() < 800_000_000);
        let ctx = egui::Context::default();
        for dir in dirs.iter().filter(|d| small(d)).take(3) {
            let mut app = App::new(&ctx, dir.clone()).unwrap();
            let default = app.ladder_text.clone();
            let [a, b, c, e] = app.d.m.extent;
            for (i, ladder) in ["2,2,2,2,2,2", "7,4,13", default.as_str(), "2,2,2,2,2,2", default.as_str()].into_iter().enumerate() {
                app.sel.band = app.d.nb() - 1;
                // the whole domain on even rounds (its rows stay on screen), a selection on odd ones
                app.select(&ctx, (i % 2 == 1).then_some([a + (b - a) * 0.4, a + (b - a) * 0.6, c + (e - c) * 0.4, c + (e - c) * 0.6]));
                if i % 2 == 0 { settle(&mut app, &ctx) } else { frames(&mut app, &ctx, 2) } // rows of the old ladder on screen, or jobs still in flight
                app.ladder_text = ladder.into();
                app.apply_ladder(&ctx);
                frames(&mut app, &ctx, 3); // new ladder, no results yet
                app.new_generation();
                app.recompute_all(&ctx);
                app.layer = if i == 3 { map::Layer::Level } else { map::Layer::Band };
                app.sel.band = app.d.nb() - 1;
                settle(&mut app, &ctx);
                assert!(app.spec_all.is_some() && app.ladder_err.is_none(), "{} ladder {ladder}", dir.display());
            }
        }
    }
}

