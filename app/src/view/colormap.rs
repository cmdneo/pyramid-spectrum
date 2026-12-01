//! 256-entry colour lookup tables from colorgrad presets.
use colorgrad::{preset, Gradient};
use eframe::egui::Color32;

pub struct Lut(Vec<Color32>);

impl Lut {
    fn new(g: impl Gradient) -> Self {
        Self((0..256).map(|i| { let [r, g, b, _] = g.at(i as f32 / 255.0).to_rgba8(); Color32::from_rgb(r, g, b) }).collect())
    }
    /// Map-colour choices, each a (one-sided, signed) pair; the first (None from `named`) is the default pair. Names read "band / level" like the layer buttons: the band map is signed, the level map one-sided.
    pub const NAMES: [&'static str; 2] = ["RdBu / viridis", "blue-orange / magma"];
    pub fn named(i: usize) -> Option<(Self, Self)> {
        match i {
            1 => Some((Self::new(preset::magma()), Self::video_diverging())),
            _ => None,
        }
    }
    /// Signed map: black at zero, blue for negative, orange for positive.
    fn video_diverging() -> Self {
        let ramp = |s: f32, c: [[f32; 3]; 3]| {
            let (a, b, t) = if s < 0.5 { (c[0], c[1], s * 2.0) } else { (c[1], c[2], (s - 0.5) * 2.0) };
            let p = |i: usize| (a[i] + (b[i] - a[i]) * t) as u8;
            Color32::from_rgb(p(0), p(1), p(2))
        };
        Self((0..256).map(|i| {
            let s = (i as f32 / 255.0) * 2.0 - 1.0;
            if s < 0.0 { ramp(-s, [[0.0; 3], [40.0, 110.0, 230.0], [175.0, 215.0, 255.0]]) } else { ramp(s, [[0.0; 3], [235.0, 95.0, 20.0], [255.0, 228.0, 140.0]]) }
        }).collect())
    }
    pub fn viridis() -> Self {
        Self::new(preset::viridis())
    }
    /// Blue (negative) to red (positive), light in the middle.
    pub fn diverging() -> Self {
        Self::new(preset::rd_bu().inverse())
    }
    /// t in [0, 1], clamped; NaN maps to the low end.
    pub fn at(&self, t: f32) -> Color32 {
        self.0[(t.clamp(0.0, 1.0) * 255.0 + 0.5) as usize]
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn ends() {
        let v = super::Lut::viridis();
        assert_eq!(v.at(0.0), eframe::egui::Color32::from_rgb(0x44, 0x01, 0x54));
        assert_eq!(v.at(f32::NAN), v.at(0.0));
        let d = super::Lut::diverging();
        assert!(d.at(0.0).b() > d.at(0.0).r() && d.at(1.0).r() > d.at(1.0).b());
    }
}
