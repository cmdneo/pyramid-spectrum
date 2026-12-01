//! Playback: advances the selected day in units of the selected band's step size.
pub struct Play {
    pub playing: bool,
    pub speed: f32, // band steps per second
    acc: f32,
}

impl Play {
    pub fn new() -> Self {
        Self { playing: false, speed: 8.0, acc: 0.0 }
    }
    /// New day after `dt` seconds (wraps at the end); snaps to a multiple of `step` when it moves.
    pub fn advance(&mut self, day: usize, step: usize, days: usize, dt: f32) -> usize {
        if !self.playing {
            return day;
        }
        self.acc += dt * self.speed;
        let n = self.acc as usize;
        self.acc -= n as f32;
        if n == 0 {
            return day;
        }
        let next = (day / step + n) * step;
        if next >= days { 0 } else { next }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steps_in_band_units() {
        let mut p = Play::new();
        p.playing = true;
        p.speed = 10.0;
        assert_eq!(p.advance(10, 7, 1000, 0.25), 21); // 2 steps from frame 1 -> frame 3
        assert_eq!(p.advance(995, 7, 1000, 0.1), 0);
        p.playing = false;
        assert_eq!(p.advance(5, 7, 1000, 1.0), 5);
    }
}
