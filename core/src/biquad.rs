//! Second-order IIR sections (RBJ audio-EQ-cookbook designs), transposed direct form II.

use libm::{cosf, sinf};

const PI: f32 = core::f32::consts::PI;

/// Q values of a 4th-order Butterworth split into two biquads.
pub const BUTTER4_Q: [f32; 2] = [0.541_196_1, 1.306_563];
pub const BUTTER2_Q: f32 = core::f32::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

/// Keep cut-off frequencies safely below Nyquist so a bad config cannot blow up.
fn clamp_f(fs: f32, f: f32) -> f32 {
    let max = 0.45 * fs;
    if f > max {
        max
    } else if f < 1e-3 {
        1e-3
    } else {
        f
    }
}

impl Biquad {
    pub const fn identity() -> Self {
        Biquad { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, z1: 0.0, z2: 0.0 }
    }

    fn norm(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        let inv = 1.0 / a0;
        Biquad { b0: b0 * inv, b1: b1 * inv, b2: b2 * inv, a1: a1 * inv, a2: a2 * inv, z1: 0.0, z2: 0.0 }
    }

    pub fn lowpass(fs: f32, f: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * clamp_f(fs, f) / fs;
        let (c, s) = (cosf(w0), sinf(w0));
        let sh = sinf(0.5 * w0);
        let sh2 = sh * sh;
        let alpha = s / (2.0 * q);
        Self::norm(sh2, 2.0 * sh2, sh2, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn highpass(fs: f32, f: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * clamp_f(fs, f) / fs;
        let (c, s) = (cosf(w0), sinf(w0));
        let ch = cosf(0.5 * w0);
        let ch2 = ch * ch;
        let alpha = s / (2.0 * q);
        Self::norm(ch2, -2.0 * ch2, ch2, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    pub fn notch(fs: f32, f: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * clamp_f(fs, f) / fs;
        let (c, s) = (cosf(w0), sinf(w0));
        let alpha = s / (2.0 * q);
        Self::norm(1.0, -2.0 * c, 1.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Seed a unity-DC-gain low-pass filter to steady state at constant input `x`.
    pub fn seed_dc(&mut self, x: f32) {
        self.z2 = (self.b2 - self.a2) * x;
        self.z1 = (1.0 - self.b0) * x;
    }

    /// Magnitude response |H(e^{jw})| at frequency `f` (Hz). Used by tests and for docs.
    pub fn gain_at(&self, fs: f32, f: f32) -> f32 {
        let w = 2.0 * PI * f / fs;
        let (c1, s1, c2, s2) = (cosf(w), sinf(w), cosf(2.0 * w), sinf(2.0 * w));
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        libm::sqrtf((nr * nr + ni * ni) / (dr * dr + di * di))
    }
}

/// A chain of biquads processed in order.
#[derive(Clone, Copy, Debug)]
pub struct Cascade<const N: usize> {
    pub sections: [Biquad; N],
}

impl<const N: usize> Cascade<N> {
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let mut y = x;
        for s in self.sections.iter_mut() {
            y = s.process(y);
        }
        y
    }
    pub fn reset(&mut self) {
        for s in self.sections.iter_mut() {
            s.reset();
        }
    }
}

impl Cascade<2> {
    pub fn butter4_lowpass(fs: f32, f: f32) -> Self {
        Cascade { sections: [Biquad::lowpass(fs, f, BUTTER4_Q[0]), Biquad::lowpass(fs, f, BUTTER4_Q[1])] }
    }
    pub fn butter4_highpass(fs: f32, f: f32) -> Self {
        Cascade { sections: [Biquad::highpass(fs, f, BUTTER4_Q[0]), Biquad::highpass(fs, f, BUTTER4_Q[1])] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_gain(mut f: impl FnMut(f32) -> f32, fs: f32, hz: f32) -> f32 {
        // steady-state RMS ratio of a sine passed through the filter
        let n = (fs * 20.0) as usize;
        let (mut si, mut so, mut cnt) = (0.0f64, 0.0f64, 0usize);
        for i in 0..n {
            let x = sinf(2.0 * PI * hz * i as f32 / fs);
            let y = f(x);
            if i > n / 2 {
                si += (x * x) as f64;
                so += (y * y) as f64;
                cnt += 1;
            }
        }
        let _ = cnt;
        (so / si).sqrt() as f32
    }

    #[test]
    fn notch_kills_mains_but_not_neighbours() {
        let fs = 250.0;
        let mut n = Biquad::notch(fs, 50.0, 30.0);
        assert!(tone_gain(|x| n.process(x), fs, 50.0) < 0.01);
        let mut n = Biquad::notch(fs, 50.0, 30.0);
        assert!(tone_gain(|x| n.process(x), fs, 20.0) > 0.98);
    }

    #[test]
    fn highpass_blocks_dc_passes_10hz() {
        let fs = 250.0;
        let mut h = Biquad::highpass(fs, 0.5, BUTTER2_Q);
        let mut y = 0.0;
        for _ in 0..5000 {
            y = h.process(1.0);
        }
        assert!(y.abs() < 1e-3, "DC leak {y}");
        let mut h = Biquad::highpass(fs, 0.5, BUTTER2_Q);
        assert!(tone_gain(|x| h.process(x), fs, 10.0) > 0.99);
    }

    #[test]
    fn butter4_is_minus3db_at_cutoff() {
        let c = Cascade::<2>::butter4_lowpass(1000.0, 100.0);
        let g = c.sections[0].gain_at(1000.0, 100.0) * c.sections[1].gain_at(1000.0, 100.0);
        assert!((g - core::f32::consts::FRAC_1_SQRT_2).abs() < 0.01, "gain {g}");
    }

    #[test]
    fn analytic_gain_matches_measured() {
        let fs = 500.0;
        let b = Biquad::lowpass(fs, 40.0, BUTTER2_Q);
        let mut bm = b;
        let m = tone_gain(|x| bm.process(x), fs, 60.0);
        assert!((m - b.gain_at(fs, 60.0)).abs() < 0.01);
    }

    #[test]
    fn low_freq_lowpass_dc_gain_and_seed_dc() {
        let mut lp = Biquad::lowpass(100.0, 0.3, BUTTER2_Q);
        let dc_gain = lp.gain_at(100.0, 0.0);
        assert!((dc_gain - 1.0).abs() < 1e-4, "dc_gain {dc_gain}");
        lp.seed_dc(100_000.0);
        for _ in 0..10 {
            let y = lp.process(100_000.0);
            assert!((y - 100_000.0).abs() < 1.0, "seeded y {y}");
        }
    }
}
