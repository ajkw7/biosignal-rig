//! Windowed artefact detection. Works on the *raw* signal (in ADC counts or volts) so that
//! it sees what the electrodes saw, before any filter hides it.

use crate::biquad::{Biquad, BUTTER2_Q};
use libm::{cosf, sqrtf};

pub mod flags {
    /// Peak-to-peak below `flat_pp`: lead off, wire fell out, dead sensor.
    pub const FLAT: u8 = 1;
    /// More than 1 % of samples sat on an ADC rail.
    pub const SATURATED: u8 = 2;
    /// Too much energy above `hf_cut` relative to the whole signal (EMG pickup, loose electrode).
    pub const NOISY: u8 = 4;
    /// Mains (50/60 Hz) holds too large a share of the window's power.
    pub const MAINS: u8 = 8;
    /// Too much energy below `lf_cut` (cable swing / electrode motion) – used for EMG.
    pub const MOTION: u8 = 16;
    /// Peak-to-peak far above the running reference from recent good windows.
    pub const EXCURSION: u8 = 32;
    /// Hardware lead-off detected during the window.
    pub const LEAD_OFF: u8 = 64;
}

#[derive(Clone, Copy, Debug)]
pub struct QualityConfig {
    pub fs: f32,
    /// Window length in samples (use an integer number of mains cycles for best Goertzel accuracy).
    pub window: usize,
    pub rail_lo: f32,
    pub rail_hi: f32,
    pub flat_pp: f32,
    pub hf_cut: f32,
    /// Max allowed rms(HP(hf_cut)) / rms(signal). `f32::INFINITY` disables.
    pub hf_max: f32,
    pub lf_cut: f32,
    /// Max allowed rms(LP(lf_cut)) / rms(signal). `f32::INFINITY` disables.
    pub lf_max: f32,
    pub mains_hz: f32,
    /// Max allowed fraction of window power at mains frequency.
    pub mains_max: f32,
    /// Flag when pp > excursion_k * reference pp. `f32::INFINITY` disables.
    pub excursion_k: f32,
}

impl QualityConfig {
    /// Preset for ECG in millivolts or ADC counts (set the rails for your ADC).
    /// `mains_hz` must be the value given to `EcgFilter::new`.
    pub fn ecg(fs: f32, rail_lo: f32, rail_hi: f32, flat_pp: f32, mains_hz: f32) -> Self {
        QualityConfig {
            fs,
            window: fs as usize,
            rail_lo,
            rail_hi,
            flat_pp,
            hf_cut: 40.0,
            hf_max: 0.35,
            lf_cut: 0.8,
            lf_max: 0.85,
            mains_hz,
            mains_max: 0.25,
            excursion_k: 2.5,
        }
    }

    /// Preset for surface EMG (needs fs >= ~500 Hz to be meaningful).
    /// `mains_hz` must be the value given to `EmgProcessor::new`.
    pub fn emg(fs: f32, rail_lo: f32, rail_hi: f32, flat_pp: f32, mains_hz: f32) -> Self {
        QualityConfig {
            fs,
            window: fs as usize,
            rail_lo,
            rail_hi,
            flat_pp,
            hf_cut: f32::INFINITY,
            hf_max: f32::INFINITY,
            lf_cut: 10.0,
            lf_max: 0.6,
            mains_hz,
            mains_max: 0.35,
            excursion_k: f32::INFINITY,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WindowReport {
    pub start: u64,
    pub flags: u8,
    pub pp: f32,
    pub rms: f32,
    pub sat_frac: f32,
    pub hf_ratio: f32,
    pub lf_ratio: f32,
    pub mains_frac: f32,
}

impl WindowReport {
    pub fn is_good(&self) -> bool {
        self.flags == 0
    }
}

pub struct QualityMonitor {
    cfg: QualityConfig,
    hf: Biquad,
    lf: Biquad,
    use_hf: bool,
    use_lf: bool,
    g_coeff: f32,
    // window accumulators
    n: usize,
    start: u64,
    total: u64,
    mean: f32,
    m2: f32,
    min: f32,
    max: f32,
    sat: usize,
    lead_off_cnt: usize,
    hf_sq: f32,
    lf_mean: f32,
    lf_m2: f32,
    s1: f32,
    s2: f32,
    dc0: f32,
    dc: f32,
    have_dc: bool,
    ref_pp: f32,
}

impl QualityMonitor {
    pub fn new(mut cfg: QualityConfig) -> Self {
        cfg.window = cfg.window.max(1);
        let use_hf = cfg.hf_cut.is_finite() && cfg.hf_max.is_finite();
        let use_lf = cfg.lf_cut.is_finite() && cfg.lf_max.is_finite() && cfg.lf_cut > 0.0;
        let w = 2.0 * core::f32::consts::PI * cfg.mains_hz / cfg.fs;
        let mut m = QualityMonitor {
            cfg,
            hf: if use_hf { Biquad::highpass(cfg.fs, cfg.hf_cut, BUTTER2_Q) } else { Biquad::identity() },
            lf: if use_lf { Biquad::lowpass(cfg.fs, cfg.lf_cut, BUTTER2_Q) } else { Biquad::identity() },
            use_hf,
            use_lf,
            g_coeff: 2.0 * cosf(w),
            n: 0,
            start: 0,
            total: 0,
            mean: 0.0,
            m2: 0.0,
            min: f32::MAX,
            max: f32::MIN,
            sat: 0,
            lead_off_cnt: 0,
            hf_sq: 0.0,
            lf_mean: 0.0,
            lf_m2: 0.0,
            s1: 0.0,
            s2: 0.0,
            dc0: 0.0,
            dc: 0.0,
            have_dc: false,
            ref_pp: 0.0,
        };
        m.reset_window();
        m
    }

    fn reset_window(&mut self) {
        self.n = 0;
        self.mean = 0.0;
        self.m2 = 0.0;
        self.min = f32::MAX;
        self.max = f32::MIN;
        self.sat = 0;
        self.lead_off_cnt = 0;
        self.hf_sq = 0.0;
        self.lf_mean = 0.0;
        self.lf_m2 = 0.0;
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    /// Feed one raw sample. Returns a report each time a window completes.
    pub fn push(&mut self, x: f32) -> Option<WindowReport> {
        self.push_with_leadoff(x, false)
    }

    /// Feed one raw sample with an optional hardware lead-off indicator.
    pub fn push_with_leadoff(&mut self, x: f32, lead_off: bool) -> Option<WindowReport> {
        if !self.have_dc {
            // First sample anchors the DC offset so high-DC signals (e.g. 12-bit ADC counts)
            // never cause f32 variance cancellation or filter step transients.
            self.dc0 = x;
            self.dc = x;
            self.have_dc = true;
        }
        if self.n == 0 {
            self.start = self.total;
        }
        self.total += 1;
        self.n += 1;
        let nf = self.n as f32;
        let x_ac = x - self.dc0;
        let d = x_ac - self.mean;
        self.mean += d / nf;
        self.m2 += d * (x_ac - self.mean);

        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        if x <= self.cfg.rail_lo || x >= self.cfg.rail_hi {
            self.sat += 1;
        }
        if lead_off {
            self.lead_off_cnt += 1;
        }
        let hf = self.hf.process(x_ac);
        self.hf_sq += hf * hf;
        let lf = self.lf.process(x_ac);
        let ld = lf - self.lf_mean;
        self.lf_mean += ld / nf;
        self.lf_m2 += ld * (lf - self.lf_mean);

        let s0 = (x - self.dc) + self.g_coeff * self.s1 - self.s2;
        self.s2 = self.s1;
        self.s1 = s0;

        if self.n < self.cfg.window {
            return None;
        }
        Some(self.finish())
    }

    fn finish(&mut self) -> WindowReport {
        let nf = self.n as f32;
        let var = (self.m2 / nf).max(0.0);
        let rms = sqrtf(var);
        let pp = self.max - self.min;
        let sat_frac = self.sat as f32 / nf;
        let hf_ratio = if rms > 1e-9 { sqrtf(self.hf_sq / nf) / rms } else { 0.0 };
        let lf_var = (self.lf_m2 / nf).max(0.0);
        let lf_ratio = if rms > 1e-9 { sqrtf(lf_var) / rms } else { 0.0 };
        let gp = self.s1 * self.s1 + self.s2 * self.s2 - self.g_coeff * self.s1 * self.s2;
        let mains_frac = if var > 1e-12 { (2.0 * gp / (nf * nf)) / var } else { 0.0 };

        let mut f = 0u8;
        if pp < self.cfg.flat_pp {
            f |= flags::FLAT;
        }
        if sat_frac > 0.01 {
            f |= flags::SATURATED;
        }
        if self.lead_off_cnt > 0 {
            f |= flags::LEAD_OFF;
        }
        // The remaining checks only make sense if there is a live signal.
        if f & flags::FLAT == 0 {
            if self.use_hf && hf_ratio > self.cfg.hf_max {
                f |= flags::NOISY;
            }
            if mains_frac > self.cfg.mains_max {
                f |= flags::MAINS;
            }
            if self.use_lf && lf_ratio > self.cfg.lf_max {
                f |= flags::MOTION;
            }
            if self.ref_pp > 0.0 && pp > self.cfg.excursion_k * self.ref_pp {
                f |= flags::EXCURSION;
            }
        }
        if f == 0 {
            self.ref_pp = if self.ref_pp == 0.0 { pp } else { 0.8 * self.ref_pp + 0.2 * pp };
        }
        let rep = WindowReport { start: self.start, flags: f, pp, rms, sat_frac, hf_ratio, lf_ratio, mains_frac };
        self.dc = self.dc0 + self.mean;
        self.reset_window();
        rep
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libm::sinf;

    fn run(cfg: QualityConfig, sig: impl Fn(usize) -> f32, secs: usize) -> std::vec::Vec<WindowReport> {
        let mut q = QualityMonitor::new(cfg);
        (0..secs * cfg.fs as usize).filter_map(|i| q.push(sig(i))).collect()
    }

    fn cfg() -> QualityConfig {
        QualityConfig::ecg(250.0, -2.0, 2.0, 0.05, 50.0)
    }

    #[test]
    fn flat_line_flagged() {
        let r = run(cfg(), |_| 0.3, 3);
        assert!(r.iter().all(|w| w.flags & flags::FLAT != 0));
    }

    #[test]
    fn clean_slow_signal_is_good() {
        let r = run(cfg(), |i| sinf(2.0 * core::f32::consts::PI * 1.2 * i as f32 / 250.0), 5);
        assert!(r.iter().all(|w| w.is_good()), "{:?}", r);
    }

    #[test]
    fn mains_check_uses_the_configured_frequency() {
        let pickup = |i: usize| (2.0 * core::f32::consts::PI * 60.0 * i as f32 / 1000.0).sin();
        for preset in [QualityConfig::ecg, QualityConfig::emg] {
            for hz in [50.0, 60.0] {
                let r = run(preset(1000.0, -9.0, 9.0, 0.01, hz), pickup, 2);
                assert!(r.iter().all(|w| (w.flags & flags::MAINS != 0) == (hz == 60.0)), "{hz} {r:?}");
            }
        }
    }

    #[test]
    fn mains_flagged() {
        let r = run(cfg(), |i| 0.2 * sinf(2.0 * core::f32::consts::PI * 1.2 * i as f32 / 250.0) + 0.5 * sinf(2.0 * core::f32::consts::PI * 50.0 * i as f32 / 250.0), 3);
        assert!(r.iter().all(|w| w.flags & flags::MAINS != 0), "{:?}", r);
    }

    #[test]
    fn saturation_flagged() {
        let r = run(cfg(), |i| if i % 10 < 3 { 2.5 } else { 0.0 } + 0.1 * sinf(i as f32), 2);
        assert!(r.iter().all(|w| w.flags & flags::SATURATED != 0));
    }

    #[test]
    fn excursion_flagged_after_reference_established() {
        let r = run(cfg(), |i| {
            let a = if i >= 250 * 4 { 6.0 } else { 1.0 };
            a * 0.3 * sinf(2.0 * core::f32::consts::PI * 1.2 * i as f32 / 250.0)
        }, 6);
        assert!(r[0].is_good() && r[3].is_good());
        assert!(r[4].flags & flags::EXCURSION != 0, "{:?}", r[4]);
    }

    #[test]
    fn dc_offset_invariance_on_adc_counts() {
        let mut q0 = QualityMonitor::new(QualityConfig::ecg(250.0, -2.0, 2.0, 0.05, 50.0));
        let mut q1 = QualityMonitor::new(QualityConfig::ecg(250.0, 5.0, 4090.0, 0.05, 50.0));
        let mut r0 = std::vec::Vec::new();
        let mut r1 = std::vec::Vec::new();
        for i in 0..1000 {
            let x = 0.5 * sinf(2.0 * core::f32::consts::PI * 1.2 * i as f32 / 250.0)
                + 0.05 * sinf(2.0 * core::f32::consts::PI * 50.0 * i as f32 / 250.0);
            if let Some(w) = q0.push(x) { r0.push(w); }
            if let Some(w) = q1.push(x + 2048.0) { r1.push(w); }
        }
        for (a, b) in r0.iter().zip(r1.iter()) {
            assert_eq!(a.flags, b.flags);
            assert!((a.rms - b.rms).abs() < 1e-3, "{} vs {}", a.rms, b.rms);
            assert!((a.hf_ratio - b.hf_ratio).abs() < 1e-3);
            assert!((a.mains_frac - b.mains_frac).abs() < 1e-3);
        }
    }

    #[test]
    fn leadoff_flagged() {
        let mut q = QualityMonitor::new(cfg());
        let mut rep = None;
        for i in 0..250 {
            let x = 0.5 * sinf(2.0 * core::f32::consts::PI * 1.2 * i as f32 / 250.0);
            rep = q.push_with_leadoff(x, i == 100);
        }
        assert!(rep.unwrap().flags & flags::LEAD_OFF != 0);
    }

    #[test]
    fn sub_rail_wander_flagged_as_motion_or_excursion() {
        let r = run(cfg(), |i| {
            let t = i as f32 / 250.0;
            let base = 0.3 * sinf(2.0 * core::f32::consts::PI * 1.2 * t);
            if i >= 250 * 3 {
                base + 1.2 * sinf(2.0 * core::f32::consts::PI * 0.4 * t)
            } else {
                base
            }
        }, 6);
        assert!(r[0].is_good() && r[1].is_good());
        assert!(r[4].flags & (flags::MOTION | flags::EXCURSION) != 0, "{:?}", r[4]);
    }
}
