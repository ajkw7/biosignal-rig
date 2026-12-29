//! MAX30102-style red/IR photoplethysmography: heart rate, perfusion index, SpO2.
//!
//! SpO2 uses the textbook "ratio of ratios" with a *generic* linear map
//! (110 - 25 R). Real devices are calibrated per optical stack; treat the number as
//! uncalibrated until you have fitted it against a reference oximeter.

use crate::biquad::{Biquad, BUTTER2_Q};
use libm::sqrtf;

pub mod pflags {
    pub const FINGER_OFF: u8 = 1;
    pub const SATURATED: u8 = 2;
    pub const LOW_PERFUSION: u8 = 4;
    pub const IRREGULAR: u8 = 8;
    pub const LOW_CORR: u8 = 16;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PulseOxOut {
    pub hr_bpm: Option<f32>,
    pub spo2: Option<f32>,
    /// Raw ratio of ratios R = (AC_red/DC_red)/(AC_ir/DC_ir). This is the measured quantity; SpO2 is a
    /// calibration curve applied to it, so log R if you intend to calibrate against a reference oximeter.
    pub ratio_r: Option<f32>,
    /// Perfusion index in percent (AC/DC of IR x 100).
    pub pi_pct: f32,
    pub flags: u8,
}

struct Channel {
    dc: Biquad,
    hp: Biquad,
    lp: Biquad,
    pow: f32,
    dc_v: f32,
}

impl Channel {
    fn new(fs: f32) -> Self {
        Channel {
            dc: Biquad::lowpass(fs, 0.3, BUTTER2_Q),
            hp: Biquad::highpass(fs, 0.5, BUTTER2_Q),
            lp: Biquad::lowpass(fs, 5.0, BUTTER2_Q),
            pow: 0.0,
            dc_v: 0.0,
        }
    }
}

pub struct PulseOx {
    fs: f32,
    red: Channel,
    ir: Channel,
    alpha: f32,
    n: u64,
    settle_until: u64,
    sat_level: f32,
    finger_min_dc: f32,
    finger_was_off: bool,
    inverted: bool,
    sat_hold: u32,
    cov_ri: f32,
    // peak finder on IR AC
    a1: f32,
    a2: f32,
    last_peak: i64,
    ints: [f32; 5],
    ints_n: usize,
    ints_i: usize,
    cal_a: f32,
    cal_b: f32,
}

impl PulseOx {
    /// `fs` is the effective sample rate of (red, ir) pairs, e.g. 100 Hz.
    /// `finger_min_dc` is the raw count below which no finger is assumed (depends on LED current).
    pub fn new(fs: f32, finger_min_dc: f32) -> Self {
        PulseOx {
            fs,
            red: Channel::new(fs),
            ir: Channel::new(fs),
            alpha: 1.0 / (3.0 * fs),
            n: 0,
            settle_until: (4.0 * fs) as u64,
            sat_level: 262_143.0 - 2.0, // 18-bit ADC
            finger_min_dc,
            finger_was_off: false,
            inverted: false,
            sat_hold: 0,
            cov_ri: 0.0,
            a1: 0.0,
            a2: 0.0,
            last_peak: i64::MIN / 2,
            ints: [0.0; 5],
            ints_n: 0,
            ints_i: 0,
            cal_a: 110.0,
            cal_b: 25.0,
        }
    }

    /// Replace the generic `SpO2 = 110 - 25 R` line with your own fit `SpO2 = a - b R`
    /// (see python/biosig_rig/calibrate_spo2.py).
    pub fn set_calibration(&mut self, a: f32, b: f32) {
        self.cal_a = a;
        self.cal_b = b;
    }

    /// Override the ADC saturation threshold (default is 18-bit `262141.0`).
    pub fn set_sat_level(&mut self, level: f32) {
        self.sat_level = level;
    }

    /// Invert AC polarity (set true for reflective PPG where systole is a downward trough).
    pub fn set_inverted(&mut self, inv: bool) {
        self.inverted = inv;
    }

    fn reset_ac(&mut self, red: f32, ir: f32) {
        self.red.dc.seed_dc(red);
        self.ir.dc.seed_dc(ir);
        self.red.hp.reset();
        self.red.lp.reset();
        self.ir.hp.reset();
        self.ir.lp.reset();
        self.red.pow = 0.0;
        self.ir.pow = 0.0;
        self.cov_ri = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
        self.ints_n = 0;
        self.settle_until = self.n + (4.0 * self.fs) as u64;
    }

    /// Push one (red, ir) pair of raw ADC counts. Returns true when a pulse peak was found.
    pub fn push(&mut self, red: f32, ir: f32) -> bool {
        let n = self.n as i64;
        self.n += 1;
        if self.n == 1 {
            self.reset_ac(red, ir);
            self.finger_was_off = ir < self.finger_min_dc;
        } else if self.finger_was_off && ir >= self.finger_min_dc {
            // Finger re-attached: re-seed DC and clear AC transients so HR/SpO2 recover quickly.
            self.reset_ac(red, ir);
            self.finger_was_off = false;
        }
        if ir < self.finger_min_dc {
            self.finger_was_off = true;
            self.ints_n = 0;
        }
        if red >= self.sat_level || ir >= self.sat_level {
            self.sat_hold = (2.0 * self.fs) as u32;
            self.ints_n = 0;
        } else if self.sat_hold > 0 {
            self.sat_hold -= 1;
        }
        self.red.dc_v = self.red.dc.process(red);
        self.ir.dc_v = self.ir.dc.process(ir);
        let sign = if self.inverted { -1.0 } else { 1.0 };
        let ar = sign * self.red.lp.process(self.red.hp.process(red - self.red.dc_v));
        let ai = sign * self.ir.lp.process(self.ir.hp.process(ir - self.ir.dc_v));
        self.red.pow += self.alpha * (ar * ar - self.red.pow);
        self.ir.pow += self.alpha * (ai * ai - self.ir.pow);
        self.cov_ri += self.alpha * (ar * ai - self.cov_ri);

        // peak finding on the IR AC signal, with the settling period ignored
        let mut beat = false;
        if self.n > self.settle_until && self.a1 > self.a2 && self.a1 >= ai {
            let thr = 1.0 * sqrtf(self.ir.pow);
            let gap = n - 1 - self.last_peak;
            if self.a1 > thr && gap as f32 > 0.3 * self.fs {
                if gap as f32 <= 2.0 * self.fs {
                    if self.ints_n == 0 {
                        self.ints_i = 0; // history restarted: estimate() reads from the front
                    }
                    self.ints[self.ints_i] = gap as f32 / self.fs;
                    self.ints_i = (self.ints_i + 1) % self.ints.len();
                    self.ints_n = (self.ints_n + 1).min(self.ints.len());
                } else {
                    self.ints_n = 0; // long gap: restart the interval history
                }
                self.last_peak = n - 1;
                beat = true;
            }
        }
        self.a2 = self.a1;
        self.a1 = ai;
        beat
    }

    /// Current estimate; call about once per second.
    pub fn estimate(&self) -> PulseOxOut {
        let mut f = 0u8;
        let dc_ir = self.ir.dc_v;
        if dc_ir < self.finger_min_dc {
            f |= pflags::FINGER_OFF;
        }
        if self.sat_hold > 0 {
            f |= pflags::SATURATED;
        }
        let ac_ir = sqrtf(self.ir.pow);
        let ac_red = sqrtf(self.red.pow);
        let pi = if dc_ir > 1.0 { 100.0 * ac_ir * 1.414 / dc_ir } else { 0.0 };
        if f & pflags::FINGER_OFF == 0 && pi < 0.1 {
            f |= pflags::LOW_PERFUSION;
        }
        if f & (pflags::FINGER_OFF | pflags::SATURATED | pflags::LOW_PERFUSION) == 0
            && self.n > self.settle_until + (2.0 * self.fs) as u64
            && ac_ir > 0.0
            && ac_red > 0.0
        {
            let corr_ri = self.cov_ri / (ac_red * ac_ir);
            if corr_ri < 0.7 {
                f |= pflags::LOW_CORR;
            }
        }

        let mut hr = None;
        let fresh_peak = self.last_peak > i64::MIN / 4 && (self.n as i64 - self.last_peak) <= (2.5 * self.fs) as i64;
        if self.ints_n >= 3 && f == 0 && fresh_peak {
            let mut v = [0.0f32; 5];
            v[..self.ints_n].copy_from_slice(&self.ints[..self.ints_n]);
            let s = &mut v[..self.ints_n];
            for i in 1..s.len() {
                let mut j = i;
                while j > 0 && s[j - 1] > s[j] {
                    s.swap(j - 1, j);
                    j -= 1;
                }
            }
            let med = s[s.len() / 2];
            let mean = s.iter().sum::<f32>() / s.len() as f32;
            let var = s.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / s.len() as f32;
            if sqrtf(var) / mean > 0.25 {
                f |= pflags::IRREGULAR;
            } else {
                hr = Some(60.0 / med);
            }
        }

        let mut spo2 = None;
        let mut ratio_r = None;
        if f & (pflags::FINGER_OFF | pflags::SATURATED | pflags::LOW_PERFUSION | pflags::IRREGULAR | pflags::LOW_CORR) == 0
            && ac_ir > 0.0
            && self.red.dc_v > 1.0
            && self.n > self.settle_until + (4.0 * self.fs) as u64
        {
            let r = (ac_red / self.red.dc_v) / (ac_ir / dc_ir);
            ratio_r = Some(r);
            spo2 = Some((self.cal_a - self.cal_b * r).clamp(0.0, 100.0));
        }
        PulseOxOut { hr_bpm: hr, spo2, ratio_r, pi_pct: pi, flags: f }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libm::sinf;

    fn feed(p: &mut PulseOx, secs: f32, fs: f32, hz: f32, r_target: f32, dc_ir: f32) {
        for i in 0..(secs * fs) as usize {
            let ph = sinf(2.0 * core::f32::consts::PI * hz * i as f32 / fs);
            let ir = dc_ir * (1.0 + 0.02 * ph);
            let red = dc_ir * 0.9 * (1.0 + 0.02 * r_target * ph);
            p.push(red, ir);
        }
    }

    #[test]
    fn recovers_hr_and_ratio_of_ratios() {
        let fs = 100.0;
        let mut p = PulseOx::new(fs, 20_000.0);
        feed(&mut p, 30.0, fs, 1.25, 0.5, 100_000.0);
        let e = p.estimate();
        assert_eq!(e.flags, 0, "{:?}", e);
        assert!((e.hr_bpm.unwrap() - 75.0).abs() < 2.0, "{:?}", e);
        // R = 0.5 -> 110 - 12.5 = 97.5
        assert!((e.spo2.unwrap() - 97.5).abs() < 1.0, "{:?}", e);
        // 2 % modulation depth -> PI = peak AC / DC = 2.0 %
        assert!((e.pi_pct - 2.0).abs() < 0.2, "{:?}", e);
    }

    #[test]
    fn custom_calibration_is_applied() {
        let fs = 100.0;
        let mut p = PulseOx::new(fs, 20_000.0);
        p.set_calibration(104.0, 17.0);
        feed(&mut p, 30.0, fs, 1.25, 0.5, 100_000.0);
        let e = p.estimate();
        assert!((e.ratio_r.unwrap() - 0.5).abs() < 0.02, "{:?}", e);
        assert!((e.spo2.unwrap() - (104.0 - 17.0 * 0.5)).abs() < 0.5, "{:?}", e);
    }

    #[test]
    fn finger_off_flagged() {
        let fs = 100.0;
        let mut p = PulseOx::new(fs, 20_000.0);
        feed(&mut p, 15.0, fs, 1.25, 0.5, 500.0);
        let e = p.estimate();
        assert!(e.flags & pflags::FINGER_OFF != 0);
        assert!(e.hr_bpm.is_none() && e.spo2.is_none());
    }

    #[test]
    fn finger_reattachment_recovers_hr_and_spo2_within_10s() {
        let fs = 100.0;
        let mut p = PulseOx::new(fs, 20_000.0);
        feed(&mut p, 5.0, fs, 1.25, 0.5, 500.0);
        assert!(p.estimate().flags & pflags::FINGER_OFF != 0);
        feed(&mut p, 10.0, fs, 1.25, 0.5, 100_000.0);
        let e = p.estimate();
        assert_eq!(e.flags, 0, "{:?}", e);
        assert!((e.hr_bpm.unwrap() - 75.0).abs() < 2.0, "{:?}", e);
        assert!((e.spo2.unwrap() - 97.5).abs() < 1.5, "{:?}", e);
    }

    #[test]
    fn reattached_finger_never_shows_the_previous_heart_rate() {
        let fs = 100.0;
        for secs in [11.0, 12.0, 13.0, 14.0, 15.0] {
            let mut p = PulseOx::new(fs, 20_000.0);
            feed(&mut p, secs, fs, 1.25, 0.5, 100_000.0); // 75 bpm
            assert!((p.estimate().hr_bpm.unwrap() - 75.0).abs() < 2.0);
            feed(&mut p, 6.0, fs, 1.25, 0.5, 500.0);
            let mut seen = 0;
            for i in 0..(15.0 * fs) as usize {
                let ph = sinf(2.0 * core::f32::consts::PI * i as f32 / fs); // 60 bpm
                p.push(90_000.0 * (1.0 + 0.01 * ph), 100_000.0 * (1.0 + 0.02 * ph));
                if let Some(hr) = p.estimate().hr_bpm {
                    assert!((hr - 60.0).abs() < 4.0, "{hr} bpm at {} s after {secs} s", i as f32 / fs);
                    seen += 1;
                }
            }
            assert!(seen > 0);
        }
    }

    #[test]
    fn stale_hr_expires_when_pulse_stops() {
        let fs = 100.0;
        let mut p = PulseOx::new(fs, 20_000.0);
        feed(&mut p, 15.0, fs, 1.25, 0.5, 100_000.0);
        assert!(p.estimate().hr_bpm.is_some());
        for _ in 0..(4.0 * fs) as usize {
            p.push(90_000.0, 100_000.0);
        }
        assert!(p.estimate().hr_bpm.is_none());
    }

    #[test]
    fn uncorrelated_red_ir_raises_low_corr_and_suppresses_spo2() {
        let fs = 100.0;
        let mut p = PulseOx::new(fs, 20_000.0);
        for i in 0..(15.0 * fs) as usize {
            let ph_ir = sinf(2.0 * core::f32::consts::PI * 1.25 * i as f32 / fs);
            let ph_red = sinf(2.0 * core::f32::consts::PI * 2.1 * i as f32 / fs);
            p.push(90_000.0 * (1.0 + 0.02 * ph_red), 100_000.0 * (1.0 + 0.02 * ph_ir));
        }
        let e = p.estimate();
        assert!(e.flags & pflags::LOW_CORR != 0, "{:?}", e);
        assert!(e.spo2.is_none());
    }
}
