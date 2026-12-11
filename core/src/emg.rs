//! Surface EMG: band-pass + mains notch, RMS envelope, and an adaptive-threshold onset detector.

use crate::biquad::{Biquad, Cascade, BUTTER2_Q};
use libm::sqrtf;

const MAX_RMS: usize = 256;

#[derive(Clone, Copy, Debug, Default)]
pub struct EmgOut {
    /// Band-passed, notched signal.
    pub filtered: f32,
    /// Moving RMS of `filtered` (same units as input).
    pub envelope: f32,
    /// True while the muscle is judged active.
    pub active: bool,
    /// True on the first sample of a new burst.
    pub onset: bool,
    /// True once the resting baseline has been learned (before this, `active` is always false).
    pub calibrated: bool,
}

pub struct EmgProcessor {
    hp: Cascade<2>,
    notch: Biquad,
    lp: Biquad,
    buf: [f32; MAX_RMS],
    len: usize,
    pos: usize,
    sum: f32,
    n: u64,
    // baseline calibration (Welford) over the envelope after the RMS window has filled
    calib_start: u64,
    calib_end: u64,
    calib_len_s: u64,
    cnt: f32,
    mean: f32,
    m2: f32,
    k: f32,
    on_thr: f32,
    off_thr: f32,
    min_on: usize,
    run_on: usize,
    run_off: usize,
    active: bool,
}

impl EmgProcessor {
    /// `rest_s`: seconds of *relaxed* muscle at the start used to learn the baseline.
    /// `k`: onset threshold = baseline mean + k * baseline std.
    pub fn new(fs: f32, mains_hz: f32, rest_s: f32, k: f32) -> Self {
        let len = ((0.1 * fs) as usize).clamp(4, MAX_RMS);
        let lp_hz = if 450.0 < 0.4 * fs { 450.0 } else { 0.4 * fs };
        let calib_skip_s = (0.5 * fs) as u64 + len as u64;
        let calib_len_s = (rest_s.max(0.2) * fs) as u64;
        EmgProcessor {
            hp: Cascade::<2>::butter4_highpass(fs, 20.0),
            // Q=10: wide enough that the notch stops ringing within ~60 ms after a large burst
            // (Q=30 rang for ~0.4 s and delayed offset detection).
            notch: Biquad::notch(fs, mains_hz, 10.0),
            lp: Biquad::lowpass(fs, lp_hz, BUTTER2_Q),
            buf: [0.0; MAX_RMS],
            len,
            pos: 0,
            sum: 0.0,
            n: 0,
            calib_start: calib_skip_s, // skip filter transient + RMS fill
            calib_end: calib_skip_s + calib_len_s,
            calib_len_s,
            cnt: 0.0,
            mean: 0.0,
            m2: 0.0,
            k,
            on_thr: f32::MAX,
            off_thr: f32::MAX,
            min_on: ((0.03 * fs) as usize).max(1),
            run_on: 0,
            run_off: 0,
            active: false,
        }
    }

    pub fn threshold(&self) -> f32 {
        self.on_thr
    }

    /// Restart baseline calibration from the current sample.
    pub fn recalibrate(&mut self) {
        self.calib_start = self.n + (self.len as u64);
        self.calib_end = self.calib_start + self.calib_len_s;
        self.cnt = 0.0;
        self.mean = 0.0;
        self.m2 = 0.0;
        self.on_thr = f32::MAX;
        self.off_thr = f32::MAX;
        self.run_on = 0;
        self.run_off = 0;
        self.active = false;
    }

    pub fn push(&mut self, x: f32) -> EmgOut {
        self.push_gated(x, false)
    }

    /// Push one sample with an optional external artefact flag (pauses calibration and suppresses new onsets).
    pub fn push_gated(&mut self, x: f32, artefact: bool) -> EmgOut {
        let y = self.lp.process(self.notch.process(self.hp.process(x)));
        let sq = y * y;
        self.sum += sq - self.buf[self.pos];
        self.buf[self.pos] = sq;
        self.pos = (self.pos + 1) % self.len;
        if self.pos == 0 {
            self.sum = self.buf[..self.len].iter().sum();
        }
        let env = sqrtf(self.sum.max(0.0) / self.len as f32);
        let n = self.n;
        self.n += 1;

        let mut out = EmgOut { filtered: y, envelope: env, ..Default::default() };
        if n >= self.calib_start && n < self.calib_end {
            if artefact {
                self.calib_end += 1;
            } else {
                self.cnt += 1.0;
                let d = env - self.mean;
                self.mean += d / self.cnt;
                self.m2 += d * (env - self.mean);
            }
        }
        if n == self.calib_end {
            let sd = sqrtf(self.m2 / self.cnt.max(1.0));
            // floor the spread so a very quiet baseline cannot produce a hair-trigger
            let sd = sd.max(0.1 * self.mean);
            self.on_thr = self.mean + self.k * sd;
            self.off_thr = self.mean + 0.5 * self.k * sd;
        }
        out.calibrated = n >= self.calib_end;
        if !out.calibrated {
            return out;
        }
        if artefact {
            self.run_on = 0;
            out.active = self.active;
            return out;
        }
        if !self.active {
            if env > self.on_thr {
                self.run_on += 1;
                if self.run_on >= self.min_on {
                    self.active = true;
                    out.onset = true;
                    self.run_on = 0;
                    self.run_off = 0;
                }
            } else {
                self.run_on = 0;
            }
        } else if env < self.off_thr {
            self.run_off += 1;
            if self.run_off >= 3 * self.min_on {
                self.active = false;
                self.run_off = 0;
            }
        } else {
            self.run_off = 0;
        }
        out.active = self.active;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic white-ish noise (xorshift) so tests need no rand crate.
    fn noise(state: &mut u32) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        (*state as f32 / u32::MAX as f32) - 0.5
    }

    #[test]
    fn detects_burst_onset_and_offset() {
        let fs = 1000.0;
        let mut p = EmgProcessor::new(fs, 50.0, 2.0, 5.0);
        let mut s = 12345u32;
        let (mut onsets, mut first_onset, mut last_active) = (0, None, None);
        for i in 0..8000usize {
            let t = i as f32 / fs;
            let burst = (4.0..5.0).contains(&t);
            let amp = if burst { 0.5 } else { 0.01 };
            let x = amp * noise(&mut s) * 3.4;
            let o = p.push(x);
            if o.onset {
                onsets += 1;
                first_onset.get_or_insert(t);
            }
            if o.active {
                last_active = Some(t);
            }
        }
        assert_eq!(onsets, 1);
        assert!((first_onset.unwrap() - 4.0).abs() < 0.15, "{:?}", first_onset);
        // Offset is deliberately lazy: 100 ms RMS window + 90 ms off-debounce + decay to the
        // lower threshold, so ~0.3 s of latency after the true end of the burst is expected.
        assert!((0.0..0.35).contains(&(last_active.unwrap() - 5.0)), "{:?}", last_active);
    }

    #[test]
    fn recalibrate_and_artefact_gating_work() {
        let fs = 1000.0;
        let mut p = EmgProcessor::new(fs, 50.0, 1.0, 5.0);
        let mut s = 9876u32;
        for _ in 0..2000 {
            p.push(0.01 * noise(&mut s));
        }
        assert!(p.push(0.01 * noise(&mut s)).calibrated);
        // Artefact gating suppresses onset even for huge amplitude
        let mut saw_onset = false;
        for _ in 0..200 {
            if p.push_gated(1.0 * noise(&mut s), true).onset {
                saw_onset = true;
            }
        }
        assert!(!saw_onset);
        // Recalibrate resets calibration state
        p.recalibrate();
        assert!(!p.push(0.01 * noise(&mut s)).calibrated);
        for _ in 0..1500 {
            p.push(0.01 * noise(&mut s));
        }
        assert!(p.push(0.01 * noise(&mut s)).calibrated);
    }
}
