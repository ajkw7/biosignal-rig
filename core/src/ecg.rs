//! ECG conditioning and streaming QRS detection (Pan-Tompkins family).

use crate::biquad::{Biquad, BUTTER2_Q};
use libm::fabsf;

/// Diagnostic-ish chain for display/logging: 0.5 Hz HP (baseline), mains notch, 40 Hz LP.
#[derive(Clone, Copy, Debug)]
pub struct EcgFilter {
    hp: Biquad,
    notch: Biquad,
    lp: Biquad,
}

impl EcgFilter {
    pub fn new(fs: f32, mains_hz: f32) -> Self {
        EcgFilter {
            hp: Biquad::highpass(fs, 0.5, BUTTER2_Q),
            notch: Biquad::notch(fs, mains_hz, 30.0),
            lp: Biquad::lowpass(fs, 40.0, BUTTER2_Q),
        }
    }
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.lp.process(self.notch.process(self.hp.process(x)))
    }
}

/// Group delay of [`EcgFilter`] at QRS frequencies (dominated by the 40 Hz 2nd-order low-pass, ~sqrt(2)/(2*pi*40) s).
/// Reported beat indices are shifted back by this so they point at the R peak of the *input* signal.
pub const ECG_FILTER_DELAY_S: f32 = 0.0056;

const RING: usize = 2048;
const MAX_MWI: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beat {
    /// Sample index of the R peak (in the input stream's own numbering).
    pub index: i64,
    /// Sample index at which the detector emitted the beat (latency = emitted_at - index).
    pub emitted_at: i64,
    /// RR interval to the previous beat in seconds (0.0 for the first beat).
    pub rr_s: f32,
    /// True if found by the missed-beat search-back rather than the normal threshold.
    pub searchback: bool,
    /// Pearson correlation of this beat's QRS-centred segment with the running template of recent
    /// good beats (1.0 for the first beat). Low values = noise, motion, or a different morphology
    /// (e.g. an ectopic beat). The beat is emitted `SEG_POST_S` after the R peak so the segment is complete.
    pub corr: f32,
}

/// Segment around R used for the morphology check: SEG_PRE_S before, SEG_POST_S after.
pub const SEG_PRE_S: f32 = 0.12;
pub const SEG_POST_S: f32 = 0.12;
const SEG_MAX: usize = 257;

/// Streaming QRS detector. Feed it the output of [`EcgFilter`] (or any baseline-free ECG).
pub struct QrsDetector {
    fs: f32,
    hp: Biquad,
    lp: Biquad,
    b: [f32; 4], // b[0]=bp[n-1] .. b[3]=bp[n-4]
    mwi_len: usize,
    mwi_buf: [f32; MAX_MWI],
    mwi_pos: usize,
    mwi_sum: f32,
    m1: f32,
    m2: f32,
    xring: [f32; RING],
    bpring: [f32; RING],
    dring: [f32; RING],
    n: i64,
    learn_n: i64,
    learn_max: f32,
    learn_sum: f32,
    spki: f32,
    npki: f32,
    thr: f32,
    last_beat: i64,
    last_r: i64,
    rr: [f32; 8],
    rr_n: usize,
    rr_i: usize,
    last_slope: f32,
    cand: Option<(i64, f32)>,
    refractory: i64,
    pre: usize,
    post: usize,
    template: [f32; SEG_MAX],
    have_template: bool,
    low_run: u8,
    pending: Option<Beat>,
    comp: i64,
}

#[inline]
fn at(r: &[f32; RING], i: i64) -> f32 {
    if i < 0 {
        0.0
    } else {
        r[(i as usize) & (RING - 1)]
    }
}

impl QrsDetector {
    pub fn new(fs: f32) -> Self {
        let mwi_len = ((0.15 * fs) as usize).clamp(3, MAX_MWI);
        QrsDetector {
            fs,
            hp: Biquad::highpass(fs, 5.0, BUTTER2_Q),
            lp: Biquad::lowpass(fs, 15.0, BUTTER2_Q),
            b: [0.0; 4],
            mwi_len,
            mwi_buf: [0.0; MAX_MWI],
            mwi_pos: 0,
            mwi_sum: 0.0,
            m1: 0.0,
            m2: 0.0,
            xring: [0.0; RING],
            bpring: [0.0; RING],
            dring: [0.0; RING],
            n: 0,
            learn_n: (2.0 * fs) as i64,
            learn_max: 0.0,
            learn_sum: 0.0,
            spki: 0.0,
            npki: 0.0,
            thr: f32::MAX,
            last_beat: i64::MIN / 2,
            last_r: i64::MIN / 2,
            rr: [0.0; 8],
            rr_n: 0,
            rr_i: 0,
            last_slope: 0.0,
            cand: None,
            refractory: (0.2 * fs) as i64,
            pre: ((SEG_PRE_S * fs) as usize).min((SEG_MAX - 1) / 2),
            post: ((SEG_POST_S * fs) as usize).min((SEG_MAX - 1) / 2),
            template: [0.0; SEG_MAX],
            have_template: false,
            low_run: 0,
            pending: None,
            comp: libm::roundf(ECG_FILTER_DELAY_S * fs) as i64,
        }
    }

    /// Override the filter group-delay compensation (seconds).
    pub fn with_delay_comp(mut self, delay_s: f32) -> Self {
        self.comp = libm::roundf(delay_s * self.fs) as i64;
        self
    }

    /// Mean of the recent RR intervals in seconds (None until two beats have been seen).
    pub fn mean_rr(&self) -> Option<f32> {
        if self.rr_n == 0 {
            return None;
        }
        Some(self.rr[..self.rr_n].iter().sum::<f32>() / self.rr_n as f32)
    }

    pub fn heart_rate_bpm(&self) -> Option<f32> {
        self.mean_rr().map(|r| 60.0 / r)
    }

    fn argmax_abs(&self, ring: &[f32; RING], lo: i64, hi: i64) -> i64 {
        let lo = lo.max(0).max(self.n - RING as i64 + 1);
        let hi = hi.min(self.n - 1);
        let (mut bi, mut bv) = (hi, -1.0f32);
        let mut i = lo;
        while i <= hi {
            let v = fabsf(at(ring, i));
            if v > bv {
                bv = v;
                bi = i;
            }
            i += 1;
        }
        bi
    }

    /// Zero-mean, unit-norm copy of the conditioned signal around `idx` into `out`; returns false if flat or out of ring range.
    fn segment(&self, idx: i64, out: &mut [f32; SEG_MAX]) -> bool {
        let len = self.pre + self.post + 1;
        let start = idx - self.pre as i64;
        let oldest = (self.n - RING as i64).max(0);
        if start < oldest || start + (len as i64) > self.n {
            return false;
        }
        let mut mean = 0.0f32;
        for k in 0..len {
            out[k] = at(&self.xring, start + k as i64);
            mean += out[k];
        }
        mean /= len as f32;
        let mut ss = 0.0f32;
        for v in out[..len].iter_mut() {
            *v -= mean;
            ss += *v * *v;
        }
        if ss < 1e-12 {
            return false;
        }
        let inv = 1.0 / libm::sqrtf(ss);
        for v in out[..len].iter_mut() {
            *v *= inv;
        }
        true
    }

    /// Morphology score of the beat at `idx` against the running template, then update the template.
    fn beat_corr(&mut self, idx: i64) -> f32 {
        let len = self.pre + self.post + 1;
        let mut seg = [0.0f32; SEG_MAX];
        if !self.have_template {
            if !self.segment(idx, &mut seg) {
                return 0.0;
            }
            self.template = seg;
            self.have_template = true;
            return 1.0;
        }
        let mut best_c = -1.0f32;
        let mut best_seg = [0.0f32; SEG_MAX];
        let mut any = false;
        for d in -2i64..=2i64 {
            if !self.segment(idx + d, &mut seg) {
                continue;
            }
            let mut c = 0.0f32;
            for k in 0..len {
                c += seg[k] * self.template[k];
            }
            if !any || c > best_c {
                best_c = c;
                best_seg = seg;
                any = true;
            }
        }
        if !any {
            return 0.0;
        }
        if best_c > 0.9 {
            // adapt slowly, only from clearly good beats so noise cannot corrupt the template
            let mut ss = 0.0f32;
            for k in 0..len {
                self.template[k] = 0.8 * self.template[k] + 0.2 * best_seg[k];
                ss += self.template[k] * self.template[k];
            }
            let inv = 1.0 / libm::sqrtf(ss);
            for v in self.template[..len].iter_mut() {
                *v *= inv;
            }
            self.low_run = 0;
        } else if best_c < 0.75 {
            // six poor beats in a row: the template itself is probably wrong (e.g. first beat was noise)
            self.low_run += 1;
            if self.low_run >= 6 {
                self.template = best_seg;
                self.low_run = 0;
            }
        } else if best_c >= 0.85 {
            self.low_run = 0;
        }
        best_c
    }

    fn accept(&mut self, pk_idx: i64, pk: f32, searchback: bool) -> Beat {
        let w = if searchback { 0.25 } else { 0.125 };
        let pk_eff = if !searchback && self.rr_n >= 2 && self.spki > 0.0 {
            pk.min(4.0 * self.spki)
        } else {
            pk
        };
        self.spki = w * pk_eff + (1.0 - w) * self.spki;
        self.thr = self.npki + 0.25 * (self.spki - self.npki);

        // locate the R peak: coarse on the band-passed trace, refined on the conditioned trace
        let span = self.mwi_len as i64 + (0.04 * self.fs) as i64;
        let coarse = self.argmax_abs(&self.bpring, pk_idx - span, pk_idx);
        let r = (0.05 * self.fs) as i64;
        let idx = self.argmax_abs(&self.xring, coarse - r, coarse + r);

        let mut rr_s = 0.0;
        if self.last_r > i64::MIN / 4 {
            rr_s = (idx - self.last_r) as f32 / self.fs;
            if rr_s > 0.25 && rr_s < 2.5 {
                self.rr[self.rr_i] = rr_s;
                self.rr_i = (self.rr_i + 1) % self.rr.len();
                if self.rr_n < self.rr.len() {
                    self.rr_n += 1;
                }
            }
        }
        // slope reference for T-wave discrimination
        let mut s = 0.0f32;
        let mut i = (pk_idx - self.mwi_len as i64).max(self.n - RING as i64 + 1).max(0);
        while i <= pk_idx {
            s = s.max(at(&self.dring, i));
            i += 1;
        }
        self.last_slope = s;
        self.last_beat = pk_idx;
        self.last_r = idx;
        self.cand = None;
        Beat { index: idx, emitted_at: self.n - 1, rr_s, searchback, corr: 1.0 }
    }

    /// Push one conditioned ECG sample. May return a beat (always delayed by ~0.1–0.3 s).
    pub fn push(&mut self, x: f32) -> Option<Beat> {
        let n = self.n;
        let bp = self.lp.process(self.hp.process(x));
        // five-point derivative
        let d = (2.0 * bp + self.b[0] - self.b[2] - 2.0 * self.b[3]) * (self.fs / 8.0);
        self.b = [bp, self.b[0], self.b[1], self.b[2]];
        let sq = d * d;

        // moving-window integration
        let old = self.mwi_buf[self.mwi_pos];
        self.mwi_buf[self.mwi_pos] = sq;
        self.mwi_sum += sq - old;
        self.mwi_pos += 1;
        if self.mwi_pos >= self.mwi_len {
            self.mwi_pos = 0;
            // recompute occasionally so f32 drift cannot accumulate
            self.mwi_sum = self.mwi_buf[..self.mwi_len].iter().sum();
        }
        let mwi = self.mwi_sum.max(0.0) / self.mwi_len as f32;

        let slot = (n as usize) % RING;
        self.xring[slot] = x;
        self.bpring[slot] = bp;
        self.dring[slot] = fabsf(d);
        self.n += 1;

        // learning phase: seed signal/noise peak estimates from the first 2 s
        if n < self.learn_n {
            self.learn_max = self.learn_max.max(mwi);
            self.learn_sum += mwi;
            if n == self.learn_n - 1 {
                self.spki = 0.25 * self.learn_max;
                self.npki = 0.5 * self.learn_sum / self.learn_n as f32;
                self.thr = self.npki + 0.25 * (self.spki - self.npki);
            }
            self.m2 = self.m1;
            self.m1 = mwi;
            return None;
        }

        let mut out = None;
        let mut accepted = false;
        // local maximum of the integrated signal at n-1
        if self.m1 > self.m2 && self.m1 >= mwi {
            let pk = self.m1;
            let pk_idx = n - 1;
            let since = pk_idx - self.last_beat;
            if since > self.refractory {
                if pk > self.thr {
                    let mut is_t = false;
                    if since < (0.36 * self.fs) as i64 && self.last_slope > 0.0 {
                        let mut s = 0.0f32;
                        let mut i = pk_idx - self.mwi_len as i64;
                        while i <= pk_idx {
                            s = s.max(at(&self.dring, i));
                            i += 1;
                        }
                        is_t = s < 0.5 * self.last_slope;
                    }
                    if is_t {
                        self.npki = 0.125 * pk + 0.875 * self.npki;
                        self.thr = self.npki + 0.25 * (self.spki - self.npki);
                    } else {
                        self.pending = Some(self.accept(pk_idx, pk, false));
                        accepted = true;
                    }
                } else {
                    self.npki = 0.125 * pk + 0.875 * self.npki;
                    self.thr = self.npki + 0.25 * (self.spki - self.npki);
                    if pk > 0.5 * self.thr && self.cand.is_none_or(|(_, v)| pk > v) {
                        self.cand = Some((pk_idx, pk));
                    }
                }
            }
        }

        // search-back: no beat for 1.66 x mean RR -> take the best sub-threshold candidate
        if !accepted && self.pending.is_none() {
            if let (Some(rr), Some((ci, cv))) = (self.mean_rr(), self.cand) {
                let span = self.mwi_len as i64 + (0.04 * self.fs) as i64;
                let max_age = (RING as i64) - span - (self.pre as i64) - 4;
                if (n - self.last_beat) as f32 > 1.66 * rr * self.fs && cv > 0.5 * self.thr && (self.n - ci) < max_age {
                    self.pending = Some(self.accept(ci, cv, true));
                    accepted = true;
                }
            }
        }
        // threshold decay if no beat has been accepted for a long time (e.g. after a giant motion spike)
        if !accepted && self.pending.is_none() && self.last_beat > i64::MIN / 4 {
            let timeout = ((2.5 * self.mean_rr().unwrap_or(1.2) * self.fs) as i64).max((3.0 * self.fs) as i64);
            let step = ((0.5 * self.fs) as i64).max(1);
            let since_last = n - self.last_beat;
            if since_last > timeout && since_last % step == 0 {
                self.spki *= 0.75;
                self.thr = self.npki + 0.25 * (self.spki - self.npki);
            }
        }
        // release a pending beat once its post-R segment (plus ±2 lag samples) has been received
        if let Some(mut b) = self.pending {
            if self.n > b.index + self.post as i64 + 2 {
                self.pending = None;
                b.corr = self.beat_corr(b.index);
                b.index = (b.index - self.comp).max(0); // undo the conditioning filter's delay (after corr, which needs the ring index)
                b.emitted_at = self.n - 1;
                out = Some(b);
            }
        }
        self.m2 = self.m1;
        self.m1 = mwi;
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::vec::Vec;

    /// Minimal synthetic ECG: Gaussian P, QRS, T per beat. Returns (signal, true R indices).
    pub fn synth(fs: f32, secs: f32, hr: f32) -> (Vec<f32>, Vec<i64>) {
        let n = (fs * secs) as usize;
        let mut x = std::vec![0.0f32; n];
        let rr = 60.0 / hr;
        let mut truth = Vec::new();
        let mut t0 = 0.5;
        while t0 < secs - 0.5 {
            truth.push((t0 * fs).round() as i64);
            for (dt, a, w) in [(-0.2, 0.12, 0.025), (-0.03, -0.12, 0.010), (0.0, 1.0, 0.010), (0.03, -0.25, 0.010), (0.25, 0.3, 0.05)] {
                let c = t0 + dt;
                for i in ((c - 5.0 * w) * fs).max(0.0) as usize..(((c + 5.0 * w) * fs) as usize).min(n) {
                    let t = i as f32 / fs - c;
                    x[i] += a * libm::expf(-t * t / (2.0 * w * w));
                }
            }
            t0 += rr;
        }
        (x, truth)
    }

    fn score(beats: &[Beat], truth: &[i64], fs: f32, skip_s: f32) -> (usize, usize, usize) {
        let tol = (0.075 * fs) as i64;
        let truth: Vec<_> = truth.iter().filter(|&&t| t as f32 > skip_s * fs).collect();
        let tp = truth.iter().filter(|&&&t| beats.iter().any(|b| (b.index - t).abs() <= tol)).count();
        let fp = beats.iter().filter(|b| b.index as f32 > skip_s * fs && !truth.iter().any(|&&t| (b.index - t).abs() <= tol)).count();
        (tp, truth.len() - tp, fp)
    }

    #[test]
    fn detects_clean_synthetic_ecg_at_several_rates() {
        for &(fs, hr) in &[(250.0, 60.0), (250.0, 110.0), (360.0, 75.0), (500.0, 45.0)] {
            let (x, truth) = synth(fs, 60.0, hr);
            let mut f = EcgFilter::new(fs, 50.0);
            let mut d = QrsDetector::new(fs);
            let beats: Vec<_> = x.iter().filter_map(|&v| d.push(f.process(v))).collect();
            let (tp, fnn, fp) = score(&beats, &truth, fs, 3.0);
            assert!(fnn <= 1 && fp <= 1, "fs {fs} hr {hr}: tp {tp} fn {fnn} fp {fp}");
            let bpm = d.heart_rate_bpm().unwrap();
            assert!((bpm - hr).abs() < 2.0, "hr {hr} got {bpm}");
        }
    }

    #[test]
    fn corr_flags_a_corrupted_beat_but_not_clean_ones() {
        let fs = 250.0;
        let (mut x, truth) = synth(fs, 40.0, 70.0);
        // wreck beat #20 with broadband junk of QRS-like amplitude
        let c = truth[20] as usize;
        let mut s = 99u32;
        for i in c - 20..c + 20 {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            x[i] += 1.5 * (s as f32 / u32::MAX as f32 - 0.5);
        }
        let mut f = EcgFilter::new(fs, 50.0);
        let mut d = QrsDetector::new(fs);
        let beats: Vec<_> = x.iter().filter_map(|&v| d.push(f.process(v))).collect();
        let tol = (0.075 * fs) as i64;
        let bad = beats.iter().find(|b| (b.index - truth[20]).abs() <= tol).expect("beat 20 detected");
        assert!(bad.corr < 0.8, "corrupted beat corr {}", bad.corr);
        let clean: Vec<_> = beats.iter().filter(|b| (b.index - truth[20]).abs() > 5 * tol && b.index as f32 > 4.0 * fs).collect();
        assert!(clean.iter().all(|b| b.corr > 0.95), "min clean corr {:?}", clean.iter().map(|b| b.corr).fold(1.0, f32::min));
    }

    #[test]
    fn survives_mains_and_baseline_wander() {
        let fs = 250.0;
        let (mut x, truth) = synth(fs, 60.0, 72.0);
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f32 / fs;
            *v += 0.4 * libm::sinf(2.0 * core::f32::consts::PI * 50.0 * t) + 0.8 * libm::sinf(2.0 * core::f32::consts::PI * 0.25 * t);
        }
        let mut f = EcgFilter::new(fs, 50.0);
        let mut d = QrsDetector::new(fs);
        let beats: Vec<_> = x.iter().filter_map(|&v| d.push(f.process(v))).collect();
        let (_tp, fnn, fp) = score(&beats, &truth, fs, 3.0);
        assert!(fnn <= 2 && fp <= 2, "fn {fnn} fp {fp}");
    }

    #[test]
    fn recovers_after_giant_motion_spike() {
        let fs = 250.0;
        let (mut x, truth) = synth(fs, 30.0, 72.0);
        // Inject a 20x normal amplitude spike at 10 s
        let idx = (10.0 * fs) as usize;
        x[idx] += 20.0;
        x[idx + 1] -= 20.0;
        let mut f = EcgFilter::new(fs, 50.0);
        let mut d = QrsDetector::new(fs);
        let beats: Vec<_> = x.iter().filter_map(|&v| d.push(f.process(v))).collect();
        let late_truth: Vec<_> = truth.iter().copied().filter(|&t| t as f32 > 15.0 * fs).collect();
        let late_beats: Vec<_> = beats.iter().copied().filter(|b| b.index as f32 > 15.0 * fs).collect();
        let (tp, fnn, _fp) = score(&late_beats, &late_truth, fs, 15.0);
        assert!(fnn == 0 && tp == late_truth.len(), "tp {tp} fn {fnn}");
    }

    #[test]
    fn searchback_at_360hz_low_hr_no_ring_wrap() {
        let fs = 360.0;
        let (mut x, truth) = synth(fs, 30.0, 50.0);
        // Halve one beat's amplitude at ~15 s to force searchback
        let target = truth.iter().copied().find(|&t| t as f32 > 14.0 * fs).unwrap() as usize;
        for i in (target - 25)..(target + 25) {
            x[i] *= 0.45;
        }
        let mut f = EcgFilter::new(fs, 50.0);
        let mut d = QrsDetector::new(fs);
        let beats: Vec<_> = x.iter().filter_map(|&v| d.push(f.process(v))).collect();
        let (tp, fnn, fp) = score(&beats, &truth, fs, 3.0);
        assert!(fnn == 0 && fp == 0, "tp {tp} fn {fnn} fp {fp}");
        assert!(beats.iter().all(|b| b.index >= 0 && b.corr > 0.7));
    }

    #[test]
    fn template_recovers_from_moderately_corrupted_initial_beat() {
        let fs = 250.0;
        let (mut x, truth) = synth(fs, 25.0, 72.0);
        // Corrupt the first beat after the 2 s learning window so initial template has ~0.6-0.75 corr
        let first_after_learn = truth.iter().copied().find(|&t| t as f32 > 2.2 * fs).unwrap() as usize;
        let start = first_after_learn - 25;
        for i in start..(first_after_learn + 25) {
            x[i] += 0.6 * if (i - start) % 2 == 0 { 1.0 } else { -1.0 };
        }
        let mut f = EcgFilter::new(fs, 50.0);
        let mut d = QrsDetector::new(fs);
        let beats: Vec<_> = x.iter().filter_map(|&v| d.push(f.process(v))).collect();
        let tail: Vec<_> = beats.iter().filter(|b| b.index as f32 > 15.0 * fs).collect();
        assert!(!tail.is_empty() && tail.iter().all(|b| b.corr > 0.9), "tail corrs: {:?}", tail.iter().map(|b| b.corr).collect::<Vec<_>>());
    }
}
