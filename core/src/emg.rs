//! Surface EMG: band-pass + mains notch, RMS envelope, and an adaptive-threshold onset detector.

use crate::biquad::{Biquad, Cascade, BUTTER2_Q};
use crate::quality::{flags, QualityConfig};
use libm::{cosf, sqrtf};

const MAX_RMS: usize = 256;
/// Onsets are at least ~0.12 s apart and wait for at most a 1 s window plus `CHECK_AFTER_S`.
const MAX_PENDING: usize = 12;
/// Each pending onset can give two events at once.
const MAX_EVENTS: usize = 2 * MAX_PENDING;
/// Raw samples kept for the onset check: `CHECK_S` up to 2560 Hz, a shorter time above that.
const MAX_RAW: usize = 1024;
/// The onset check looks at this much raw signal; it and its half are whole numbers of cycles at 50 and at 60 Hz.
const CHECK_S: f32 = 0.4;
/// It looks when the onset is found, and again this much later. The second look starts 40 ms before the onset, about
/// as long as an onset takes to be found.
const CHECK_AFTER_S: f32 = 0.36;
/// The end of the signal that is also looked at by itself when an onset is found, to see something that just started.
const CHECK_NOW_S: f32 = 0.06;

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

/// What `EmgProcessor::next_event` reports. The number is the sample index of the onset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnsetEvent {
    /// A new burst. Provisional if the onset check is on: `Confirmed` or `Retracted` follows.
    Onset(u64),
    Confirmed(u64),
    /// The onset was an artefact.
    Retracted(u64),
}

#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    at: u64,
    /// `Onset` has been sent.
    shown: bool,
    /// Waits for the flags of its own window, as the window before had a flag other than drift.
    wait: bool,
    /// Looked like an artefact when it was found: not shown unless the check at the end passes.
    suspect: bool,
    /// Passed the check at the end.
    passed: bool,
}

#[derive(Clone, Copy, Debug)]
struct OnsetCheck {
    rail_lo: f32,
    rail_hi: f32,
    flat_pp: f32,
    mains_max: f32,
    hold_all: bool,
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
    /// How many more drift-only samples calibration will sit out before it starts using them.
    drift_wait: u64,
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
    /// Sample index of the onset `active` comes from.
    active_at: u64,
    /// That onset has not been shown.
    active_held: bool,
    pending: [Pending; MAX_PENDING],
    pending_n: usize,
    events: [OnsetEvent; MAX_EVENTS],
    events_n: usize,
    check: Option<OnsetCheck>,
    raw: [f32; MAX_RAW],
    raw_pos: usize,
    check_len: usize,
    check_now: usize,
    check_after: u64,
    g_coeff: f32,
    /// Samples since the end of a window with a flag other than drift, or since the check last saw an artefact where
    /// an onset would have been, while its tail may still be in the envelope.
    tail: Option<u32>,
    tail_max: u32,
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
            drift_wait: calib_len_s,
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
            active_at: 0,
            active_held: false,
            pending: [Pending::default(); MAX_PENDING],
            pending_n: 0,
            events: [OnsetEvent::Onset(0); MAX_EVENTS],
            events_n: 0,
            check: None,
            raw: [0.0; MAX_RAW],
            raw_pos: 0,
            check_len: ((CHECK_S * fs) as usize).clamp(4, MAX_RAW),
            check_now: ((CHECK_NOW_S * fs) as usize).clamp(4, MAX_RAW),
            check_after: (CHECK_AFTER_S * fs).min(0.9 * MAX_RAW as f32) as u64,
            g_coeff: 2.0 * cosf(2.0 * core::f32::consts::PI * mains_hz / fs),
            tail: None,
            tail_max: (0.4 * fs) as u32,
        }
    }

    /// Check the raw signal around every onset that `push_flagged` finds for the artefacts `cfg` describes: samples on
    /// a rail, a flat line, mains hum. `cfg` is the one given to `QualityMonitor`, which sees `x + offset`.
    ///
    /// Quality windows alone cannot do this. Their flags come up to 1 s after the onset, and an artefact that starts
    /// late in a window need not flag it at all.
    ///
    /// There is no onset while the last 0.4 s show an artefact, as its end looks like a burst too. Any other onset is
    /// still reported at once, unless the last 60 ms look wrong. 0.36 s later it is confirmed or retracted. One that
    /// looked wrong is reported then if it passes, and not at all if it does not. With `hold_all` every onset waits
    /// for the check, and none is ever retracted.
    pub fn check_onsets(&mut self, cfg: &QualityConfig, offset: f32, hold_all: bool) {
        self.check = Some(OnsetCheck {
            rail_lo: cfg.rail_lo - offset,
            rail_hi: cfg.rail_hi - offset,
            flat_pp: cfg.flat_pp,
            mains_max: cfg.mains_max,
            hold_all,
        });
    }

    pub fn threshold(&self) -> f32 {
        self.on_thr
    }

    /// Restart baseline calibration from the current sample. Onsets still waiting for a verdict get none.
    pub fn recalibrate(&mut self) {
        self.calib_start = self.n + (self.len as u64);
        self.calib_end = self.calib_start + self.calib_len_s;
        self.drift_wait = self.calib_len_s;
        self.cnt = 0.0;
        self.mean = 0.0;
        self.m2 = 0.0;
        self.on_thr = f32::MAX;
        self.off_thr = f32::MAX;
        self.run_on = 0;
        self.run_off = 0;
        self.active = false;
        self.active_held = false;
        self.pending_n = 0;
        self.events_n = 0;
        self.tail = None;
    }

    pub fn push(&mut self, x: f32) -> EmgOut {
        self.push_inner(x, false, false, false, false)
    }

    /// Push one sample with an optional external artefact flag (pauses calibration and suppresses new onsets).
    pub fn push_gated(&mut self, x: f32, artefact: bool) -> EmgOut {
        self.push_inner(x, artefact, false, false, false)
    }

    /// Like `push_gated`, but takes the flags of the last complete quality window. They pause calibration.
    /// When drift (`MOTION`) is the only flag, calibration waits at most `rest_s` in total for better
    /// windows, then learns from the drifting ones too: the 20 Hz high-pass has removed the drift from
    /// the envelope. Windows with any other flag are never learned from.
    ///
    /// Drift alone does not suppress onsets either. After a window with any other flag, onsets are held
    /// back, since those flags say nothing about the present samples: call `end_window` for them.
    ///
    /// Call `next_event` until it is empty after each call. `onset` in the result is only true for an onset
    /// reported at once.
    pub fn push_flagged(&mut self, x: f32, q_flags: u8) -> EmgOut {
        self.push_inner(x, q_flags != 0, q_flags == flags::MOTION, q_flags & !flags::MOTION != 0, true)
    }

    /// Call after the last `push_flagged` of each quality window, with that window's own flags. Reports the
    /// onsets held back in it, or drops them if a flag other than drift shows it was bad.
    pub fn end_window(&mut self, q_flags: u8) {
        let bad = q_flags & !flags::MOTION != 0;
        let mut i = 0;
        while i < self.pending_n {
            if !self.pending[i].wait {
                i += 1;
            } else if bad {
                self.drop_pending(i); // look again in the next window
            } else {
                self.pending[i].wait = false;
                i += !self.advance(i) as usize;
            }
        }
        if bad {
            self.tail = Some(0);
        }
    }

    /// The next onset, confirmation or retraction, oldest first.
    pub fn next_event(&mut self) -> Option<OnsetEvent> {
        if self.events_n == 0 {
            return None;
        }
        let e = self.events[0];
        self.events.copy_within(1..self.events_n, 0);
        self.events_n -= 1;
        Some(e)
    }

    fn emit(&mut self, e: OnsetEvent) {
        if self.events_n < MAX_EVENTS {
            self.events[self.events_n] = e;
            self.events_n += 1;
        }
    }

    fn remove_pending(&mut self, i: usize) {
        self.pending.copy_within(i + 1..self.pending_n, i);
        self.pending_n -= 1;
    }

    /// Pending onset `i` was an artefact.
    fn drop_pending(&mut self, i: usize) {
        let p = self.pending[i];
        if p.shown {
            self.emit(OnsetEvent::Retracted(p.at));
        }
        if self.active && self.active_at == p.at {
            self.active = false;
            self.active_held = false;
        }
        self.remove_pending(i);
    }

    /// Report what is now known about pending onset `i`. True if that was all, and it is no longer pending.
    fn advance(&mut self, i: usize) -> bool {
        let p = self.pending[i];
        if p.wait || (p.suspect && !p.passed) {
            return false;
        }
        if !p.shown {
            self.pending[i].shown = true;
            self.emit(OnsetEvent::Onset(p.at));
            if self.active_at == p.at {
                self.active_held = false;
            }
        }
        if p.passed {
            self.emit(OnsetEvent::Confirmed(p.at));
        } else if self.check.is_some() {
            return false;
        }
        self.remove_pending(i);
        true
    }

    /// Which artefacts that can cause an onset show in `len` raw samples, the first of them `back` samples ago
    /// (`SATURATED`, `FLAT` and `MAINS`).
    fn artefacts(&self, c: &OnsetCheck, back: usize, len: usize) -> u8 {
        let first = self.raw_pos + self.check_len - back;
        let at = |i: usize| self.raw[(first + i) % self.check_len];
        let nf = len as f32;
        let mean = (0..len).map(at).sum::<f32>() / nf;
        let (mut sat, mut sq, mut s1, mut s2) = (0, 0.0, 0.0, 0.0);
        let block = self.check_len / 4;
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        // Quieter than the resting muscle was, too.
        let flat_pp = c.flat_pp.min(2.0 * self.mean);
        let mut f = 0;
        for i in 0..len {
            let x = at(i);
            sat += (x <= c.rail_lo || x >= c.rail_hi) as usize;
            lo = lo.min(x);
            hi = hi.max(x);
            if (i + 1) % block == 0 {
                if hi - lo < flat_pp {
                    f |= flags::FLAT;
                }
                lo = f32::MAX;
                hi = f32::MIN;
            }
            let d = x - mean;
            sq += d * d;
            let s0 = d + self.g_coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        if sat as f32 > 0.01 * nf {
            f |= flags::SATURATED;
        }
        // Hum below the threshold cannot have caused the onset.
        let mains = 2.0 * (s1 * s1 + s2 * s2 - self.g_coeff * s1 * s2) / (nf * nf);
        if mains > c.mains_max * sq / nf && mains > self.on_thr * self.on_thr {
            f |= flags::MAINS;
        }
        f
    }

    /// Whether an artefact caused the onset that `check_after` samples have passed since. It is there right after the
    /// onset then; one that starts later has nothing to do with it. Muscle can look like hum for a short time, so hum
    /// has to last.
    fn caused_by_artefact(&self, c: &OnsetCheck) -> bool {
        let f = self.artefacts(c, self.check_len, self.check_len / 2);
        f & !flags::MAINS != 0 || (f != 0 && self.artefacts(c, self.check_len, self.check_len) & flags::MAINS != 0)
    }

    fn push_inner(&mut self, x: f32, artefact: bool, drift_only: bool, hold: bool, events: bool) -> EmgOut {
        self.raw[self.raw_pos] = x;
        self.raw_pos = (self.raw_pos + 1) % self.check_len;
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
            if artefact && !(drift_only && self.drift_wait == 0) {
                self.calib_end += 1;
                if drift_only {
                    self.drift_wait -= 1;
                }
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
        if artefact && !drift_only && !hold {
            self.run_on = 0;
            out.active = self.active;
            return out;
        }
        if let Some(c) = self.check.filter(|_| events) {
            let due = |p: &Pending| !p.passed && n >= p.at + self.check_after;
            if let Some(i) = self.pending[..self.pending_n].iter().position(due) {
                if self.caused_by_artefact(&c) {
                    self.drop_pending(i);
                } else {
                    self.pending[i].passed = true;
                    self.advance(i);
                }
            }
        }
        // The end of an artefact rings on in the filters and the RMS window. That is over once the envelope has
        // come down; if it has not after 0.4 s, the muscle is active.
        if let Some(t) = self.tail {
            let over = t >= self.tail_max || (t >= self.len as u32 && env <= self.on_thr);
            self.tail = if over { None } else { Some(t + 1) };
        }
        if !self.active {
            if env > self.on_thr && self.tail.is_none() {
                self.run_on += 1;
                let check = self.check.filter(|_| events);
                if self.run_on < self.min_on {
                    // not yet
                } else if check.is_some_and(|c| self.artefacts(&c, self.check_len, self.check_len) != 0) {
                    self.run_on = 0;
                    self.tail = Some(0);
                } else {
                    self.active = true;
                    self.active_at = n;
                    let suspect = check.is_some_and(|c| c.hold_all || self.artefacts(&c, self.check_now, self.check_now) != 0);
                    out.onset = !hold && !suspect;
                    self.active_held = !out.onset;
                    if events {
                        if out.onset {
                            self.emit(OnsetEvent::Onset(n));
                        }
                        if (hold || check.is_some()) && self.pending_n < MAX_PENDING {
                            self.pending[self.pending_n] = Pending { at: n, shown: out.onset, wait: hold, suspect, passed: false };
                            self.pending_n += 1;
                        }
                    }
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
                self.active_held = false;
                self.run_off = 0;
            }
        } else {
            self.run_off = 0;
        }
        out.active = self.active && !self.active_held;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::{QualityConfig, QualityMonitor};
    use std::vec::Vec;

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

    /// Resting muscle plus `drift` at 0.3 Hz, gated by the quality flags of the previous window as
    /// the firmware does. `extra` is added to every flag. Returns (first calibrated sample, threshold, flags seen).
    fn calibrate_at_rest(drift: f32, extra: u8) -> (Option<u64>, f32, u8) {
        let fs = 1000.0;
        let mut p = EmgProcessor::new(fs, 50.0, 2.0, 5.0);
        let mut q = QualityMonitor::new(QualityConfig::emg(fs, -9.0, 9.0, 0.001, 50.0));
        let (mut s, mut f, mut seen, mut done) = (12345u32, extra, 0, None);
        for i in 0..20_000u64 {
            let x = 0.034 * noise(&mut s) + drift * libm::sinf(2.0 * core::f32::consts::PI * 0.3 * i as f32 / fs);
            if let Some(w) = q.push(x) {
                f = w.flags | extra;
                seen |= w.flags;
            }
            if p.push_flagged(x, f).calibrated && done.is_none() {
                done = Some(i);
            }
        }
        (done, p.threshold(), seen)
    }

    #[test]
    fn drift_delays_calibration_by_at_most_the_rest_time() {
        let (still, still_thr, seen) = calibrate_at_rest(0.0, 0);
        assert_eq!((still, seen), (Some(2600), 0));
        // Every window drifts: 2 s of waiting, then the same baseline as without the drift.
        let (drifting, thr, seen) = calibrate_at_rest(0.1, 0);
        assert_eq!((drifting, seen), (Some(4600), flags::MOTION));
        assert!((thr / still_thr - 1.0).abs() < 0.1, "{thr} vs {still_thr}");
    }

    #[test]
    fn calibration_never_learns_from_other_flags() {
        for bad in [flags::FLAT, flags::SATURATED, flags::MAINS, flags::LEAD_OFF] {
            assert_eq!(calibrate_at_rest(0.0, bad).0, None);
            assert_eq!(calibrate_at_rest(0.1, bad).0, None);
        }
    }

    #[test]
    fn short_drift_is_left_out_of_the_baseline() {
        let mut p = EmgProcessor::new(1000.0, 50.0, 2.0, 5.0);
        for round in 0..2u64 {
            let start = if round == 0 { 600 } else { 100 };
            let mut done = None;
            for i in 0..5000u64 {
                let drift = (1000..2500).contains(&i);
                if p.push_flagged(0.0, if drift { flags::MOTION } else { 0 }).calibrated {
                    done = done.or(Some(i));
                }
            }
            assert_eq!(done, Some(start + 2000 + 1500));
            p.recalibrate(); // allows for drift afresh
        }
    }

    /// Events reported as (when, event), driven as the firmware does, after a calibration on clean rest.
    /// `amp(i)` is the noise amplitude and `add(i)` anything on top of it. `check` is `hold_all`, or None for no check.
    fn events(check: Option<bool>, amp: impl Fn(u64) -> f32, add: impl Fn(u64) -> f32) -> (Vec<(u64, OnsetEvent)>, Vec<u8>) {
        let fs = 1000.0;
        let mut p = EmgProcessor::new(fs, 50.0, 2.0, 5.0);
        let cfg = QualityConfig::emg(fs, -5.0, 5.0, 0.001, 50.0);
        if let Some(hold_all) = check {
            p.check_onsets(&cfg, 0.0, hold_all);
        }
        let mut q = QualityMonitor::new(cfg);
        let (mut s, mut f, mut found, mut seen) = (12345u32, 0, Vec::new(), Vec::new());
        for i in 0..14_000u64 {
            let x = (amp(i) * noise(&mut s) + add(i)).clamp(-5.0, 5.0);
            let w = q.push(x);
            if let Some(w) = w {
                f = w.flags;
                seen.push(f);
            }
            let o = p.push_flagged(x, f);
            if w.is_some() {
                p.end_window(f);
            }
            let n = found.len();
            while let Some(e) = p.next_event() {
                found.push((i, e));
            }
            assert_eq!(o.onset, found[n..].contains(&(i, OnsetEvent::Onset(i))));
        }
        (found, seen)
    }

    /// The onsets of `events` without the check, as (when, sample index).
    fn onsets(amp: impl Fn(u64) -> f32, add: impl Fn(u64) -> f32) -> (Vec<(u64, u64)>, Vec<u8>) {
        let (found, seen) = events(None, amp, add);
        let at = |(when, e)| match e {
            OnsetEvent::Onset(at) => (when, at),
            _ => panic!("{e:?} without the check"),
        };
        (found.into_iter().map(at).collect(), seen)
    }

    fn sine(a: f32, hz: f32, i: u64) -> f32 {
        a * libm::sinf(2.0 * core::f32::consts::PI * hz * i as f32 / 1000.0)
    }

    fn burst(i: u64, from: u64, len: u64) -> f32 {
        if (from..from + len).contains(&i) { 1.7 } else { 0.034 }
    }

    #[test]
    fn a_short_burst_during_drift_is_reported_at_once() {
        // Within a window, across a boundary, and two in one window; small drift, and enough to keep the window flagged.
        for drift in [0.1, 0.8] {
            for (from, len) in [(8300, 100), (8300, 200), (8950, 200)] {
                let (found, seen) = onsets(|i| burst(i, from, len), |i| sine(drift, 0.3, i));
                assert_eq!(seen[7], flags::MOTION);
                assert_eq!(found.len(), 1, "{drift} {from} {len}: {found:?}");
                let (when, at) = found[0];
                assert!(when == at && (from..from + 60).contains(&at), "{found:?}");
            }
            let (found, _) = onsets(|i| burst(i, 8100, 150).max(burst(i, 8600, 150)), |i| sine(drift, 0.3, i));
            assert_eq!(found.len(), 2, "{found:?}");
        }
    }

    #[test]
    fn clean_drift_has_no_onsets() {
        for (a, hz) in [(0.1, 0.3), (2.0, 0.3), (3.0, 1.0), (2.0, 3.0)] {
            let (found, seen) = onsets(|_| 0.034, |i| sine(a, hz, i));
            assert!(found.is_empty() && seen.iter().all(|&f| f == flags::MOTION), "{a} {hz}: {found:?} {seen:?}");
        }
    }

    #[test]
    fn other_flags_apply_to_their_own_window() {
        let mains = |to: u64| move |i: u64| if (7000..to).contains(&i) { sine(1.0, 50.0, i) } else { 0.0 };
        let flagged = |from: u64, len: u64, to: u64| onsets(|i| burst(i, from, len), mains(to));
        // The window after a bad one is good: its burst is reported when it ends, where it happened.
        let (found, seen) = flagged(8400, 150, 8000);
        assert_eq!(&seen[6..9], &[0, flags::MAINS, 0]);
        let late: Vec<_> = found.iter().filter(|(_, at)| *at >= 8000).collect();
        assert!(late.len() == 1 && late[0].0 == 8999 && (8400..8460).contains(&late[0].1), "{found:?}");
        // A bad window after a bad one reports nothing.
        let (found, seen) = flagged(8400, 150, 9000);
        assert_eq!(&seen[7..9], &[flags::MAINS, flags::MAINS]);
        assert!(found.iter().all(|(_, at)| *at < 7100), "{found:?}");
        // A burst running from a bad window into a good one is reported in the good one, once it cannot be the
        // tail of whatever was wrong.
        let (found, _) = onsets(|i| burst(i, 8700, 1000), |i| if (7000..9000).contains(&i) { 6.0 } else { 0.0 });
        let late: Vec<_> = found.iter().filter(|(_, at)| *at >= 8000).collect();
        assert!(late.len() == 1 && late[0].0 == 9999 && (9400..9460).contains(&late[0].1), "{found:?}");
    }

    /// Starting at each of these, an artefact takes up little or much of its own quality window.
    const STARTS: [u64; 5] = [8020, 8300, 8600, 8800, 8950];

    #[test]
    fn an_artefact_after_a_good_window_is_not_left_standing() {
        use OnsetEvent::*;
        for from in STARTS {
            let on = move |i: u64| (from..from + 1500).contains(&i);
            // Mains and a rail are seen at once: there is no onset at all.
            for a in [0.3, 1.0, 3.0] {
                let (found, seen) = events(Some(false), |_| 0.034, |i| if on(i) { sine(a, 50.0, i) } else { 0.0 });
                assert!(found.is_empty() && seen[7] == 0, "mains {a} {from}: {found:?} {seen:?}");
            }
            let (found, _) = events(Some(false), |_| 0.034, |i| if on(i) { 6.0 } else { 0.0 });
            assert!(found.is_empty(), "rail {from}: {found:?}");
            // A line that goes dead away from the rails starts like a burst. It is taken back, also if it is short.
            for len in [300, 1500] {
                let on = move |i: u64| (from..from + len).contains(&i);
                let (found, _) = events(Some(false), |i| if on(i) { 0.0 } else { 0.034 }, |i| if on(i) { -3.0 } else { 0.0 });
                assert!(matches!(found[..], [(a, Onset(b)), (c, Retracted(d))] if a == b && b == d && c == a + 360 && a - from < 60), "flat {from} {len}: {found:?}");
            }
        }
        // Without the check they are all reported.
        let (found, _) = onsets(|_| 0.034, |i| if (8600..10_100).contains(&i) { sine(1.0, 50.0, i) } else { 0.0 });
        assert!(!found.is_empty());
    }

    #[test]
    fn a_burst_is_reported_at_once_and_then_confirmed() {
        use OnsetEvent::*;
        for from in STARTS {
            for (len, amp) in [(100, 1.7), (300, 0.3), (1500, 1.7)] {
                // Also with an artefact soon after it, in the same window for most starts, and with drift.
                for (hum, drift) in [(0.0, 0.0), (1.0, 0.0), (0.0, 0.8)] {
                    let (found, _) = events(
                        Some(false),
                        |i| if (from..from + len).contains(&i) { amp } else { 0.034 },
                        |i| sine(drift, 0.3, i) + if (from + 200..from + 2000).contains(&i) { sine(hum, 50.0, i) } else { 0.0 },
                    );
                    assert!(matches!(found[..], [(a, Onset(b)), (c, Confirmed(d))] if a == b && b == d && c == a + 360 && a - from < 60),
                        "{from} {len} {hum} {drift}: {found:?}");
                }
            }
        }
    }

    #[test]
    fn hold_all_reports_only_what_is_confirmed() {
        use OnsetEvent::*;
        let (found, _) = events(Some(true), |i| burst(i, 8600, 200), |_| 0.0);
        assert!(matches!(found[..], [(a, Onset(b)), (c, Confirmed(d))] if a == c && b == d && a == b + 360), "{found:?}");
        let flat = |i: u64| (8600..10_100).contains(&i);
        let (found, _) = events(Some(true), |i| if flat(i) { 0.0 } else { 0.034 }, |i| if flat(i) { -3.0 } else { 0.0 });
        assert!(found.is_empty(), "{found:?}");
    }

    #[test]
    fn the_check_and_the_flags_of_the_window_both_apply_after_a_bad_window() {
        use OnsetEvent::*;
        let hum = |i: u64| if (7000..8000).contains(&i) { sine(1.0, 50.0, i) } else { 0.0 };
        let late = |(found, _): (Vec<(u64, OnsetEvent)>, Vec<u8>)| found.into_iter().filter(|(w, _)| *w >= 8000).collect::<Vec<_>>();
        // Reported when its window ends, as without the check, whether or not the check is over by then.
        let found = late(events(Some(false), |i| burst(i, 8450, 150), hum));
        assert!(matches!(found[..], [(8999, Onset(a)), (8999, Confirmed(b))] if a == b && a - 8450 < 60), "{found:?}");
        let found = late(events(Some(false), |i| burst(i, 8800, 150), hum));
        assert!(matches!(found[..], [(8999, Onset(a)), (w, Confirmed(b))] if a == b && w == a + 360), "{found:?}");
        // The window is good, but the hum is back at its end.
        let found = late(events(Some(false), |_| 0.034, |i| hum(i) + if (8800..10_000).contains(&i) { sine(1.0, 50.0, i) } else { 0.0 }));
        assert!(found.is_empty(), "{found:?}");
    }
}
