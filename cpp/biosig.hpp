// biosig.hpp - header-only C++11 port of biosig-core (Rust). No heap, no STL containers,
// float only, so it builds under the Arduino-ESP32 core and on a laptop.
// Algorithms and constants mirror core/src/*.rs; python/tests/test_pipeline.py compares the two.
// Not a medical device.
#pragma once
#include <math.h>
#include <stdint.h>

namespace biosig {

static const float PI_F = 3.14159265358979323846f;
static const float BUTTER2_Q = 0.70710678f;

inline float fmaxf_(float a, float b) { return a > b ? a : b; }
inline int64_t imax(int64_t a, int64_t b) { return a > b ? a : b; }
inline int64_t imin(int64_t a, int64_t b) { return a < b ? a : b; }

// ------------------------------------------------------------------ Biquad -----------
struct Biquad {
  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;

  static float clampf(float fs, float f) {
    float mx = 0.45f * fs;
    return f > mx ? mx : (f < 1e-3f ? 1e-3f : f);
  }
  static Biquad norm(float b0, float b1, float b2, float a0, float a1, float a2) {
    Biquad q;
    float inv = 1.0f / a0;
    q.b0 = b0 * inv; q.b1 = b1 * inv; q.b2 = b2 * inv; q.a1 = a1 * inv; q.a2 = a2 * inv;
    return q;
  }
  static Biquad lowpass(float fs, float f, float q) {
    float w0 = 2.0f * PI_F * clampf(fs, f) / fs, c = cosf(w0), s = sinf(w0), al = s / (2.0f * q);
    float sh = sinf(0.5f * w0), sh2 = sh * sh;
    return norm(sh2, 2.0f * sh2, sh2, 1 + al, -2 * c, 1 - al);
  }
  static Biquad highpass(float fs, float f, float q) {
    float w0 = 2.0f * PI_F * clampf(fs, f) / fs, c = cosf(w0), s = sinf(w0), al = s / (2.0f * q);
    float ch = cosf(0.5f * w0), ch2 = ch * ch;
    return norm(ch2, -2.0f * ch2, ch2, 1 + al, -2 * c, 1 - al);
  }
  static Biquad notch(float fs, float f, float q) {
    float w0 = 2.0f * PI_F * clampf(fs, f) / fs, c = cosf(w0), s = sinf(w0), al = s / (2.0f * q);
    return norm(1, -2 * c, 1, 1 + al, -2 * c, 1 - al);
  }
  void reset() { z1 = 0; z2 = 0; }
  void seed_dc(float x) { z2 = (b2 - a2) * x; z1 = (1.0f - b0) * x; }
  inline float process(float x) {
    float y = b0 * x + z1;
    z1 = b1 * x - a1 * y + z2;
    z2 = b2 * x - a2 * y;
    return y;
  }
};

struct Butter4 {  // two cascaded sections
  Biquad s[2];
  static Butter4 highpass(float fs, float f) {
    Butter4 b; b.s[0] = Biquad::highpass(fs, f, 0.5411961f); b.s[1] = Biquad::highpass(fs, f, 1.306563f); return b;
  }
  inline float process(float x) { return s[1].process(s[0].process(x)); }
};

// ------------------------------------------------------------------ ECG --------------
struct EcgFilter {
  Biquad hp, nt, lp;
  EcgFilter() {}
  EcgFilter(float fs, float mains_hz)
      : hp(Biquad::highpass(fs, 0.5f, BUTTER2_Q)), nt(Biquad::notch(fs, mains_hz, 30.0f)), lp(Biquad::lowpass(fs, 40.0f, BUTTER2_Q)) {}
  inline float process(float x) { return lp.process(nt.process(hp.process(x))); }
};

struct Beat {
  int64_t index;       // R-peak sample index
  int64_t emitted_at;  // detector clock when emitted
  float rr_s;          // 0 for the first beat, and when samples were lost since the previous one
  bool searchback;
  float corr;          // Pearson corr of QRS-centred segment with running template (1.0 for first beat)
};

static const float SEG_PRE_S = 0.12f, SEG_POST_S = 0.12f;
// Group delay of EcgFilter at QRS frequencies; reported beat indices are shifted back by this.
static const float ECG_FILTER_DELAY_S = 0.0056f;
// Two peaks of the integrated signal whose R peaks are closer than this belong to one (wide) QRS.
static const float SAME_QRS_S = 0.15f;
// A beat whose band-passed peak is below WEAK_FRAC x the median of recent beats may be a P wave. It is held back, and
// dropped if a beat P_WAVE_RATIO x as large follows within P_WAVE_S.
static const float WEAK_FRAC = 0.7f, P_WAVE_S = 0.25f, P_WAVE_RATIO = 1.5f;

class QrsDetector {
 public:
  static const int RING = 2048;
  static const int MAX_MWI = 256;
  static const int SEG_MAX = 257;

  explicit QrsDetector(float fs_) : fs(fs_) {
    int ml = (int)(0.15f * fs);
    mwi_len = ml < 3 ? 3 : (ml > MAX_MWI ? MAX_MWI : ml);
    hp = Biquad::highpass(fs, 5.0f, BUTTER2_Q);
    lp = Biquad::lowpass(fs, 15.0f, BUTTER2_Q);
    learn_n = (int64_t)(2.0f * fs);
    refractory = (int64_t)(0.2f * fs);
    for (int i = 0; i < MAX_MWI; i++) mwi_buf[i] = 0;
    for (int i = 0; i < RING; i++) xring[i] = bpring[i] = dring[i] = 0;
    int mx = (SEG_MAX - 1) / 2;
    pre = (int)(SEG_PRE_S * fs); if (pre > mx) pre = mx;
    post = (int)(SEG_POST_S * fs); if (post > mx) post = mx;
    hold = (int)(P_WAVE_S * fs) + mwi_len + (int)(0.04f * fs);
    for (int i = 0; i < SEG_MAX; i++) tmpl[i] = 0;
    comp = (int64_t)(ECG_FILTER_DELAY_S * fs + 0.5f);
  }

  void set_delay_comp(float delay_s) { comp = (int64_t)roundf(delay_s * fs); }

  float mean_rr() const {  // 0 if unknown
    if (s.rr_n == 0) return 0;
    float sum = 0;
    for (int i = 0; i < s.rr_n; i++) sum += s.rr[i];
    return sum / s.rr_n;
  }
  float heart_rate_bpm() const { float m = mean_rr(); return m > 0 ? 60.0f / m : 0; }

  // Say that samples were lost just before the next push. The interval they fall in comes out too short, so it
  // gets rr_s = 0 and stays out of mean_rr().
  void note_lost_samples() {
    if (s.first_gap < 0) s.first_gap = n;
    last_gap = n;
  }

  // Push one conditioned ECG sample. Returns true and fills `out` when a beat is emitted, ~0.1-0.3 s after its R peak
  // (up to ~0.45 s for one held back as a possible P wave).
  bool push(float x, Beat* out) {
    int64_t n = this->n;
    float bp = lp.process(hp.process(x));
    float d = (2.0f * bp + b[0] - b[2] - 2.0f * b[3]) * (fs / 8.0f);
    b[3] = b[2]; b[2] = b[1]; b[1] = b[0]; b[0] = bp;
    float sq = d * d;

    float old = mwi_buf[mwi_pos];
    mwi_buf[mwi_pos] = sq;
    mwi_sum += sq - old;
    if (++mwi_pos >= mwi_len) {
      mwi_pos = 0;
      float sum = 0;
      for (int i = 0; i < mwi_len; i++) sum += mwi_buf[i];
      mwi_sum = sum;
    }
    float mwi = fmaxf_(mwi_sum, 0.0f) / (float)mwi_len;

    int slot = (int)(n % RING);
    xring[slot] = x; bpring[slot] = bp; dring[slot] = fabsf(d);
    this->n++;

    if (n < learn_n) {
      learn_max = fmaxf_(learn_max, mwi);
      learn_sum += mwi;
      if (n == learn_n - 1) {
        s.spki = 0.25f * learn_max;
        s.npki = 0.5f * learn_sum / (float)learn_n;
        s.thr = s.npki + 0.25f * (s.spki - s.npki);
      }
      m2 = m1; m1 = mwi;
      return false;
    }

    bool emitted = false, accepted = false;
    if (m1 > m2 && m1 >= mwi) {
      float pk = m1;
      int64_t pk_idx = n - 1;
      int64_t since = pk_idx - s.last_beat;
      if (since > refractory) {
        if (pk > s.thr) {
          bool is_t = false;
          if (since < (int64_t)(0.36f * fs) && s.last_slope > 0.0f) {
            float slope = 0;
            for (int64_t i = pk_idx - mwi_len; i <= pk_idx; i++) slope = fmaxf_(slope, at(dring, i));
            is_t = slope < 0.5f * s.last_slope;
          }
          if (is_t) {
            s.npki = 0.125f * pk + 0.875f * s.npki;
            s.thr = s.npki + 0.25f * (s.spki - s.npki);
          } else {
            int64_t r_idx = locate(pk_idx);
            float a = bp_amp(pk_idx);
            bool replaces = has_pending && held && a > P_WAVE_RATIO * held_amp && r_idx - s.last_r < (int64_t)(P_WAVE_S * fs);
            if (replaces) {  // the held beat was a P wave: forget it, and count its peak as noise
              int64_t gap = s.first_gap;
              s = before_held;
              if (s.first_gap < 0) s.first_gap = gap;
              s.npki = 0.125f * held_pk + 0.875f * s.npki;
            }
            if (replaces || r_idx - s.last_r >= (int64_t)(SAME_QRS_S * fs)) {
              if (has_pending && !replaces) { released = pending; has_released = true; }
              held = s.amp_n < 4 || a < WEAK_FRAC * median_amp();
              held_amp = a; held_pk = pk; before_held = s;
              pending = accept(pk_idx, pk, false);
              has_pending = true;
              accepted = true;
            }
          }
        } else {
          s.npki = 0.125f * pk + 0.875f * s.npki;
          s.thr = s.npki + 0.25f * (s.spki - s.npki);
          if (pk > 0.5f * s.thr && (!has_cand || pk > cand_v)) { has_cand = true; cand_i = pk_idx; cand_v = pk; }
        }
      }
    }
    if (!accepted && !has_pending && has_cand) {
      float mr = mean_rr();
      int64_t span = mwi_len + (int64_t)(0.04f * fs);
      int64_t max_age = (int64_t)RING - span - (int64_t)pre - 4;
      if (mr > 0 && (float)(n - s.last_beat) > 1.66f * mr * fs && cand_v > 0.5f * s.thr && (this->n - cand_i) < max_age) {
        if (locate(cand_i) - s.last_r >= (int64_t)(SAME_QRS_S * fs)) {
          pending = accept(cand_i, cand_v, true);
          has_pending = true;
          held = false;
          accepted = true;
        } else {
          has_cand = false;
        }
      }
    }
    // Threshold decay without beats, counted from the end of the learning phase before the first one: a spike in there
    // sets the threshold too high.
    if (!accepted && !has_pending) {
      float mr = mean_rr();
      int64_t timeout = imax((int64_t)(2.5f * (mr > 0 ? mr : 1.2f) * fs), (int64_t)(3.0f * fs));
      int64_t step = imax((int64_t)(0.5f * fs), 1);
      int64_t since_last = n - imax(s.last_beat, learn_n);
      if (since_last > timeout && since_last % step == 0) {
        s.spki *= 0.75f;
        s.thr = s.npki + 0.25f * (s.spki - s.npki);
      }
    }
    if (has_released) {
      has_released = false;
      *out = finish(released);
      emitted = true;
    } else if (has_pending && this->n - 1 >= pending.index + (held ? hold : post + 2)) {
      has_pending = false;
      *out = finish(pending);
      emitted = true;
    }
    m2 = m1; m1 = mwi;
    return emitted;
  }

 private:
  float fs;
  Biquad hp, lp;
  float b[4] = {0, 0, 0, 0};
  int mwi_len;
  float mwi_buf[MAX_MWI];
  int mwi_pos = 0;
  float mwi_sum = 0, m1 = 0, m2 = 0;
  float xring[RING], bpring[RING], dring[RING];
  int64_t n = 0, learn_n;
  float learn_max = 0, learn_sum = 0;
  // What accepting a beat changes, so that a held beat can be taken back.
  struct State {
    float spki = 0, npki = 0, thr = 3.4028235e38f;
    int64_t last_beat = INT64_MIN / 2, last_r = INT64_MIN / 2;
    int64_t first_gap = -1;  // first sample after the earliest loss since last_r (-1: none)
    float rr[8] = {0};
    int rr_n = 0, rr_i = 0;
    float last_slope = 0;
    float amp[8] = {0};  // band-passed R amplitudes of recent beats
    int amp_n = 0, amp_i = 0;
  };
  State s, before_held;
  int64_t last_gap = -1;  // first sample after the latest loss
  bool held = false;  // `pending` may be a P wave
  float held_amp = 0, held_pk = 0;
  bool has_cand = false;
  int64_t cand_i = 0;
  float cand_v = 0;
  int64_t refractory;
  int pre = 0, post = 0, hold = 0;
  float tmpl[SEG_MAX];
  bool have_tmpl = false, has_pending = false, has_released = false;
  int low_run = 0;
  int64_t comp = 0;
  Beat pending, released;  // `released`: a held beat that the next one has overtaken

  bool segment(int64_t idx, float* o) const {
    int len = pre + post + 1;
    int64_t start = idx - pre;
    int64_t oldest = imax(n - RING, 0);
    if (start < oldest || start + len > n) return false;
    float mean = 0;
    for (int k = 0; k < len; k++) { o[k] = at(xring, start + k); mean += o[k]; }
    mean /= (float)len;
    float ss = 0;
    for (int k = 0; k < len; k++) { o[k] -= mean; ss += o[k] * o[k]; }
    if (ss < 1e-12f) return false;
    float inv = 1.0f / sqrtf(ss);
    for (int k = 0; k < len; k++) o[k] *= inv;
    return true;
  }

  float beat_corr(int64_t idx) {
    int len = pre + post + 1;
    float seg[SEG_MAX];
    for (int k = 0; k < SEG_MAX; k++) seg[k] = 0;
    if (!have_tmpl) {
      if (!segment(idx, seg)) return 0.0f;
      for (int k = 0; k < SEG_MAX; k++) tmpl[k] = seg[k];
      have_tmpl = true;
      return 1.0f;
    }
    float best_c = -1.0f;
    float best_seg[SEG_MAX];
    for (int k = 0; k < SEG_MAX; k++) best_seg[k] = 0;
    bool any = false;
    for (int d = -2; d <= 2; d++) {
      if (!segment(idx + d, seg)) continue;
      float c = 0;
      for (int k = 0; k < len; k++) c += seg[k] * tmpl[k];
      if (!any || c > best_c) {
        best_c = c;
        for (int k = 0; k < len; k++) best_seg[k] = seg[k];
        any = true;
      }
    }
    if (!any) return 0.0f;
    if (best_c > 0.9f) {
      float ss = 0;
      for (int k = 0; k < len; k++) { tmpl[k] = 0.8f * tmpl[k] + 0.2f * best_seg[k]; ss += tmpl[k] * tmpl[k]; }
      float inv = 1.0f / sqrtf(ss);
      for (int k = 0; k < len; k++) tmpl[k] *= inv;
      low_run = 0;
    } else if (best_c < 0.75f) {
      if (++low_run >= 6) { for (int k = 0; k < len; k++) tmpl[k] = best_seg[k]; low_run = 0; }
    } else if (best_c >= 0.85f) {
      low_run = 0;
    }
    return best_c;
  }

  static float at(const float* r, int64_t i) { return i < 0 ? 0.0f : r[(int)(i & (RING - 1))]; }

  int64_t argmax_abs(const float* ring, int64_t lo, int64_t hi) const {
    lo = imax(imax(lo, 0), n - RING + 1);
    hi = imin(hi, n - 1);
    int64_t bi = hi;
    float bv = -1.0f;
    for (int64_t i = lo; i <= hi; i++) {
      float v = fabsf(at(ring, i));
      if (v > bv) { bv = v; bi = i; }
    }
    return bi;
  }

  // The R peak behind a peak of the integrated signal: coarse on the band-passed trace, refined on the conditioned one.
  int64_t locate_coarse(int64_t pk_idx) const { return argmax_abs(bpring, pk_idx - mwi_len - (int64_t)(0.04f * fs), pk_idx); }
  int64_t locate(int64_t pk_idx) const {
    int64_t coarse = locate_coarse(pk_idx), r = (int64_t)(0.05f * fs);
    return argmax_abs(xring, coarse - r, coarse + r);
  }
  float bp_amp(int64_t pk_idx) const { return fabsf(at(bpring, locate_coarse(pk_idx))); }

  float median_amp() const {
    float v[8];
    for (int i = 0; i < s.amp_n; i++) {
      int j = i;
      for (; j > 0 && v[j - 1] > s.amp[i]; j--) v[j] = v[j - 1];
      v[j] = s.amp[i];
    }
    return v[s.amp_n / 2];
  }

  // Score the morphology and undo the conditioning filter's delay (after the score, which needs the ring index).
  Beat finish(Beat bt) {
    bt.corr = beat_corr(bt.index);
    bt.index = imax(bt.index - comp, 0);
    bt.emitted_at = n - 1;
    return bt;
  }

  Beat accept(int64_t pk_idx, float pk, bool searchback) {
    float w = searchback ? 0.25f : 0.125f;
    float pk_eff = (!searchback && s.rr_n >= 2 && s.spki > 0.0f && pk > 4.0f * s.spki) ? 4.0f * s.spki : pk;
    s.spki = w * pk_eff + (1.0f - w) * s.spki;
    s.thr = s.npki + 0.25f * (s.spki - s.npki);
    int64_t idx = locate(pk_idx);
    s.amp[s.amp_i] = bp_amp(pk_idx);
    s.amp_i = (s.amp_i + 1) % 8;
    if (s.amp_n < 8) s.amp_n++;
    float rr_s = 0;
    int64_t at_r = idx - comp;  // the index the beat is reported at
    bool lost = s.first_gap >= 0 && s.first_gap <= at_r;
    if (last_gap <= at_r) s.first_gap = -1;
    else if (lost) s.first_gap = at_r + 1;  // the earliest loss after this beat is not known: assume the soonest
    if (s.last_r > INT64_MIN / 4 && !lost) {
      rr_s = (float)(idx - s.last_r) / fs;
      if (rr_s > 0.25f && rr_s < 2.5f) {
        s.rr[s.rr_i] = rr_s;
        s.rr_i = (s.rr_i + 1) % 8;
        if (s.rr_n < 8) s.rr_n++;
      }
    }
    float slope = 0;
    for (int64_t i = imax(imax(pk_idx - mwi_len, n - RING + 1), 0); i <= pk_idx; i++) slope = fmaxf_(slope, at(dring, i));
    s.last_slope = slope;
    s.last_beat = pk_idx;
    s.last_r = idx;
    has_cand = false;
    Beat bt; bt.index = idx; bt.emitted_at = n - 1; bt.rr_s = rr_s; bt.searchback = searchback; bt.corr = 1.0f;
    return bt;
  }
};

// ------------------------------------------------------------------ Quality ----------
namespace flags {
static const uint8_t FLAT = 1, SATURATED = 2, NOISY = 4, MAINS = 8, MOTION = 16, EXCURSION = 32, LEAD_OFF = 64;
}

struct QualityConfig {
  float fs, rail_lo, rail_hi, flat_pp, hf_cut, hf_max, lf_cut, lf_max, mains_hz, mains_max, excursion_k;
  int window;
  // mains_hz must be the value given to EcgFilter / EmgProcessor.
  static QualityConfig ecg(float fs, float lo, float hi, float flat_pp, float mains_hz) {
    QualityConfig c;
    c.fs = fs; c.window = (int)fs; c.rail_lo = lo; c.rail_hi = hi; c.flat_pp = flat_pp;
    c.hf_cut = 40.0f; c.hf_max = 0.35f; c.lf_cut = 0.8f; c.lf_max = 0.85f;
    c.mains_hz = mains_hz; c.mains_max = 0.25f; c.excursion_k = 2.5f;
    return c;
  }
  static QualityConfig emg(float fs, float lo, float hi, float flat_pp, float mains_hz) {
    QualityConfig c;
    c.fs = fs; c.window = (int)fs; c.rail_lo = lo; c.rail_hi = hi; c.flat_pp = flat_pp;
    c.hf_cut = INFINITY; c.hf_max = INFINITY; c.lf_cut = 10.0f; c.lf_max = 0.6f;
    c.mains_hz = mains_hz; c.mains_max = 0.35f; c.excursion_k = INFINITY;
    return c;
  }
};

struct WindowReport {
  uint64_t start; uint8_t flags;
  float pp, rms, sat_frac, hf_ratio, lf_ratio, mains_frac;
};

class QualityMonitor {
 public:
  explicit QualityMonitor(const QualityConfig& c) : cfg(c) {
    if (cfg.window < 1) cfg.window = 1;
    use_hf = isfinite(cfg.hf_cut) && isfinite(cfg.hf_max);
    use_lf = isfinite(cfg.lf_cut) && isfinite(cfg.lf_max) && cfg.lf_cut > 0;
    if (use_hf) hf = Biquad::highpass(cfg.fs, cfg.hf_cut, BUTTER2_Q);
    if (use_lf) lf = Biquad::lowpass(cfg.fs, cfg.lf_cut, BUTTER2_Q);
    g = 2.0f * cosf(2.0f * PI_F * cfg.mains_hz / cfg.fs);
    reset_window();
  }

  bool push(float x, WindowReport* out, bool lead_off = false) {
    if (!have_dc) {
      dc0 = x; dc = x; have_dc = true;
    }
    if (n == 0) start = total;
    total++; n++;
    float nf = (float)n;
    float x_ac = x - dc0;
    float d = x_ac - mean;
    mean += d / nf;
    m2 += d * (x_ac - mean);
    if (x < mn) mn = x;
    if (x > mx) mx = x;
    if (x <= cfg.rail_lo || x >= cfg.rail_hi) sat++;
    if (lead_off) lead_off_cnt++;
    float h = hf.process(x_ac);
    hf_sq += h * h;
    float l = lf.process(x_ac);
    float ld = l - lf_mean;
    lf_mean += ld / nf;
    lf_m2 += ld * (l - lf_mean);
    float s0 = (x - dc) + g * s1 - s2;
    s2 = s1; s1 = s0;
    if (n < cfg.window) return false;
    finish(out);
    return true;
  }

 private:
  QualityConfig cfg;
  Biquad hf, lf;
  bool use_hf, use_lf;
  float g;
  int n = 0;
  uint64_t start = 0, total = 0;
  float mean, m2, mn, mx;
  int sat, lead_off_cnt;
  float hf_sq, lf_mean, lf_m2, s1, s2, dc0 = 0, dc = 0, ref_pp = 0;
  bool have_dc = false;

  void reset_window() {
    n = 0; mean = 0; m2 = 0; mn = 3.4028235e38f; mx = -3.4028235e38f; sat = 0; lead_off_cnt = 0;
    hf_sq = 0; lf_mean = 0; lf_m2 = 0; s1 = 0; s2 = 0;
  }

  void finish(WindowReport* out) {
    float nf = (float)n;
    float var = fmaxf_(m2 / nf, 0.0f), rms = sqrtf(var), pp = mx - mn;
    float sat_frac = (float)sat / nf;
    float hf_ratio = rms > 1e-9f ? sqrtf(hf_sq / nf) / rms : 0.0f;
    float lf_var = fmaxf_(lf_m2 / nf, 0.0f);
    float lf_ratio = rms > 1e-9f ? sqrtf(lf_var) / rms : 0.0f;
    float gp = s1 * s1 + s2 * s2 - g * s1 * s2;
    float mains_frac = var > 1e-12f ? (2.0f * gp / (nf * nf)) / var : 0.0f;
    uint8_t f = 0;
    if (pp < cfg.flat_pp) f |= flags::FLAT;
    if (sat_frac > 0.01f) f |= flags::SATURATED;
    if (lead_off_cnt > 0) f |= flags::LEAD_OFF;
    if (!(f & flags::FLAT)) {
      if (use_hf && hf_ratio > cfg.hf_max) f |= flags::NOISY;
      if (mains_frac > cfg.mains_max) f |= flags::MAINS;
      if (use_lf && lf_ratio > cfg.lf_max) f |= flags::MOTION;
      if (ref_pp > 0 && pp > cfg.excursion_k * ref_pp) f |= flags::EXCURSION;
    }
    if (f == 0) ref_pp = ref_pp == 0 ? pp : 0.8f * ref_pp + 0.2f * pp;
    out->start = start; out->flags = f; out->pp = pp; out->rms = rms; out->sat_frac = sat_frac;
    out->hf_ratio = hf_ratio; out->lf_ratio = lf_ratio; out->mains_frac = mains_frac;
    dc = dc0 + mean;
    reset_window();
  }
};

// ------------------------------------------------------------------ EMG --------------
struct EmgOut { float filtered, envelope; bool active, onset, calibrated; };

// What EmgProcessor::next_event() reports; `at` is the sample index of the onset.
struct OnsetEvent {
  enum Kind {
    ONSET,      // a new burst; provisional if the onset check is on, as CONFIRMED or RETRACTED follows
    CONFIRMED,
    RETRACTED   // the onset was an artefact
  } kind;
  uint64_t at;
};

class EmgProcessor {
 public:
  static const int MAX_RMS = 256;
  static const int MAX_PENDING = 12;  // onsets are at least ~0.12 s apart and wait for at most a 1 s window plus 0.36 s
  static const int MAX_EVENTS = 2 * MAX_PENDING;  // each pending onset can give two events at once
  static const int MAX_RAW = 1024;  // raw samples kept for the onset check: 0.4 s up to 2560 Hz, less above that
  EmgProcessor(float fs, float mains_hz, float rest_s, float k_) : k(k_) {
    int l = (int)(0.1f * fs);
    len = l < 4 ? 4 : (l > MAX_RMS ? MAX_RMS : l);
    float lp_hz = 450.0f < 0.4f * fs ? 450.0f : 0.4f * fs;
    hp = Butter4::highpass(fs, 20.0f);
    nt = Biquad::notch(fs, mains_hz, 10.0f);
    lp = Biquad::lowpass(fs, lp_hz, BUTTER2_Q);
    calib_start = (uint64_t)(0.5f * fs) + (uint64_t)len;
    calib_len_s = (uint64_t)(fmaxf_(rest_s, 0.2f) * fs);
    calib_end = calib_start + calib_len_s;
    drift_wait = calib_len_s;
    tail_max = (int)(0.4f * fs);
    min_on = (int)(0.03f * fs); if (min_on < 1) min_on = 1;
    for (int i = 0; i < MAX_RMS; i++) buf[i] = 0;
    // The onset check looks at 0.4 s (it and its half are whole numbers of cycles at 50 and at 60 Hz): when the onset is found, and again
    // 0.36 s later. The second look starts 40 ms before the onset, about as long as an onset takes to be found. The last
    // 60 ms are also looked at by themselves when it is found, to see something that just started.
    check_len = clamp_raw(0.4f * fs);
    check_now = clamp_raw(0.06f * fs);
    float after = 0.36f * fs;
    check_after = (uint64_t)(after < 0.9f * MAX_RAW ? after : 0.9f * MAX_RAW);
    g = 2.0f * cosf(2.0f * PI_F * mains_hz / fs);
    for (int i = 0; i < MAX_RAW; i++) raw[i] = 0;
  }

  // Check the raw signal around every onset that push_flagged() finds for the artefacts `c` describes: samples on a
  // rail, a flat line, mains hum. `c` is the one given to QualityMonitor, which sees x + offset.
  //
  // Quality windows alone cannot do this. Their flags come up to 1 s after the onset, and an artefact that starts late
  // in a window need not flag it at all.
  //
  // There is no onset while the last 0.4 s show an artefact, as its end looks like a burst too. Any other onset is still
  // reported at once, unless the last 60 ms look wrong. 0.36 s later it is confirmed or retracted. One that looked wrong
  // is reported then if it passes, and not at all if it does not. With `hold_all_` every onset waits for the check, and
  // none is ever retracted.
  void check_onsets(const QualityConfig& c, float offset, bool hold_all_ = false) {
    check = true; hold_all = hold_all_;
    rail_lo = c.rail_lo - offset; rail_hi = c.rail_hi - offset;
    flat_pp = c.flat_pp; mains_max = c.mains_max;
  }
  float threshold() const { return on_thr; }

  // Onsets still waiting for a verdict get none.
  void recalibrate() {
    calib_start = n + (uint64_t)len;
    calib_end = calib_start + calib_len_s;
    drift_wait = calib_len_s;
    cnt = 0; mean = 0; m2 = 0;
    on_thr = 3.4028235e38f; off_thr = 3.4028235e38f;
    run_on = 0; run_off = 0; active = false;
    active_held = false; pending_n = 0; events_n = 0; tail = -1;
  }

  EmgOut push(float x, bool artefact = false) { return push_inner(x, artefact, false, false, false); }

  // Like push(), but takes the flags of the last complete quality window. They pause calibration.
  // When drift (MOTION) is the only flag, calibration waits at most rest_s in total for better windows,
  // then learns from the drifting ones too: the 20 Hz high-pass has removed the drift from the envelope.
  // Windows with any other flag are never learned from.
  //
  // Drift alone does not suppress onsets either. After a window with any other flag, onsets are held back,
  // since those flags say nothing about the present samples: call end_window() for them.
  //
  // Call next_event() until it returns false after each call. `onset` in the result is only true for an onset
  // reported at once.
  EmgOut push_flagged(float x, uint8_t q_flags) {
    return push_inner(x, q_flags != 0, q_flags == flags::MOTION, (q_flags & ~flags::MOTION) != 0, true);
  }

  // Call after the last push_flagged() of each quality window, with that window's own flags. Reports the onsets held
  // back in it, or drops them if a flag other than drift shows it was bad.
  void end_window(uint8_t q_flags) {
    bool bad = (q_flags & ~flags::MOTION) != 0;
    for (int i = 0; i < pending_n;) {
      if (!pending[i].wait) i++;
      else if (bad) drop_pending(i);  // look again in the next window
      else { pending[i].wait = false; if (!advance(i)) i++; }
    }
    if (bad) tail = 0;
  }

  // The next onset, confirmation or retraction, oldest first. False if there is none.
  bool next_event(OnsetEvent* e) {
    if (events_n == 0) return false;
    *e = events[0];
    events_n--;
    for (int i = 0; i < events_n; i++) events[i] = events[i + 1];
    return true;
  }

 private:
  struct Pending {
    uint64_t at;
    bool shown;    // ONSET has been sent
    bool wait;     // for the flags of its own window, as the window before had a flag other than drift
    bool suspect;  // looked like an artefact when it was found: not shown unless the check at the end passes
    bool passed;   // the check at the end
  };

  static int clamp_raw(float v) { return v < 4.0f ? 4 : (v > (float)MAX_RAW ? (int)MAX_RAW : (int)v); }

  void emit(OnsetEvent::Kind kind, uint64_t at) {
    if (events_n < MAX_EVENTS) { events[events_n].kind = kind; events[events_n].at = at; events_n++; }
  }
  void remove_pending(int i) {
    pending_n--;
    for (; i < pending_n; i++) pending[i] = pending[i + 1];
  }
  // Pending onset i was an artefact.
  void drop_pending(int i) {
    if (pending[i].shown) emit(OnsetEvent::RETRACTED, pending[i].at);
    if (active && active_at == pending[i].at) active = active_held = false;
    remove_pending(i);
  }
  // Report what is now known about pending onset i. True if that was all, and it is no longer pending.
  bool advance(int i) {
    Pending& p = pending[i];
    if (p.wait || (p.suspect && !p.passed)) return false;
    if (!p.shown) {
      p.shown = true;
      emit(OnsetEvent::ONSET, p.at);
      if (active_at == p.at) active_held = false;
    }
    if (p.passed) emit(OnsetEvent::CONFIRMED, p.at);
    else if (check) return false;
    remove_pending(i);
    return true;
  }

  // Which artefacts that can cause an onset show in `l` raw samples, the first of them `back` samples ago (SATURATED,
  // FLAT and MAINS).
  uint8_t artefacts(int back, int l) const {
    int first = raw_pos + check_len - back, block = check_len / 4;
    float nf = (float)l, avg = 0;
    for (int i = 0; i < l; i++) avg += raw[(first + i) % check_len];
    avg /= nf;
    int sat = 0;
    float ss = 0, s1 = 0, s2 = 0, lo = 3.4028235e38f, hi = -3.4028235e38f;
    float quiet = flat_pp < 2.0f * mean ? flat_pp : 2.0f * mean;  // quieter than the resting muscle was, too
    uint8_t f = 0;
    for (int i = 0; i < l; i++) {
      float x = raw[(first + i) % check_len];
      if (x <= rail_lo || x >= rail_hi) sat++;
      if (x < lo) lo = x;
      if (x > hi) hi = x;
      if ((i + 1) % block == 0) {
        if (hi - lo < quiet) f |= flags::FLAT;
        lo = 3.4028235e38f; hi = -3.4028235e38f;
      }
      float d = x - avg;
      ss += d * d;
      float s0 = d + g * s1 - s2;
      s2 = s1; s1 = s0;
    }
    if ((float)sat > 0.01f * nf) f |= flags::SATURATED;
    // Hum below the threshold cannot have caused the onset.
    float mains = 2.0f * (s1 * s1 + s2 * s2 - g * s1 * s2) / (nf * nf);
    if (mains > mains_max * ss / nf && mains > on_thr * on_thr) f |= flags::MAINS;
    return f;
  }

  // Whether an artefact caused the onset that check_after samples have passed since. It is there right after the onset
  // then; one that starts later has nothing to do with it. Muscle can look like hum for a short time, so hum has to last.
  bool caused_by_artefact() const {
    uint8_t f = artefacts(check_len, check_len / 2);
    return (f & ~flags::MAINS) || (f && (artefacts(check_len, check_len) & flags::MAINS));
  }

  EmgOut push_inner(float x, bool artefact, bool drift_only, bool hold, bool give_events) {
    raw[raw_pos] = x;
    raw_pos = (raw_pos + 1) % check_len;
    float y = lp.process(nt.process(hp.process(x)));
    float sq = y * y;
    sum += sq - buf[pos];
    buf[pos] = sq;
    pos = (pos + 1) % len;
    if (pos == 0) { float s = 0; for (int i = 0; i < len; i++) s += buf[i]; sum = s; }
    float env = sqrtf(fmaxf_(sum, 0.0f) / (float)len);
    uint64_t nn = n++;
    EmgOut o; o.filtered = y; o.envelope = env; o.active = false; o.onset = false; o.calibrated = false;
    if (nn >= calib_start && nn < calib_end) {
      if (artefact && !(drift_only && drift_wait == 0)) {
        calib_end += 1;
        if (drift_only) drift_wait--;
      } else {
        cnt += 1.0f;
        float d = env - mean;
        mean += d / cnt;
        m2 += d * (env - mean);
      }
    }
    if (nn == calib_end) {
      float sd = sqrtf(m2 / fmaxf_(cnt, 1.0f));
      sd = fmaxf_(sd, 0.1f * mean);
      on_thr = mean + k * sd;
      off_thr = mean + 0.5f * k * sd;
    }
    o.calibrated = nn >= calib_end;
    if (!o.calibrated) return o;
    if (artefact && !drift_only && !hold) {
      run_on = 0;
      o.active = active;
      return o;
    }
    if (check && give_events) {
      for (int i = 0; i < pending_n; i++) {
        if (pending[i].passed || nn < pending[i].at + check_after) continue;
        if (caused_by_artefact()) drop_pending(i);
        else { pending[i].passed = true; advance(i); }
        break;
      }
    }
    // The end of an artefact rings on in the filters and the RMS window. That is over once the envelope has
    // come down; if it has not after 0.4 s, the muscle is active.
    if (tail >= 0) tail = (tail >= tail_max || (tail >= len && env <= on_thr)) ? -1 : tail + 1;
    if (!active) {
      if (env > on_thr && tail < 0) {
        bool chk = check && give_events;
        if (++run_on < min_on) {
          // not yet
        } else if (chk && artefacts(check_len, check_len)) {
          run_on = 0; tail = 0;
        } else {
          bool suspect = chk && (hold_all || artefacts(check_now, check_now));
          o.onset = !hold && !suspect;
          active = true; active_at = nn; active_held = !o.onset; run_on = 0; run_off = 0;
          if (give_events) {
            if (o.onset) emit(OnsetEvent::ONSET, nn);
            if ((hold || chk) && pending_n < MAX_PENDING) {
              Pending p = {nn, o.onset, hold, suspect, false};
              pending[pending_n++] = p;
            }
          }
        }
      } else run_on = 0;
    } else if (env < off_thr) {
      if (++run_off >= 3 * min_on) { active = false; active_held = false; run_off = 0; }
    } else run_off = 0;
    o.active = active && !active_held;
    return o;
  }

  Butter4 hp; Biquad nt, lp;
  float buf[MAX_RMS];
  int len, pos = 0, min_on, run_on = 0, run_off = 0;
  uint64_t n = 0, calib_start, calib_end, calib_len_s, drift_wait;
  float sum = 0, cnt = 0, mean = 0, m2 = 0, k, on_thr = 3.4028235e38f, off_thr = 3.4028235e38f;
  bool active = false;
  // Samples since the end of a window with a flag other than drift, or since the check last saw an artefact where an
  // onset would have been, while its tail may still be in the envelope (-1: over).
  int tail = -1, tail_max;
  uint64_t active_at = 0;    // sample index of the onset `active` comes from
  bool active_held = false;  // that onset has not been shown
  Pending pending[MAX_PENDING];
  OnsetEvent events[MAX_EVENTS];
  int pending_n = 0, events_n = 0;
  bool check = false, hold_all = false;
  float rail_lo = 0, rail_hi = 0, flat_pp = 0, mains_max = 0, g;
  float raw[MAX_RAW];
  int raw_pos = 0, check_len, check_now;
  uint64_t check_after;
};

// ------------------------------------------------------------------ PPG --------------
namespace pflags { static const uint8_t FINGER_OFF = 1, SATURATED = 2, LOW_PERFUSION = 4, IRREGULAR = 8, LOW_CORR = 16; }

struct PulseOxOut { bool has_hr, has_spo2; float hr_bpm, spo2, ratio_r, pi_pct; uint8_t flags; };

class PulseOx {
 public:
  PulseOx(float fs_, float finger_min_dc_) : fs(fs_), finger_min_dc(finger_min_dc_) {
    init(red); init(ir);
    alpha = 1.0f / (3.0f * fs);
    settle_until = (uint64_t)(4.0f * fs);
    for (int i = 0; i < 5; i++) ints[i] = 0;
  }

  // Replace the generic SpO2 = 110 - 25 R with your own fit SpO2 = a - b R.
  void set_calibration(float a, float b) { cal_a = a; cal_b = b; }
  void set_sat_level(float level) { sat_level = level; }
  void set_inverted(bool inv) { inverted = inv; }

  // Returns true when a pulse peak was found.
  bool push(float r, float i) {
    int64_t nn = (int64_t)n;
    n++;
    if (n == 1) {
      reset_ac(r, i);
      finger_was_off = i < finger_min_dc;
    } else if (finger_was_off && i >= finger_min_dc) {
      reset_ac(r, i);
      finger_was_off = false;
    }
    if (i < finger_min_dc) {
      finger_was_off = true;
      ints_n = 0;
    }
    if (r >= sat_level || i >= sat_level) {
      sat_hold = (int)(2.0f * fs);
      ints_n = 0;
    } else if (sat_hold > 0) sat_hold--;
    red.dc_v = red.dc.process(r);
    ir.dc_v = ir.dc.process(i);
    float sign = inverted ? -1.0f : 1.0f;
    float ar = sign * red.lp.process(red.hp.process(r - red.dc_v));
    float ai = sign * ir.lp.process(ir.hp.process(i - ir.dc_v));
    red.pow += alpha * (ar * ar - red.pow);
    ir.pow += alpha * (ai * ai - ir.pow);
    cov_ri += alpha * (ar * ai - cov_ri);
    bool beat = false;
    if (n > settle_until && a1 > a2 && a1 >= ai) {
      float thr = 1.0f * sqrtf(ir.pow);
      int64_t gap = nn - 1 - last_peak;
      if (a1 > thr && (float)gap > 0.3f * fs) {
        if ((float)gap <= 2.0f * fs) {
          if (ints_n == 0) ints_i = 0;  // history restarted: estimate() reads from the front
          ints[ints_i] = (float)gap / fs;
          ints_i = (ints_i + 1) % 5;
          if (ints_n < 5) ints_n++;
        } else {
          ints_n = 0;
        }
        last_peak = nn - 1;
        beat = true;
      }
    }
    a2 = a1; a1 = ai;
    return beat;
  }

  PulseOxOut estimate() const {
    PulseOxOut o; o.has_hr = o.has_spo2 = false; o.hr_bpm = o.spo2 = o.ratio_r = 0;
    uint8_t f = 0;
    float dc_ir = ir.dc_v;
    if (dc_ir < finger_min_dc) f |= pflags::FINGER_OFF;
    if (sat_hold > 0) f |= pflags::SATURATED;
    float ac_ir = sqrtf(ir.pow), ac_red = sqrtf(red.pow);
    float pi = dc_ir > 1.0f ? 100.0f * ac_ir * 1.414f / dc_ir : 0.0f;
    if (!(f & pflags::FINGER_OFF) && pi < 0.1f) f |= pflags::LOW_PERFUSION;
    if (!(f & (pflags::FINGER_OFF | pflags::SATURATED | pflags::LOW_PERFUSION)) && n > settle_until + (uint64_t)(2.0f * fs) && ac_ir > 0 && ac_red > 0) {
      float corr_ri = cov_ri / (ac_red * ac_ir);
      if (corr_ri < 0.7f) f |= pflags::LOW_CORR;
    }
    bool fresh_peak = last_peak > INT64_MIN / 4 && ((int64_t)n - last_peak) <= (int64_t)(2.5f * fs);
    if (ints_n >= 3 && f == 0 && fresh_peak) {
      float v[5]; for (int i = 0; i < ints_n; i++) v[i] = ints[i];
      for (int i = 1; i < ints_n; i++) { int j = i; while (j > 0 && v[j - 1] > v[j]) { float t = v[j]; v[j] = v[j - 1]; v[j - 1] = t; j--; } }
      float med = v[ints_n / 2], mean = 0;
      for (int i = 0; i < ints_n; i++) mean += v[i];
      mean /= ints_n;
      float var = 0;
      for (int i = 0; i < ints_n; i++) var += (v[i] - mean) * (v[i] - mean);
      var /= ints_n;
      if (sqrtf(var) / mean > 0.25f) f |= pflags::IRREGULAR;
      else { o.has_hr = true; o.hr_bpm = 60.0f / med; }
    }
    if (!(f & (pflags::FINGER_OFF | pflags::SATURATED | pflags::LOW_PERFUSION | pflags::IRREGULAR | pflags::LOW_CORR))
        && ac_ir > 0 && red.dc_v > 1.0f && n > settle_until + (uint64_t)(4.0f * fs)) {
      float r = (ac_red / red.dc_v) / (ac_ir / dc_ir);
      o.ratio_r = r;
      float s = cal_a - cal_b * r;
      o.spo2 = s < 0 ? 0 : (s > 100 ? 100 : s);
      o.has_spo2 = true;
    }
    o.pi_pct = pi; o.flags = f;
    return o;
  }

 private:
  struct Channel { Biquad dc, hp, lp; float pow, dc_v; };
  Channel red, ir;
  float fs, finger_min_dc, alpha;
  float cal_a = 110.0f, cal_b = 25.0f;
  uint64_t n = 0, settle_until = 0;
  float sat_level = 262143.0f - 2.0f;
  bool finger_was_off = false, inverted = false;
  int sat_hold = 0;
  float cov_ri = 0;
  float a1 = 0, a2 = 0;
  int64_t last_peak = INT64_MIN / 2;
  float ints[5];
  int ints_n = 0, ints_i = 0;
  void init(Channel& c) {
    c.dc = Biquad::lowpass(fs, 0.3f, BUTTER2_Q);
    c.hp = Biquad::highpass(fs, 0.5f, BUTTER2_Q);
    c.lp = Biquad::lowpass(fs, 5.0f, BUTTER2_Q);
    c.pow = 0; c.dc_v = 0;
  }
  void reset_ac(float r, float i) {
    red.dc.seed_dc(r); ir.dc.seed_dc(i);
    red.hp.reset(); red.lp.reset();
    ir.hp.reset(); ir.lp.reset();
    red.pow = 0; ir.pow = 0; cov_ri = 0;
    a1 = 0; a2 = 0; ints_n = 0;
    settle_until = n + (uint64_t)(4.0f * fs);
  }
};

}  // namespace biosig
