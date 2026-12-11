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
  float rr_s;          // 0 for first beat
  bool searchback;
  float corr;          // Pearson corr of QRS-centred segment with running template (1.0 for first beat)
};

static const float SEG_PRE_S = 0.12f, SEG_POST_S = 0.12f;
// Group delay of EcgFilter at QRS frequencies; reported beat indices are shifted back by this.
static const float ECG_FILTER_DELAY_S = 0.0056f;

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
    for (int i = 0; i < 8; i++) rr[i] = 0;
    int mx = (SEG_MAX - 1) / 2;
    pre = (int)(SEG_PRE_S * fs); if (pre > mx) pre = mx;
    post = (int)(SEG_POST_S * fs); if (post > mx) post = mx;
    for (int i = 0; i < SEG_MAX; i++) tmpl[i] = 0;
    comp = (int64_t)(ECG_FILTER_DELAY_S * fs + 0.5f);
  }

  void set_delay_comp(float delay_s) { comp = (int64_t)roundf(delay_s * fs); }

  float mean_rr() const {  // 0 if unknown
    if (rr_n == 0) return 0;
    float s = 0;
    for (int i = 0; i < rr_n; i++) s += rr[i];
    return s / rr_n;
  }
  float heart_rate_bpm() const { float m = mean_rr(); return m > 0 ? 60.0f / m : 0; }

  // Push one conditioned ECG sample. Returns true and fills `out` when a beat is emitted.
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
      float s = 0;
      for (int i = 0; i < mwi_len; i++) s += mwi_buf[i];
      mwi_sum = s;
    }
    float mwi = fmaxf_(mwi_sum, 0.0f) / (float)mwi_len;

    int slot = (int)(n % RING);
    xring[slot] = x; bpring[slot] = bp; dring[slot] = fabsf(d);
    this->n++;

    if (n < learn_n) {
      learn_max = fmaxf_(learn_max, mwi);
      learn_sum += mwi;
      if (n == learn_n - 1) {
        spki = 0.25f * learn_max;
        npki = 0.5f * learn_sum / (float)learn_n;
        thr = npki + 0.25f * (spki - npki);
      }
      m2 = m1; m1 = mwi;
      return false;
    }

    bool emitted = false, accepted = false;
    if (m1 > m2 && m1 >= mwi) {
      float pk = m1;
      int64_t pk_idx = n - 1;
      int64_t since = pk_idx - last_beat;
      if (since > refractory) {
        if (pk > thr) {
          bool is_t = false;
          if (since < (int64_t)(0.36f * fs) && last_slope > 0.0f) {
            float s = 0;
            for (int64_t i = pk_idx - mwi_len; i <= pk_idx; i++) s = fmaxf_(s, at(dring, i));
            is_t = s < 0.5f * last_slope;
          }
          if (is_t) {
            npki = 0.125f * pk + 0.875f * npki;
            thr = npki + 0.25f * (spki - npki);
          } else {
            pending = accept(pk_idx, pk, false);
            has_pending = true;
            accepted = true;
          }
        } else {
          npki = 0.125f * pk + 0.875f * npki;
          thr = npki + 0.25f * (spki - npki);
          if (pk > 0.5f * thr && (!has_cand || pk > cand_v)) { has_cand = true; cand_i = pk_idx; cand_v = pk; }
        }
      }
    }
    if (!accepted && !has_pending && has_cand) {
      float mr = mean_rr();
      int64_t span = mwi_len + (int64_t)(0.04f * fs);
      int64_t max_age = (int64_t)RING - span - (int64_t)pre - 4;
      if (mr > 0 && (float)(n - last_beat) > 1.66f * mr * fs && cand_v > 0.5f * thr && (this->n - cand_i) < max_age) {
        pending = accept(cand_i, cand_v, true);
        has_pending = true;
        accepted = true;
      }
    }
    if (!accepted && !has_pending && last_beat > INT64_MIN / 4) {
      float mr = mean_rr();
      int64_t timeout = imax((int64_t)(2.5f * (mr > 0 ? mr : 1.2f) * fs), (int64_t)(3.0f * fs));
      int64_t step = imax((int64_t)(0.5f * fs), 1);
      int64_t since_last = n - last_beat;
      if (since_last > timeout && since_last % step == 0) {
        spki *= 0.75f;
        thr = npki + 0.25f * (spki - npki);
      }
    }
    if (has_pending && this->n - 1 >= pending.index + post + 2) {
      has_pending = false;
      pending.corr = beat_corr(pending.index);
      pending.index = imax(pending.index - comp, 0);
      pending.emitted_at = this->n - 1;
      *out = pending;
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
  float learn_max = 0, learn_sum = 0, spki = 0, npki = 0, thr = 3.4028235e38f;
  int64_t last_beat = INT64_MIN / 2, last_r = INT64_MIN / 2;
  float rr[8];
  int rr_n = 0, rr_i = 0;
  float last_slope = 0;
  bool has_cand = false;
  int64_t cand_i = 0;
  float cand_v = 0;
  int64_t refractory;
  int pre = 0, post = 0;
  float tmpl[SEG_MAX];
  bool have_tmpl = false, has_pending = false;
  int low_run = 0;
  int64_t comp = 0;
  Beat pending;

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

  Beat accept(int64_t pk_idx, float pk, bool searchback) {
    float w = searchback ? 0.25f : 0.125f;
    float pk_eff = (!searchback && rr_n >= 2 && spki > 0.0f && pk > 4.0f * spki) ? 4.0f * spki : pk;
    spki = w * pk_eff + (1.0f - w) * spki;
    thr = npki + 0.25f * (spki - npki);
    int64_t span = mwi_len + (int64_t)(0.04f * fs);
    int64_t coarse = argmax_abs(bpring, pk_idx - span, pk_idx);
    int64_t r = (int64_t)(0.05f * fs);
    int64_t idx = argmax_abs(xring, coarse - r, coarse + r);
    float rr_s = 0;
    if (last_r > INT64_MIN / 4) {
      rr_s = (float)(idx - last_r) / fs;
      if (rr_s > 0.25f && rr_s < 2.5f) {
        rr[rr_i] = rr_s;
        rr_i = (rr_i + 1) % 8;
        if (rr_n < 8) rr_n++;
      }
    }
    float s = 0;
    for (int64_t i = imax(imax(pk_idx - mwi_len, n - RING + 1), 0); i <= pk_idx; i++) s = fmaxf_(s, at(dring, i));
    last_slope = s;
    last_beat = pk_idx;
    last_r = idx;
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
  static QualityConfig ecg(float fs, float lo, float hi, float flat_pp) {
    QualityConfig c;
    c.fs = fs; c.window = (int)fs; c.rail_lo = lo; c.rail_hi = hi; c.flat_pp = flat_pp;
    c.hf_cut = 40.0f; c.hf_max = 0.35f; c.lf_cut = 0.8f; c.lf_max = 0.85f;
    c.mains_hz = 50.0f; c.mains_max = 0.25f; c.excursion_k = 2.5f;
    return c;
  }
  static QualityConfig emg(float fs, float lo, float hi, float flat_pp) {
    QualityConfig c;
    c.fs = fs; c.window = (int)fs; c.rail_lo = lo; c.rail_hi = hi; c.flat_pp = flat_pp;
    c.hf_cut = INFINITY; c.hf_max = INFINITY; c.lf_cut = 10.0f; c.lf_max = 0.6f;
    c.mains_hz = 50.0f; c.mains_max = 0.35f; c.excursion_k = INFINITY;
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

class EmgProcessor {
 public:
  static const int MAX_RMS = 256;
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
    min_on = (int)(0.03f * fs); if (min_on < 1) min_on = 1;
    for (int i = 0; i < MAX_RMS; i++) buf[i] = 0;
  }
  float threshold() const { return on_thr; }

  void recalibrate() {
    calib_start = n + (uint64_t)len;
    calib_end = calib_start + calib_len_s;
    cnt = 0; mean = 0; m2 = 0;
    on_thr = 3.4028235e38f; off_thr = 3.4028235e38f;
    run_on = 0; run_off = 0; active = false;
  }

  EmgOut push(float x, bool artefact = false) {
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
      if (artefact) {
        calib_end += 1;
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
    if (artefact) {
      run_on = 0;
      o.active = active;
      return o;
    }
    if (!active) {
      if (env > on_thr) {
        if (++run_on >= min_on) { active = true; o.onset = true; run_on = 0; run_off = 0; }
      } else run_on = 0;
    } else if (env < off_thr) {
      if (++run_off >= 3 * min_on) { active = false; run_off = 0; }
    } else run_off = 0;
    o.active = active;
    return o;
  }

 private:
  Butter4 hp; Biquad nt, lp;
  float buf[MAX_RMS];
  int len, pos = 0, min_on, run_on = 0, run_off = 0;
  uint64_t n = 0, calib_start, calib_end, calib_len_s;
  float sum = 0, cnt = 0, mean = 0, m2 = 0, k, on_thr = 3.4028235e38f, off_thr = 3.4028235e38f;
  bool active = false;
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
