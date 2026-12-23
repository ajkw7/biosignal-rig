// Self-test for the C++ EMG and PPG ports (the ECG/quality ports are cross-checked against Rust in Python).
#include <cstdio>
#include <cstdint>
#include "biosig.hpp"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)

static float noise(uint32_t* s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return (float)*s / 4294967295.0f - 0.5f; }

int main() {
  {  // EMG burst 4.0-5.0 s
    float fs = 1000;
    biosig::EmgProcessor p(fs, 50.0f, 2.0f, 5.0f);
    uint32_t s = 12345; int onsets = 0; float first = -1, last = -1;
    for (int i = 0; i < 8000; i++) {
      float t = i / fs; bool burst = t >= 4.0f && t < 5.0f;
      biosig::EmgOut o = p.push((burst ? 0.5f : 0.01f) * noise(&s) * 3.4f);
      if (o.onset) { onsets++; if (first < 0) first = t; }
      if (o.active) last = t;
    }
    CHECK(onsets == 1, "emg onsets %d", onsets);
    CHECK(first > 3.85f && first < 4.15f, "emg first onset %.3f", first);
    CHECK(last > 5.0f && last < 5.35f, "emg last active %.3f", last);
  }
  // EMG calibration on a drifting signal; core/src/emg.rs has the same cases and sample numbers.
  for (int c = 0; c < 4; c++) {
    static const float drift[4] = {0.0f, 0.1f, 0.0f, 0.1f};
    uint8_t extra = c < 2 ? 0 : biosig::flags::SATURATED;
    float fs = 1000;
    biosig::EmgProcessor p(fs, 50.0f, 2.0f, 5.0f);
    biosig::QualityMonitor q(biosig::QualityConfig::emg(fs, -9.0f, 9.0f, 0.001f, 50.0f));
    uint32_t s = 12345; uint8_t f = extra; int done = -1;
    for (int i = 0; i < 20000; i++) {
      float x = 0.034f * noise(&s) + drift[c] * sinf(2 * biosig::PI_F * 0.3f * i / fs);
      biosig::WindowReport w;
      if (q.push(x, &w)) f = w.flags | extra;
      if (p.push_flagged(x, f).calibrated && done < 0) done = i;
    }
    int want = c == 0 ? 2600 : c == 1 ? 4600 : -1;
    CHECK(done == want, "emg calibration %d done at %d, not %d", c, done, want);
  }
  // EMG onsets against the flags of their own window; core/src/emg.rs has more of these.
  for (int run = 0; run < 12; run++) {  // the second half with the onset check
    static const struct { float drift; int mains_to, from, len, lo, hi, when; } T[6] = {
        {0.1f, 0, 8300, 200, 8300, 8360, -1},     // short burst during drift
        {0.8f, 0, 8300, 200, 8300, 8360, -1},     // the same, in a window that stays flagged
        {0.8f, 0, 8950, 200, 8950, 9010, -1},     // across a window boundary
        {3.0f, 0, 0, 0, 0, 0, -1},                // clean drift
        {0, 8000, 8400, 150, 8400, 8460, 8999},   // good window after a bad one: reported when it ends
        {0, 9000, 8400, 150, 0, 0, -1}};          // bad window after a bad one
    int c = run % 6;
    float fs = 1000;
    biosig::EmgProcessor p(fs, 50.0f, 2.0f, 5.0f);
    biosig::QualityConfig qc = biosig::QualityConfig::emg(fs, -5.0f, 5.0f, 0.001f, 50.0f);
    if (run >= 6) p.check_onsets(qc, 0.0f);
    biosig::QualityMonitor q(qc);
    uint32_t s = 12345; uint8_t f = 0; int count = 0, verdicts = 0, at = -1, when = -1;
    for (int i = 0; i < 14000; i++) {
      bool burst = i >= T[c].from && i < T[c].from + T[c].len;
      float x = (burst ? 1.7f : 0.034f) * noise(&s) + T[c].drift * sinf(2 * biosig::PI_F * 0.3f * i / fs);
      if (i >= 7000 && i < T[c].mains_to) x += sinf(2 * biosig::PI_F * 50.0f * i / fs);
      biosig::WindowReport w;
      bool done = q.push(x, &w);
      if (done) f = w.flags;
      p.push_flagged(x, f);
      if (done) p.end_window(f);
      biosig::OnsetEvent e;
      while (p.next_event(&e)) {
        if (i < 7100) CHECK(T[c].mains_to && run < 6, "emg own flags %d: event at rest, %d", run, i);
        else if (e.kind == biosig::OnsetEvent::ONSET) { count++; at = (int)e.at; when = i; }
        else { CHECK(e.kind == biosig::OnsetEvent::CONFIRMED && (int)e.at == at, "emg own flags %d: verdict", run); verdicts++; }
      }
    }
    CHECK(count == (T[c].hi ? 1 : 0), "emg own flags %d: %d onsets", run, count);
    CHECK(verdicts == (run < 6 ? 0 : count), "emg own flags %d: %d verdicts", run, verdicts);
    if (T[c].hi) CHECK(at >= T[c].lo && at < T[c].hi && when == (T[c].when < 0 ? at : T[c].when), "emg own flags %d: at %d, reported at %d", run, at, when);
  }
  // Artefacts after a good window, little or much of which they take up; core/src/emg.rs has the same cases.
  for (int c = 0; c < 15; c++) {
    static const int STARTS[5] = {8020, 8300, 8600, 8800, 8950};
    int kind = c / 5, from = STARTS[c % 5];  // mains, rail, flat line
    float fs = 1000;
    biosig::EmgProcessor p(fs, 50.0f, 2.0f, 5.0f);
    biosig::QualityConfig qc = biosig::QualityConfig::emg(fs, -5.0f, 5.0f, 0.001f, 50.0f);
    p.check_onsets(qc, 0.0f);
    biosig::QualityMonitor q(qc);
    uint32_t s = 12345; uint8_t f = 0; int onsets = 0, taken_back = 0;
    for (int i = 0; i < 14000; i++) {
      float x = 0.034f * noise(&s);
      if (i >= from && i < from + 1500) x = kind == 0 ? x + sinf(2 * biosig::PI_F * 50.0f * i / fs) : kind == 1 ? 5.0f : -3.0f;
      biosig::WindowReport w;
      bool done = q.push(x, &w);
      if (done) f = w.flags;
      p.push_flagged(x, f);
      if (done) p.end_window(f);
      biosig::OnsetEvent e;
      while (p.next_event(&e)) {
        if (e.kind == biosig::OnsetEvent::ONSET) onsets++;
        else if (e.kind == biosig::OnsetEvent::RETRACTED && i == (int)e.at + 360) taken_back++;
      }
    }
    CHECK(onsets == (kind == 2) && taken_back == onsets, "emg artefact %d at %d: %d onsets, %d retracted", kind, from, onsets, taken_back);
  }
  for (int note = 0; note < 2; note++) {  // ECG at 60 bpm, losing 40 samples in every other interval
    float fs = 250;
    biosig::QrsDetector d(fs);
    int shorter = 0, whole = 0, zero = 0;
    for (int i = 0; i < 10000; i++) {
      int in_pair = i % 500;
      if (in_pair >= 235 && in_pair < 275) continue;
      if (note && in_pair == 275) d.note_lost_samples();
      float t = (i % 250 - 125) / fs;
      biosig::Beat b;
      if (!d.push(expf(-t * t / (2 * 0.01f * 0.01f)), &b)) continue;
      if (b.rr_s == 0) zero++; else if (b.rr_s < 0.95f) shorter++; else whole++;
    }
    float hr = d.heart_rate_bpm();
    if (note) CHECK(shorter == 0 && whole > 10 && zero > 10 && hr > 59 && hr < 61, "lost samples: %d %d %d, hr %.1f", shorter, whole, zero, hr);
    else CHECK(shorter > 10 && hr > 63, "lost samples should matter: %d, hr %.1f", shorter, hr);
  }
  {  // PPG: HR 75, R = 0.5 -> SpO2 97.5
    float fs = 100;
    biosig::PulseOx p(fs, 20000.0f);
    for (int i = 0; i < 3000; i++) {
      float ph = sinf(2 * biosig::PI_F * 1.25f * i / fs);
      p.push(100000.0f * 0.9f * (1 + 0.02f * 0.5f * ph), 100000.0f * (1 + 0.02f * ph));
    }
    biosig::PulseOxOut e = p.estimate();
    CHECK(e.has_spo2 && e.ratio_r > 0.47f && e.ratio_r < 0.53f, "ppg ratio %.3f", e.ratio_r);
    CHECK(e.flags == 0, "ppg flags %u", e.flags);
    CHECK(e.has_hr && e.hr_bpm > 73 && e.hr_bpm < 77, "ppg hr %.2f", e.hr_bpm);
    CHECK(e.has_spo2 && e.spo2 > 96.5f && e.spo2 < 98.5f, "ppg spo2 %.2f", e.spo2);
    CHECK(e.pi_pct > 1.8f && e.pi_pct < 2.2f, "ppg pi %.3f", e.pi_pct);
  }
  {  // QualityMonitor DC-offset invariance (+2048 ADC counts)
    float fs = 250;
    biosig::QualityMonitor q0(biosig::QualityConfig::ecg(fs, -2.0f, 2.0f, 0.05f, 50.0f));
    biosig::QualityMonitor q1(biosig::QualityConfig::ecg(fs, 5.0f, 4090.0f, 0.05f, 50.0f));
    for (int i = 0; i < 1000; i++) {
      float x = 0.5f * sinf(2 * biosig::PI_F * 1.2f * i / fs) + 0.05f * sinf(2 * biosig::PI_F * 50.0f * i / fs);
      biosig::WindowReport w0, w1;
      bool r0 = q0.push(x, &w0), r1 = q1.push(x + 2048.0f, &w1);
      CHECK(r0 == r1, "dc invariance report sync");
      if (r0 && r1) {
        CHECK(w0.flags == w1.flags, "dc invariance flags %u vs %u", w0.flags, w1.flags);
        CHECK(fabsf(w0.rms - w1.rms) < 1e-3f, "dc invariance rms %.4f vs %.4f", w0.rms, w1.rms);
      }
    }
  }
  for (int emg = 0; emg < 2; emg++) {  // mains check follows the configured frequency
    float fs = 1000;
    for (int hz = 50; hz <= 60; hz += 10) {
      biosig::QualityMonitor q(emg ? biosig::QualityConfig::emg(fs, -9.0f, 9.0f, 0.01f, (float)hz)
                                   : biosig::QualityConfig::ecg(fs, -9.0f, 9.0f, 0.01f, (float)hz));
      biosig::WindowReport w;
      for (int i = 0; i < 1000; i++) {
        if (q.push(sinf(2 * biosig::PI_F * 60.0f * i / fs), &w))
          CHECK(((w.flags & biosig::flags::MAINS) != 0) == (hz == 60), "60 Hz pickup, mains %d Hz, flags %u", hz, w.flags);
      }
    }
  }
  {  // PulseOx finger re-attachment & LOW_CORR rejection
    float fs = 100;
    biosig::PulseOx p(fs, 20000.0f);
    for (int i = 0; i < 500; i++) p.push(500.0f, 500.0f);
    CHECK((p.estimate().flags & biosig::pflags::FINGER_OFF) != 0, "ppg finger off");
    for (int i = 0; i < 1000; i++) {
      float ph = sinf(2 * biosig::PI_F * 1.25f * i / fs);
      p.push(90000.0f * (1 + 0.02f * 0.5f * ph), 100000.0f * (1 + 0.02f * ph));
    }
    biosig::PulseOxOut e = p.estimate();
    CHECK(e.flags == 0 && e.has_hr && e.has_spo2, "ppg reattach flags %u hr %d spo2 %d", e.flags, e.has_hr, e.has_spo2);

    biosig::PulseOx p2(fs, 20000.0f);
    for (int i = 0; i < 1500; i++) {
      float ph_ir = sinf(2 * biosig::PI_F * 1.25f * i / fs);
      float ph_r = sinf(2 * biosig::PI_F * 2.1f * i / fs);
      p2.push(90000.0f * (1 + 0.02f * ph_r), 100000.0f * (1 + 0.02f * ph_ir));
    }
    biosig::PulseOxOut e2 = p2.estimate();
    CHECK((e2.flags & biosig::pflags::LOW_CORR) != 0 && !e2.has_spo2, "ppg low_corr flags %u", e2.flags);
  }
  printf(fails ? "%d FAILED\n" : "all C++ self-tests passed\n", fails);
  return fails != 0;
}
