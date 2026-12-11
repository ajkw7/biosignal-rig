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
    biosig::QualityMonitor q0(biosig::QualityConfig::ecg(fs, -2.0f, 2.0f, 0.05f));
    biosig::QualityMonitor q1(biosig::QualityConfig::ecg(fs, 5.0f, 4090.0f, 0.05f));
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
