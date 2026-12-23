// biosig_rig.ino - ESP32 DIY biosignal logger (ECG / EMG on an AD8232 board, pulse-ox on a MAX30102).
//
// Pick ONE mode below. The sketch streams raw samples as CSV over serial (the raw log is the source of
// truth - analyse it offline with python/biosig_rig/analyse_log.py) and also runs the C++ port of the
// biosig-core pipeline on-device, printing beat and quality events.
//
//   S,<t_us>,<adc>            ECG/EMG raw sample (ADC counts, 64-bit us, clock read just before the ADC)
//   P,<t_us>,<red>,<ir>       PPG raw sample (MAX30102, 18-bit counts, 64-bit us)
//   B,<sample_index>,<rr_s>,<corr>  ECG beat (R peak + template correlation); rr_s is 0 for the first beat
//                             and when sampling ticks were missed since the previous one
//   Q,<start_index>,<flags>   quality window report (flags per biosig::flags)
//   O,<sample_index>          EMG onset, normally at once and provisional. 0.36 s late if it looks like mains or a rail,
//                             and up to 1 s late if the previous window had a flag other than drift (16), as it is
//                             then checked against the flags of its own window. O lines can be out of order
//   V,<sample_index>,<0|1>    verdict on that onset, once, at the latest 0.36 s after the onset or with its O line:
//                             1 = confirmed, 0 = retracted, it was an artefact (rail, flat line or mains)
//   L,<t_us>,<0|1>            ECG lead-off pins changed (1 = at least one electrode off)
//   #LATE,<n>                 n sampling ticks were missed (also visible as a gap in t_us)
//   <sample_index> and <start_index> count the S lines sent, from 0. Missed ticks are not counted.
//   E,<t_s>,<hr>,<spo2>,<ratio_r>,<pi>,<flags>  PPG estimate once per second (spo2 UNCALIBRATED)
//
// NOT a medical device. Never connect to mains-powered equipment while electrodes are on a person:
// run from a battery / USB power bank with the laptop on battery or via a USB isolator.

#define MODE_ECG 1
#define MODE_EMG 2
#define MODE_PPG 3
#define MODE MODE_ECG

// Mains frequency for both the notch filter and the quality check: 60.0f in the Americas, 50.0f in most other places.
#define MAINS_HZ 50.0f

// 1: print only confirmed EMG onsets. There are no retractions then, but every onset is at least 0.36 s late.
#define EMG_CONFIRMED_ONSETS_ONLY 0

#include "biosig.hpp"

#if MODE == MODE_PPG
#include <Wire.h>
#include "MAX30105.h"  // SparkFun MAX3010x library (works for MAX30102)
#include "esp_timer.h"
static MAX30105 sensor;
static biosig::PulseOx pox(100.0f, 20000.0f);
#else
#include "esp_timer.h"
static const int ADC_PIN = 34;  // ADC1 only (ADC2 is unusable while Wi-Fi is on)
static const int LO_PLUS = 32, LO_MINUS = 33;  // AD8232 lead-off outputs (ECG mode)
#endif

#if MODE == MODE_ECG
static const float FS = 250.0f;
// ESP32 ADC is 12-bit: rails are 0 and 4095. flat_pp is in counts; ~6 counts is below a plugged-in electrode's noise.
static biosig::EcgFilter ecgf(FS, MAINS_HZ);
static biosig::QrsDetector qrs(FS);
static biosig::QualityMonitor qm(biosig::QualityConfig::ecg(FS, 5.0f, 4090.0f, 6.0f, MAINS_HZ));
#elif MODE == MODE_EMG
static const float FS = 1000.0f;
static biosig::EmgProcessor emg(FS, MAINS_HZ, 2.0f, 5.0f);  // keep the muscle RELAXED for the first ~3 s (~5 s if the signal drifts)
static const biosig::QualityConfig qcfg = biosig::QualityConfig::emg(FS, 5.0f, 4090.0f, 4.0f, MAINS_HZ);
static biosig::QualityMonitor qm(qcfg);
static uint8_t last_q_flags = 0;
#endif

#if MODE != MODE_PPG
// Sampling is driven by a periodic esp_timer, which is drift-free and not delayed by Serial.print.
// The loop only reads the ADC when a tick has arrived. Timestamps are taken at the read, so t_us shows both
// missed ticks (a gap) and jitter (a read that came late within its tick).
static volatile uint32_t tick_count = 0;
static uint32_t period_us;
static uint32_t last_tick = 0;
static int64_t idx = 0;  // samples read so far; the index every on-device stage counts in
static int lead_state = -1;
static void on_tick(void*) { tick_count = tick_count + 1; }
#endif

void setup() {
  Serial.begin(921600);
#if MODE == MODE_EMG
  emg.check_onsets(qcfg, 2048.0f, EMG_CONFIRMED_ONSETS_ONLY);
#endif
#if MODE == MODE_PPG
  Wire.begin();
  if (!sensor.begin(Wire, I2C_SPEED_FAST)) { Serial.println("#ERR MAX30102 not found"); while (1) delay(1000); }
  // brightness 0x3F, avg 1, red+IR, 100 sps, 411 us pulse, 16384 nA range
  sensor.setup(0x3F, 1, 2, 100, 411, 16384);
  Serial.println("#MODE PPG fs=100");
#else
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
  period_us = (uint32_t)(1e6f / FS);
  esp_timer_create_args_t args = {};
  args.callback = &on_tick;
  args.name = "sample";
  esp_timer_handle_t timer;
  esp_timer_create(&args, &timer);
  esp_timer_start_periodic(timer, period_us);
  Serial.print("#MODE "); Serial.print(MODE == MODE_ECG ? "ECG" : "EMG"); Serial.print(" fs="); Serial.println((int)FS);
#endif
}

#if MODE == MODE_PPG
void loop() {
  static uint32_t n = 0;
  sensor.check();
  while (sensor.available()) {
    float red = (float)sensor.getFIFORed(), ir = (float)sensor.getFIFOIR();
    sensor.nextSample();
    int64_t now_us = esp_timer_get_time();
    Serial.printf("P,%lld,%lu,%lu\n", (long long)now_us, (unsigned long)red, (unsigned long)ir);
    pox.push(red, ir);
    if (++n % 100 == 0) {
      biosig::PulseOxOut e = pox.estimate();
      Serial.printf("E,%lu,%.2f,%.2f,%.4f,%.3f,%u\n",
                    (unsigned long)(n / 100),
                    e.has_hr ? e.hr_bpm : -1.0f,
                    e.has_spo2 ? e.spo2 : -1.0f,
                    e.has_spo2 ? e.ratio_r : -1.0f,
                    e.pi_pct,
                    (unsigned)e.flags);
    }
  }
}
#else
void loop() {
  uint32_t c = tick_count;
  if (c == last_tick) return;
  if (c - last_tick > 1) {  // fell behind: skip the missed ticks and say so
    uint32_t missed = c - last_tick - 1;
    Serial.print("#LATE,"); Serial.println(missed);
#if MODE == MODE_ECG
    qrs.note_lost_samples();
#endif
  }
  last_tick = c;
  int64_t now = esp_timer_get_time();
  float v = (float)analogRead(ADC_PIN);
  Serial.printf("S,%lld,%d\n", (long long)now, (int)v);
#if MODE == MODE_ECG
  int lo = digitalRead(LO_PLUS) | digitalRead(LO_MINUS);
  if (lo != lead_state) {
    lead_state = lo;
    Serial.printf("L,%lld,%d\n", (long long)now, lo);
  }
#endif

  biosig::WindowReport w;
#if MODE == MODE_ECG
  if (qm.push(v, &w, lo != 0)) {
    Serial.printf("Q,%llu,%u\n", (unsigned long long)w.start, (unsigned)w.flags);
  }
  biosig::Beat b;
  if (qrs.push(ecgf.process(v - 2048.0f), &b)) {
    Serial.printf("B,%lld,%.3f,%.4f\n", (long long)b.index, b.rr_s, b.corr);
  }
#else
  bool window_done = qm.push(v, &w);
  if (window_done) {
    last_q_flags = w.flags;
    Serial.printf("Q,%llu,%u\n", (unsigned long long)w.start, (unsigned)w.flags);
  }
  emg.push_flagged(v - 2048.0f, last_q_flags);
  if (window_done) emg.end_window(w.flags);
  biosig::OnsetEvent e;
  while (emg.next_event(&e)) {
    if (e.kind == biosig::OnsetEvent::ONSET) Serial.printf("O,%lld\n", (long long)e.at);
    else Serial.printf("V,%lld,%d\n", (long long)e.at, e.kind == biosig::OnsetEvent::CONFIRMED ? 1 : 0);
  }
#endif
  idx++;
}
#endif
