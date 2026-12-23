// Host-side CLI for the C++ port, emitting the same JSON lines as the Rust rig-cli,
// so python/tests/test_pipeline.py can diff the two implementations across ecg, emg, and ppg.
//   rig_cli_cpp ecg --fs 360 [--mains 50] [--flat-pp 0.05] [--dump-filtered out.csv] FILE
//   rig_cli_cpp emg --fs 1000 [--rest 2 --k 5] [--onsets raw|checked|confirmed] [--env-out env.csv] FILE
//   rig_cli_cpp ppg --fs 100 [--finger-min 20000 --cal-a 110 --cal-b 25] FILE
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "biosig.hpp"

static float arg_f(int argc, char** argv, const char* k, float d) {
  for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return (float)atof(argv[i + 1]);
  return d;
}
static int arg_i(int argc, char** argv, const char* k, int d) {
  for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return atoi(argv[i + 1]);
  return d;
}
static const char* arg_s(int argc, char** argv, const char* k) {
  for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return argv[i + 1];
  return nullptr;
}

static void print_q(const biosig::WindowReport& w) {
  printf("{\"type\":\"quality\",\"start\":%llu,\"flags\":%u,\"pp\":%.6f,\"rms\":%.6f,\"sat_frac\":%.4f,\"hf_ratio\":%.4f,\"lf_ratio\":%.4f,\"mains_frac\":%.4f}\n",
         (unsigned long long)w.start, w.flags, w.pp, w.rms, w.sat_frac, w.hf_ratio, w.lf_ratio, w.mains_frac);
}

static bool parse_cols(const char* line, int c0, int c1, float* v0, float* v1) {
  int col = 0;
  const char* p = line;
  bool got0 = false, got1 = (c1 < 0);
  while (*p) {
    char* e = nullptr;
    float val = strtof(p, &e);
    if (e == p || !std::isfinite(val)) return false;
    if (col == c0) { *v0 = val; got0 = true; }
    if (col == c1) { *v1 = val; got1 = true; }
    p = e;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == ',') { p++; col++; }
    else break;
  }
  return got0 && got1;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: rig_cli_cpp <ecg|emg|ppg> [options] FILE\n"); return 2; }
  const char* mode = argv[1];
  float fs = arg_f(argc, argv, "--fs", 250.0f);
  if (!std::isfinite(fs) || fs < 1.0f) { fprintf(stderr, "error: --fs must be >= 1.0\n"); return 2; }
  float mains = arg_f(argc, argv, "--mains", 50.0f);
  FILE* f = fopen(argv[argc - 1], "r");
  if (!f) { perror("open"); return 2; }

  char line[512];
  if (!strcmp(mode, "ecg")) {
    int col = arg_i(argc, argv, "--col", 0);
    const char* dump = arg_s(argc, argv, "--dump-filtered");
    biosig::QualityConfig qc = biosig::QualityConfig::ecg(
        fs, arg_f(argc, argv, "--rail-lo", -1e30f), arg_f(argc, argv, "--rail-hi", 1e30f),
        arg_f(argc, argv, "--flat-pp", 0.02f), mains);
    qc.hf_max = arg_f(argc, argv, "--hf-max", qc.hf_max);
    qc.mains_max = arg_f(argc, argv, "--mains-max", qc.mains_max);
    qc.lf_cut = arg_f(argc, argv, "--lf-cut", qc.lf_cut);
    qc.lf_max = arg_f(argc, argv, "--lf-max", qc.lf_max);
    qc.excursion_k = arg_f(argc, argv, "--excursion-k", qc.excursion_k);
    biosig::QualityMonitor q(qc);
    biosig::EcgFilter filt(fs, mains);
    biosig::QrsDetector det(fs);
    if (arg_s(argc, argv, "--delay-comp")) det.set_delay_comp(arg_f(argc, argv, "--delay-comp", biosig::ECG_FILTER_DELAY_S));
    FILE* df = dump ? fopen(dump, "w") : nullptr;
    uint64_t n_samples = 0;
    while (fgets(line, sizeof line, f)) {
      float v = 0, unused = 0;
      if (!parse_cols(line, col, -1, &v, &unused)) continue;
      n_samples++;
      biosig::WindowReport w;
      if (q.push(v, &w)) print_q(w);
      float y = filt.process(v);
      if (df) fprintf(df, "%.6f\n", y);
      biosig::Beat b;
      if (det.push(y, &b))
        printf("{\"type\":\"beat\",\"index\":%lld,\"emitted_at\":%lld,\"rr_s\":%.4f,\"searchback\":%s,\"corr\":%.4f}\n",
               (long long)b.index, (long long)b.emitted_at, b.rr_s, b.searchback ? "true" : "false", b.corr);
    }
    if (df) fclose(df);
    float hr = det.heart_rate_bpm();
    if (hr > 0.0f) printf("{\"type\":\"summary\",\"samples\":%llu,\"hr_bpm\":%.2f}\n", (unsigned long long)n_samples, hr);
    else printf("{\"type\":\"summary\",\"samples\":%llu,\"hr_bpm\":null}\n", (unsigned long long)n_samples);
  } else if (!strcmp(mode, "emg")) {
    int col = arg_i(argc, argv, "--col", 0);
    const char* env_out = arg_s(argc, argv, "--env-out");
    biosig::QualityConfig qc = biosig::QualityConfig::emg(
        fs, arg_f(argc, argv, "--rail-lo", -1e30f), arg_f(argc, argv, "--rail-hi", 1e30f),
        arg_f(argc, argv, "--flat-pp", 0.002f), mains);
    const char* onsets = arg_s(argc, argv, "--onsets");
    if (!onsets) onsets = "raw";
    bool raw = !strcmp(onsets, "raw"), confirmed = !strcmp(onsets, "confirmed");
    if (!raw && !confirmed && strcmp(onsets, "checked")) { fprintf(stderr, "error: --onsets must be raw, checked or confirmed\n"); return 2; }
    biosig::QualityMonitor q(qc);
    biosig::EmgProcessor p(fs, mains, arg_f(argc, argv, "--rest", 2.0f), arg_f(argc, argv, "--k", 5.0f));
    if (!raw) p.check_onsets(qc, 0.0f, confirmed);
    uint8_t q_flags = 0;
    FILE* ef = env_out ? fopen(env_out, "w") : nullptr;
    uint64_t i = 0;
    while (fgets(line, sizeof line, f)) {
      float v = 0, unused = 0;
      if (!parse_cols(line, col, -1, &v, &unused)) continue;
      biosig::WindowReport w;
      bool done = q.push(v, &w);
      if (done) { print_q(w); q_flags = w.flags; }
      biosig::EmgOut o = raw ? p.push(v) : p.push_flagged(v, q_flags);
      if (ef) fprintf(ef, "%.6f,%d\n", o.envelope, o.active ? 1 : 0);
      if (raw && o.onset) printf("{\"type\":\"onset\",\"index\":%llu}\n", (unsigned long long)i);
      if (!raw && done) p.end_window(q_flags);
      biosig::OnsetEvent e;
      while (p.next_event(&e)) {
        if (e.kind == biosig::OnsetEvent::ONSET) printf("{\"type\":\"onset\",\"index\":%llu,\"emitted_at\":%llu}\n", (unsigned long long)e.at, (unsigned long long)i);
        else printf("{\"type\":\"verdict\",\"index\":%llu,\"emitted_at\":%llu,\"ok\":%s}\n", (unsigned long long)e.at, (unsigned long long)i, e.kind == biosig::OnsetEvent::CONFIRMED ? "true" : "false");
      }
      i++;
    }
    if (ef) fclose(ef);
    printf("{\"type\":\"summary\",\"samples\":%llu,\"threshold\":%.6f}\n", (unsigned long long)i, p.threshold());
  } else if (!strcmp(mode, "ppg")) {
    int rcol = arg_i(argc, argv, "--red-col", 0);
    int icol = arg_i(argc, argv, "--ir-col", 1);
    biosig::PulseOx p(fs, arg_f(argc, argv, "--finger-min", 20000.0f));
    p.set_calibration(arg_f(argc, argv, "--cal-a", 110.0f), arg_f(argc, argv, "--cal-b", 25.0f));
    if (arg_s(argc, argv, "--sat-level")) p.set_sat_level(arg_f(argc, argv, "--sat-level", 262141.0f));
    size_t step = (size_t)fs;
    if (step < 1) step = 1;
    size_t i = 0;
    while (fgets(line, sizeof line, f)) {
      float r = 0, ir = 0;
      if (!parse_cols(line, rcol, icol, &r, &ir)) continue;
      p.push(r, ir);
      i++;
      if (i % step == 0) {
        biosig::PulseOxOut e = p.estimate();
        printf("{\"type\":\"estimate\",\"t_s\":%llu,\"hr_bpm\":", (unsigned long long)(i / step));
        if (e.has_hr) printf("%.2f", e.hr_bpm); else printf("null");
        printf(",\"spo2\":");
        if (e.has_spo2) printf("%.2f", e.spo2); else printf("null");
        printf(",\"ratio_r\":");
        if (e.has_spo2) printf("%.2f", e.ratio_r); else printf("null");
        printf(",\"pi_pct\":%.3f,\"flags\":%u}\n", e.pi_pct, e.flags);
      }
    }
  } else {
    fclose(f);
    fprintf(stderr, "error: unknown mode %s\n", mode);
    return 2;
  }
  fclose(f);
  return 0;
}
