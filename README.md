# DIY Biosignal Rig

Low-cost ESP32 ECG, PPG, and (with hardware caveats) EMG logger with real-time filtering, noise rejection, and validation tools. **Not a medical device** — intended for learning, prototyping, and signal-quality testing only.

## Quick Start

```sh
make test                                   # run full Rust, C++, and Python suite
cargo test -p biosig-core                   # 27 Rust DSP tests
cargo build --release -p biosig-cli
g++ -std=c++11 -O2 -o cpp/rig_cli_cpp cpp/rig_cli.cpp
g++ -std=c++11 -O2 -o cpp/selftest cpp/selftest.cpp && cpp/selftest
cd python && pip install -r requirements.txt
python -m pytest -q tests                   # includes Rust-vs-C++ cross-check
python -m biosig_rig.validate --out ../validation
```

On hardware: flash `firmware/arduino/biosig_rig/biosig_rig.ino` via Arduino IDE (ESP32 core + `SparkFun MAX3010x`, set `MODE`), then run:

```sh
python -m biosig_rig.log_serial --port /dev/ttyUSB0 --seconds 120 --out run.csv
python -m biosig_rig.analyse_log run.csv --mode ecg --fs 250
```

## Hardware and Safety

| Part | Role | Wiring (to ESP32) | Approx. Cost |
| --- | --- | --- | --- |
| ESP32 DevKit (30-pin) | MCU, 12-bit ADC, I²C | — | £5–8 |
| AD8232 ECG module | Analog ECG front end | `3.3V`/`GND` -> `3V3`/`GND`; `OUTPUT` -> `GPIO34` (ADC1); `LO+`/`LO-` -> `GPIO32`/`GPIO33` (optional) | £8–12 |
| MAX30102 module | Red/IR PPG (HR, SpO2) | `VIN`/`GND` -> `3V3`/`GND`; `SDA`/`SCL` -> `GPIO21`/`GPIO22` | £3–6 |
| Ag/AgCl electrodes + leads | Skin contact | — | £5 |

- **Safety**: Power only from a USB power bank, and keep any connected laptop on battery or behind a USB isolator whenever electrodes are attached to a person. Never connect to mains-powered equipment.
- **EMG caveat**: Stock AD8232 boards pass ~0.5–40 Hz (ECG band), whereas surface EMG needs ~20–450 Hz at `>= 1` kHz sampling. EMG DSP is tested on synthetic signals only; real EMG requires a wider-bandwidth front end (e.g., MyoWare or modified AD8232 filter capacitors).
- **SpO2 caveat**: Default `110 - 25R` ratio-of-ratios curve is uncalibrated textbook math; calibrate against a reference oximeter before trusting values.

## Signal Processing

- **ECG**: 0.5 Hz high-pass, 50/60 Hz notch, 40 Hz low-pass; Pan-Tompkins QRS detector (5–15 Hz band-pass, derivative, squaring, 150 ms integration, adaptive thresholds with post-spike decay, 200 ms refractory, T-wave rejection, missed-beat search-back, 5.6 ms filter group-delay compensation).
- **Two-layer noise rejection**:
  1. Per-1 s raw window flags: flat-line/lead-off, ADC saturation, hardware lead-off (`L,` / `LEAD_OFF`), high-frequency noise, mains interference (Goertzel), low-frequency motion, amplitude excursion.
  2. Per-beat morphology: Pearson correlation (`corr`, ±2 sample lag-tolerant) of each ±0.12 s QRS-centered beat (emitted 0.12 s after R peak) against a running good-beat template. `analyse_log.py --policy hybrid` (default) drops beats if the window is `FLAT`/`SATURATED`/`LEAD_OFF`, if `corr < 0.9` in any other flagged window, or if `corr < 0.8` otherwise. RR intervals and RMSSD use only consecutive kept beats.
- **PPG (MAX30102)**: DC/AC separation, perfusion index, IR-peak heart rate (median of 5 intervals, irregular intervals rejected, stale HR expiry, finger re-attachment reset), finger-off/saturation/low-perfusion/low-red-IR-correlation flags, raw ratio `R`, and SpO2 via `set_calibration(a, b)` / `--cal-a --cal-b` (fit with `python -m biosig_rig.calibrate_spo2 pairs.csv`).
- **EMG**: 20 Hz 4th-order high-pass, notch, low-pass, 100 ms RMS envelope, baseline learned from initial relaxed muscle, ~0.3 s offset hold.

```text
electrode -> AD8232 -> ESP32 ADC (250 Hz) -+-> serial S,t_us,adc -> run.csv -> analyse_log.py -> rig-cli (Rust)
                                           +-> on-device C++ port -> B/Q events (cross-checked against Rust)
finger -> MAX30102 (100 Hz red/IR) ----------> P,t_us,red,ir / E,...
```

## Validation and Limits

Full metrics in [validation/report.md](validation/report.md):

- **Cross-checks**: Rust filters match SciPy (~1e-4 relative RMS error, `f32` vs `f64`). Rust and C++ produce identical beat indices/flags and `corr` within `5e-3`.
- **Synthetic ECG**: 1.000 sensitivity and PPV across 50–140 bpm at 250/360 Hz (+1 ms / 0 ms timing bias after 5.6 ms group-delay compensation). Window flags catch `>= 0.1` mV EMG and `>= 0.2` mV mains noise with 0.6% false flags (detector degrades at ~0.45 mV).
- **Beat gating** (held-out synthetic records):

| Policy | True Beats Kept | PPV |
| --- | --- | --- |
| `none` | 0.909 | 0.957 |
| `window ±1` | 0.687 | 0.999 |
| `hybrid` (default) | 0.809 | 1.000 |
| `hybrid` (tuned) | 0.849 | 0.998 |

- **Ectopic beats & wander**: 100% of synthetic PVC-like beats (vs 0% normal) and 79% of 1.2 mV / 1 Hz baseline-wander beats score `corr < 0.8` with accurate R timing (use `--policy none` for heart rate only, `hybrid` for morphology).
- **Untested on real recordings or hardware**: PhysioNet was unreachable from the build environment, so `fetch_mitdb.py`, real-data `validate.py`, and `tune.py --mitdb-dir` have not run on real MIT-BIH data (run `fetch_mitdb`, `validate --mitdb-dir`, and `tune --mitdb-dir` locally before relying on thresholds). The Arduino sketch is only syntax-checked against mock headers (`esp_timer` sampling, `#LATE` gap markers, and `L,` lead-off lines are unverified on an ESP32), and there is no `esp-hal` Rust firmware.

## Layout

- `core/` — `no_std`, allocation-free Rust DSP: biquad filters, quality monitor, QRS detector + per-beat template score, EMG, SpO2 (27 unit tests).
- `cli/` — `rig-cli` binary running the Rust pipeline on CSV input and emitting JSON lines.
- `cpp/` — header-only C++11 port (`biosig.hpp`), host CLI, and self-test.
- `firmware/` — Arduino-ESP32 sketch (`ECG | EMG | PPG`) using `biosig.hpp`.
- `python/` — synthetic data generator, validation suite, beat-gating and threshold tuning, SpO2 calibration fitter, PhysioNet MIT-BIH fetcher, serial logger, log analyzer, and tests.
- `scripts/sync_header.sh` — copies `cpp/biosig.hpp` into the Arduino sketch folder.
- `Makefile` / `.github/workflows/ci.yml` — `make test` runs all Rust, C++, and Python checks (CI workflow not yet run on GitHub).
- `validation/` — `report.md` and `results.json` from the latest run.
