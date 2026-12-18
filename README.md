# DIY Biosignal Rig

ESP32 ECG, PPG, and EMG logger with DSP filtering, noise rejection, and validation tools. **Not a medical device** — for learning and signal-quality testing only.

```sh
make test
```

Flash `firmware/arduino/biosig_rig/biosig_rig.ino` via Arduino IDE (ESP32 core + `SparkFun MAX3010x`, set `MODE`), then log and analyse:

```sh
python -m biosig_rig.log_serial --port /dev/ttyUSB0 --seconds 120 --out run.csv
python -m biosig_rig.analyse_log run.csv --mode ecg --fs 250
```

## Caveats

- **Safety:** power only from a USB power bank, and keep any connected laptop on battery or behind a USB isolator while electrodes touch a person.
- **EMG:** stock AD8232 boards pass ~0.5–40 Hz (ECG band), not 20–450 Hz; EMG DSP is tested on synthetic signals only.
- **SpO2:** the default `110 - 25R` curve is uncalibrated; fit against a reference oximeter with `biosig_rig.calibrate_spo2`.
- **Validation:** untested on real MIT-BIH recordings or physical ESP32 hardware (Arduino sketch is only syntax-checked against mock headers). See [validation/report.md](validation/report.md) for synthetic results.

## Layout

`core/` (`no_std` Rust DSP), `cli/` (`rig-cli`), `cpp/` (C++11 port `biosig.hpp`), `firmware/` (Arduino sketch), `python/` (data gen, validation, serial logger, tests), `validation/` (latest report).
