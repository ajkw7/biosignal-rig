# DIY Biosignal Rig

ESP32 ECG, PPG, and EMG logger with DSP filtering, noise rejection, and validation tools. **Not a medical device** — for learning and signal-quality testing only.

## Safety

Power only from a USB power bank, and keep any connected laptop on battery or behind a USB isolator while electrodes touch a person.

## Quick start

Flash `firmware/arduino/biosig_rig/biosig_rig.ino` via Arduino IDE (ESP32 core + `SparkFun MAX3010x`, set `MODE`, and `MAINS_HZ` to 60 where the mains is 60 Hz), then log and analyse:

```sh
cd python
uv run python -m biosig_rig.log_serial --port /dev/ttyUSB0 --seconds 120 --out run.csv
uv run python -m biosig_rig.analyse_log run.csv --mode ecg --fs 250   # add --mains 60 for 60 Hz mains
```

`analyse_log` flags the lead-off periods that `log_serial` saved in `run.csv.events`. Use `--events FILE` for another file or `--no-events` to ignore it.

## EMG onsets

In EMG mode, keep the muscle relaxed for the first 3 s while the sketch learns the resting level, or 5 s if the signal drifts (`Q` lines with flag 16). Drift alone delays it no further; windows with any other flag still do. Drift does not hide a contraction (`O` line). After a window with any other flag, an onset is checked against the flags of its own window, so its line comes up to 1 s late, with the right sample index.

An onset line is provisional. A `V,<index>,<1|0>` line, normally 0.36 s later, confirms it or takes it back because it was an artefact (hum, a rail or a flat line). An onset that already looks like hum or a rail is only sent if it passes. Set `EMG_CONFIRMED_ONSETS_ONLY` to 1 to get no onset before it is confirmed. `analyse_log` applies the same check, and lists what the device sent and took back. Bumps that touch no rail, such as an electrode pop, still count as onsets.

## Validation

Beat detection on 44 MIT-BIH records (100,569 beats): sensitivity 0.998, PPV 0.996. Record 108 has the most false positives (PPV 0.898); see `validation/report.md`. Ventricular flutter (only in record 207) is left out of the score, as in AAMI EC57. Not yet tried on a physical ESP32, on EMG hardware, or against a reference oximeter.

## Layout

- `core/` — `no_std` Rust DSP
- `cli/` — `rig-cli`
- `cpp/` — C++11 port `biosig.hpp`
- `firmware/` — Arduino sketch
- `python/` — data gen, validation, serial logger, tests
- `validation/` — latest report

## Testing

```sh
make test
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
