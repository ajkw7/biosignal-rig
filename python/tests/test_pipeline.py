import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biosig_rig import rustcli, validate  # noqa: E402
from biosig_rig.metrics import beat_scores  # noqa: E402
from biosig_rig.synth import Artefact, synth_ecg  # noqa: E402

_CPP_DIR = Path(__file__).resolve().parents[2] / "cpp"
CPP = _CPP_DIR / ("rig_cli_cpp.exe" if os.name == "nt" else "rig_cli_cpp")
if os.name == "nt" and not CPP.exists() and (_CPP_DIR / "rig_cli_cpp").exists():
    CPP = _CPP_DIR / "rig_cli_cpp"


def test_clean_ecg_all_beats_found():
    rec = synth_ecg(fs=250, hr=75, secs=60, seed=3)
    s = beat_scores(rec.r_idx, rustcli.beats(rustcli.run("ecg", rec.x, fs=250, flat_pp=0.05)), 250)
    assert s["sensitivity"] > 0.99 and s["ppv"] > 0.99
    assert abs(s["timing_err_ms_mean"]) < 15


def test_flat_lead_flagged():
    rec = synth_ecg(fs=250, secs=30, seed=1, artefacts=[Artefact("flat", 10, 6)])
    q = rustcli.quality(rustcli.run("ecg", rec.x, fs=250, flat_pp=0.05))
    flagged = {w["start"] // 250: w["flags"] for w in q}
    assert all(flagged[w] & 1 for w in range(10, 16))
    assert not any(flagged[w] for w in range(4, 9))


def test_filters_match_scipy():
    r = validate.check_filters()
    assert r["rel_rms_err"] < 1e-3


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
def test_cpp_matches_rust(tmp_path):
    rec = synth_ecg(
        fs=250, secs=100, hr=80, seed=7,
        artefacts=[Artefact("emg", 20, 5), Artefact("flat", 40, 5), Artefact("mains", 60, 5), Artefact("motion", 75, 4), Artefact("wander", 85, 5)],
    )
    ev_r, y_r = rustcli.run("ecg", rec.x, dump=True, fs=250, flat_pp=0.05)
    f = tmp_path / "x.csv"
    d = tmp_path / "y.csv"
    np.savetxt(f, rec.x, fmt="%.9g")
    out = subprocess.run([str(CPP), "ecg", "--fs", "250", "--flat-pp", "0.05", "--dump-filtered", str(d), str(f)], capture_output=True, text=True, check=True).stdout
    import json
    ev_c = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert np.array_equal(rustcli.beats(ev_r), rustcli.beats(ev_c)), "beat indices differ"
    cr = [e["corr"] for e in ev_r if e["type"] == "beat"]
    cc = [e["corr"] for e in ev_c if e["type"] == "beat"]
    assert np.max(np.abs(np.array(cr) - np.array(cc))) < 5e-3, "beat corr differs between Rust and C++"
    assert [w["flags"] for w in rustcli.quality(ev_r)] == [w["flags"] for w in rustcli.quality(ev_c)]
    assert np.max(np.abs(np.loadtxt(d) - y_r)) < 1e-3


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
def test_cpp_matches_rust_ecg_360hz(tmp_path):
    rec = synth_ecg(fs=360, secs=60, hr=55, seed=9)
    ev_r = rustcli.run("ecg", rec.x, fs=360, flat_pp=0.05)
    f = tmp_path / "x360.csv"
    np.savetxt(f, rec.x, fmt="%.9g")
    out = subprocess.run([str(CPP), "ecg", "--fs", "360", "--flat-pp", "0.05", str(f)], capture_output=True, text=True, check=True).stdout
    import json
    ev_c = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert np.array_equal(rustcli.beats(ev_r), rustcli.beats(ev_c))
    assert [w["flags"] for w in rustcli.quality(ev_r)] == [w["flags"] for w in rustcli.quality(ev_c)]


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
def test_cpp_matches_rust_on_tall_p_waves(tmp_path):
    """Both ports hold back a weak beat, and drop it when a larger one shows it was a P wave."""
    import json
    fs = 360
    rec = synth_ecg(fs=fs, secs=60, hr=60, seed=9, pvc_rate=0.1)
    x, t = rec.x.copy(), np.arange(len(rec.x)) / fs
    for k, r in enumerate(rec.r_idx):
        if k % 3 == 0:
            x[max(0, r - 60) : r + 60] *= 0.6
        x += 0.28 * np.exp(-((t - r / fs + 0.21) ** 2) / (2 * 0.012**2))
    ev_r = rustcli.run("ecg", x, fs=fs, flat_pp=0.05)
    f = tmp_path / "p.csv"
    np.savetxt(f, x, fmt="%.9g")
    out = subprocess.run([str(CPP), "ecg", "--fs", str(fs), "--flat-pp", "0.05", str(f)], capture_output=True, text=True, check=True).stdout
    ev_c = [json.loads(line) for line in out.splitlines() if line.strip()]
    keys = ("index", "emitted_at", "searchback")
    beats_r, beats_c = ([tuple(e[k] for k in keys) for e in ev if e["type"] == "beat"] for ev in (ev_r, ev_c))
    assert beats_r == beats_c
    assert max(b[1] - b[0] for b in beats_r) > 0.3 * fs, "some beat should have been held back"
    s = beat_scores(rec.r_idx, rustcli.beats(ev_r), fs)
    assert s["sensitivity"] > 0.98 and s["ppv"] > 0.98, s


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
def test_cpp_matches_rust_emg_and_ppg(tmp_path):
    import json
    from biosig_rig.synth import synth_emg, synth_ppg

    x, _ = synth_emg(fs=1000.0, secs=18.0, seed=3)
    ev_r, env_r = rustcli.run("emg", x, dump=True, fs=1000.0, rest=2.0, k=5.0, flat_pp=1e-6)
    f_emg = tmp_path / "emg.csv"
    e_emg = tmp_path / "env.csv"
    np.savetxt(f_emg, x, fmt="%.9g")
    out = subprocess.run(
        [str(CPP), "emg", "--fs", "1000", "--rest", "2.0", "--k", "5.0", "--flat-pp", "1e-6", "--env-out", str(e_emg), str(f_emg)],
        capture_output=True, text=True, check=True,
    ).stdout
    ev_c = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert [e["index"] for e in ev_r if e["type"] == "onset"] == [e["index"] for e in ev_c if e["type"] == "onset"]
    assert [w["flags"] for w in rustcli.quality(ev_r)] == [w["flags"] for w in rustcli.quality(ev_c)]
    env_c = np.loadtxt(e_emg, delimiter=",")
    assert np.max(np.abs(env_c[:, 0] - env_r[:, 0])) < 1e-4

    red_off, ir_off = synth_ppg(fs=100.0, secs=5.0, dc_ir=300.0, seed=1)
    red_on, ir_on = synth_ppg(fs=100.0, secs=15.0, hr=72.0, spo2=96.0, seed=2)
    ppg = np.c_[np.concatenate([red_off, red_on]), np.concatenate([ir_off, ir_on])]
    ev_pr = rustcli.run("ppg", ppg, fs=100.0)
    f_ppg = tmp_path / "ppg.csv"
    np.savetxt(f_ppg, ppg, delimiter=",", fmt="%.9g")
    out_p = subprocess.run([str(CPP), "ppg", "--fs", "100", str(f_ppg)], capture_output=True, text=True, check=True).stdout
    ev_pc = [json.loads(line) for line in out_p.splitlines() if line.strip()]
    assert [e["flags"] for e in ev_pr] == [e["flags"] for e in ev_pc]
    for a, b in zip(ev_pr, ev_pc):
        if a["hr_bpm"] is not None:
            assert abs(a["hr_bpm"] - b["hr_bpm"]) < 0.05
        if a["spo2"] is not None:
            assert abs(a["spo2"] - b["spo2"]) < 0.05
            assert abs(a["ratio_r"] - b["ratio_r"]) < 0.02
        assert abs(a["pi_pct"] - b["pi_pct"]) < 0.02


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
@pytest.mark.parametrize("onsets", ["checked", "confirmed"])
def test_cpp_matches_rust_on_checked_emg_onsets(tmp_path, onsets):
    import json
    from biosig_rig.synth import synth_emg_event
    seen = set()
    for kind in ("burst", "mains", "rail", "flat"):
        for start in (6.1, 6.55, 6.9):
            x = synth_emg_event(kind, start, 1.5) - 2048
            ev_r, env_r = rustcli.run("emg", x, dump=True, fs=1000, flat_pp=4, rail_lo=-2043, rail_hi=2042, onsets=onsets)
            f, env = tmp_path / "x.csv", tmp_path / "env.csv"
            np.savetxt(f, x, fmt="%.9g")
            out = subprocess.run([str(CPP), "emg", "--fs", "1000", "--flat-pp", "4", "--rail-lo", "-2043", "--rail-hi", "2042",
                                  "--onsets", onsets, "--env-out", str(env), str(f)], capture_output=True, text=True, check=True).stdout
            ev_r, ev_c = ([e for e in ev if e["type"] in ("onset", "verdict")] for ev in (ev_r, map(json.loads, out.splitlines())))
            assert ev_r == ev_c, (kind, start)
            assert np.array_equal(env_r[:, 1], np.loadtxt(env, delimiter=",")[:, 1])
            standing, retracted = rustcli.onsets(ev_r)
            assert len(standing) == (kind == "burst") and len(retracted) == (kind == "flat" and onsets == "checked"), (kind, start)
            seen |= {(e["type"], e.get("ok")) for e in ev_r}
    assert ("verdict", True) in seen and (("verdict", False) in seen) == (onsets == "checked")


def test_cli_onsets_option(tmp_path):
    from biosig_rig.synth import synth_emg_event
    x = synth_emg_event("flat", 6.6, 1.5) - 2048
    f = tmp_path / "x.csv"
    np.savetxt(f, x, fmt="%.9g")
    for exe in [rustcli.BIN] + ([CPP] if CPP.exists() else []):
        default, raw = (subprocess.run([str(exe), "emg", "--fs", "1000", *o, str(f)], capture_output=True, text=True, check=True).stdout
                        for o in ([], ["--onsets", "raw"]))
        assert default == raw and '"onset","index"' in raw and "verdict" not in raw and "emitted_at" not in raw
        bad = subprocess.run([str(exe), "emg", "--fs", "1000", "--onsets", "x", str(f)], capture_output=True, text=True)
        assert bad.returncode == 2 and "--onsets" in bad.stderr


def test_wfdb_loader_roundtrip(tmp_path):
    """The real-data path (MIT-BIH style WFDB record + annotations) works end to end on a locally written record."""
    wfdb = pytest.importorskip("wfdb")
    rec = synth_ecg(fs=360, hr=70, secs=60, seed=5)
    wfdb.wrsamp("999", fs=360, units=["mV"], sig_name=["MLII"], p_signal=rec.x[:, None], fmt=["16"], write_dir=str(tmp_path))
    wfdb.wrann("999", "atr", sample=rec.r_idx, symbol=["N"] * len(rec.r_idx), write_dir=str(tmp_path))
    rows = validate.mitdb(str(tmp_path), ["999"])
    assert rows[0]["sensitivity"] > 0.99 and rows[0]["ppv"] > 0.99 and rows[0]["fs"] == 360


def test_flutter_is_left_out_of_the_score_by_its_annotations(tmp_path):
    """MIT-BIH marks no beats between `[` and `]`, so detections there are neither right nor wrong."""
    wfdb = pytest.importorskip("wfdb")
    rec = synth_ecg(fs=360, hr=70, secs=60, seed=5)
    a, b = 20 * 360, 30 * 360  # the QRS complexes in here are annotated as flutter, not as beats
    beats = rec.r_idx[(rec.r_idx < a) | (rec.r_idx > b)]
    for name, marks in (("901", [(a, "["), (b, "]")]), ("902", [])):
        ann = sorted([(int(i), "N") for i in beats] + marks)
        wfdb.wrsamp(name, fs=360, units=["mV"], sig_name=["MLII"], p_signal=rec.x[:, None], fmt=["16"], write_dir=str(tmp_path))
        wfdb.wrann(name, "atr", sample=np.array([i for i, _ in ann]), symbol=[s for _, s in ann], write_dir=str(tmp_path))
    marked, unmarked = validate.mitdb(str(tmp_path), ["901", "902"])
    assert marked["fp"] == 0 and marked["fn"] <= 1 and marked["flutter_excluded_s"] == 10
    assert unmarked["fp"] >= 10 and unmarked["flutter_excluded_s"] == 0
    assert marked["n_truth"] == unmarked["n_truth"]


def test_flutter_segments_and_exclusion_edges():
    assert validate.flutter_segments("N[!!]N[!", [1, 5, 6, 7, 8, 9, 20, 21]) == [(5, 8), (20, np.inf)]
    truth, det = np.array([1000, 2000, 3000]), np.array([1000, 2010, 2100, 2200, 3000])
    # A beat just before the episode still matches the detection just inside it.
    s = beat_scores(truth, det, 100, skip_s=0, exclude=[(2005, 2500)])
    assert (s["tp"], s["fn"], s["fp"]) == (3, 0, 0)
    s = beat_scores(truth, det, 100, skip_s=0)
    assert (s["tp"], s["fn"], s["fp"]) == (3, 0, 2)


def test_analyse_log_reports_timing_gaps_and_hr(tmp_path, capsys):
    """Simulated ESP32 log (ADC counts, microsecond timestamps) with 6 dropped samples."""
    from biosig_rig import analyse_log
    rec = synth_ecg(fs=250, hr=66, secs=60, seed=11, mains_mv=0.02, rail=2.5)
    counts = np.clip(np.round(2048 + rec.x * 400), 0, 4095)
    t = (np.arange(len(counts)) * 4000).astype(np.int64)
    keep = np.ones(len(counts), bool)
    keep[5000:5006] = False
    f = tmp_path / "run.csv"
    np.savetxt(f, np.c_[t[keep], counts[keep]], fmt="%d", delimiter=",")
    analyse_log.main([str(f), "--mode", "ecg", "--fs", "250"])
    out = capsys.readouterr().out
    assert "'gaps': 1" in out and "'missing_samples_est': 6" in out
    hr = float(out.split("median ")[1].split(" bpm")[0])
    assert abs(hr - 66) < 3


def test_rr_not_computed_across_rejected_beats(tmp_path, capsys):
    """A rejected beat must not create a double-length RR interval (it would inflate RMSSD)."""
    from biosig_rig import analyse_log
    rec = synth_ecg(fs=250, hr=70, secs=80, seed=2, mains_mv=0.02, pvc_rate=0.15)
    counts = np.clip(np.round(2048 + rec.x * 400), 0, 4095)
    f = tmp_path / "run.csv"
    np.savetxt(f, np.c_[(np.arange(len(counts)) * 4000), counts], fmt="%d", delimiter=",")
    analyse_log.main([str(f), "--mode", "ecg", "--fs", "250"])
    out = capsys.readouterr().out
    rmssd = float(out.split("RMSSD ")[1].split(" ms")[0])
    assert rmssd < 80, out  # synthetic HRV is ~25-40 ms; double-length RRs would push this far above 100


def test_hybrid_gate_rejects_ectopic_and_keeps_normal():
    from biosig_rig import gating
    rec = synth_ecg(fs=250, hr=72, secs=90, seed=4, pvc_rate=0.1)
    t = gating.make_table(rec.x, rec.r_idx, 250, rec.ectopic_idx, cli_opts=dict(flat_pp=0.05))
    k = gating.keep("hybrid", t)
    assert t.ectopic_det.sum() >= 5
    assert not k[t.ectopic_det].any()
    assert k[~t.ectopic_det].mean() > 0.97


def test_spo2_calibration_fit_recovers_known_curve_and_warns_on_narrow_range():
    from biosig_rig import calibrate_spo2
    rng = np.random.default_rng(0)
    r = rng.uniform(0.3, 0.9, 40)
    ref = 104.0 - 17.0 * r + 0.4 * rng.standard_normal(40)
    res = calibrate_spo2.fit(r, ref)
    assert abs(res["a"] - 104) < 1.0 and abs(res["b"] - 17) < 2.0 and res["loo_rmse"] < 0.7
    narrow = calibrate_spo2.fit(rng.uniform(0.45, 0.55, 20), 98 + 0.3 * rng.standard_normal(20))
    assert any("range is only" in w for w in narrow["warnings"])


def test_calibration_round_trips_through_rust_cli():
    from biosig_rig.synth import synth_ppg
    red, ir = synth_ppg(secs=40, hr=70, spo2=96.0)  # true R = (110 - 96)/25 = 0.56
    ev = rustcli.run("ppg", np.c_[red, ir], fs=100, cal_a=104.0, cal_b=17.0)
    last = [e for e in ev if e["type"] == "estimate"][-1]
    assert abs(last["ratio_r"] - 0.56) < 0.03
    assert abs(last["spo2"] - (104.0 - 17.0 * last["ratio_r"])) < 0.05


def test_firmware_header_is_in_sync_with_cpp_source():
    root = Path(__file__).resolve().parents[2]
    assert (root / "cpp" / "biosig.hpp").read_bytes() == (root / "firmware/arduino/biosig_rig/biosig.hpp").read_bytes(), \
        "run scripts/sync_header.sh"


def test_rmssd_ignores_non_adjacent_pairs_across_dropped_beat(tmp_path, capsys):
    """Dropping a beat in the middle must not difference RR_before against RR_after in RMSSD."""
    from biosig_rig import analyse_log
    rec = synth_ecg(fs=250, hr=60, secs=40, seed=12, noise_mv=0.0, mains_mv=0.0, wander_mv=0.0)
    # Corrupt one beat around 20 s so it gets rejected by corr, leaving constant-HR beats elsewhere
    x = rec.x.copy()
    mid = int(20 * 250)
    x[mid - 40 : mid + 40] += 0.8 * np.sin(2 * np.pi * 22.0 * np.arange(80) / 250.0)
    counts = np.clip(np.round(2048 + x * 400), 0, 4095)
    f = tmp_path / "run.csv"
    np.savetxt(f, np.c_[(np.arange(len(counts)) * 4000), counts], fmt="%d", delimiter=",")
    analyse_log.main([str(f), "--mode", "ecg", "--fs", "250"])
    out = capsys.readouterr().out
    rmssd = float(out.split("RMSSD ")[1].split(" ms")[0])
    assert "38 detected, 37 kept" in out and rmssd < 60, out


def test_timing_report_unwraps_uint32_rollover():
    from biosig_rig import analyse_log
    fs = 250.0
    t = ((np.arange(1000, dtype=np.int64) * 4000 + (1 << 32) - 2_000_000) % (1 << 32))
    tr = analyse_log.timing_report(t, fs)
    assert tr["gaps"] == 0
    assert abs(tr["effective_fs"] - fs) < 0.1
    assert abs(tr["duration_s"] - 999 / fs) < 1e-3


def test_analyse_log_options_and_leadoff_events(tmp_path, capsys):
    from biosig_rig import analyse_log
    from biosig_rig.synth import synth_ppg

    # ECG with --mains 60 and --events L, lead-off
    rec = synth_ecg(fs=250, hr=70, secs=30, seed=5, mains_mv=0.0)
    counts = np.clip(np.round(2048 + rec.x * 400), 0, 4095)
    t = np.arange(len(counts), dtype=np.int64) * 4000
    f = tmp_path / "ecg60.csv"
    np.savetxt(f, np.c_[t, counts], fmt="%d", delimiter=",")
    evf = tmp_path / "ecg60.csv.events"
    evf.write_text(f"L,{t[2500]},1\nL,{t[3250]},0\n")
    analyse_log.main([str(f), "--mode", "ecg", "--fs", "250", "--mains", "60", "--events", str(evf)])
    out = capsys.readouterr().out
    assert "LEAD_OFF" in out

    # The file log_serial.py writes beside the log is found by itself, unless told otherwise.
    args = [str(f), "--mode", "ecg", "--fs", "250", "--mains", "60"]
    analyse_log.main(args)
    assert capsys.readouterr().out == out
    analyse_log.main([*args, "--no-events"])
    assert "LEAD_OFF" not in capsys.readouterr().out
    other = tmp_path / "other.events"
    other.write_text("")
    analyse_log.main([*args, "--events", str(other)])
    assert "LEAD_OFF" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        analyse_log.main([*args, "--events", str(tmp_path / "missing.events")])
    capsys.readouterr()
    evf.unlink()
    analyse_log.main(args)
    assert "LEAD_OFF" not in capsys.readouterr().out

    # PPG with --cal-a / --cal-b
    red, ir = synth_ppg(fs=100.0, secs=20.0, hr=70.0, spo2=96.0)
    tp = np.arange(len(red), dtype=np.int64) * 10000
    fp = tmp_path / "ppg.csv"
    np.savetxt(fp, np.c_[tp, red, ir], fmt="%d", delimiter=",")
    analyse_log.main([str(fp), "--mode", "ppg", "--fs", "100", "--cal-a", "104", "--cal-b", "17"])
    out_p = capsys.readouterr().out
    assert "seconds clean" in out_p


def test_rig_cli_validation_and_ppg_columns(tmp_path):
    from biosig_rig.synth import synth_ppg

    f = tmp_path / "in.csv"
    f.write_text("0\n1\n")
    bad_flag = subprocess.run([str(rustcli.BIN), "ecg", "--bogus", "1", str(f)], capture_output=True, text=True)
    assert bad_flag.returncode != 0 and "unknown option" in bad_flag.stderr

    bad_fs = subprocess.run([str(rustcli.BIN), "ecg", "--fs", "0", str(f)], capture_output=True, text=True)
    assert bad_fs.returncode != 0

    red, ir = synth_ppg(fs=100.0, secs=15.0, hr=72.0, spo2=97.0)
    t = np.arange(len(red)) * 10000
    fp = tmp_path / "t_red_ir.csv"
    np.savetxt(fp, np.c_[t, red, ir], delimiter=",", fmt="%.9g")
    ev = rustcli.run("ppg", np.c_[t, red, ir], fs=100.0, red_col=1, ir_col=2)
    est = [e for e in ev if e["type"] == "estimate"]
    assert est and est[-1]["flags"] == 0 and abs(est[-1]["hr_bpm"] - 72.0) < 2.0


def test_match_beats_scans_past_used_detections():
    from biosig_rig.metrics import match_beats

    pairs, fn, fp = match_beats(np.array([98, 99, 100]), np.array([100, 101, 102]), tol=10)
    assert len(pairs) == 3 and len(fn) == 0 and len(fp) == 0


def test_cli_skips_non_finite_csv_rows(tmp_path):
    import json

    rec = synth_ecg(fs=250, hr=75, secs=15, seed=1)
    f = tmp_path / "nan_inf.csv"
    lines = ["0.0\n"]
    for i, v in enumerate(rec.x):
        if i == 100:
            lines.append("NaN\n")
        elif i == 200:
            lines.append("inf\n")
        lines.append(f"{v:.9g}\n")
    f.write_text("".join(lines))

    for exe in [rustcli.BIN] + ([CPP] if CPP.exists() else []):
        out = subprocess.run([str(exe), "ecg", "--fs", "250", "--flat-pp", "0.05", str(f)], capture_output=True, text=True, check=True).stdout
        events = [json.loads(line) for line in out.splitlines() if line.strip()]
        summary = [e for e in events if e["type"] == "summary"][-1]
        assert summary["hr_bpm"] is not None and abs(summary["hr_bpm"] - 75.0) < 3.0
        assert all(np.isfinite(w["rms"]) and np.isfinite(w["pp"]) for w in rustcli.quality(events))


def _hr_rmssd(out):
    return float(out.split("median ")[1].split(" bpm")[0]), float(out.split("RMSSD ")[1].split(" ms")[0])


def _log(path, t, x):
    np.savetxt(path, np.c_[t, np.clip(np.round(2048 + x * 400), 0, 4095)], fmt="%d", delimiter=",")


def test_rr_comes_from_timestamps_and_skips_gaps(tmp_path, capsys):
    """Losing 40 samples between beats, again and again, must not shorten RR."""
    from biosig_rig import analyse_log
    rec = synth_ecg(fs=250, hr=60, secs=60, seed=12, noise_mv=0.0, mains_mv=0.0, wander_mv=0.0)
    f = tmp_path / "run.csv"
    t = np.arange(len(rec.x), dtype=np.int64) * 4000
    keep = np.ones(len(t), bool)
    for r in rec.r_idx[8::4]:
        keep[r + 110 : r + 150] = False
    # What is left to measure: true intervals with no loss in them, from the third beat on (the detector learns first).
    r = rec.r_idx[2:-1]
    rr = np.diff(r) / 250
    whole = np.array([keep[a:b].all() for a, b in zip(r[:-1], r[1:])])
    hr0 = 60 / np.median(rr[whole])
    rmssd0 = 1000 * np.sqrt(np.mean(np.diff(rr)[whole[1:] & whole[:-1]] ** 2))
    _log(f, t[keep], rec.x[keep])
    analyse_log.main([str(f), "--mode", "ecg", "--fs", "250", "--policy", "none"])
    out = capsys.readouterr().out
    hr, rmssd = _hr_rmssd(out)
    assert abs(hr - hr0) < 0.5 and abs(rmssd - rmssd0) < 5, (hr0, rmssd0, out)
    n_gaps = int(out.split("'gaps': ")[1].split(",")[0])
    beats = int(out.split("beats: ")[1].split(" ")[0])
    assert n_gaps == len(rec.r_idx[8::4])
    assert int(out.split("), ")[1].split(" ")[0]) <= beats - 1 - n_gaps, "intervals with a gap in them are not used"


def test_late_reads_are_jitter_not_gaps():
    """The firmware stamps the actual read: a read 3 ms late leaves a 7 ms interval but loses nothing."""
    from biosig_rig import analyse_log
    t = np.arange(2000, dtype=np.int64) * 4000
    late = t.copy()
    late[500] += 3500
    late[900:903] += [3900, 2500, 600]
    rows, _ = analyse_log.find_gaps(late, 250.0)
    assert len(rows) == 0
    rep = analyse_log.timing_report(late, 250.0)
    assert rep["gaps"] == 0 and rep["missing_samples_est"] == 0 and rep["jitter_sd_us"] > 50
    # The same late reads plus 1 and 6 lost samples, one of them right after a late read.
    keep = np.ones(2000, bool)
    keep[[501]] = False
    keep[1200:1206] = False
    rows, missing = analyse_log.find_gaps(late[keep], 250.0)
    # 500 is late and 501 lost: the long interval is the one before 500, so the gap is put there.
    assert rows.tolist() == [499, 1198] and missing.tolist() == [1, 6]


def test_log_serial_rejects_truncated_lines(tmp_path, monkeypatch):
    from biosig_rig import log_serial
    chunks = [b"S,1000,2048\r\n", b"S,5000\r\n", b"S,9000,\r\n", b"S,13000,20", b"48\r\n", b"S,170S,21000,7\r\n",
              b"S,25000,1,2\r\n", b"P,29000,100\r\n", b"P,33000,100,200\r\n", b"L,33000,1\r\n", b"Q,250,0\r\n", b"#LATE,2\r\n", b"S,37000,20"]
    clock = iter(range(1000))

    class Port:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def reset_input_buffer(self): pass
        def readline(self): return chunks.pop(0) if chunks else b""

    monkeypatch.setitem(sys.modules, "serial", type(sys)("serial"))
    sys.modules["serial"].Serial = Port
    monkeypatch.setattr(log_serial.time, "time", lambda: next(clock))
    out = tmp_path / "run.csv"
    log_serial.main(["--port", "x", "--seconds", "40", "--out", str(out)])
    assert out.read_text().split() == ["1000,2048", "13000,2048", "33000,100,200"]
    assert (tmp_path / "run.csv.events").read_text().split() == ["L,33000,1", "#ROW,3", "Q,250,0", "#LATE,2"]


def test_validate_keeps_the_mitdb_table_when_records_are_not_rerun(tmp_path, monkeypatch):
    import json
    committed = Path(__file__).resolve().parents[2] / "validation" / "results.json"
    old = json.loads(committed.read_text())
    shutil.copy(committed, tmp_path / "results.json")
    for name, key in (("check_filters", "filters"), ("ecg_clean", "ecg_clean"), ("ecg_artefacts", "ecg_artefacts"),
                      ("artefact_sweep", "artefact_sweep"), ("gating_section", "gating"), ("ppg", "ppg"), ("emg", "emg"),
                      ("emg_artefacts", "emg_artefacts")):
        monkeypatch.setattr(validate, name, lambda v=old[key]: v)

    validate.main(["--out", str(tmp_path)])
    assert json.loads((tmp_path / "results.json").read_text())["mitdb"] == old["mitdb"]
    report = (tmp_path / "report.md").read_text()
    assert "Not run" not in report and "| 234 | 2749 |" in report and "Kept from an earlier run" in report

    # Rerunning one record replaces only that record.
    monkeypatch.setattr(validate, "mitdb", lambda d, records: [{**old["mitdb"][0], "record": r, "fp": 7} for r in records])
    validate.main(["--out", str(tmp_path), "--mitdb-dir", "x", "--records", "101"])
    res = json.loads((tmp_path / "results.json").read_text())
    assert [r["record"] for r in res["mitdb"]] == [r["record"] for r in old["mitdb"]]
    assert [r["record"] for r in res["mitdb"] if r["fp"] == 7 and r["record"] == "101"] == ["101"]
    assert "101" not in res["mitdb_not_rerun"] and len(res["mitdb_not_rerun"]) == 43


_HOST = r"""
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include "esp_timer.h"
#define INPUT 0
#define ADC_11db 0
static int64_t now_us = 12345;
static void (*tick)(void*);
int64_t esp_timer_get_time() { return now_us; }
void esp_timer_create(const esp_timer_create_args_t* a, esp_timer_handle_t*) { tick = a->callback; }
static int64_t period = 0, next_tick = 0;
void esp_timer_start_periodic(esp_timer_handle_t, uint64_t p) { period = p; next_tick = now_us + p; }
static void advance(int64_t us) { for (now_us += us; next_tick <= now_us; next_tick += period) tick(nullptr); }
struct {
  void begin(int) {}
  void print(const char* s) { fputs(s, stdout); }
  void print(uint32_t v) { ::printf("%lu", (unsigned long)v); }
  void println(uint32_t v) { ::printf("%lu\n", (unsigned long)v); }
  void println(int v) { ::printf("%d\n", v); }
  void printf(const char* f, ...) { va_list a; va_start(a, f); vprintf(f, a); va_end(a); }
} Serial;
void analogReadResolution(int) {}
void analogSetAttenuation(int) {}
void pinMode(int, int) {}
int digitalRead(int) { return 0; }
static std::vector<int> wave;  // one value per ms
int analogRead(int) { size_t i = now_us / 1000; return wave[i < wave.size() ? i : wave.size() - 1]; }
#include "sketch.ino"
int main(int, char** argv) {
  FILE* f = fopen(argv[1], "r");
  int v, stall_every = atoi(argv[2]);
  while (fscanf(f, "%d", &v) == 1) wave.push_back(v);
  setup();
  for (int64_t n = 1; now_us < (int64_t)wave.size() * 1000; n++) {
    advance(n % 97 == 0 ? 900 : 100);                      // ordinary loop jitter
    if (stall_every && n % stall_every == 0) advance(3 * period);  // the loop was blocked: ticks are missed
    loop();
  }
}
"""


def _run_sketch(tmp_path, mode, wave, stall):
    """Output lines of the sketch, run on the host over `wave` (ADC counts, one per ms)."""
    fw = Path(__file__).resolve().parents[2] / "firmware/arduino/biosig_rig"
    src = (fw / "biosig_rig.ino").read_text()
    assert "#define MODE MODE_ECG" in src
    (tmp_path / "sketch.ino").write_text(src.replace("#define MODE MODE_ECG", f"#define MODE MODE_{mode}"))
    shutil.copy(fw / "biosig.hpp", tmp_path)
    (tmp_path / "esp_timer.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef void* esp_timer_handle_t;\n"
        "struct esp_timer_create_args_t { void (*callback)(void*); const char* name; };\n"
        "int64_t esp_timer_get_time();\nvoid esp_timer_create(const esp_timer_create_args_t*, esp_timer_handle_t*);\n"
        "void esp_timer_start_periodic(esp_timer_handle_t, uint64_t);\n")
    (tmp_path / "host.cpp").write_text(_HOST)
    exe = tmp_path / "host.exe"
    subprocess.run(["g++", "-std=c++11", "-O1", "-Wall", "-o", str(exe), str(tmp_path / "host.cpp")], check=True)
    (tmp_path / "wave.txt").write_text("\n".join(str(int(v)) for v in np.clip(np.round(wave), 0, 4095)))
    return subprocess.run([str(exe), str(tmp_path / "wave.txt"), str(stall)],
                          capture_output=True, text=True, check=True).stdout.splitlines()


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("mode", ["ECG", "EMG"])
def test_firmware_indexes_and_timestamps_agree_with_the_log(tmp_path, capsys, mode):
    """Run the sketch on the host with a fake timer, ADC and serial port, blocking the loop now and then."""
    from biosig_rig import analyse_log
    if mode == "ECG":
        rec = synth_ecg(fs=1000, hr=60, secs=60, seed=12, noise_mv=0.0, mains_mv=0.0, wander_mv=0.0)
        fs, truth = 250, rec.r_idx / 1000
        wave = 2048 + rec.x * 400
    else:
        fs, truth = 1000, np.array([5.0, 9.0, 14.0])
        amp = np.full(18 * fs, 8.0)
        for b in truth:
            amp[int(b * fs) : int((b + 1) * fs)] = 400.0
        wave = 2048 + amp * np.random.default_rng(3).standard_normal(len(amp))
    lines = _run_sketch(tmp_path, mode, wave, 14000 if mode == "ECG" else 5003)

    rows = [ln[2:] for ln in lines if ln.startswith("S,")]
    t = np.array([int(r.split(",")[0]) for r in rows])
    missed = sum(int(ln.split(",")[1]) for ln in lines if ln.startswith("#LATE"))
    gaps, missing = analyse_log.find_gaps(t, fs)
    assert missed > 0 and missing.sum() == missed
    assert len(set(np.diff(t))) > 2, "t_us should show the jitter of the actual reads"

    events = [ln.split(",") for ln in lines if ln.startswith("B," if mode == "ECG" else "O,")]
    at = t[[int(e[1]) for e in events]] / 1e6            # the index is a row of the log
    near = np.abs(at[:, None] - truth[None, :]).min(axis=1)
    assert len(at) >= len(truth) - 3 and near.max() < (0.02 if mode == "ECG" else 0.15), near
    if mode == "ECG":
        idx = np.array([int(e[1]) for e in events])
        rr = np.array([float(e[2]) for e in events])[1:]
        spans = np.diff(np.searchsorted(gaps, idx)) > 0
        assert spans.any() and (rr[spans] == 0).all()
        np.testing.assert_allclose(rr[~spans], np.diff(at)[~spans], atol=0.005)

    log = tmp_path / "run.csv"
    log.write_text("\n".join(rows) + "\n")
    analyse_log.main([str(log), "--mode", mode.lower(), "--fs", str(fs)])
    out = capsys.readouterr().out
    assert f"'missing_samples_est': {missed}" in out
    if mode == "ECG":
        assert abs(float(out.split("median ")[1].split(" bpm")[0]) - 60) < 1.5, out


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_firmware_calibrates_emg_while_the_electrodes_drift(tmp_path):
    n = 14000
    rest, burst = 8.0, 400.0
    amp = np.where(np.arange(n) >= 8500, burst, rest)
    wave = 2048 + amp * np.random.default_rng(3).standard_normal(n) + 100 * np.sin(2 * np.pi * 0.3 * np.arange(n) / 1000)
    lines = _run_sketch(tmp_path, "EMG", wave, 0)
    flags = [int(ln.split(",")[2]) for ln in lines if ln.startswith("Q,")]
    assert set(flags[:8]) == {16}, flags      # every resting window drifts, and nothing else is wrong
    onsets = [int(ln.split(",")[1]) for ln in lines if ln.startswith("O,")]
    assert len(onsets) == 1 and 8500 <= onsets[0] < 8560, onsets


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("drift, mains_to, bursts, want", [
    (100, 0, [(8300, 200)], [8300]),
    (300, 0, [(8300, 200)], [8300]),                    # too weak to clear its window's drift flag
    (300, 0, [(8950, 200)], [8950]),                    # across a window boundary
    (600, 0, [], []),                                   # clean drift
    (0, 8000, [(8300, 100), (8700, 100)], [8300, 8700]),  # mains in the window before
    (0, 9000, [(8400, 150)], []),                       # mains in the same window
])
def test_firmware_judges_emg_onsets_by_their_own_window(tmp_path, drift, mains_to, bursts, want):
    n = 14000
    i = np.arange(n)
    amp = np.full(n, 8.0)
    for b, length in bursts:
        amp[b : b + length] = 400.0
    wave = 2048 + amp * np.random.default_rng(3).standard_normal(n) + drift * np.sin(2 * np.pi * 0.3 * i / 1000)
    wave += 300 * np.sin(2 * np.pi * 50 * i / 1000) * ((i >= 7000) & (i < mains_to))
    lines = _run_sketch(tmp_path, "EMG", wave, 0)
    onsets = np.array([int(ln.split(",")[1]) for ln in lines if ln.startswith("O,")])
    assert len(onsets) == len(want), onsets
    assert all(0 <= o - w < 60 for o, w in zip(onsets, want)), onsets


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("kind, start, sent, stands", [
    ("burst", 6.1, True, True), ("burst", 6.9, True, True),
    ("mains", 6.1, False, False), ("mains", 6.7, False, False), ("mains", 6.95, False, False),
    ("rail", 6.1, False, False), ("rail", 6.95, False, False),
    ("flat", 6.1, True, False), ("flat", 6.7, True, False), ("flat", 6.95, True, False),
])
def test_firmware_takes_back_onsets_that_were_artefacts(tmp_path, capsys, kind, start, sent, stands):
    """The window before is good, and one that starts late does not even flag its own window."""
    from biosig_rig import analyse_log
    from biosig_rig.synth import synth_emg_event
    lines = _run_sketch(tmp_path, "EMG", synth_emg_event(kind, start, 1.5), 0)
    events = [(i, ln.split(",")) for i, ln in enumerate(lines) if ln[0] in "OV"]
    assert [e[0] for _, e in events] == (["O", "V"] if sent else []), events
    if sent:
        (o, onset), (v, verdict) = events
        at = int(onset[1])
        assert 0 <= at - start * 1000 < 60 and verdict[1:] == [str(at), str(int(stands))]
        rows = [i for i, ln in enumerate(lines) if ln.startswith("S,")]
        assert rows[at] < o < rows[at + 1] and rows[at + 360] < v < rows[at + 361]

    # Logged and analysed on the host, which finds the same.
    log = tmp_path / "run.csv"
    log.write_text("\n".join(ln[2:] for ln in lines if ln.startswith("S,")) + "\n")
    (tmp_path / "run.csv.events").write_text("\n".join(ln for ln in lines if not ln.startswith("S,")) + "\n")
    analyse_log.main([str(log), "--mode", "emg", "--fs", "1000"])
    out = capsys.readouterr().out.splitlines()
    found = {k: v for k, _, v in (ln.partition(" at s: ") for ln in out) if v}
    listed = f"[{round(at / 1000, 2)}]" if sent else "[]"
    want = {"onsets": listed if stands else "[]", "on-device onsets": listed if stands else "[]"}
    if sent and not stands:
        want |= {"retracted as artefacts,": listed, "retracted on the device,": listed}
    assert found == want


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_firmware_can_hold_onsets_until_they_are_confirmed(tmp_path, monkeypatch):
    from biosig_rig.synth import synth_emg_event
    read = Path.read_text

    def patched(self, *a, **k):
        s = read(self, *a, **k)
        if self.name == "biosig_rig.ino":
            assert "#define EMG_CONFIRMED_ONSETS_ONLY 0" in s
            s = s.replace("#define EMG_CONFIRMED_ONSETS_ONLY 0", "#define EMG_CONFIRMED_ONSETS_ONLY 1")
        return s

    monkeypatch.setattr(Path, "read_text", patched)
    for kind in ("burst", "flat"):
        lines = _run_sketch(tmp_path, "EMG", synth_emg_event(kind, 6.7, 1.5), 0)
        events = [ln.split(",") for ln in lines if ln[0] in "OV"]
        if kind == "flat":
            assert events == []
        else:
            assert [e[0] for e in events] == ["O", "V"] and events[0][1] == events[1][1] and events[1][2] == "1"
            rows = [i for i, ln in enumerate(lines) if ln.startswith("S,")]
            assert lines.index(f"O,{events[0][1]}") > rows[int(events[0][1]) + 360]


def test_device_onsets_reads_logs_with_and_without_verdicts():
    from biosig_rig import analyse_log
    assert analyse_log.device_onsets("#MODE EMG fs=1000\nQ,0,0\nO,5000\nO,9000\n") == ([], [], [5000, 9000])
    text = "O,5000\nV,5000,1\nO,7000\nO,6800\nV,6800,0\nV,7000,1\nV,8000,0\nO,90\x0000\nV,12\nO,9900\nL,1,1\n"
    assert analyse_log.device_onsets(text) == ([5000, 7000], [6800, 8000], [9900])


def test_on_device_onsets_are_placed_in_a_log_that_starts_late(tmp_path, capsys):
    """Logging starts 8.3 s after the board did and loses 5 lines later on."""
    from biosig_rig import analyse_log
    fs, late, bursts = 1000, 8300, (2.0, 12.0)
    amp = np.full(20 * fs, 8.0)
    for b in bursts:
        amp[int(b * fs) : int((b + 1) * fs)] = 400.0
    x = np.round(2048 + amp * np.random.default_rng(3).standard_normal(len(amp)))
    lost = range(7000, 7005)
    rows, marked, plain = [], [], []
    for i, v in enumerate(x):
        if i not in lost:
            rows.append(f"{(late + i) * 1000 + 300000},{int(v)}")
        sent = late + i + 1
        if sent % fs == 0:
            marked.append(f"#ROW,{len(rows)}")
            for ev in (marked, plain):
                ev.append(f"Q,{sent - fs},0")
        if i in (2050, 12050):
            for ev in (marked, plain):
                ev.append(f"O,{sent - 1}")
    log = tmp_path / "run.csv"
    log.write_text("\n".join(rows) + "\n")
    events = tmp_path / "run.csv.events"

    events.write_text("\n".join(marked) + "\n")
    analyse_log.main([str(log), "--mode", "emg", "--fs", "1000"])
    out = capsys.readouterr().out
    assert "on-device onsets at s: [2.05, 12.05]" in out and "NOTE" not in out, out

    # A log from before the #ROW lines cannot place them, and says so.
    events.write_text("\n".join(plain) + "\n")
    analyse_log.main([str(log), "--mode", "emg", "--fs", "1000"])
    out = capsys.readouterr().out
    assert "NOTE: logging began after" in out and "on-device onsets at s: [10.35, 20.35]" in out, out


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
@pytest.mark.parametrize("start, stop", [(0.0, 0.5), (1.0, 1.3), (5.0, 5.3)])
def test_early_artefact_does_not_silence_the_beat_detector(tmp_path, start, stop):
    import json
    fs = 250.0
    rec = synth_ecg(fs=fs, hr=70, secs=60, seed=4, noise_mv=0.02)
    x = rec.x * 300
    x[int(start * fs) : int(stop * fs)] = 2047
    f = tmp_path / "x.csv"
    np.savetxt(f, x, fmt="%.9g")
    found = rustcli.beats(rustcli.run("ecg", x, fs=fs, mains=50.0, flat_pp=6))
    out = subprocess.run([str(CPP), "ecg", "--fs", "250", "--mains", "50", "--flat-pp", "6", str(f)],
                         capture_output=True, text=True, check=True).stdout
    cpp = [e["index"] for e in map(json.loads, out.splitlines()) if e["type"] == "beat"]
    assert list(found) == cpp
    late = rec.r_idx[rec.r_idx > 12 * fs]
    assert beat_scores(late, found[found > 12 * fs - 20], fs)["sensitivity"] > 0.98


@pytest.mark.skipif(not CPP.exists(), reason="build cpp/rig_cli_cpp first")
def test_reattached_finger_shows_only_the_new_heart_rate(tmp_path):
    import json
    from biosig_rig.synth import synth_ppg
    for secs in (20.0, 21.0, 22.0, 23.0):
        parts = [synth_ppg(fs=100.0, secs=secs, hr=75.0, spo2=96.0, seed=1), synth_ppg(fs=100.0, secs=6.0, dc_ir=300.0, seed=2),
                 synth_ppg(fs=100.0, secs=15.0, hr=60.0, spo2=96.0, seed=3)]
        ppg = np.c_[np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])]
        f = tmp_path / "ppg.csv"
        np.savetxt(f, ppg, delimiter=",", fmt="%.9g")
        out = subprocess.run([str(CPP), "ppg", "--fs", "100", str(f)], capture_output=True, text=True, check=True).stdout
        for ev in (rustcli.run("ppg", ppg, fs=100.0), [json.loads(ln) for ln in out.splitlines() if ln.strip()]):
            hr = [e["hr_bpm"] for e in ev if e["type"] == "estimate"][int(secs) + 6 :]
            hr = [h for h in hr if h is not None]
            assert hr and all(abs(h - 60) < 6 for h in hr), (secs, hr)


def test_analyse_log_still_lists_onsets_when_every_window_is_flagged(tmp_path, capsys):
    """Without one good window there is no resting level to check against; the onsets are listed as before, with a warning."""
    from biosig_rig import analyse_log
    from biosig_rig.synth import synth_emg_event
    x = synth_emg_event("burst", 6.2, 0.5) + 60 * np.sin(2 * np.pi * 50 * np.arange(12000) / 1000)
    f = tmp_path / "hum.csv"
    np.savetxt(f, np.c_[np.arange(len(x)) * 1000, np.round(x)], fmt="%d", delimiter=",")
    analyse_log.main([str(f), "--mode", "emg", "--fs", "1000"])
    out = capsys.readouterr().out
    assert "WARNING: no window" in out and "onsets at s: [6.2" in out, out
