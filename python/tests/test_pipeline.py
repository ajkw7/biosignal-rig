import os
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


def test_wfdb_loader_roundtrip(tmp_path):
    """The real-data path (MIT-BIH style WFDB record + annotations) works end to end on a locally written record."""
    wfdb = pytest.importorskip("wfdb")
    rec = synth_ecg(fs=360, hr=70, secs=60, seed=5)
    wfdb.wrsamp("999", fs=360, units=["mV"], sig_name=["MLII"], p_signal=rec.x[:, None], fmt=["16"], write_dir=str(tmp_path))
    wfdb.wrann("999", "atr", sample=rec.r_idx, symbol=["N"] * len(rec.r_idx), write_dir=str(tmp_path))
    rows = validate.mitdb(str(tmp_path), ["999"])
    assert rows[0]["sensitivity"] > 0.99 and rows[0]["ppv"] > 0.99 and rows[0]["fs"] == 360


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
