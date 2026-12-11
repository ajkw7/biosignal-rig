"""Fit SpO2 = a - b*R from paired readings against a reference pulse oximeter.

    python -m biosig_rig.calibrate_spo2 pairs.csv          # columns: ratio_r, reference_spo2

How to collect the pairs: log the rig (`E` lines / `ratio_r` from rig-cli ppg) on the same finger as a
reference oximeter for several minutes, at rest, then average each ~30 s block and note the reference
reading. Use several finger positions and people if you can. You cannot ethically induce low SpO2, so
real calibration data almost always covers only ~94-100 %, and the fit is NOT trustworthy below that.
The script says so when it sees a narrow range.

Feed the result back with:  rig-cli ppg --cal-a A --cal-b B ...   or   PulseOx::set_calibration(A, B).
"""
from __future__ import annotations

import argparse

import numpy as np


def fit(r: np.ndarray, spo2: np.ndarray) -> dict:
    r, spo2 = np.asarray(r, float), np.asarray(spo2, float)
    if len(r) < 5:
        raise ValueError("need at least 5 pairs")
    A = np.c_[np.ones_like(r), -r]
    (a, b), *_ = np.linalg.lstsq(A, spo2, rcond=None)
    pred = a - b * r
    rmse = float(np.sqrt(np.mean((pred - spo2) ** 2)))
    # leave-one-out RMSE: an honest estimate of error on a new reading
    loo = []
    for i in range(len(r)):
        m = np.arange(len(r)) != i
        (ai, bi), *_ = np.linalg.lstsq(A[m], spo2[m], rcond=None)
        loo.append(ai - bi * r[i] - spo2[i])
    warn = []
    if spo2.max() - spo2.min() < 6:
        warn.append(f"reference range is only {spo2.min():.0f}-{spo2.max():.0f} %: the fit says nothing about hypoxia")
    if r.max() - r.min() < 0.15:
        warn.append("ratio R barely varies: slope b is poorly determined")
    if b <= 0:
        warn.append("fitted slope is not positive: SpO2 should fall as R rises, so check the data")
    return {"a": float(a), "b": float(b), "n": int(len(r)), "rmse": rmse,
            "loo_rmse": float(np.sqrt(np.mean(np.square(loo)))), "warnings": warn}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    a = ap.parse_args(argv)
    d = np.loadtxt(a.pairs, delimiter=",", comments="#", ndmin=2)
    res = fit(d[:, 0], d[:, 1])
    print(f"SpO2 = {res['a']:.2f} - {res['b']:.2f} * R   (n={res['n']}, RMSE {res['rmse']:.2f}, leave-one-out RMSE {res['loo_rmse']:.2f} %-points)")
    for w in res["warnings"]:
        print("WARNING:", w)
    print(f"rig-cli ppg --cal-a {res['a']:.3f} --cal-b {res['b']:.3f} ...")
    return res


if __name__ == "__main__":
    main()
