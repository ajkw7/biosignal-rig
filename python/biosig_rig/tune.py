"""Tune the artefact thresholds and gating policy on a TRAIN set, report on a held-out TEST set.

    python -m biosig_rig.tune                         # synthetic random-artefact records
    python -m biosig_rig.tune --mitdb-dir mitdb       # real MIT-BIH records (even-numbered = train, odd = test)

Real recordings carry no artefact labels, so on MIT-BIH the objective rewards keeping beats that match
the cardiologist annotations and penalises keeping detections that do not (lam x). That tunes the
rig to *agree with annotations*, which is what you want from a QC gate; it does not prove the flags
identify "artefact" in a clinical sense.

Searched: hf_max, mains_max (window flags), then corr threshold c and the stricter c_strict used
when a window is flagged (gating.grid_best).
"""
from __future__ import annotations

import argparse
import itertools
import json

from . import gating


def run_synthetic(train=range(100, 110), test=range(0, 10), lam=5.0):
    results = []
    train_base = gating.tables_for(train)
    base = gating.tables_for(test)
    for hf, mains in itertools.product(gating.HF_GRID, gating.MAINS_GRID):
        tr = [gating.with_thresholds(t, hf, mains) for t in train_base]
        s, p = gating.grid_best(tr, lam)
        results.append({"hf_max": hf, "mains_max": mains, **p, "train_J": s["J"]})
    best = max(results, key=lambda r: r["train_J"])
    te = [gating.with_thresholds(t, best["hf_max"], best["mains_max"]) for t in base]
    return {
        "chosen": best,
        "chosen_at_grid_edge": gating.at_edge(best),
        "test_tuned": gating.score(te, "hybrid", lam=lam, c=best["c"], c_strict=best["c_strict"]),
        "test_default_window_pm1": gating.score(base, "window_pm1", lam=lam),
        "test_default_hybrid": gating.score(base, "hybrid", lam=lam),
        "test_ungated": gating.score(base, "none", lam=lam),
    }


def run_mitdb(path, records, lam=5.0):
    from .validate import load_wfdb_record
    from .gating import make_table
    tabs = {}
    for r in records:
        x, truth, fs = load_wfdb_record(path, r)
        tabs[r] = (x, truth, fs)
    train = [r for r in records if int(r) % 2 == 0]
    test = [r for r in records if int(r) % 2 == 1]
    train_base = [make_table(*tabs[r][:2], tabs[r][2], cli_opts={"flat_pp": 0.05}) for r in train]
    base = [make_table(*tabs[r][:2], tabs[r][2], cli_opts={"flat_pp": 0.05}) for r in test]
    results = []
    for hf, mains in itertools.product(gating.HF_GRID, gating.MAINS_GRID):
        tr = [gating.with_thresholds(t, hf, mains) for t in train_base]
        s, p = gating.grid_best(tr, lam)
        results.append({"hf_max": hf, "mains_max": mains, **p, "train_J": s["J"]})
    best = max(results, key=lambda r: r["train_J"])
    te = [gating.with_thresholds(t, best["hf_max"], best["mains_max"]) for t in base]
    return {"train_records": train, "test_records": test, "chosen": best, "chosen_at_grid_edge": gating.at_edge(best),
            "test_tuned": gating.score(te, "hybrid", lam=lam, c=best["c"], c_strict=best["c_strict"]),
            "test_default_window_pm1": gating.score(base, "window_pm1", lam=lam),
            "test_ungated": gating.score(base, "none", lam=lam)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mitdb-dir")
    ap.add_argument("--records", nargs="*", default=["100", "101", "103", "105", "106", "108", "109", "111", "112", "113", "114", "115"])
    ap.add_argument("--lam", type=float, default=5.0)
    a = ap.parse_args(argv)
    res = run_mitdb(a.mitdb_dir, a.records, a.lam) if a.mitdb_dir else run_synthetic(lam=a.lam)
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
