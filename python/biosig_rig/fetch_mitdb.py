"""Download a handful of MIT-BIH Arrhythmia Database records for the real-data validation.

    python -m biosig_rig.fetch_mitdb --out mitdb
    python -m biosig_rig.validate --mitdb-dir mitdb --out ../validation
    python -m biosig_rig.tune --mitdb-dir mitdb

Needs internet access to physionet.org (it was NOT reachable from the sandbox this project was built in,
so this script and the real-data numbers have never been run there). The default list skips the four
paced-rhythm records (102, 104, 107, 217), as AAMI EC57 does.
"""
from __future__ import annotations

import argparse

DEFAULT = ["100", "101", "103", "105", "106", "108", "109", "111", "112", "113", "114", "115"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mitdb")
    ap.add_argument("--records", nargs="*", default=DEFAULT)
    a = ap.parse_args(argv)
    import wfdb
    wfdb.dl_database("mitdb", a.out, records=a.records)
    print(f"downloaded {len(a.records)} records to {a.out}")


if __name__ == "__main__":
    main()
