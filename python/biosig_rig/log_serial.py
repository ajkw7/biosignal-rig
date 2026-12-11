"""Capture the ESP32 sketch's serial stream into a CSV.

    python -m biosig_rig.log_serial --port /dev/ttyUSB0 --seconds 120 --out run.csv

Writes only the raw sample lines (S,... or P,...) as `t_us,value[,ir]`; event lines the device
computed (B/Q/O/E) go to <out>.events so the offline analysis can be compared to the on-device one.
"""
from __future__ import annotations

import argparse
import time


def main(argv=None):
    import serial  # pyserial, imported lazily so the rest of the package works without it

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    n = bad = 0
    t_end = time.time() + a.seconds
    with serial.Serial(a.port, a.baud, timeout=1) as s, open(a.out, "w") as f, open(a.out + ".events", "w") as ev:
        s.reset_input_buffer()
        while time.time() < t_end:
            line = s.readline().decode("ascii", "ignore").strip()
            if not line:
                continue
            tag, _, rest = line.partition(",")
            if tag in ("S", "P"):
                try:
                    [float(x) for x in rest.split(",")]
                except ValueError:
                    bad += 1  # truncated line from a serial hiccup
                    continue
                f.write(rest + "\n")
                n += 1
            else:
                ev.write(line + "\n")
    print(f"{n} samples, {bad} corrupt lines dropped -> {a.out}")


if __name__ == "__main__":
    main()
