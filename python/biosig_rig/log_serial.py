"""Capture the ESP32 sketch's serial stream into a CSV.

    python -m biosig_rig.log_serial --port /dev/ttyUSB0 --seconds 120 --out run.csv

Writes only the raw sample lines (S,... or P,...) as `t_us,value[,ir]`; event lines the device
computed (B/Q/O/V/L/E) go to <out>.events so the offline analysis can be compared to the on-device one.
Their sample indexes count from when the board started, not from the first logged row, so every Q line, which the
sketch sends right after the last sample of its window, follows a `#ROW,<rows logged so far>` line.
"""
from __future__ import annotations

import argparse
import time


FIELDS = {"S": 2, "P": 3}  # t_us,adc and t_us,red,ir


def sample_fields(line: str) -> str | None:
    """The `t_us,value[,ir]` part of a sample line, or None if the line is truncated or corrupt."""
    tag, _, rest = line.partition(",")
    parts = rest.split(",")
    return rest if len(parts) == FIELDS[tag] and all(p.isascii() and p.isdigit() for p in parts) else None


def main(argv=None):
    import serial  # pyserial, imported lazily so the rest of the package works without it

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    n = bad = 0
    raw = b""
    t_end = time.time() + a.seconds
    with serial.Serial(a.port, a.baud, timeout=1) as s, open(a.out, "w") as f, open(a.out + ".events", "w") as ev:
        s.reset_input_buffer()
        while time.time() < t_end:
            raw += s.readline()
            if not raw.endswith(b"\n"):  # the read timed out inside a line: wait for the rest
                continue
            line, raw = raw.decode("ascii", "replace").strip(), b""
            if not line:
                continue
            if line.partition(",")[0] in FIELDS:
                rest = sample_fields(line)
                if rest is None:
                    bad += 1  # truncated line from a serial hiccup
                    continue
                f.write(rest + "\n")
                n += 1
            else:
                if line.startswith("Q,"):
                    ev.write(f"#ROW,{n}\n")
                ev.write(line + "\n")
    print(f"{n} samples, {bad} corrupt lines dropped -> {a.out}")


if __name__ == "__main__":
    main()
