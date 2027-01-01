"""
Paths, CSV format and run log shared by every script.

CSV files use ';' between columns and ',' as decimal mark, for Excel with
European regional settings. Undefined values are written as #N/A.
"""
from __future__ import annotations

import csv
import hashlib
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
EXCEL = ROOT / "excel"
DATA = ROOT / "data"

SEP = ";"
DECIMAL = ","
ENCODING = "utf-8-sig"
NA = "#N/A"


def fmt(v):
    """One cell as text."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not math.isfinite(v):
            return NA
        return repr(v).replace(".", DECIMAL)
    return str(v)


def parse(s):
    """Inverse of fmt: number if it reads as one, None for #N/A or empty, text otherwise."""
    if s == "" or s == NA:
        return None
    try:
        return float(s.replace(DECIMAL, "."))
    except ValueError:
        return s


def write_csv(name, header, rows):
    """Write results/<name>; rows are sequences in header order or dicts."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    with open(path, "w", newline="", encoding=ENCODING) as f:
        w = csv.writer(f, delimiter=SEP)
        w.writerow(header)
        for r in rows:
            if isinstance(r, dict):
                r = [r.get(h) for h in header]
            w.writerow([fmt(v) for v in r])
    return path


def read_csv(name, folder=None):
    """Rows of results/<name> as dicts, numbers parsed."""
    path = (folder or RESULTS) / name
    with open(path, newline="", encoding=ENCODING) as f:
        rd = csv.reader(f, delimiter=SEP)
        head = next(rd)
        return [dict(zip(head, (parse(x) for x in row))) for row in rd]


def inputs_hash():
    """Fingerprint of core/inputs.py, written to the log with every run."""
    return hashlib.sha256((ROOT / "core" / "inputs.py").read_bytes()).hexdigest()[:12]


class Run:
    """Times a script and appends one line to results/_log.csv when it ends."""

    def __init__(self, script):
        self.script = Path(script).name
        self.t0 = time.time()

    def done(self, control=""):
        RESULTS.mkdir(exist_ok=True)
        log = RESULTS / "_log.csv"
        new = not log.exists()
        with open(log, "a", newline="", encoding=ENCODING) as f:
            w = csv.writer(f, delimiter=SEP)
            if new:
                w.writerow(["script", "finished", "seconds", "inputs_hash", "control"])
            w.writerow([self.script, datetime.now().strftime("%Y-%m-%d %H:%M"),
                        fmt(round(time.time() - self.t0, 1)), inputs_hash(), control])
        print(f"{self.script} done in {time.time() - self.t0:.0f} s. {control}")
