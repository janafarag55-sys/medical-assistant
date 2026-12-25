"""TOOL 2: check_labs (compare values with ranges) and a small PDF lab-report reader."""
import re
import time

import pandas as pd

import config
from tools.common import log_call

INFLAMMATION = ["WBC", "Neutrophils", "CRP", "Procalcitonin"]


def load_ranges():
    return pd.read_csv(config.RANGES_CSV)


def check_labs(labs, ranges=None):
    """labs: {'WBC': 15.2, ...}. Returns a table with flag = low / normal / high / invalid / no range."""
    start = time.time()
    ranges = (load_ranges() if ranges is None else ranges).set_index("test")
    rows = []
    for test, raw in labs.items():
        value = pd.to_numeric(raw, errors="coerce")
        low = high = None
        unit = ""
        if test in ranges.index:
            low, high, unit = ranges.loc[test, ["low", "high", "unit"]]
        if pd.isna(value) or value < 0:
            flag, value = "invalid", None
        elif low is None or pd.isna(low) or pd.isna(high):
            flag = "no range"
        else:
            flag = "low" if value < low else "high" if value > high else "normal"
        rows.append({"test": test, "value": None if value is None else float(value), "unit": unit,
                     "low": low, "high": high, "flag": flag})
    log_call("check_labs", True, time.time() - start)
    return rows


def read_lab_text(text):
    """Find known tests in text such as 'WBC 15.2 10^3/uL'. Takes the first number after the name."""
    found = {}
    for test in load_ranges()["test"]:
        match = re.search(rf"\b{re.escape(test)}\b\s*[:=]?\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
        if match:
            found[test] = float(match.group(1))
    return found


def read_lab_pdf(file):
    """Works for PDFs that contain real text (not scanned pictures)."""
    from pypdf import PdfReader
    start = time.time()
    text = "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    found = read_lab_text(text)
    log_call("read_lab_pdf", bool(found), time.time() - start)
    return found
