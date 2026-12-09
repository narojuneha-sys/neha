"""
Real gaze coordinates of children with diagnosed amblyopia.

Source: "Eye-tracking records of patients with visual disorders", Zenodo
record 17046553 (CC-BY 4.0), fetched by ml/download_data.py into
data/amblyopia_gaze/. Five patients did a visual search task wearing a Pupil
Core eye tracker; A<n>_Socks.csv holds both eyes' gaze direction in degrees
and clinical_data_A.xlsx the diagnosis, amblyopic eye and visual acuity.

These recordings are summarised on the Evaluation page but are NOT used to
train the CNN-LSTM: there are only five patients with 6-23 s each, all with
the same amblyopic eye, there is no stimulus position to measure tracking
error against, and there are no healthy controls recorded on the same task.
"""
import os
import re
import zipfile
from functools import lru_cache

import numpy as np

from .strabismus import DATA_DIR

GAZE_DIR = os.path.join(DATA_DIR, "amblyopia_gaze")
_EYES = {"RE": "right", "LE": "left"}


def _clinical():
    """Rows of clinical_data_A.xlsx as dicts (no spreadsheet library needed)."""
    z = zipfile.ZipFile(os.path.join(GAZE_DIR, "clinical_data_A.xlsx"))
    strings = [re.sub(r"<[^>]+>", "", s) for s in
               re.findall(r"<si>(.*?)</si>", z.read("xl/sharedStrings.xml").decode("utf8"), flags=re.S)]
    rows = []
    for row in re.findall(r"<row[^>]*>(.*?)</row>", z.read("xl/worksheets/sheet1.xml").decode("utf8"), flags=re.S):
        cells = {}
        for col, attrs, inner in re.findall(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', row, flags=re.S):
            v = re.search(r"<v>(.*?)</v>", inner or "")
            if v:
                cells[col] = strings[int(v.group(1))] if 't="s"' in attrs else v.group(1)
        rows.append(cells)
    header = rows[0]
    return [{header[c]: v for c, v in r.items() if c in header} for r in rows[1:] if r.get("A")]


def _median_speed(t, x, y):
    """Median sample-to-sample gaze speed in deg/s, ignoring missing samples."""
    dt = np.diff(t)
    ok = (dt > 0) & np.isfinite(np.diff(x)) & np.isfinite(np.diff(y))
    return float(np.median(np.hypot(np.diff(x), np.diff(y))[ok] / dt[ok])) if ok.any() else None


@lru_cache(maxsize=1)
def summary():
    """Per-patient description of the real recordings, or None if not downloaded."""
    if not os.path.exists(os.path.join(GAZE_DIR, "clinical_data_A.xlsx")):
        return None
    out = []
    for c in _clinical():
        path = os.path.join(GAZE_DIR, f"{c['ID']}_Socks.csv")
        if not os.path.exists(path):
            continue
        tr, rx, ry, tl, lx, ly = np.genfromtxt(path, delimiter=",", skip_header=1).T
        speed = {"right": _median_speed(tr, rx, ry), "left": _median_speed(tl, lx, ly)}
        amb = _EYES[c["Amblyopic_eye"]]
        fellow = "left" if amb == "right" else "right"
        out.append({
            "id": c["ID"], "age": int(float(c["Age"])), "gender": c["Gender"],
            "type": c["Amblyopia_type"], "amblyopic_eye": amb, "treatment": c["Treatment_period"],
            "acuity_amblyopic": float(c[f"AV_{c['Amblyopic_eye']}_decimal"]),
            "acuity_fellow": float(c["AV_LE_decimal" if amb == "right" else "AV_RE_decimal"]),
            "samples": int(len(tr)), "duration_s": round(float(tr[-1] - tr[0]), 1),
            "valid": float(np.isfinite(rx + ry + lx + ly).mean()),
            "speed_amblyopic": speed[amb], "speed_fellow": speed[fellow],
        })
    return out
