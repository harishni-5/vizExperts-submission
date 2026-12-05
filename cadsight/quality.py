"""Capture-quality gate.

Field research: installers return to site just to re-shoot photos that were
rejected later. So we judge the photo *before* judging the parts, and say
exactly what to fix while the technician is still standing there.
"""
from __future__ import annotations

import cv2
import numpy as np


def assess(real: np.ndarray, abox, silhouette: float | None, parts_px: list[int], min_px: int):
    x, y, w, h = abox
    roi = real[y:y + h, x:x + w]
    small = cv2.resize(roi, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    over = float((g >= 250).mean())
    under = float((g <= 8).mean())
    mean = float(g.mean())
    checks = []

    def add(key, label, ok, value, advice, weight):
        checks.append({"key": key, "label": label, "status": ok, "value": value, "advice": advice, "weight": weight})

    s_ok = "pass" if sharp > 60 else ("warn" if sharp > 25 else "fail")
    add("sharpness", "Focus / motion blur", s_ok, round(sharp, 1),
        "Hold steady or tap to focus on the assembly." if s_ok != "pass" else "Sharp enough to read fastener edges.", 25)
    e_ok = "pass" if over < 0.02 and under < 0.05 and 50 < mean < 215 else ("warn" if over < 0.06 and under < 0.12 else "fail")
    add("exposure", "Exposure", e_ok, {"clipped_highlights": round(over, 4), "crushed_shadows": round(under, 4), "mean": round(mean, 1)},
        "Avoid direct light/flash; diffuse lighting reduces glare on zinc fasteners." if e_ok != "pass" else "Well exposed.", 20)
    if silhouette is not None:
        a_ok = "pass" if silhouette > 0.45 else ("warn" if silhouette > 0.25 else "fail")
        add("viewpoint", "Viewpoint matches CAD view", a_ok, round(silhouette, 3),
            "Re-shoot from the CAD camera position (use the ghost overlay to line up)." if a_ok != "pass"
            else "Assembly outline lines up with the CAD silhouette.", 30)
    if parts_px:
        med = float(np.median(parts_px))
        r_ok = "pass" if med > 4 * min_px else ("warn" if med > min_px else "fail")
        add("resolution", "Pixels on each part", r_ok, int(med),
            "Move closer or zoom: fasteners need more pixels to be verified." if r_ok != "pass" else "Parts are large enough to judge.", 25)
    score = 0.0
    tot = 0.0
    for c in checks:
        tot += c["weight"]
        score += c["weight"] * {"pass": 1.0, "warn": 0.55, "fail": 0.0}[c["status"]]
    score = round(100 * score / max(tot, 1))
    verdict = "good" if score >= 75 else ("usable" if score >= 50 else "retake")
    return {"score": score, "verdict": verdict, "checks": checks}
