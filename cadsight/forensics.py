"""Evidence integrity.

An inspection photo is a quality record. Regulators have suspended installers
for submitting doctored verification photos, and an AI verdict on an edited
photo is worse than no verdict. Checks here are cheap and explainable:

* editing-software traces in XMP/EXIF (CreatorTool, softwareAgent, history)
* transparency in a "photo" (cameras never emit partial alpha; editors do),
  with the location of the semi-transparent pixels
* save-pipeline fingerprint differing from the golden/original photo
* pixel-change localisation vs the golden sample when one exists
"""
from __future__ import annotations

import re

import cv2
import numpy as np
from PIL import Image

EDITORS = ["gimp", "photoshop", "lightroom", "snapseed", "picsart", "canva", "affinity",
           "paint.net", "pixelmator", "facetune", "remini", "photoroom", "firefly"]


def _meta(path: str) -> dict:
    out = {"format": None, "mode": None, "keys": [], "software": [], "history": [], "modify_date": None}
    try:
        im = Image.open(path)
        out["format"], out["mode"] = im.format, im.mode
        info = dict(im.info)
        out["keys"] = sorted(k for k in info.keys())
        blob = " ".join(str(v) for k, v in info.items() if k != "icc_profile")
        try:
            ex = im.getexif()
            for tag in (0x0131, 0x010F, 0x0110):   # Software, Make, Model
                if tag in ex:
                    blob += f" exif{tag}={ex[tag]}"
            if 0x010F in ex or 0x0110 in ex:
                out["camera"] = f"{ex.get(0x010F, '')} {ex.get(0x0110, '')}".strip()
        except Exception:
            pass
        for k in ("CreatorTool", "softwareAgent"):
            for m in re.findall(k + r"[=>\"']+([^<\"']{1,60})", blob):
                out["software"].append(m.strip())
        out["history"] = sorted(set(re.findall(r"stEvt:action[=>\"']+([^<\"']{1,30})", blob)))
        md = re.findall(r"ModifyDate[=>\"']+([^<\"']{1,40})", blob)
        out["modify_date"] = md[0] if md else None
        low = blob.lower()
        for e in EDITORS:
            if e in low and not any(e in s.lower() for s in out["software"]):
                out["software"].append(e)
        out["software"] = sorted(set(out["software"]))
    except Exception as e:  # never fail an inspection because of metadata
        out["error"] = str(e)
    return out


def assess(path: str, real_bgr: np.ndarray, golden_path: str | None = None,
           golden_bgr: np.ndarray | None = None, part_mask: np.ndarray | None = None):
    findings = []
    meta = _meta(path)
    if meta["software"]:
        findings.append({"severity": "high", "code": "EDITOR_TRACE",
                         "text": f"File metadata records editing software: {', '.join(meta['software'])}"
                                 + (f" (saved {meta['modify_date']})" if meta.get("modify_date") else "") + "."})
    # alpha anomalies
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    alpha_box = None
    if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
        a = raw[:, :, 3]
        semi = a < 255
        n = int(semi.sum())
        if n:
            ys, xs = np.nonzero(semi)
            alpha_box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            findings.append({"severity": "high", "code": "ALPHA_ANOMALY",
                             "text": f"{n} semi-transparent pixels inside the photo around x={alpha_box[0]}–{alpha_box[2]}, "
                                     f"y={alpha_box[1]}–{alpha_box[3]}. Cameras do not produce transparency; this is a "
                                     f"typical residue of pasting a layer."})
    # pipeline fingerprint vs golden original
    if golden_path and golden_path != path:
        g = _meta(golden_path)
        if set(meta["keys"]) != set(g["keys"]):
            extra = sorted(set(meta["keys"]) - set(g["keys"]))
            if extra:
                findings.append({"severity": "medium", "code": "PIPELINE_CHANGED",
                                 "text": "Saved through a different pipeline than the original photo "
                                         f"(new metadata blocks: {', '.join(extra[:5])})."})
    # pixel change localisation vs golden
    regions = []
    if golden_bgr is not None and golden_bgr.shape == real_bgr.shape and golden_path != path:
        d = cv2.absdiff(real_bgr, golden_bgr).max(2)
        d = cv2.morphologyEx((d > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(d)
        for i in range(1, n):
            if st[i, 4] > 400:
                x, y, w, h = st[i, :4]
                regions.append([int(x), int(y), int(w), int(h), int(st[i, 4])])
        regions.sort(key=lambda r: -r[4])
        regions = regions[:8]
        if regions:
            findings.append({"severity": "info", "code": "DIFF_VS_GOLDEN",
                             "text": f"{len(regions)} region(s) differ from the golden sample photo."})
    level = "edited" if any(f["severity"] == "high" for f in findings) else \
        ("suspicious" if any(f["severity"] == "medium" for f in findings) else "clean")
    return {"level": level, "findings": findings, "metadata": meta, "alpha_box": alpha_box, "diff_regions": regions}
