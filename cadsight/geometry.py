"""Problem 2 prototype: is each present part where the CAD says, at the right size?

1. Segment the *real* object with GrabCut seeded by the CAD silhouette
   (holes filled: a washer ring + nut = one physical disc). The CAD gives the
   prior; the photo's own colours decide the boundary.
2. Compare real vs CAD: centroid offset, equivalent-diameter ratio, IoU.
3. Separate the two sources of offset:
     common-mode   = median offset of all reliable parts -> camera pose / CAD
                     registration error, not a manufacturing defect;
     differential  = part offset minus common-mode -> actual misplacement.
   Only the differential part is judged against tolerance.
"""
from __future__ import annotations

import cv2
import numpy as np


def _fill(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros(m.shape, np.uint8)
    cv2.drawContours(f, cs, -1, 1, -1)
    return f


BAND = 0.2   # uncertain ring around the CAD footprint, as a fraction of its radius


def segment(real: np.ndarray, union_mask: np.ndarray):
    ys, xs = np.nonzero(union_mask)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(0.7 * max(x1 - x0, y1 - y0)) + 12
    X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
    X1, Y1 = min(real.shape[1], x1 + pad), min(real.shape[0], y1 + pad)
    R = real[Y0:Y1, X0:X1]
    mf = _fill(union_mask[Y0:Y1, X0:X1])
    r = int(max(3, BAND * np.sqrt(mf.sum() / np.pi)))
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)

    def grab(prior):
        gc = np.full(prior.shape, cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(prior, k) > 0] = cv2.GC_PR_BGD
        gc[prior > 0] = cv2.GC_PR_FGD
        bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
        try:
            cv2.grabCut(R, gc, None, bg, fg, 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None
        out = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)
        n, lab, _, _ = cv2.connectedComponentsWithStats(out)
        if n <= 1:
            return None
        best = max(range(1, n), key=lambda i: int(((lab == i) & (prior > 0)).sum()))
        return _fill(lab == best)

    # Mean-shift style: re-centre the CAD prior on what was found, so a displaced part
    # is not pulled back toward where the CAD expects it.
    prior = mf
    of = None
    total = np.zeros(2)
    for _ in range(4):
        seg = grab(prior)
        if seg is None or seg.sum() == 0:
            break
        of = seg
        ys_, xs_ = np.nonzero(seg)
        yp, xp = np.nonzero(prior)
        step = np.array([xs_.mean() - xp.mean(), ys_.mean() - yp.mean()])
        if np.hypot(*step) < 1.5:
            break
        total += step
        M = np.float32([[1, 0, total[0]], [0, 1, total[1]]])
        prior = cv2.warpAffine(mf, M, (mf.shape[1], mf.shape[0]), flags=cv2.INTER_NEAREST)
    if of is None:
        return None
    # IoU of the shape after removing the translation (shape agreement), not of positions
    M = np.float32([[1, 0, total[0]], [0, 1, total[1]]])
    moved = cv2.warpAffine(mf, M, (mf.shape[1], mf.shape[0]), flags=cv2.INTER_NEAREST)
    yc, xc = np.nonzero(mf)
    yr, xr = np.nonzero(of)
    if len(xr) == 0:
        return None
    iou = float(((of > 0) & (moved > 0)).sum() / max(((of > 0) | (moved > 0)).sum(), 1))
    cs, _ = cv2.findContours(of, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, max(1.0, 0.006 * cv2.arcLength(c, True)), True).reshape(-1, 2) + [X0, Y0]
    # orientation of the real object (for hex parts: min-area-rect angle mod 60 is unstable; report rect angle)
    return {
        "cad_centroid": [float(xc.mean() + X0), float(yc.mean() + Y0)],
        "real_centroid": [float(xr.mean() + X0), float(yr.mean() + Y0)],
        "offset_px": [round(float(xr.mean() - xc.mean()), 1), round(float(yr.mean() - yc.mean()), 1)],
        "scale": round(float(np.sqrt(of.sum() / max(mf.sum(), 1))), 3),
        "iou": round(iou, 3),
        "cad_diam_px": round(float(2 * np.sqrt(mf.sum() / np.pi)), 1),
        "real_contour": c.astype(int).tolist(),
    }


def analyse(real, stencil_shape, parts_by_stencil: dict, results: list[dict], settings) -> dict:
    """Run segmentation per fastener stack / single part that is present or changed."""
    groups: dict[str, list] = {}
    for r in results:
        if r["verdict"] not in ("present", "changed") or r.get("structural") or r["visibility"] != "visible":
            continue
        groups.setdefault(r.get("joint") or f"P{r['stencil']}", []).append(r)
    items = []
    for gid, members in groups.items():
        U = np.zeros(stencil_shape[:2], np.uint8)
        for m in members:
            U |= parts_by_stencil[m["stencil"]].full_mask(stencil_shape)
        s = segment(real, U)
        if s is None:
            continue
        lead = max(members, key=lambda m: m["px"])
        s.update(id=gid, label=(f"Stack {gid}" if gid.startswith("J") else lead["display"]), location=lead["location"],
                 members=[m["stencil"] for m in members], reliable=s["iou"] >= 0.5 and s["cad_diam_px"] >= 90)
        items.append(s)
    rel = [i for i in items if i["reliable"]]
    if len(rel) >= 2:
        cm = [float(np.median([i["offset_px"][0] for i in rel])), float(np.median([i["offset_px"][1] for i in rel]))]
    else:
        cm = [0.0, 0.0]
    tol = settings.position_tol_pct
    for i in items:
        dx, dy = i["offset_px"][0] - cm[0], i["offset_px"][1] - cm[1]
        mag = float(np.hypot(dx, dy))
        pct = 100 * mag / max(i["cad_diam_px"], 1)
        i["differential_px"] = [round(dx, 1), round(dy, 1)]
        i["differential_pct"] = round(pct, 1)
        se = round(100 * (i["scale"] - 1), 1)
        i["scale_err_pct"] = se
        if settings.px_per_mm:
            i["differential_mm"] = round(mag / settings.px_per_mm, 2)
            i["diam_mm"] = round(i["cad_diam_px"] / settings.px_per_mm, 1)
        if not i["reliable"]:
            i["status"] = "low_reliability"
        elif pct > tol:
            i["status"] = "misplaced"
        elif abs(se) > settings.scale_tol_pct:
            i["status"] = "wrong_size"
        else:
            i["status"] = "ok"
    mag_cm = float(np.hypot(*cm))
    return {
        "common_mode_px": [round(cm[0], 1), round(cm[1], 1)],
        "common_mode_note": ("All parts are shifted together by about "
                             f"{mag_cm:.0f} px. That is camera-pose / registration error, so it is removed before judging placement.")
        if mag_cm > 2 else "No systematic camera-pose offset detected.",
        "tolerance_pct": tol, "scale_tolerance_pct": settings.scale_tol_pct,
        "items": sorted(items, key=lambda i: -i["differential_pct"]),
    }
