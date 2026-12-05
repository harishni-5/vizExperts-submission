"""Self-test: the system manufactures its own defects and grades itself.

There is no labelled defect dataset — there never is on day one of a new
product. Instead we take a known-good photo and, part by part:

* ERASE   — inpaint the part away (what a missing part on a clean surface looks like)
* HOLE    — erase it and leave a dark bore (what a missing bolt really looks like)
* SHIFT   — physically move a fastener stack by a known amount (Problem 2)

and check whether the inspector catches each one. Runs in CAD-only mode
(no golden photo) so it measures the hardest setting.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .dataset import Case, load_partmap, read_rgb, read_stencil
from .evidence import part_evidence, surface_fill
from .geometry import segment
from .inspect import ABSENT, PRESENT, Settings, _fuse
from .parts import build_catalog


def _erase(real, mask, hole=False, r=None, centroid=None, labels=None, own=None):
    ys, xs = np.nonzero(mask)
    pad = int(max(xs.max() - xs.min(), ys.max() - ys.min())) + 20
    X0, Y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    X1, Y1 = min(real.shape[1], xs.max() + pad), min(real.shape[0], ys.max() + pad)
    out = real.copy()
    L = labels[Y0:Y1, X0:X1] if labels is not None else None
    out[Y0:Y1, X0:X1] = surface_fill(real[Y0:Y1, X0:X1], mask[Y0:Y1, X0:X1], L, own, noise=True,
                                     rng=np.random.default_rng(int(xs.mean())))
    if hole and r and centroid:
        cx, cy = int(centroid[0]), int(centroid[1])
        base = out[cy, cx].astype(int)
        cv2.circle(out, (cx, cy), int(0.42 * r), tuple(int(v * 0.35) for v in base), -1)
        cv2.circle(out, (cx, cy), int(0.42 * r), tuple(int(min(255, v * 1.1)) for v in base), max(2, int(0.05 * r)))
        x0, y0 = max(0, cx - int(r * 1.2)), max(0, cy - int(r * 1.2))
        sub = out[y0:cy + int(r * 1.2), x0:cx + int(r * 1.2)]
        out[y0:cy + int(r * 1.2), x0:cx + int(r * 1.2)] = cv2.GaussianBlur(sub, (5, 5), 0)
    return out


def _shift(real, mask, dx, dy, labels=None):
    """Move the masked object by (dx,dy): erase, then paste shifted pixels."""
    filled = np.zeros_like(mask)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, cs, -1, 1, -1)
    # move the REAL object (its segmented silhouette), not just the CAD footprint,
    # otherwise a crescent of the real part stays behind at the old position
    sg = segment(real, mask)
    if sg and sg["iou"] > 0.3:
        cv2.fillPoly(filled, [np.array(sg["real_contour"], np.int32)], 1)
    r = np.sqrt(filled.sum() / np.pi)
    filled = cv2.dilate(filled, np.ones((int(0.15 * r) | 1,) * 2, np.uint8))
    out = _erase(real, cv2.dilate(filled, np.ones((9, 9), np.uint8)), labels=labels)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(real, M, (real.shape[1], real.shape[0]))
    mmask = cv2.warpAffine(filled, M, (real.shape[1], real.shape[0]), flags=cv2.INTER_NEAREST)
    soft = cv2.GaussianBlur(mmask.astype(np.float32), (7, 7), 0)[..., None]
    return (out * (1 - soft) + moved * soft).astype(np.uint8)


def run(case: Case, image_path: str | None = None, progress=None) -> dict:
    t0 = time.time()
    s = Settings(use_golden=False, null_k=8)
    stencil = read_stencil(case.mask)
    cad = read_rgb(case.cad)
    parts, _ = build_catalog(stencil, load_partmap(case.partmap))
    real = read_rgb(image_path or case.golden or case.reals[0])
    vis = [p for p in parts if p.visibility == "visible" and not p.structural]
    base = {p.stencil: part_evidence(real, cad, stencil, p, None, s.null_k)[0] for p in vis}
    base_f = _fuse(parts, base, s)
    false_alarms = [p.display for p in vis if base_f[p.stencil]["verdict"] != PRESENT]
    excluded = list(false_alarms)
    # only parts the baseline confirms present can be "removed"; others may really be missing
    testable = [p for p in vis if base_f[p.stencil]["verdict"] == PRESENT]
    rows = []
    total = len(testable) * 2
    done = 0
    for p in testable:
        m = p.full_mask(stencil.shape)
        sg = segment(real, m)
        if sg and sg["iou"] > 0.3:
            poly = np.array(sg["real_contour"], np.int32)
            cv2.fillPoly(m, [poly], 1)
        m = cv2.dilate(m, np.ones((int(0.2 * p.radius) | 1,) * 2, np.uint8))
        for mode in ("erase", "hole"):
            if mode == "hole" and p.kind not in ("nut", "bolt"):
                done += 1
                continue
            mod = _erase(real, m, hole=(mode == "hole"), r=p.radius, centroid=p.centroid, labels=stencil, own=p.stencil)
            ev = dict(base)
            ev[p.stencil] = part_evidence(mod, cad, stencil, p, None, s.null_k)[0]
            f = _fuse(parts, ev, s)[p.stencil]
            rows.append({"part": p.display, "stencil": p.stencil, "family": p.family, "px": p.px, "defect": mode,
                         "verdict": f["verdict"], "presence": f["presence"], "caught": f["verdict"] == ABSENT,
                         "flagged": f["verdict"] != PRESENT})
            done += 1
            if progress:
                progress(done / total * 0.8, f"{mode} {p.display}")
    # displacement (Problem 2)
    groups = {}
    for p in vis:
        groups.setdefault(p.joint or f"P{p.stencil}", []).append(p)
    shifts = []
    for gid, ps in groups.items():
        U = np.zeros(stencil.shape, np.uint8)
        for q in ps:
            U |= q.full_mask(stencil.shape)
        base_seg = segment(real, U)
        if not base_seg or base_seg["iou"] < 0.5 or base_seg["cad_diam_px"] < 90:
            continue
        d = base_seg["cad_diam_px"]
        for frac, ang in ((0.0, 0), (0.08, 30), (0.15, 120), (0.25, 250)):
            dx, dy = frac * d * np.cos(np.radians(ang)), frac * d * np.sin(np.radians(ang))
            mod = _shift(real, U, int(round(dx)), int(round(dy)), stencil) if frac else real
            sg = segment(mod, U)
            if not sg:
                continue
            mdx = sg["offset_px"][0] - base_seg["offset_px"][0]
            mdy = sg["offset_px"][1] - base_seg["offset_px"][1]
            meas = 100 * np.hypot(mdx, mdy) / d
            shifts.append({"group": gid, "label": f"Stack {gid}" if gid.startswith("J") else ps[0].display,
                           "injected_pct": round(frac * 100, 1), "measured_pct": round(float(meas), 1),
                           "error_pct": round(float(meas - frac * 100), 1),
                           "flagged": bool(meas > s.position_tol_pct), "should_flag": frac * 100 > s.position_tol_pct})
        if progress:
            progress(0.8 + 0.2 * len(shifts) / max(1, 4 * len(groups)), f"shift {gid}")
    erase = [r for r in rows if r["defect"] == "erase"]
    hole = [r for r in rows if r["defect"] == "hole"]
    sh_eval = [x for x in shifts if x["injected_pct"] != 8.0]   # 8% sits inside tolerance band: reported, not scored
    summary = {
        "parts_tested": len(testable),
        "excluded_not_present_in_baseline": excluded,
        "erase_recall": round(sum(r["caught"] for r in erase) / max(len(erase), 1), 3),
        "erase_flag_rate": round(sum(r["flagged"] for r in erase) / max(len(erase), 1), 3),
        "hole_recall": round(sum(r["caught"] for r in hole) / max(len(hole), 1), 3) if hole else None,
        "hole_flag_rate": round(sum(r["flagged"] for r in hole) / max(len(hole), 1), 3) if hole else None,
        "baseline_flags": false_alarms,
        "shift_accuracy": round(sum(x["flagged"] == x["should_flag"] for x in sh_eval) / max(len(sh_eval), 1), 3) if sh_eval else None,
        "shift_mae_pct": round(float(np.mean([abs(x["error_pct"]) for x in shifts if x["injected_pct"] > 0])), 2) if shifts else None,
        "seconds": round(time.time() - t0, 1),
    }
    if progress:
        progress(1.0, "done")
    return {"case": case.id, "image": (image_path or case.golden or case.reals[0]).split("/")[-1],
            "summary": summary, "rows": rows, "shifts": shifts}
