"""CAD <-> photo registration.

The CAD render in the dataset was posed to match the photo, but phones move.
We refine with ECC on gradient-magnitude images (robust to the CAD/real
colour gap: CAD is blue-shaded, the real box is grey paint) and only accept
the refinement when it actually improves agreement. Per-part residual offsets
are measured later in evidence.py — those are what Problem 2 needs.
"""
from __future__ import annotations

import cv2
import numpy as np


def _grad(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    m = cv2.GaussianBlur(m, (9, 9), 0)
    return m / (np.percentile(m, 99) + 1e-6)


def silhouette_agreement(cad_mask: np.ndarray, real: np.ndarray, scale=0.25) -> float:
    """Fraction of the CAD silhouette boundary that lies on a real image edge."""
    sm = cv2.resize(cad_mask.astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    boundary = cv2.morphologyEx(sm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    r = cv2.resize(real, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_AREA)
    e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), (3, 3), 0), 30, 90)
    dt = cv2.distanceTransform(255 - e, cv2.DIST_L2, 3)
    if boundary.sum() == 0:
        return 0.0
    return float((dt[boundary] <= 2.5).mean())


def refine_global(cad: np.ndarray, real: np.ndarray, roi_mask: np.ndarray, scale=0.25):
    """Return (2x3 affine in full-res coords mapping CAD->real, info dict)."""
    a = cv2.resize(cad, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b = cv2.resize(real, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    m = cv2.resize(roi_mask.astype(np.uint8), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    ga, gb = _grad(a), _grad(b)
    ident = np.eye(2, 3, dtype=np.float32)

    def cc(w):
        wa = cv2.warpAffine(ga, w, (ga.shape[1], ga.shape[0]))
        x, y = wa[m > 0], gb[m > 0]
        x = x - x.mean(); y = y - y.mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))

    c0 = cc(ident)
    info = {"method": "ECC affine on gradient magnitude", "cc_before": round(c0, 3), "applied": False}
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
        _, w = cv2.findTransformECC(gb, ga, ident.copy(), cv2.MOTION_AFFINE, crit, m, 5)
        c1 = cc(w)
        sx = float(np.hypot(w[0, 0], w[1, 0])); sy = float(np.hypot(w[0, 1], w[1, 1]))
        shift = float(np.hypot(w[0, 2], w[1, 2])) / scale
        info.update(cc_after=round(c1, 3), scale=[round(sx, 4), round(sy, 4)], shift_px=round(shift, 1))
        sane = 0.9 < sx < 1.1 and 0.9 < sy < 1.1 and shift < 0.06 * max(real.shape[:2])
        if sane and c1 > c0 + 0.01:
            W = w.copy()
            W[:, 2] /= scale
            info["applied"] = True
            return W, info
    except cv2.error as e:  # ECC may fail to converge — keep identity
        info["error"] = str(e).splitlines()[-1][:120]
    W = ident.copy()
    return W, info


def warp_to_real(img: np.ndarray, W: np.ndarray, shape, nearest=False) -> np.ndarray:
    if np.allclose(W, np.eye(2, 3)):
        return img
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(img, W, (shape[1], shape[0]), flags=flag)


def conform_size(real: np.ndarray, target_shape) -> tuple[np.ndarray, dict]:
    """Uploaded photos may differ in size from the CAD render; resize if aspect matches."""
    H, W = target_shape[:2]
    h, w = real.shape[:2]
    info = {"original_size": [w, h], "resized": False}
    if (h, w) == (H, W):
        return real, info
    if abs(w / h - W / H) > 0.03:
        # rotate portrait/landscape if that matches better
        if abs(h / w - W / H) < 0.03:
            real = cv2.rotate(real, cv2.ROTATE_90_CLOCKWISE)
            info["rotated"] = True
        else:
            info["aspect_mismatch"] = True
    real = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA if w > W else cv2.INTER_CUBIC)
    info["resized"] = True
    return real, info
