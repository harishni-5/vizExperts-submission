"""Per-part evidence.

Three independent questions are asked of every visible part:

1. COUNTERFACTUAL — "If this part were missing, what would the photo look like?"
   We digitally erase the part (inpainting from its surroundings) and measure
   how much the photo changes (mean ΔE in CIELAB). A part that is really there
   changes the picture a lot; a missing part changes nothing. To know what
   "nothing" looks like on *this* photo (paint texture, noise, JPEG), the same
   measurement is repeated at empty spots on the same surface -> a null
   distribution. No defect images, no training.

2. GEOMETRY — "Is the CAD outline in the photo?"
   Edges of the CAD render inside the part are searched for in the photo's
   edge map, allowing a small local shift. The best shift is the part's
   positional offset (used by Problem 2).

3. REFERENCE (optional) — "Does it look like the known-good build?"
   With a golden photo, masked NCC catches substituted, rotated or tampered
   parts that are present but wrong.
"""
from __future__ import annotations

import cv2
import numpy as np

from .parts import Part


def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def _roi(part: Part, shape, pad_frac=0.6, extra=10):
    x, y, w, h = part.bbox
    pad = int(pad_frac * max(w, h)) + extra
    X0, Y0 = max(0, x - pad), max(0, y - pad)
    X1, Y1 = min(shape[1], x + w + pad), min(shape[0], y + h + pad)
    return X0, Y0, X1, Y1


def _local_mask(part: Part, roi, dx=0, dy=0):
    X0, Y0, X1, Y1 = roi
    m = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    x, y, w, h = part.bbox
    ox, oy = x - X0 + dx, y - Y0 + dy
    # clip
    sx0, sy0 = max(0, -ox), max(0, -oy)
    ex, ey = min(w, m.shape[1] - ox), min(h, m.shape[0] - oy)
    if ex > sx0 and ey > sy0:
        m[oy + sy0:oy + ey, ox + sx0:ox + ex] = part.mask[sy0:ey, sx0:ex]
    return m


def _fill_holes(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    f = np.zeros(m.shape, np.uint8)
    cv2.drawContours(f, cs, -1, 1, -1)
    return f


def surface_fill(img: np.ndarray, fill: np.ndarray, labels: np.ndarray | None = None,
                 own: int | None = None, noise: bool = False, rng=None) -> np.ndarray:
    """Paint `fill` with the bare surface the part sits on.

    A smooth shading field (2nd-order polynomial per channel, outliers trimmed)
    is fitted to a ring of pixels around the region that belong to the dominant
    surrounding surface label. Unlike diffusion inpainting this never drags the
    colours of neighbouring bright parts into the hole.
    """
    fill = fill.astype(np.uint8)
    if fill.sum() == 0:
        return img.copy()
    r = np.sqrt(fill.sum() / np.pi)
    gap = max(5, int(0.25 * r)) | 1
    w = (gap + max(9, int(0.5 * r))) | 1
    ring = (cv2.dilate(fill, np.ones((w, w), np.uint8)) > 0) & (cv2.dilate(fill, np.ones((gap, gap), np.uint8)) == 0)
    if labels is not None:
        lv = labels[ring]
        if own is not None:
            lv = lv[lv != own]
        if lv.size:
            vals, cnt = np.unique(lv, return_counts=True)
            dom = vals[np.argmax(cnt)]
            sel = ring & (labels == dom)
            if sel.sum() >= 30:
                ring = sel
    ys, xs = np.nonzero(ring)
    if len(xs) < 12:
        return cv2.inpaint(img, fill * 255, 9, cv2.INPAINT_TELEA)
    h, w_ = img.shape[:2]
    def basis(x, y):
        x = x / w_ - 0.5; y = y / h - 0.5
        return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    A = basis(xs.astype(np.float32), ys.astype(np.float32))
    out = img.copy().astype(np.float32)
    fy, fx = np.nonzero(fill)
    B = basis(fx.astype(np.float32), fy.astype(np.float32))
    rng = rng or np.random.default_rng(0)
    for c in range(3):
        v = img[ys, xs, c].astype(np.float32)
        keep = np.ones(len(v), bool)
        for _ in range(3):
            coef, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
            res = v - A @ coef
            mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 0.5
            keep = np.abs(res) < 2.5 * mad
        val = B @ coef
        if noise:
            val = val + rng.normal(0, min(mad, 6.0), len(val))
        out[fy, fx, c] = val
    out = np.clip(out, 0, 255).astype(np.uint8)
    # feather the seam
    soft = cv2.GaussianBlur(fill.astype(np.float32), (5, 5), 0)[..., None]
    return (out * soft + img * (1 - soft)).astype(np.uint8)


def counterfactual(real_roi: np.ndarray, m: np.ndarray, grow=None, labels=None, own=None):
    """Erase region m from real_roi; return (erased image, mean ΔE inside m).

    Ring-shaped parts (washers) are filled solid first, so the "absent" picture
    is painted from the surface *around* the part, never from the nut inside it.
    The erase region grows with part size to absorb CAD-to-photo misregistration.
    """
    if grow is None:
        r = np.sqrt(max(m.sum(), 1) / np.pi)
        grow = max(11, int(0.3 * r))
    k = max(5, grow) | 1
    md = cv2.dilate(_fill_holes(m), np.ones((k, k), np.uint8))
    erased = surface_fill(real_roi, md, labels, own)
    if m.sum() == 0:
        return erased, 0.0
    d = np.abs(_lab(real_roi) - _lab(erased))
    de = np.sqrt((d ** 2).sum(-1))
    return erased, float(de[m > 0].mean())


def edge_match(real_roi, cad_roi, m, max_shift):
    """Fraction of CAD edges (inside dilated mask) found in the photo, best over shifts."""
    gr = cv2.cvtColor(real_roi, cv2.COLOR_BGR2GRAY)
    gc = cv2.cvtColor(cad_roi, cv2.COLOR_BGR2GRAY)
    er = cv2.Canny(cv2.GaussianBlur(gr, (5, 5), 0), 40, 110)
    ec = cv2.Canny(cv2.GaussianBlur(gc, (5, 5), 0), 20, 60)
    md = cv2.dilate(m, np.ones((5, 5), np.uint8))
    pts = np.argwhere((ec > 0) & (md > 0))
    if len(pts) < 8:
        # CAD render has no internal edges here -> use mask boundary as template
        b = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        pts = np.argwhere(b > 0)
    if len(pts) == 0:
        return 0.0, (0, 0), er
    if len(pts) > 4000:
        pts = pts[np.linspace(0, len(pts) - 1, 4000).astype(int)]
    dt = cv2.distanceTransform(255 - er, cv2.DIST_L2, 3)
    H, W = dt.shape

    def score(dy, dx):
        p = pts + (dy, dx)
        ok = (p[:, 0] >= 0) & (p[:, 0] < H) & (p[:, 1] >= 0) & (p[:, 1] < W)
        if not ok.any():
            return 0.0
        return float((dt[p[ok, 0], p[ok, 1]] <= 3.0).sum() / len(pts))

    best, bd = -1.0, (0, 0)
    step = max(2, max_shift // 6)
    for dy in range(-max_shift, max_shift + 1, step):
        for dx in range(-max_shift, max_shift + 1, step):
            s = score(dy, dx)
            if s > best:
                best, bd = s, (dy, dx)
    # refine around best
    cy, cx = bd
    for dy in range(cy - step, cy + step + 1):
        for dx in range(cx - step, cx + step + 1):
            s = score(dy, dx)
            if s > best + 1e-9 or (abs(s - best) < 1e-9 and abs(dy) + abs(dx) < abs(bd[0]) + abs(bd[1])):
                best, bd = s, (dy, dx)
    # prefer zero shift if it is (nearly) as good: avoids chasing texture
    s0 = score(0, 0)
    if s0 >= best - 0.02:
        best, bd = s0, (0, 0)
    return best, (int(bd[1]), int(bd[0])), er


def scale_match(real_edges, cad_roi, m, dxy):
    """Best isotropic scale (0.85-1.15) of the CAD edge template onto photo edges."""
    gc = cv2.cvtColor(cad_roi, cv2.COLOR_BGR2GRAY)
    ec = cv2.Canny(cv2.GaussianBlur(gc, (5, 5), 0), 20, 60)
    md = cv2.dilate(m, np.ones((5, 5), np.uint8))
    pts = np.argwhere((ec > 0) & (md > 0)).astype(np.float32)
    if len(pts) < 8:
        b = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        pts = np.argwhere(b > 0).astype(np.float32)
    if len(pts) < 8:
        return 1.0, 0.0
    c = pts.mean(0)
    dt = cv2.distanceTransform(255 - real_edges, cv2.DIST_L2, 3)
    H, W = dt.shape
    best, bs = -1, 1.0
    for s in np.arange(0.85, 1.151, 0.025):
        p = ((pts - c) * s + c + (dxy[1], dxy[0])).round().astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < H) & (p[:, 1] >= 0) & (p[:, 1] < W)
        sc = float((dt[p[ok, 0], p[ok, 1]] <= 3.0).mean()) if ok.any() else 0
        if sc > best + 0.005:
            best, bs = sc, float(s)
    return round(bs, 3), round(best, 3)


def null_distribution(real, stencil, part: Part, k=10, rng=None):
    """ΔE of erasing the part's shape at empty spots on the same parent surface."""
    if part.parent is None:
        return []
    rng = rng or np.random.default_rng(part.stencil)
    x, y, w, h = part.bbox
    H, W = stencil.shape
    out = []
    tries = 0
    r = max(w, h)
    while len(out) < k and tries < 120:
        tries += 1
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(1.3, 4.0) * r
        dx, dy = int(np.cos(ang) * dist), int(np.sin(ang) * dist)
        nx, ny = x + dx, y + dy
        if nx < 0 or ny < 0 or nx + w >= W or ny + h >= H:
            continue
        pad = 6
        win = stencil[max(0, ny - pad):ny + h + pad, max(0, nx - pad):nx + w + pad]
        if not np.all(win == part.parent):
            continue
        shifted = Part(**{**part.__dict__, "bbox": (nx, ny, w, h)})
        roi = _roi(shifted, real.shape, 0.6, 10)
        m = _local_mask(shifted, roi)
        _, de = counterfactual(real[roi[1]:roi[3], roi[0]:roi[2]], m, labels=stencil[roi[1]:roi[3], roi[0]:roi[2]])
        out.append(de)
    return out


def golden_compare(real, golden, part: Part, roi, m):
    """Masked NCC vs golden photo (±8 px), plus best in-plane rotation."""
    X0, Y0, X1, Y1 = roi
    R = cv2.cvtColor(real[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    G = cv2.cvtColor(golden[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    def ncc_at(Gimg):
        tpl = Gimg[y0:y1, x0:x1]
        s = 8
        a0, b0 = max(0, y0 - s), max(0, x0 - s)
        search = R[a0:min(R.shape[0], y1 + s), b0:min(R.shape[1], x1 + s)]
        if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            return 0.0, (0, 0)
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        return float(mx), (loc[0] + b0 - x0, loc[1] + a0 - y0)

    # masked NCC at zero shift (strict) + best-shift NCC on the bounding crop
    r_in, g_in = R[m > 0], G[m > 0]
    r0, g0 = r_in - r_in.mean(), g_in - g_in.mean()
    masked = float((r0 * g0).sum() / (np.sqrt((r0 ** 2).sum() * (g0 ** 2).sum()) + 1e-6))
    best_ncc, shift = ncc_at(G)
    rot_best, rot_ang = best_ncc, 0
    if part.kind in ("nut", "bolt") and best_ncc < 0.85:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        for a in range(-30, 31, 3):
            if a == 0:
                continue
            M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
            Gr = cv2.warpAffine(G, M, (G.shape[1], G.shape[0]), borderMode=cv2.BORDER_REFLECT)
            v, _ = ncc_at(Gr)
            if v > rot_best:
                rot_best, rot_ang = v, a
    diff = np.abs(R - G)
    change = float((diff[m > 0] > 25).mean())
    return {
        "ncc": round(max(masked, best_ncc), 3),
        "masked_ncc": round(masked, 3),
        "shift": [int(shift[0]), int(shift[1])],
        "changed_fraction": round(change, 3),
        "rotation_deg": rot_ang if rot_best > best_ncc + 0.05 else 0,
        "rotation_ncc": round(rot_best, 3),
    }


def appearance(real_roi, m):
    """Small rotation-invariant descriptor used for sibling consensus."""
    if m.sum() < 10:
        return None
    lab = _lab(real_roi)[m > 0]
    g = cv2.cvtColor(real_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))[m > 0]
    hist = np.histogram(lab[:, 0], bins=8, range=(0, 255))[0].astype(np.float32)
    hist /= hist.sum() + 1e-6
    return [float(v) for v in np.r_[lab.mean(0) / 50.0, lab.std(0) / 25.0, [np.log1p(gm.mean()) / 2.0], hist * 3]]


def glare_fraction(real_roi, m):
    hsv = cv2.cvtColor(real_roi, cv2.COLOR_BGR2HSV)
    g = (hsv[:, :, 2] >= 245) & (hsv[:, :, 1] <= 30)
    return float(g[m > 0].mean()) if m.sum() else 0.0


def part_evidence(real, cad, stencil, part: Part, golden=None, null_k=10):
    roi = _roi(part, real.shape)
    X0, Y0, X1, Y1 = roi
    R = real[Y0:Y1, X0:X1]
    C = cad[Y0:Y1, X0:X1]
    m0 = _local_mask(part, roi)
    max_shift = int(max(6, 0.14 * max(part.bbox[2], part.bbox[3])))
    erec, (dx, dy), real_edges = edge_match(R, C, m0, max_shift)
    m = _local_mask(part, roi, dx, dy)
    L = stencil[Y0:Y1, X0:X1]
    erased, de = counterfactual(R, m, labels=L, own=part.stencil)
    _, de0 = counterfactual(R, m0, labels=L, own=part.stencil) if (dx or dy) else (None, de)
    de = max(de, de0)
    nulls = null_distribution(real, stencil, part, k=null_k)
    scale, scale_fit = scale_match(real_edges, C, m0, (dx, dy))
    ev = {
        "roi": [int(X0), int(Y0), int(X1), int(Y1)],
        "delta_e": round(de, 2),
        "null": [round(v, 2) for v in nulls],
        "null_hi": round(float(np.percentile(nulls, 90)), 2) if len(nulls) >= 3 else None,
        "edge_recall": round(erec, 3),
        "offset_px": [dx, dy],
        "scale": scale,
        "scale_fit": scale_fit,
        "glare": round(glare_fraction(R, m), 3),
        "appearance": appearance(R, m),
        "px": int(part.px),
    }
    if golden is not None:
        ev["golden"] = golden_compare(real, golden, part, roi, m0)
    return ev, erased


def structural_evidence(real, part: Part, full_mask):
    from .align import silhouette_agreement
    s = silhouette_agreement(full_mask, real)
    return {"silhouette": round(s, 3), "px": int(part.px)}
