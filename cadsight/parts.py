"""Part catalogue built from the stencil mask + JSON part map.

Includes "mask hygiene": CAD stencil exports leave anti-aliasing fringe pixels
on silhouette edges of *other* parts. E.g. `small_washer_2` owns 700 pixels
scattered over a 1500 px wide area although the washer is hidden. Taking
those pixels at face value produces wrong bounding boxes and false verdicts,
so every part mask is cleaned and audited before use.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

STRUCTURAL_FRACTION = 0.03   # parts covering >3% of the image are structural (box, cover)


@dataclass
class Part:
    stencil: int
    name: str
    display: str
    family: str
    kind: str                 # nut | bolt | washer | plate | cover | box | other
    size: str | None          # M8, M10 ...
    raw_px: int               # pixels in the raw stencil
    px: int = 0               # pixels after hygiene
    fringe_px: int = 0        # pixels discarded as fringe/speckle
    bbox: tuple = (0, 0, 0, 0)   # x, y, w, h (full-res)
    centroid: tuple = (0.0, 0.0)
    radius: float = 0.0       # equivalent radius
    visibility: str = "visible"   # visible | sliver | hidden
    structural: bool = False
    contour: list = field(default_factory=list)  # simplified polygons [[x,y],...]
    location: str = ""
    joint: str | None = None
    mask: np.ndarray | None = field(default=None, repr=False)  # cropped bool mask
    parent: int | None = None  # stencil of the surface it sits on

    def public(self):
        d = {k: v for k, v in self.__dict__.items() if k != "mask"}
        d["bbox"] = [int(v) for v in self.bbox]
        d["centroid"] = [round(float(v), 1) for v in self.centroid]
        return d

    def full_mask(self, shape) -> np.ndarray:
        m = np.zeros(shape[:2], np.uint8)
        x, y, w, h = self.bbox
        if self.mask is not None and w and h:
            m[y:y + h, x:x + w] = self.mask
        return m


# ---------------------------------------------------------------- naming
_KIND_WORDS = [
    ("washer", "washer"), ("nut", "nut"), ("bolt", "bolt"), ("screw", "bolt"),
    ("plate", "plate"), ("cover", "cover"), ("box", "box"), ("bracket", "plate"),
    ("pin", "pin"), ("rivet", "rivet"),
]


def normalise_name(name: str) -> tuple[str, str, str, str | None]:
    """-> (display, family, kind, size).

    'hex nut style 1 gradeab_iso-7_BRep_1.019' -> ('Hex nut (ISO, style 1) #019', 'hex nut style 1', 'nut', None)
    'Bolts_M8_3' -> ('Bolt M8 #3', 'bolt m8', 'bolt', 'M8')
    """
    s = name.strip()
    low = s.lower()
    kind = next((k for w, k in _KIND_WORDS if w in low), "other")
    size_m = re.search(r"\bm(\d{1,2})\b|m(\d{1,2})(?=[_\-\s]|$)|_m(\d{1,2})", low)
    size = None
    if size_m:
        size = "M" + next(g for g in size_m.groups() if g)
    idx_m = re.search(r"(?:[_\-\s.]|brep_\d\.)(\d{1,3})$", low)
    idx = idx_m.group(1) if idx_m else ""
    fam = low
    fam = re.sub(r"_brep_\d+\.\d+$", "", fam)
    fam = re.sub(r"[_\-\s.]*\d{1,3}$", "", fam)
    fam = re.sub(r"[_\-]+", " ", fam)
    fam = re.sub(r"\bnuts\b", "nut", fam)
    fam = re.sub(r"\bbolts\b", "bolt", fam)
    fam = re.sub(r"\s+", " ", fam).strip()
    if "iso" in fam and kind == "nut":
        family = "hex nut iso"
        pretty = "Hex nut (ISO, style 1)"
    else:
        adj = sorted(w for w in fam.split() if w not in (kind, f"{kind}s") and not re.fullmatch(r"m\d+", w))
        family = " ".join([kind] + ([size.lower()] if size else []) + adj) if kind != "other" else fam
        words = [w.upper() if re.fullmatch(r"m\d+", w) else w for w in fam.split()]
        # put size after kind: 'm10 nut' -> 'Nut M10'
        if words and re.fullmatch(r"M\d+", words[0]) and len(words) > 1:
            words = words[1:] + [words[0]]
        pretty = " ".join(words).capitalize() if words else s
        pretty = re.sub(r"\bm(\d+)\b", lambda m: "M" + m.group(1), pretty)
    display = f"{pretty} #{idx}" if idx else pretty
    return display, family, kind, size


# ---------------------------------------------------------------- hygiene
def _clean(binary: np.ndarray) -> np.ndarray:
    b = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    if n <= 1:
        return np.zeros_like(b)
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.zeros(n, bool)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        thin = min(w, h) <= 4 and a < 0.5 * big          # 1-3 px wide fringe lines
        keep[i] = a >= max(40, 0.15 * big) and not thin
    return keep[lab].astype(np.uint8)


def _location_word(cx, cy, box):
    x, y, w, h = box
    fx = (cx - x) / max(w, 1)
    fy = (cy - y) / max(h, 1)
    col = "left" if fx < 0.36 else ("right" if fx > 0.64 else "centre")
    row = "top" if fy < 0.36 else ("bottom" if fy > 0.64 else "middle")
    if row == "middle" and col == "centre":
        return "centre"
    if row == "middle":
        return f"middle-{col}"
    if col == "centre":
        return f"{row}-centre"
    return f"{row}-{col}"


def build_catalog(stencil: np.ndarray, partmap: list[dict]) -> tuple[list[Part], dict]:
    H, W = stencil.shape[:2]
    total = H * W
    min_judge = max(900, int(total * 1.0e-4))   # fewer pixels than this cannot be judged
    parts: list[Part] = []
    present_vals = set(np.unique(stencil).tolist())
    for e in partmap:
        v = e["stencil"]
        display, family, kind, size = normalise_name(e["name"])
        raw = (stencil == v).astype(np.uint8)
        raw_px = int(raw.sum()) if v in present_vals else 0
        p = Part(stencil=v, name=e["name"], display=display, family=family, kind=kind,
                 size=size, raw_px=raw_px)
        if raw_px == 0:
            p.visibility = "hidden"
            parts.append(p)
            continue
        clean = _clean(raw)
        px = int(clean.sum())
        p.px = px
        p.fringe_px = raw_px - px
        if px == 0:
            p.visibility = "hidden"
            parts.append(p)
            continue
        x, y, w, h = cv2.boundingRect(clean)
        p.bbox = (x, y, w, h)
        p.mask = clean[y:y + h, x:x + w].astype(bool)
        ys, xs = np.nonzero(p.mask)
        p.centroid = (float(xs.mean() + x), float(ys.mean() + y))
        p.radius = float(np.sqrt(px / np.pi))
        p.structural = px > STRUCTURAL_FRACTION * total
        p.visibility = "visible" if px >= min_judge else "sliver"
        cs, _ = cv2.findContours(clean[y:y + h, x:x + w], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in sorted(cs, key=cv2.contourArea, reverse=True)[:4]:
            eps = max(1.0, 0.004 * cv2.arcLength(c, True))
            a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2) + [x, y]
            if len(a) >= 3:
                polys.append(a.astype(int).tolist())
        p.contour = polys
        parts.append(p)

    # assembly bounding box = union of structural parts (or all visible)
    vis = [p for p in parts if p.visibility != "hidden"]
    base = [p for p in vis if p.structural] or vis
    if base:
        x0 = min(p.bbox[0] for p in base); y0 = min(p.bbox[1] for p in base)
        x1 = max(p.bbox[0] + p.bbox[2] for p in base); y1 = max(p.bbox[1] + p.bbox[3] for p in base)
        abox = (x0, y0, x1 - x0, y1 - y0)
    else:
        abox = (0, 0, W, H)
    small = [p for p in vis if not p.structural]
    if len(small) >= 4:
        sx0 = min(p.centroid[0] for p in small); sx1 = max(p.centroid[0] for p in small)
        sy0 = min(p.centroid[1] for p in small); sy1 = max(p.centroid[1] for p in small)
        lbox = (sx0, sy0, max(sx1 - sx0, 1), max(sy1 - sy0, 1))
    else:
        lbox = abox
    for p in vis:
        p.location = _location_word(*p.centroid, lbox)

    _assign_parents(parts, stencil)
    _group_joints(parts)
    audit = {
        "image_size": [W, H],
        "min_judgeable_px": min_judge,
        "assembly_bbox": [int(v) for v in abox],
        "listed": len(parts),
        "visible": sum(p.visibility == "visible" for p in parts),
        "sliver": sum(p.visibility == "sliver" for p in parts),
        "hidden": sum(p.visibility == "hidden" for p in parts),
        "fringe_px_removed": int(sum(p.fringe_px for p in parts)),
        "parts_with_fringe": [p.display for p in parts if p.fringe_px > 0.2 * max(p.raw_px, 1) and p.raw_px > 0],
        "unlisted_stencil_values": sorted(int(v) for v in present_vals - {0} - {e["stencil"] for e in partmap}),
    }
    return parts, audit


def _assign_parents(parts: list[Part], stencil: np.ndarray):
    """The surface a part sits on = most frequent other label in a ring around it."""
    byval = {p.stencil: p for p in parts}
    for p in parts:
        if p.visibility == "hidden" or p.structural:
            continue
        x, y, w, h = p.bbox
        pad = int(max(w, h) * 0.6) + 6
        X0, Y0 = max(0, x - pad), max(0, y - pad)
        X1, Y1 = min(stencil.shape[1], x + w + pad), min(stencil.shape[0], y + h + pad)
        win = stencil[Y0:Y1, X0:X1]
        own = np.zeros(win.shape, np.uint8)
        own[y - Y0:y - Y0 + h, x - X0:x - X0 + w] = p.mask
        ring = cv2.dilate(own, np.ones((2 * pad // 3 + 1,) * 2, np.uint8)) & (1 - own)
        vals, counts = np.unique(win[ring > 0], return_counts=True)
        best = None
        for v, c in sorted(zip(vals.tolist(), counts.tolist()), key=lambda t: -t[1]):
            if v == 0 or v == p.stencil:
                continue
            q = byval.get(v)
            if q is not None and q.structural:
                best = v
                break
        p.parent = best


def _group_joints(parts: list[Part]):
    """Concentric small parts (washer + nut + bolt head) form one fastener stack."""
    small = [p for p in parts if p.visibility != "hidden" and not p.structural]
    small.sort(key=lambda p: -p.px)
    joints: list[list[Part]] = []
    for p in small:
        placed = False
        for j in joints:
            a = j[0]
            d = np.hypot(p.centroid[0] - a.centroid[0], p.centroid[1] - a.centroid[1])
            if d < 0.6 * max(a.radius, p.radius) * 1.6:
                j.append(p)
                placed = True
                break
        if not placed:
            joints.append([p])
    jid = 0
    for j in joints:
        if len(j) < 2:
            continue
        jid += 1
        for p in j:
            p.joint = f"J{jid}"
            p.location = j[0].location
