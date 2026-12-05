"""Render one submission results sheet per real photo.

Each sheet shows the CAD render and the real photo side by side with the
same part outlines (green = present in both, red = absent from the real
photo, purple = present but changed, amber = review), plus the lists of
present / absent / not-verifiable parts.

    python tools/make_screenshots.py            -> screenshots/*.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cadsight.dataset import discover, read_rgb  # noqa: E402
from cadsight.inspect import Settings, run  # noqa: E402

COL = {"present": (47, 191, 132), "absent": (255, 93, 93), "changed": (161, 124, 255), "review": (242, 177, 52)}
LABEL = {"present": "PRESENT", "absent": "ABSENT", "changed": "CHANGED", "review": "REVIEW"}
BG, PANEL, TX, TX2 = (15, 21, 32), (23, 33, 49), (232, 238, 245), (169, 183, 200)


def font(size, bold=False):
    for name in (["Arial Bold.ttf", "Helvetica-Bold.ttf"] if bold else ["Arial.ttf", "Helvetica.ttc"]):
        for d in ("/System/Library/Fonts/Supplemental/", "/System/Library/Fonts/", "/Library/Fonts/"):
            try:
                return ImageFont.truetype(d + name, size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_parts(img_bgr, res, scale, offset, highlight_label=True):
    out = img_bgr.copy()
    ox, oy = offset
    for p in sorted(res["parts"], key=lambda q: -q.get("px", 0)):
        if p.get("structural") or p["verdict"] not in COL:
            continue
        c = COL[p["verdict"]][::-1]
        for poly in p.get("contour", []):
            pts = ((np.array(poly, np.float32) - [ox, oy]) * scale).astype(np.int32)
            ov = out.copy()
            cv2.fillPoly(ov, [pts], c)
            out = cv2.addWeighted(ov, 0.28 if p["verdict"] == "present" else 0.45, out, 0.72 if p["verdict"] == "present" else 0.55, 0)
            cv2.polylines(out, [pts], True, c, 3, cv2.LINE_AA)
    return out


def sheet(case, res, out_path):
    W, H = res["image_size"]
    x, y, w, h = res["audit"]["assembly_bbox"]
    pad = 0.1
    x0, y0 = int(max(0, x - w * pad)), int(max(0, y - h * pad))
    x1, y1 = int(min(W, x + w * (1 + pad))), int(min(H, y + h * (1 + pad)))
    tw = 820
    s = tw / (x1 - x0)
    th = int((y1 - y0) * s)
    real = read_rgb(str(Path(case.root) / res["image"]) if not res["image"].startswith("BG_upload") else res["image"])
    cad = read_rgb(case.cad)
    tiles = []
    for im in (cad, real):
        crop = cv2.resize(im[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
        tiles.append(draw_parts(crop, res, s, (x0, y0)))
    head_h, list_w, gap = 150, 560, 30
    Wt = gap + tw + gap + tw + gap + list_w + gap
    Ht = head_h + th + 120
    canvas = Image.new("RGB", (Wt, Ht), BG)
    d = ImageDraw.Draw(canvas)
    ov = {"pass": ("PASS", COL["present"]), "fail": ("FAIL", COL["absent"]), "review": ("REVIEW", COL["review"])}[res["overall"]]
    d.text((gap, 28), f"CADSight · {case.id.replace('__', ' / ')} · {res['image']}", fill=TX, font=font(36, True))
    d.text((gap, 82), f"Reference photo: {res.get('golden') or 'none (CAD-only)'}   ·   photo integrity: {res['integrity']['level']}"
           f"   ·   capture score {res['quality']['score']}/100", fill=TX2, font=font(24))
    d.text((Wt - gap - 180, 34), ov[0], fill=ov[1], font=font(64, True))
    for i, (t, lab) in enumerate(zip(tiles, ("CAD render (expected parts)", "Real photo (what is there)"))):
        xx = gap + i * (tw + gap)
        canvas.paste(Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)), (xx, head_h))
        d.text((xx, head_h + th + 14), lab, fill=TX2, font=font(26, True))
    # legend
    lx = gap
    for k in ("present", "absent", "changed", "review"):
        d.rounded_rectangle((lx, head_h + th + 64, lx + 26, head_h + th + 90), 6, fill=COL[k])
        d.text((lx + 36, head_h + th + 62), {"present": "present in CAD and photo", "absent": "absent from photo",
                                             "changed": "present but changed", "review": "needs review"}[k], fill=TX2, font=font(24))
        lx += 36 + d.textlength({"present": "present in CAD and photo", "absent": "absent from photo",
                                 "changed": "present but changed", "review": "needs review"}[k], font=font(24)) + 40
    # lists
    px = gap + 2 * (tw + gap)
    d.rounded_rectangle((px, head_h, px + list_w, head_h + th), 16, fill=PANEL)
    yy = head_h + 22
    groups = [("absent", "ABSENT FROM PHOTO"), ("changed", "PRESENT BUT CHANGED"), ("review", "NEEDS REVIEW"), ("present", "PRESENT IN BOTH")]
    for k, title in groups:
        items = [p for p in res["parts"] if p["verdict"] == k and not p.get("structural")]
        if not items and k != "absent":
            continue
        d.text((px + 24, yy), f"{title} ({len(items)})", fill=COL[k], font=font(24, True))
        yy += 36
        for p in items or [{"display": "none", "location": ""}]:
            line = p["display"] + (f"  ·  {p['location']}" if p.get("location") else "")
            d.text((px + 34, yy), line[:46], fill=TX, font=font(22))
            yy += 30
        yy += 14
    hid = res["counts"]["not_visible"] + res["counts"]["too_small"]
    d.text((px + 24, yy), f"NOT VISIBLE FROM THIS VIEW ({hid})", fill=TX2, font=font(24, True))
    d.text((px + 34, yy + 34), "occluded in the CAD view: not judged", fill=TX2, font=font(22))
    canvas.save(out_path, quality=84, optimize=True)
    print("wrote", out_path)


def main():
    out = ROOT / "screenshots"
    out.mkdir(exist_ok=True)
    for case in discover(ROOT / "data"):
        for rp in case.reals:
            res = run(case, rp, Settings())
            name = f"{case.id.split('__')[-1]}_{Path(rp).stem}.jpg".replace("AI_sample_CAD_", "")
            sheet(case, res, out / name)


if __name__ == "__main__":
    main()
