"""Inspection pipeline: photo + CAD part map -> verified bill of materials."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .align import conform_size, refine_global, warp_to_real, silhouette_agreement
from .dataset import Case, load_partmap, read_rgb, read_stencil, sha256
from .evidence import part_evidence, structural_evidence
from .forensics import assess as forensic_assess
from .geometry import analyse as geometry_analyse
from . import verifier
from .parts import Part, build_catalog
from .quality import assess as quality_assess

PRESENT, ABSENT, REVIEW, CHANGED, HIDDEN, SLIVER = "present", "absent", "review", "changed", "not_visible", "too_small"

DEFAULT_T = {"present": 0.55, "absent": 0.38}
GOLDEN_CHANGED_NCC = 0.72


@dataclass
class Settings:
    use_golden: bool = True
    null_k: int = 10
    px_per_mm: float | None = None
    position_tol_pct: float = 20.0    # % of part diameter (calibrated: known-good photos deviate up to ~17%)
    scale_tol_pct: float = 25.0
    thresholds: dict | None = None    # family -> {"present":..,"absent":..}
    use_model: bool = True            # trained verifier if a model file exists

    def key(self):
        return json.dumps(self.__dict__, sort_keys=True, default=str)


def _p75(vals, default):
    v = [x for x in vals if x is not None]
    return float(np.percentile(v, 75)) if len(v) else default


def _peer_consensus(p, peers, ev):
    """Similarity of a part's appearance to the most convincing of its siblings."""
    if len(peers) < 3 or ev[p.stencil].get("appearance") is None:
        return None
    others = [q for q in peers if q.stencil != p.stencil and ev[q.stencil].get("appearance") is not None]
    if len(others) < 2:
        return None
    others.sort(key=lambda q: -ev[q.stencil]["delta_e"])
    top = others[:max(2, (len(others) + 1) // 2)]
    A = np.array([ev[q.stencil]["appearance"] for q in top])
    ref = np.median(A, 0)
    spread = np.median([np.linalg.norm(a - ref) for a in A]) + 0.35
    d = np.linalg.norm(np.array(ev[p.stencil]["appearance"]) - ref)
    return float(np.exp(-max(0.0, d - spread) / spread))


def _fuse(parts: list[Part], ev: dict, settings: Settings):
    """Turn raw evidence into verdicts using family peers as the yardstick."""
    vis = [p for p in parts if p.visibility == "visible" and not p.structural]
    fam: dict[str, list[Part]] = {}
    for p in vis:
        fam.setdefault(p.family, []).append(p)
    glob_de = _p75([ev[p.stencil]["delta_e"] for p in vis], 8.0)
    glob_er = _p75([ev[p.stencil]["edge_recall"] for p in vis], 0.4)
    out = {}
    for p in vis:
        e = ev[p.stencil]
        peers = [q for q in fam[p.family] if 0.45 <= q.px / max(p.px, 1) <= 2.2]
        if len(peers) >= 3:
            ref_de = _p75([ev[q.stencil]["delta_e"] for q in peers], glob_de)
            ref_er = _p75([ev[q.stencil]["edge_recall"] for q in peers], glob_er)
            yard = f"{len(peers)} similar-sized {p.family} parts"
        else:
            ref_de, ref_er = glob_de, glob_er
            yard = "all visible parts in this view"
        null_hi = e["null_hi"] if e["null_hi"] is not None else 1.5
        null_hi = min(null_hi, 0.6 * ref_de)
        something = float(np.clip((e["delta_e"] - null_hi) / max(ref_de - null_hi, 1e-3), 0, 1.25))
        shape = float(np.clip(e["edge_recall"] / max(ref_er, 1e-3), 0, 1.25))
        peer = _peer_consensus(p, peers, ev)
        if peer is None:
            rule = 0.6 * something + 0.4 * shape
        else:
            rule = 0.45 * something + 0.3 * shape + 0.25 * peer
        feats = {
            "something": something, "shape": shape,
            "peer": 0.5 if peer is None else peer, "has_peer": 0.0 if peer is None else 1.0,
            "log_de_over_null": float(np.log((e["delta_e"] + 0.5) / (null_hi + 0.5))),
            "de_over_ref": float(min(e["delta_e"] / max(ref_de, 1e-3), 2.0)),
            "edge_recall": e["edge_recall"], "rule": rule,
            "glare": e["glare"], "log_px": float(np.log10(max(p.px, 1))),
            "is_nut": float(p.kind == "nut"), "is_bolt": float(p.kind == "bolt"), "is_washer": float(p.kind == "washer"),
        }
        model = verifier.get_model() if settings.use_model else None
        rule_p = float(np.clip((rule - 0.2) / 0.5, 0, 1))
        model_p = None
        if model is not None:
            model_p = verifier.predict(model, feats)
            presence = 0.5 * model_p + 0.5 * rule_p      # two independent judges
            T = dict(verifier.THRESHOLDS)
            engine = "ensemble: trained verifier + rule fusion"
        else:
            presence = rule
            T = dict(DEFAULT_T)
            engine = "rule fusion"
        if settings.thresholds and p.family in settings.thresholds:
            T.update(settings.thresholds[p.family])
        if presence >= T["present"]:
            verdict = PRESENT
            conf = 0.5 + 0.5 * min(1.0, (presence - T["present"]) / 0.35)
        elif presence <= T["absent"]:
            verdict = ABSENT
            conf = 0.5 + 0.5 * min(1.0, (T["absent"] - presence) / 0.3)
        else:
            verdict = REVIEW
            conf = 0.5 - abs(presence - (T["present"] + T["absent"]) / 2) / (T["present"] - T["absent"])
        if model is not None:   # calibrated probability -> confidence directly
            conf = presence if verdict == PRESENT else ((1 - presence) if verdict == ABSENT else 1 - abs(presence - 0.5) * 2)

        reasons = []
        if model is not None:
            agree = (model_p >= 0.5) == (rule_p >= 0.5)
            reasons.append(f"Two independent judges: trained verifier P(present) = {model_p:.2f}, rule fusion = {rule_p:.2f}"
                           + (" (they agree)." if agree else ". They DISAGREE, so the combined score is pulled toward review."))
        ratio = e["delta_e"] / max(ref_de, 1e-3)
        if len(peers) >= 3 and verdict == ABSENT and ratio < 0.4:
            conf = max(conf, 0.8 + 0.2 * (0.4 - ratio) / 0.4)
            reasons.append(f"Clear outlier among its siblings: only {ratio*100:.0f}% of the visual signal of comparable {p.family} parts.")
        if e["delta_e"] <= null_hi * 1.15:
            reasons.append(f"Erasing it from the photo changes almost nothing (ΔE {e['delta_e']:.1f} vs bare-surface noise {null_hi:.1f}). The spot looks like empty surface.")
        elif ratio < 0.45:
            reasons.append(f"Erasing it changes the photo by only ΔE {e['delta_e']:.1f}: above bare-surface noise ({null_hi:.1f}) but far below "
                           f"comparable parts ({ref_de:.1f}). Whatever is there does not look like this part (e.g. an empty hole or residue).")
        else:
            reasons.append(f"Erasing it changes the photo by ΔE {e['delta_e']:.1f} (bare surface: {null_hi:.1f}, comparable parts: {ref_de:.1f}). Something is physically there.")
        reasons.append(f"{e['edge_recall']*100:.0f}% of the CAD outline edges are found in the photo "
                       f"(typical for {yard}: {ref_er*100:.0f}%).")
        g = e.get("golden")
        sub = None
        if g and settings.use_golden:
            if verdict != ABSENT and g["ncc"] < GOLDEN_CHANGED_NCC:
                verdict = CHANGED
                conf = 0.5 + 0.5 * min(1.0, (GOLDEN_CHANGED_NCC - g["ncc"]) / 0.4)
                if g.get("rotation_deg"):
                    sub = "rotated"
                    reasons.append(f"Matches the golden sample only after rotating {g['rotation_deg']:+d}° (NCC {g['rotation_ncc']:.2f}). The fastener may have turned or loosened.")
                else:
                    sub = "different"
                    reasons.append(f"Does not look like the golden sample (similarity {g['ncc']:.2f}). Possibly a substituted, damaged, obscured or tampered part.")
            elif verdict in (REVIEW, ABSENT) and g["ncc"] >= 0.93:
                verdict = PRESENT
                conf = 0.6 + 0.4 * (g["ncc"] - 0.93) / 0.07
                reasons.append(f"Identical to the golden sample (similarity {g['ncc']:.2f}), so it is confirmed present despite low contrast.")
            else:
                reasons.append(f"Similarity to golden sample: {g['ncc']:.2f}.")
        if e["glare"] > 0.25:
            reasons.append(f"{e['glare']*100:.0f}% of the part is specular glare, so detail may be hidden.")
        if peer is not None:
            reasons.append(f"Looks {'like' if peer > 0.6 else ('somewhat like' if peer > 0.35 else 'unlike')} its best-looking siblings "
                           f"(appearance consensus {peer:.2f}).")
        out[p.stencil] = {
            "features": {k: round(float(v), 4) for k, v in feats.items()}, "engine": engine,
            "verdict": verdict, "sub": sub, "confidence": round(float(np.clip(conf, 0.05, 0.99)), 2),
            "presence": round(presence, 3), "scores": {"something": round(something, 3), "shape": round(shape, 3), "peer": None if peer is None else round(peer, 3),
                       "rule_p": round(rule_p, 3), "model_p": None if model_p is None else round(model_p, 3)},
            "refs": {"delta_e": round(ref_de, 2), "edge_recall": round(ref_er, 3), "null_hi": round(null_hi, 2), "yardstick": yard},
            "thresholds": T, "reasons": reasons,
        }
    return out


REWORK = {
    "nut": "Fit {d} at the {loc} position and torque to drawing spec; apply torque stripe.",
    "bolt": "Insert {d} through the {loc} hole, fit washer/nut per stack and torque to spec.",
    "washer": "Fit {d} under the fastener at the {loc} position before tightening.",
    "plate": "Mount {d}; check all its fasteners afterwards.",
    "cover": "Mount {d}; check all its fasteners afterwards.",
}


def run(case: Case, real_path: str, settings: Settings | None = None, out_dir: str | None = None) -> dict:
    settings = settings or Settings()
    t0 = time.time()
    stencil = read_stencil(case.mask)
    cad = read_rgb(case.cad)
    partmap = load_partmap(case.partmap)
    parts, audit = build_catalog(stencil, partmap)
    real = read_rgb(real_path)
    real, size_info = conform_size(real, stencil.shape)
    golden = None
    golden_path = case.golden if (settings.use_golden and case.golden and os.path.abspath(case.golden) != os.path.abspath(real_path)) else None
    if golden_path:
        golden = conform_size(read_rgb(golden_path), stencil.shape)[0]
    timings = {}

    # ---- registration
    fg = (stencil > 0)
    W, reg = refine_global(cad, real, fg)
    if reg.get("applied"):
        stencil = warp_to_real(stencil, W, real.shape, nearest=True)
        cad = warp_to_real(cad, W, real.shape)
        parts, audit = build_catalog(stencil, partmap)
    timings["register"] = round(time.time() - t0, 2)

    # ---- evidence
    ev, erased = {}, {}
    structural = {}
    t1 = time.time()
    for p in parts:
        if p.visibility != "visible":
            continue
        if p.structural:
            structural[p.stencil] = structural_evidence(real, p, p.full_mask(stencil.shape))
            continue
        ev[p.stencil], erased[p.stencil] = part_evidence(real, cad, stencil, p, golden, settings.null_k)
    timings["evidence"] = round(time.time() - t1, 2)
    fused = _fuse(parts, ev, settings)

    # ---- assemble per-part results
    results = []
    for p in parts:
        r = p.public()
        r["joint"] = p.joint
        if p.visibility == "hidden":
            r.update(verdict=HIDDEN, confidence=None, reasons=[
                "Not visible from this camera position: the CAD render shows 0 clean pixels of this part (occluded or facing away). "
                "It cannot be called present or absent from this photo. Capture another view."])
        elif p.visibility == "sliver":
            r.update(verdict=SLIVER, confidence=None, reasons=[
                f"Only {p.px} px of this part are visible, below the {audit['min_judgeable_px']} px needed for a reliable call."])
        elif p.structural:
            s = structural[p.stencil]
            ok = s["silhouette"] >= 0.25
            r.update(verdict=PRESENT if ok else REVIEW, confidence=round(min(0.99, 0.5 + s["silhouette"]), 2),
                     evidence=s, reasons=[f"{s['silhouette']*100:.0f}% of its CAD silhouette lies on real image edges."])
        else:
            f = fused[p.stencil]
            r.update(f)
            r["evidence"] = ev[p.stencil]
        results.append(r)
    byst = {r["stencil"]: r for r in results}
    t2 = time.time()
    geometry = geometry_analyse(real, stencil.shape, {p.stencil: p for p in parts}, results, settings)
    timings["geometry"] = round(time.time() - t2, 2)
    for g in geometry["items"]:
        for st_ in g["members"]:
            byst[st_]["geometry"] = {k: g[k] for k in ("id", "status", "differential_pct", "differential_px", "scale_err_pct", "iou", "reliable")}

    # ---- fastener stacks (joints)
    joints = {}
    for r in results:
        if r.get("joint"):
            joints.setdefault(r["joint"], []).append(r)
    joint_list = []
    for jid, members in sorted(joints.items(), key=lambda t: int(t[0][1:])):
        vs = [m["verdict"] for m in members]
        if all(v == PRESENT for v in vs):
            st = "complete"
        elif all(v == ABSENT for v in vs):
            st = "empty"
        elif ABSENT in vs or CHANGED in vs:
            st = "incomplete"
        else:
            st = "review"
        joint_list.append({"id": jid, "location": members[0]["location"], "status": st,
                           "members": [{"stencil": m["stencil"], "display": m["display"], "kind": m["kind"], "verdict": m["verdict"]} for m in members]})

    # ---- BOM roll-up per family
    bom = {}
    for r in results:
        b = bom.setdefault(r["family"], {"family": r["family"], "kind": r["kind"], "listed": 0, "present": 0, "absent": 0,
                                         "changed": 0, "review": 0, "not_visible": 0, "too_small": 0})
        b["listed"] += 1
        b[r["verdict"]] += 1
    counts = {k: sum(1 for r in results if r["verdict"] == k) for k in (PRESENT, ABSENT, REVIEW, CHANGED, HIDDEN, SLIVER)}
    judged = counts[PRESENT] + counts[ABSENT] + counts[REVIEW] + counts[CHANGED]

    # ---- rework tickets
    tickets = []
    for r in results:
        if r["verdict"] in (ABSENT, CHANGED):
            if r["verdict"] == ABSENT:
                tmpl = REWORK.get(r["kind"], "Install {d} at the {loc} position.")
                action = tmpl.format(d=r["display"], loc=r["location"])
                pr = "high"
            elif r.get("sub") == "rotated":
                action = f"Re-torque {r['display']} at {r['location']}: it has rotated relative to the reference build. Check the torque stripe."
                pr = "medium"
            else:
                action = f"Inspect {r['display']} at {r['location']}: it does not match the reference build (wrong part, damage or obstruction). Replace if non-conforming."
                pr = "high"
            tickets.append({"stencil": r["stencil"], "part": r["display"], "location": r["location"], "action": action, "priority": pr,
                            "joint": r.get("joint")})
        elif r["verdict"] == REVIEW:
            tickets.append({"stencil": r["stencil"], "part": r["display"], "location": r["location"], "priority": "low",
                            "action": f"Visually confirm {r['display']} at {r['location']}: the evidence is borderline. Use the override buttons to teach the system.",
                            "joint": r.get("joint")})

    # ---- capture quality + integrity
    sil = None
    st_parts = [p for p in parts if p.structural and p.visibility == "visible"]
    if st_parts:
        sil = float(np.mean([structural[p.stencil]["silhouette"] for p in st_parts]))
    quality = quality_assess(real, audit["assembly_bbox"], sil, [p.px for p in parts if p.visibility == "visible" and not p.structural],
                             audit["min_judgeable_px"])
    integrity = forensic_assess(real_path, real, golden_path, golden)

    # ---- overall verdict
    if counts[ABSENT] or counts[CHANGED]:
        overall = "fail"
    elif counts[REVIEW]:
        overall = "review"
    else:
        overall = "pass"
    if integrity["level"] == "edited":
        overall_note = "Photo shows signs of editing. Verdict not admissible as a quality record."
    else:
        overall_note = None

    run_id = hashlib.sha1((case.id + str(real_path) + settings.key()).encode()).hexdigest()[:12]
    result = {
        "run_id": run_id, "version": __version__, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "case": case.id, "image": Path(real_path).name, "image_sha256": sha256(real_path),
        "golden": Path(golden_path).name if golden_path else None,
        "overall": overall, "overall_note": overall_note,
        "counts": counts, "judged": judged, "listed": len(results),
        "coverage": round(judged / max(len(results), 1), 3),
        "parts": results, "joints": joint_list, "bom": sorted(bom.values(), key=lambda b: b["family"]),
        "tickets": sorted(tickets, key=lambda t: {"high": 0, "medium": 1, "low": 2}[t["priority"]]),
        "geometry": geometry, "audit": audit, "registration": reg, "size_info": size_info,
        "quality": quality, "integrity": integrity, "settings": settings.__dict__,
        "timings": {**timings, "total": round(time.time() - t0, 2)},
        "image_size": [real.shape[1], real.shape[0]],
    }
    if out_dir:
        _write_assets(out_dir, real, cad, golden, parts, ev, erased, results)
    return result


def _write_assets(out_dir, real, cad, golden, parts, ev, erased, results):
    od = Path(out_dir)
    (od / "parts").mkdir(parents=True, exist_ok=True)
    H, W = real.shape[:2]
    s = 1600 / W
    cv2.imwrite(str(od / "real.jpg"), cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # annotated photo for reports: verdict-coloured outlines + labels for issues
    col = {"present": (132, 191, 47), "absent": (93, 93, 255), "changed": (255, 124, 161), "review": (52, 177, 242)}
    ann = cv2.resize(real, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for r in sorted(results, key=lambda r: -r.get("px", 0)):
        if r.get("structural") or r["verdict"] not in col:
            continue
        for poly in r.get("contour", []):
            pts = (np.array(poly, np.float32) * s).astype(np.int32)
            cv2.polylines(ann, [pts], True, col[r["verdict"]], 3, cv2.LINE_AA)
        if r["verdict"] != "present":
            x, y, w, h = [int(v * s) for v in r["bbox"]]
            label = {"absent": "MISSING", "changed": "CHANGED", "review": "REVIEW"}[r["verdict"]] + " " + r["display"][:22]
            cv2.putText(ann, label, (x + w + 6, y + 14 + 18 * (r["stencil"] % 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(ann, label, (x + w + 6, y + 14 + 18 * (r["stencil"] % 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col[r["verdict"]], 1, cv2.LINE_AA)
    cv2.imwrite(str(od / "annotated.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(od / "cad.jpg"), cv2.resize(cad, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if golden is not None:
        d = cv2.absdiff(real, golden).max(2)
        heat = cv2.applyColorMap(np.clip(d * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(od / "diff.jpg"), cv2.resize(heat, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 80])
    for p in parts:
        if p.stencil not in ev:
            continue
        X0, Y0, X1, Y1 = ev[p.stencil]["roi"]

        def save(name, img):
            h, w = img.shape[:2]
            k = 260 / max(h, w)
            cv2.imwrite(str(od / "parts" / f"{p.stencil}_{name}.jpg"),
                        cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        rc = real[Y0:Y1, X0:X1].copy()
        cc = cad[Y0:Y1, X0:X1].copy()
        m = p.full_mask(real.shape)[Y0:Y1, X0:X1]
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cc2 = cc.copy()
        cv2.drawContours(cc2, cs, -1, (80, 220, 255), max(1, int(max(cc.shape[:2]) / 160)))
        save("real", rc)
        save("cad", cc2)
        save("erased", erased[p.stencil])
        if golden is not None:
            save("golden", golden[Y0:Y1, X0:X1])
