"""Trained presence verifier — learned from defects the system invents itself.

Training data never includes a photo of a real defect:
  positives  = parts on known-good photos, under photometric augmentation
               (exposure, gamma, blur, sensor noise, JPEG re-compression);
  negatives  = the same parts erased with the surface model (clean surface)
               or erased leaving an empty bore (what a missing bolt looks like).
Operator corrections from the UI are appended as extra labelled examples.

The model is a standardised logistic regression: small, calibrated, and its
weights are printed in the UI so a reviewer can see what it relies on.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["something", "shape", "peer", "has_peer", "log_de_over_null", "de_over_ref",
            "edge_recall", "rule", "glare", "log_px", "is_nut", "is_bolt", "is_washer"]
THRESHOLDS = {"present": 0.6, "absent": 0.4}
MODEL_PATH = Path(os.environ.get("CADSIGHT_MODEL", Path(__file__).resolve().parent.parent / "models" / "verifier.joblib"))
FEEDBACK_PATH = MODEL_PATH.parent / "feedback.jsonl"
_cache = {"mtime": None, "model": None}


def get_model():
    try:
        mt = MODEL_PATH.stat().st_mtime
    except FileNotFoundError:
        return None
    if _cache["mtime"] != mt:
        _cache["model"] = joblib.load(MODEL_PATH)
        _cache["mtime"] = mt
    return _cache["model"]


def predict(model, feats: dict) -> float:
    x = np.array([[feats[k] for k in FEATURES]], np.float32)
    return float(model["pipe"].predict_proba(x)[0, 1])


def _augment(img, rng, k):
    if k == 0:
        return img
    a = img.astype(np.float32)
    a = a * rng.uniform(0.75, 1.25) + rng.uniform(-18, 18)
    a = 255 * (np.clip(a, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.6, 1.6))
    a = a + rng.normal(0, rng.uniform(1, 5), a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    q = int(rng.uniform(55, 90))
    ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def generate(case, image_path=None, n_aug=3, seed=0, progress=None):
    """Return list of (features, label, meta) generated from one assembly."""
    from .benchmark import _erase
    from .dataset import load_partmap, read_rgb, read_stencil
    from .evidence import part_evidence
    from .geometry import segment
    from .inspect import PRESENT, Settings, _fuse
    from .parts import build_catalog

    s = Settings(use_golden=False, null_k=6, use_model=False)
    stencil = read_stencil(case.mask)
    cad = read_rgb(case.cad)
    parts, _ = build_catalog(stencil, load_partmap(case.partmap))
    clean = read_rgb(image_path or case.golden or case.reals[0])
    vis = [p for p in parts if p.visibility == "visible" and not p.structural]
    rng = np.random.default_rng(seed)
    rows = []
    # which parts are really present in this photo? (never train on a missing part as positive)
    ev0 = {p.stencil: part_evidence(clean, cad, stencil, p, None, s.null_k)[0] for p in vis}
    f0 = _fuse(parts, ev0, s)
    good = [p for p in vis if f0[p.stencil]["verdict"] == PRESENT]
    masks = {}
    for p in good:
        m = p.full_mask(stencil.shape)
        sg = segment(clean, m)
        if sg and sg["iou"] > 0.3:
            cv2.fillPoly(m, [np.array(sg["real_contour"], np.int32)], 1)
        masks[p.stencil] = cv2.dilate(m, np.ones((int(0.2 * p.radius) | 1,) * 2, np.uint8))
    total = n_aug * (1 + 2 * len(good))
    done = 0
    for k in range(n_aug):
        img = _augment(clean, rng, k)
        ev = {p.stencil: part_evidence(img, cad, stencil, p, None, s.null_k)[0] for p in vis}
        fz = _fuse(parts, ev, s)
        for p in good:
            rows.append((fz[p.stencil]["features"], 1, {"case": case.id, "part": p.display, "defect": "none", "aug": k}))
        done += 1
        for p in good:
            for mode in ("erase", "hole"):
                if mode == "hole" and p.kind not in ("nut", "bolt"):
                    continue
                mod = _erase(img, masks[p.stencil], hole=(mode == "hole"), r=p.radius, centroid=p.centroid,
                             labels=stencil, own=p.stencil)
                e2 = dict(ev)
                e2[p.stencil] = part_evidence(mod, cad, stencil, p, None, s.null_k)[0]
                f2 = _fuse(parts, e2, s)[p.stencil]
                rows.append((f2["features"], 0, {"case": case.id, "part": p.display, "defect": mode, "aug": k}))
            done += 2
            if progress:
                progress(min(0.99, done / total), f"{case.id}: aug {k} · {p.display}")
    return rows


def load_feedback():
    rows = []
    if FEEDBACK_PATH.exists():
        for line in FEEDBACK_PATH.read_text().splitlines():
            try:
                d = json.loads(line)
                if d.get("features") and d.get("label") in (0, 1):
                    rows.append((d["features"], int(d["label"]), {"case": d.get("case"), "part": d.get("part"), "defect": "operator"}))
            except json.JSONDecodeError:
                pass
    return rows


def fit(rows):
    X = np.array([[r[0][k] for k in FEATURES] for r in rows], np.float32)
    y = np.array([r[1] for r in rows])
    w = np.ones(len(y))
    w[[i for i, r in enumerate(rows) if r[2].get("defect") == "operator"]] = 5.0   # trust the human
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000, class_weight="balanced"))
    pipe.fit(X, y, logisticregression__sample_weight=w)
    return pipe


def evaluate(pipe, rows):
    if not rows:
        return None
    X = np.array([[r[0][k] for k in FEATURES] for r in rows], np.float32)
    y = np.array([r[1] for r in rows])
    p = pipe.predict_proba(X)[:, 1]
    pred = np.where(p >= THRESHOLDS["present"], 1, np.where(p <= THRESHOLDS["absent"], 0, -1))
    decided = pred >= 0
    acc = float((pred[decided] == y[decided]).mean()) if decided.any() else None
    neg = y == 0
    pos = y == 1
    return {
        "n": int(len(y)), "accuracy_decided": None if acc is None else round(acc, 3),
        "review_rate": round(float((~decided).mean()), 3),
        "missing_caught": round(float((pred[neg] == 0).mean()), 3) if neg.any() else None,
        "missing_flagged": round(float((pred[neg] != 1).mean()), 3) if neg.any() else None,
        "false_reject": round(float((pred[pos] == 0).mean()), 3) if pos.any() else None,
        "false_flag": round(float((pred[pos] != 1).mean()), 3) if pos.any() else None,
    }


def train(cases, n_aug=3, progress=None, save=True):
    t0 = time.time()
    per_case = {}
    for i, c in enumerate(cases):
        cb = (lambda f, msg, i=i: progress((i + f) / (len(cases) + 0.2), msg)) if progress else None
        per_case[c.id] = generate(c, n_aug=n_aug, seed=i, progress=cb)
    # leave-one-assembly-out: does it generalise to an assembly it has never seen?
    loao = {}
    if len(per_case) > 1:
        for cid in per_case:
            tr = [r for k, v in per_case.items() if k != cid for r in v]
            loao[cid] = evaluate(fit(tr), per_case[cid])
    rows = [r for v in per_case.values() for r in v]
    fb = load_feedback()
    pipe = fit(rows + fb)
    lr = pipe.named_steps["logisticregression"]
    weights = sorted(zip(FEATURES, lr.coef_[0].round(3).tolist()), key=lambda t: -abs(t[1]))
    model = {
        "pipe": pipe, "features": FEATURES, "weights": weights,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_samples": len(rows), "n_feedback": len(fb),
        "positives": int(sum(r[1] for r in rows)), "negatives": int(sum(1 - r[1] for r in rows)),
        "cases": list(per_case), "leave_one_assembly_out": loao,
        "train_fit": evaluate(pipe, rows), "seconds": round(time.time() - t0, 1),
    }
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        _cache["mtime"] = None
    if progress:
        progress(1.0, "trained")
    return model


def info():
    m = get_model()
    if m is None:
        return None
    return {k: v for k, v in m.items() if k != "pipe"}


def add_feedback(record: dict):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    import sys
    from .dataset import discover
    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    m = train(discover(root), progress=lambda f, msg: print(f"\r{f*100:5.1f}% {msg[:70]:70}", end=""))
    print()
    print(json.dumps({k: v for k, v in m.items() if k != "pipe"}, indent=1, default=str))
