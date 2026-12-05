"""CADSight web server.  Run:  python server.py  ->  http://localhost:8000"""
from __future__ import annotations

import base64
import hashlib
import csv
import io
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cadsight import __version__, benchmark, llm, verifier
from cadsight.dataset import Case, discover, read_rgb
from cadsight.inspect import Settings, run as run_inspection

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CADSIGHT_DATA", ROOT / "data"))
UPLOADS = ROOT / "uploads"
RUNS = ROOT / "runs"
WEB = ROOT / "web"
for d in (UPLOADS, RUNS):
    d.mkdir(exist_ok=True)

app = FastAPI(title="CADSight", version=__version__)
app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/runs", StaticFiles(directory=RUNS), name="runs")

_results: dict[str, dict] = {}
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


# ---------------------------------------------------------------- cases
def all_cases() -> dict[str, Case]:
    cs = {c.id: c for c in discover(DATA)}
    for c in discover(UPLOADS):
        c.id = "upload__" + c.id
        cs[c.id] = c
    # photos uploaded into existing cases
    for cid, c in cs.items():
        extra = UPLOADS / "photos" / cid
        if extra.exists():
            for p in sorted(extra.iterdir()):
                if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp") and str(p) not in c.reals:
                    c.reals.append(str(p))
    return cs


def get_case(cid: str) -> Case:
    c = all_cases().get(cid)
    if not c:
        raise HTTPException(404, f"unknown case {cid}")
    return c


def image_path(c: Case, name: str) -> str:
    for r in c.reals:
        if Path(r).name == name:
            return r
    raise HTTPException(404, f"unknown image {name}")


@app.get("/")
def index():
    v = str(int(max(f.stat().st_mtime for f in WEB.iterdir())))
    return HTMLResponse((WEB / "index.html").read_text().replace("__V__", v), headers={"Cache-Control": "no-cache"})


@app.get("/api/cases")
def cases():
    out = []
    for c in all_cases().values():
        d = c.to_dict()
        d["reals"] = [{"name": Path(r).name, "uploaded": "uploads" in r} for r in c.reals]
        out.append(d)
    return {"cases": out, "version": __version__, "llm": llm.status(), "model": verifier.info() is not None}


@app.get("/api/thumb")
def thumb(case: str, image: str, kind: str = "real", w: int = 360):
    c = get_case(case)
    src = {"real": lambda: image_path(c, image), "cad": lambda: c.cad, "mask": lambda: c.mask}[kind]()
    cache = RUNS / "_thumbs" / f"{case}__{kind}__{Path(src).name}__{w}.jpg"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        im = cv2.imread(src, cv2.IMREAD_UNCHANGED)
        if kind == "mask":
            st = im[:, :, 2] if im.ndim == 3 else im
            rng = np.random.default_rng(3)
            lut = rng.integers(60, 255, (256, 3)).astype(np.uint8)
            lut[0] = 0
            im = lut[st]
        elif im.ndim == 3 and im.shape[2] == 4:
            im = im[:, :, :3]
        s = w / im.shape[1]
        cv2.imwrite(str(cache), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return FileResponse(cache, headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------- inspection
class InspectReq(BaseModel):
    case: str
    image: str
    use_golden: bool = True
    use_model: bool = True
    px_per_mm: float | None = None
    position_tol_pct: float = 20.0
    scale_tol_pct: float = 25.0
    force: bool = False


def _load_result(run_id: str) -> dict:
    if run_id in _results:
        return _results[run_id]
    p = RUNS / run_id / "result.json"
    if p.exists():
        _results[run_id] = json.loads(p.read_text())
        return _results[run_id]
    raise HTTPException(404, "unknown run")


def _settings_from(req: InspectReq) -> Settings:
    return Settings(use_golden=req.use_golden, use_model=req.use_model, px_per_mm=req.px_per_mm,
                    position_tol_pct=req.position_tol_pct, scale_tol_pct=req.scale_tol_pct)


@app.post("/api/inspect")
async def inspect(req: InspectReq):
    return await run_in_threadpool(do_inspect, req)


def do_inspect(req: InspectReq) -> dict:
    c = get_case(req.case)
    path = image_path(c, req.image)
    s = _settings_from(req)
    model = verifier.info()
    tag = f"{c.id}|{path}|{os.path.getmtime(path)}|{s.key()}|{model['trained_at'] if model else ''}"
    run_id = hashlib.sha1(tag.encode()).hexdigest()[:12]
    rdir = RUNS / run_id
    if not req.force and (rdir / "result.json").exists():
        return _load_result(run_id)
    res = run_inspection(c, path, s, str(rdir))
    res["run_id"] = run_id
    res["model"] = {k: model[k] for k in ("trained_at", "n_samples", "weights")} if model else None
    (rdir / "result.json").write_text(json.dumps(res, default=str))
    _results[run_id] = res
    with open(RUNS / "audit.jsonl", "a") as f:
        f.write(json.dumps({"run_id": run_id, "timestamp": res["timestamp"], "case": c.id, "image": res["image"],
                            "sha256": res["image_sha256"], "overall": res["overall"], "counts": res["counts"],
                            "integrity": res["integrity"]["level"], "quality": res["quality"]["score"],
                            "settings": res["settings"], "version": __version__}) + "\n")
    return res


@app.get("/api/run/{run_id}")
def get_run(run_id: str):
    return _load_result(run_id)


@app.get("/api/history")
def history():
    p = RUNS / "audit.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    return {"runs": rows[::-1][:200]}


# ---------------------------------------------------------------- uploads
@app.post("/api/upload_photo")
async def upload_photo(case: str = Form(...), file: UploadFile = File(...)):
    c = get_case(case)
    d = UPLOADS / "photos" / c.id
    d.mkdir(parents=True, exist_ok=True)
    name = f"BG_upload_{int(time.time())}_{Path(file.filename or 'photo.jpg').stem[:40]}{Path(file.filename or '.jpg').suffix.lower() or '.jpg'}"
    data = await file.read()
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise HTTPException(400, "not an image")
    (d / name).write_bytes(data)
    return {"case": c.id, "image": name}


@app.post("/api/upload_case")
async def upload_case(name: str = Form(...), cad: UploadFile = File(...), mask: UploadFile = File(...),
                      partmap: UploadFile = File(...), photo: UploadFile = File(...)):
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_")[:40] or f"case{int(time.time())}"
    d = UPLOADS / safe
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f, fname in ((cad, "FG_00"), (mask, "Mask_00_00"), (partmap, "0000"), (photo, "BG_00")):
        ext = Path(f.filename or "").suffix.lower() or (".json" if fname == "0000" else ".png")
        (d / (fname + ext)).write_bytes(await f.read())
    try:
        json.loads((d / "0000.json").read_text())
    except Exception:
        shutil.rmtree(d)
        raise HTTPException(400, "part map must be JSON")
    return {"case": "upload__" + safe}


# ---------------------------------------------------------------- feedback / learning
class FeedbackReq(BaseModel):
    run_id: str
    stencil: int
    label: str   # present | absent


@app.post("/api/feedback")
def feedback(req: FeedbackReq):
    res = _load_result(req.run_id)
    part = next((p for p in res["parts"] if p["stencil"] == req.stencil), None)
    if not part or "features" not in part:
        raise HTTPException(400, "part has no evidence to learn from")
    verifier.add_feedback({"run_id": req.run_id, "case": res["case"], "image": res["image"], "stencil": req.stencil,
                           "part": part["display"], "label": 1 if req.label == "present" else 0,
                           "system_verdict": part["verdict"], "features": part["features"], "ts": time.time()})
    part["operator"] = req.label
    n = len(verifier.load_feedback())
    return {"ok": True, "feedback_count": n,
            "message": f"Recorded. {n} operator correction(s) stored; they count 5× when you retrain."}


# ---------------------------------------------------------------- background jobs
def _start_job(kind, fn):
    jid = uuid.uuid4().hex[:10]
    _jobs[jid] = {"id": jid, "kind": kind, "progress": 0.0, "message": "starting", "status": "running", "result": None}

    def prog(f, msg):
        _jobs[jid]["progress"] = round(float(f), 3)
        _jobs[jid]["message"] = msg

    def target():
        try:
            _jobs[jid]["result"] = fn(prog)
            _jobs[jid]["status"] = "done"
            _jobs[jid]["progress"] = 1.0
        except Exception as e:   # surface errors to the UI
            import traceback
            traceback.print_exc()
            _jobs[jid]["status"] = "error"
            _jobs[jid]["message"] = str(e)
    threading.Thread(target=target, daemon=True).start()
    return {"job": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in _jobs:
        raise HTTPException(404)
    return _jobs[jid]


@app.post("/api/train")
def train(n_aug: int = 3):
    def fn(prog):
        m = verifier.train(list(all_cases().values()), n_aug=n_aug, progress=prog)
        return {k: v for k, v in m.items() if k != "pipe"}
    return _start_job("train", fn)


@app.get("/api/model")
def model_info():
    return {"model": verifier.info(), "feedback": len(verifier.load_feedback())}


@app.post("/api/benchmark")
def run_benchmark(case: str, image: str | None = None):
    c = get_case(case)
    path = image_path(c, image) if image else None

    def fn(prog):
        r = benchmark.run(c, path, progress=prog)
        (RUNS / f"benchmark_{c.id}.json").write_text(json.dumps(r))
        return r
    return _start_job("benchmark", fn)


@app.get("/api/benchmark/{case}")
def last_benchmark(case: str):
    p = RUNS / f"benchmark_{case}.json"
    return json.loads(p.read_text()) if p.exists() else None


@app.post("/api/batch")
def batch(case: str, use_golden: bool = True):
    c = get_case(case)

    def fn(prog):
        rows = []
        for i, r in enumerate(c.reals):
            prog(i / len(c.reals), f"inspecting {Path(r).name}")
            res = do_inspect(InspectReq(case=c.id, image=Path(r).name, use_golden=use_golden))
            rows.append({"image": res["image"], "run_id": res["run_id"], "overall": res["overall"], "counts": res["counts"],
                         "integrity": res["integrity"]["level"], "quality": res["quality"]["score"],
                         "verdicts": {p["stencil"]: p["verdict"] for p in res["parts"]}})
        parts = [{"stencil": p["stencil"], "display": p["display"], "visibility": p["visibility"]} for p in res["parts"]]
        return {"case": c.id, "images": rows, "parts": parts}
    return _start_job("batch", fn)


# ---------------------------------------------------------------- AI copilot
class AskReq(BaseModel):
    run_id: str
    question: str
    history: list[dict] | None = None


@app.post("/api/ask")
async def ask(req: AskReq):
    res = _load_result(req.run_id)
    return await run_in_threadpool(llm.ask, res, req.question, req.history)


@app.post("/api/brief")
async def brief(run_id: str, audience: str = "operator"):
    return await run_in_threadpool(llm.brief, _load_result(run_id), audience)


@app.post("/api/second_opinion")
async def second_opinion(run_id: str, stencil: int):
    res = _load_result(run_id)
    part = next(p for p in res["parts"] if p["stencil"] == stencil)
    crops = {}
    for k in ("cad", "real", "golden"):
        f = RUNS / run_id / "parts" / f"{stencil}_{k}.jpg"
        if f.exists():
            crops[k] = f.read_bytes()
    return await run_in_threadpool(llm.second_opinion, part, crops)


class LLMReq(BaseModel):
    provider: str
    key: str | None = None
    model: str | None = None


@app.get("/api/llm")
def llm_status():
    return llm.status()


@app.post("/api/llm")
def llm_set(req: LLMReq):
    if req.provider not in ("gemini", "groq", "anthropic"):
        raise HTTPException(400, "provider must be gemini, groq or anthropic")
    llm.save_settings(req.provider, req.key, req.model)
    return llm.status()


# ---------------------------------------------------------------- exports
@app.get("/api/export/{run_id}.json")
def export_json(run_id: str):
    res = _load_result(run_id)
    return Response(json.dumps(res, indent=1, default=str), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="cadsight_{run_id}.json"'})


@app.get("/api/export/{run_id}.csv")
def export_csv(run_id: str):
    res = _load_result(run_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["stencil", "cad_name", "display", "kind", "location", "joint", "verdict", "detail", "confidence",
                "placement", "offset_pct_diam", "size_err_pct"])
    for p in res["parts"]:
        g = p.get("geometry") or {}
        w.writerow([p["stencil"], p["name"], p["display"], p["kind"], p.get("location", ""), p.get("joint") or "",
                    p["verdict"], p.get("sub") or "", p.get("confidence") or "", g.get("status", ""),
                    g.get("differential_pct", ""), g.get("scale_err_pct", "")])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="cadsight_{run_id}.csv"'})


def _b64(path: Path):
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() if path.exists() else ""


@app.get("/api/report/{run_id}", response_class=HTMLResponse)
def report(run_id: str):
    from report import render_report
    res = _load_result(run_id)
    return render_report(res, RUNS / run_id, _b64)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
