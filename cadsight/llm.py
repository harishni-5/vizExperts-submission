"""AI copilot: grounded explanations, Q&A, rework briefs, and a vision second opinion.

Providers (all reachable with free tiers, chosen by which key is set):
  GEMINI_API_KEY    -> Google Gemini (free tier; text + vision)
  GROQ_API_KEY      -> Groq (free tier; Llama 3.3 text, Llama 4 Scout vision)
  ANTHROPIC_API_KEY -> Claude
  none              -> offline grounded copilot (deterministic, always available)

The LLM never decides a verdict. It only explains, summarises and drafts
instructions from the inspection record it is given, and that record is
passed in full, so answers stay grounded. The vision second opinion is
advisory and is shown next to (never instead of) the measured evidence.
"""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import httpx

SETTINGS_PATH = Path(__file__).resolve().parent.parent / "models" / "llm_settings.json"
TIMEOUT = 45

SYSTEM = (
    "You are CADSight Copilot, an assistant for shop-floor quality inspectors. "
    "You are given an inspection record (JSON) produced by a computer-vision system that compares a real photo "
    "of an assembly against its CAD model. Answer ONLY from that record. Be concise, concrete and practical: "
    "name parts by their display name and location. Never invent measurements. If something is 'not_visible', "
    "say it cannot be verified from this viewpoint and needs another photo; never call it missing. "
    "Verdicts: present, absent, changed (present but differs from the golden sample), review (borderline), "
    "not_visible, too_small."
)


def _settings():
    s = {}
    if SETTINGS_PATH.exists():
        try:
            s = json.loads(SETTINGS_PATH.read_text())
        except json.JSONDecodeError:
            s = {}
    return s


def save_settings(provider: str | None, key: str | None, model: str | None = None):
    s = _settings()
    if provider:
        s["provider"] = provider
    if key is not None:
        s.setdefault("keys", {})[provider or s.get("provider", "gemini")] = key
    if model is not None:
        s.setdefault("models", {})[provider or s.get("provider", "gemini")] = model
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(s))
    try:
        os.chmod(SETTINGS_PATH, 0o600)
    except OSError:
        pass


def _key(provider):
    env = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[provider]
    return os.environ.get(env) or _settings().get("keys", {}).get(provider)


DEFAULT_MODELS = {
    "gemini": ("gemini-2.5-flash", "gemini-2.5-flash"),
    "groq": ("llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct"),
    "anthropic": ("claude-haiku-5-5", "claude-haiku-5-5"),
}


def active_provider():
    pref = _settings().get("provider")
    order = [pref] if pref else []
    order += [p for p in ("gemini", "groq", "anthropic") if p not in order]
    for p in order:
        if p and _key(p):
            return p
    return None


def status():
    p = active_provider()
    return {"provider": p or "offline", "configured": {k: bool(_key(k)) for k in DEFAULT_MODELS},
            "model": (_settings().get("models", {}).get(p) or DEFAULT_MODELS[p][0]) if p else "grounded rules"}


def _model(p, vision=False):
    custom = _settings().get("models", {}).get(p)
    return custom or DEFAULT_MODELS[p][1 if vision else 0]


def chat(messages: list[dict], images: list[bytes] | None = None, max_tokens=700) -> str:
    """messages: [{'role':'user'|'assistant','content':str}]. First system prompt is implicit."""
    p = active_provider()
    if p is None:
        raise RuntimeError("no provider")
    key = _key(p)
    vision = bool(images)
    if p == "gemini":
        contents = []
        for i, m in enumerate(messages):
            parts = [{"text": m["content"]}]
            if vision and i == len(messages) - 1:
                parts += [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in images]
            contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{_model(p, vision)}:generateContent",
                       headers={"x-goog-api-key": key}, timeout=TIMEOUT,
                       json={"system_instruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                             "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.2}})
        r.raise_for_status()
        return "".join(pt.get("text", "") for pt in r.json()["candidates"][0]["content"]["parts"])
    if p == "groq":
        msgs = [{"role": "system", "content": SYSTEM}]
        for i, m in enumerate(messages):
            if vision and i == len(messages) - 1:
                content = [{"type": "text", "text": m["content"]}] + [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}} for b in images]
                msgs.append({"role": m["role"], "content": content})
            else:
                msgs.append(m)
        r = httpx.post("https://api.groq.com/openai/v1/chat/completions", timeout=TIMEOUT,
                       headers={"Authorization": f"Bearer {key}"},
                       json={"model": _model(p, vision), "messages": msgs, "max_tokens": max_tokens, "temperature": 0.2})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    if p == "anthropic":
        msgs = []
        for i, m in enumerate(messages):
            if vision and i == len(messages) - 1:
                content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(b).decode()}} for b in images]
                content.append({"type": "text", "text": m["content"]})
                msgs.append({"role": m["role"], "content": content})
            else:
                msgs.append(m)
        r = httpx.post("https://api.anthropic.com/v1/messages", timeout=TIMEOUT,
                       headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                       json={"model": _model(p, vision), "system": SYSTEM, "messages": msgs, "max_tokens": max_tokens})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    raise RuntimeError(p)


# --------------------------------------------------------------- grounding
def compact_record(res: dict) -> dict:
    """The part of an inspection that an LLM needs (small enough for free tiers)."""
    parts = []
    for p in res["parts"]:
        d = {"name": p["display"], "cad_name": p["name"], "kind": p["kind"], "location": p.get("location"),
             "verdict": p["verdict"], "confidence": p.get("confidence"), "joint": p.get("joint")}
        if p.get("sub"):
            d["detail"] = p["sub"]
        if p.get("reasons"):
            d["evidence"] = p["reasons"][:3]
        if p.get("geometry"):
            d["geometry"] = {k: p["geometry"][k] for k in ("status", "differential_pct", "scale_err_pct")}
        parts.append(d)
    return {
        "image": res["image"], "overall": res["overall"], "overall_note": res.get("overall_note"),
        "counts": res["counts"], "coverage": res["coverage"], "golden_reference": res.get("golden"),
        "fastener_stacks": res["joints"], "rework_tickets": res["tickets"],
        "capture_quality": {"score": res["quality"]["score"], "verdict": res["quality"]["verdict"],
                            "issues": [c["label"] + ": " + c["advice"] for c in res["quality"]["checks"] if c["status"] != "pass"]},
        "photo_integrity": {"level": res["integrity"]["level"], "findings": [f["text"] for f in res["integrity"]["findings"]]},
        "geometry_common_mode": res.get("geometry", {}).get("common_mode_note"),
        "parts": parts,
    }


def ask(res: dict, question: str, history: list[dict] | None = None) -> dict:
    rec = compact_record(res)
    if active_provider():
        msgs = list(history or [])[-6:]
        msgs.append({"role": "user", "content": f"INSPECTION RECORD:\n{json.dumps(rec)}\n\nQUESTION: {question}"})
        try:
            return {"answer": chat(msgs), "provider": status()["provider"]}
        except Exception as e:   # fall through to offline copilot, but say why
            ans = offline_answer(rec, question)
            return {"answer": ans + f"\n\n_(LLM unavailable: {str(e)[:120]}. Answered by the offline copilot.)_", "provider": "offline"}
    return {"answer": offline_answer(rec, question), "provider": "offline"}


def _by_verdict(rec, v):
    return [p for p in rec["parts"] if p["verdict"] == v]


def _fmt(ps):
    return ", ".join(f"**{p['name']}** ({p['location']})" for p in ps) or "none"


def offline_answer(rec: dict, q: str) -> str:
    """Deterministic grounded copilot: intent matching over the inspection record."""
    ql = q.lower()
    absent, changed, review = _by_verdict(rec, "absent"), _by_verdict(rec, "changed"), _by_verdict(rec, "review")
    hidden = _by_verdict(rec, "not_visible") + _by_verdict(rec, "too_small")
    # specific part mentioned?
    hit = None
    for p in rec["parts"]:
        n = p["name"].lower()
        if n in ql or (p.get("cad_name", "").lower() in ql) or re.search(r"#\s*" + re.escape(n.split("#")[-1].strip()) + r"\b", ql) and n.split("#")[0].strip().split()[0] in ql:
            hit = p
            break
    if hit:
        lines = [f"**{hit['name']}** ({hit['kind']}, {hit.get('location') or 'n/a'}) → **{hit['verdict'].replace('_', ' ')}**"
                 + (f" at {hit['confidence']*100:.0f}% confidence" if hit.get("confidence") else "") + "."]
        lines += [f"- {r}" for r in hit.get("evidence", [])]
        if hit.get("geometry"):
            g = hit["geometry"]
            lines.append(f"- Placement: {g['status'].replace('_', ' ')} (offset {g['differential_pct']}% of diameter, size error {g['scale_err_pct']}%).")
        return "\n".join(lines)
    if any(w in ql for w in ("rework", "fix", "what should", "action", "ticket", "instruction", "todo", "to do")):
        if not rec["rework_tickets"]:
            return "No rework needed: every verifiable part is present and conforming."
        return "Rework list (highest priority first):\n" + "\n".join(f"{i+1}. [{t['priority']}] {t['action']}" for i, t in enumerate(rec["rework_tickets"]))
    if any(w in ql for w in ("not visible", "hidden", "can't see", "cannot see", "coverage", "another photo", "angle", "view")):
        return (f"{len(hidden)} of {len(rec['parts'])} listed parts cannot be verified from this viewpoint "
                f"(coverage {rec['coverage']*100:.0f}%): {_fmt(hidden[:12])}{' …' if len(hidden) > 12 else ''}. "
                "These are not missing; they are occluded in the CAD view. Capture another angle to verify them.")
    if any(w in ql for w in ("edit", "fake", "tamper", "photoshop", "gimp", "integrity", "genuine", "authentic")):
        pi = rec["photo_integrity"]
        return f"Photo integrity: **{pi['level']}**.\n" + ("\n".join(f"- {f}" for f in pi["findings"]) or "- No signs of editing found.")
    if any(w in ql for w in ("quality", "blur", "retake", "lighting", "photo good")):
        cq = rec["capture_quality"]
        return f"Capture quality {cq['score']}/100 ({cq['verdict']}).\n" + ("\n".join(f"- {i}" for i in cq["issues"]) or "- No issues; the photo is fit for inspection.")
    if any(w in ql for w in ("position", "place", "location", "offset", "dimension", "size", "misplac", "geometry")):
        g = [p for p in rec["parts"] if p.get("geometry")]
        bad = [p for p in g if p["geometry"]["status"] in ("misplaced", "wrong_size")]
        s = rec.get("geometry_common_mode") or ""
        return (s + "\n" if s else "") + ("Placement issues: " + _fmt(bad) if bad else f"All {len(g)} measurable parts are within placement and size tolerance.")
    if any(w in ql for w in ("stack", "joint")):
        return "\n".join(f"- {j['id']} ({j['location']}): **{j['status']}**: " + ", ".join(f"{m['display']} {m['verdict']}" for m in j["members"]) for j in rec["fastener_stacks"]) or "No multi-part fastener stacks in this view."
    # default: summary
    c = rec["counts"]
    s = [f"**Result: {rec['overall'].upper()}** for {rec['image']}. "
         f"{c['present']} present, {c['absent']} missing, {c['changed']} changed, {c['review']} to review, "
         f"{c['not_visible'] + c['too_small']} not verifiable from this view."]
    if absent:
        s.append("Missing: " + _fmt(absent) + ".")
    if changed:
        s.append("Present but not matching the reference: " + _fmt(changed) + ".")
    if review:
        s.append("Needs a human look: " + _fmt(review) + ".")
    if rec["photo_integrity"]["level"] != "clean":
        s.append(f"⚠ Photo integrity: {rec['photo_integrity']['level']}. " + (rec["photo_integrity"]["findings"][0] if rec["photo_integrity"]["findings"] else ""))
    s.append("Ask me about a specific part, the rework list, hidden parts, placement, or photo integrity.")
    return "\n\n".join(s)


def brief(res: dict, audience: str = "operator") -> dict:
    """Shift-handover / rework brief."""
    rec = compact_record(res)
    prompt = {
        "operator": "Write a short rework brief for the assembly operator: numbered steps, plain language, where on the assembly, what to fit. Max 120 words.",
        "supervisor": "Write a 4-sentence shift report for a quality supervisor: result, defects with locations, risk, and what to watch next. Mention photo integrity if not clean.",
        "customer": "Write a short, professional conformity statement for a customer: what was verified, what could not be verified from this view, and outstanding non-conformities.",
    }[audience]
    if active_provider():
        try:
            return {"text": chat([{"role": "user", "content": f"INSPECTION RECORD:\n{json.dumps(rec)}\n\nTASK: {prompt}"}]), "provider": status()["provider"]}
        except Exception as e:
            pass
    return {"text": offline_answer(rec, "rework" if audience == "operator" else "summary"), "provider": "offline"}


def second_opinion(part: dict, crops: dict[str, bytes]) -> dict:
    """Ask a vision model whether the part is present, from CAD crop / photo crop / (golden crop)."""
    if not active_provider():
        return {"available": False, "text": "No vision provider configured. Add a free Gemini or Groq key in Settings."}
    order = [k for k in ("cad", "real", "golden") if k in crops]
    desc = {"cad": "the CAD render with the expected part outlined", "real": "the real photo at the same place",
            "golden": "a known-good reference photo"}
    q = (f"Images in order: {', '.join(desc[k] for k in order)}. The expected part is '{part['display']}' "
         f"(a {part['kind']}). In the REAL photo, is this part present? Answer as JSON: "
         '{"verdict":"present|absent|different|unsure","confidence":0-1,"why":"one sentence"}')
    try:
        txt = chat([{"role": "user", "content": q}], images=[crops[k] for k in order], max_tokens=200)
        m = re.search(r"\{.*\}", txt, re.S)
        data = json.loads(m.group(0)) if m else {"verdict": "unsure", "why": txt[:200]}
        data["available"] = True
        data["provider"] = status()["provider"]
        return data
    except Exception as e:
        return {"available": False, "text": f"Vision call failed: {str(e)[:160]}"}
