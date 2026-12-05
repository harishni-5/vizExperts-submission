"""Self-contained printable inspection report (one HTML file, images embedded)."""
from __future__ import annotations

import html
from pathlib import Path

VCOL = {"present": "#1f9d6b", "absent": "#d64545", "changed": "#8a5cf6", "review": "#d99a1e",
        "not_visible": "#8892a0", "too_small": "#8892a0"}
VLABEL = {"present": "Present", "absent": "Missing", "changed": "Changed", "review": "Review",
          "not_visible": "Not visible", "too_small": "Too small"}


def _e(s):
    return html.escape(str(s if s is not None else ""))


def render_report(res: dict, rdir: Path, b64) -> str:
    c = res["counts"]
    overall = {"pass": ("PASS", "#1f9d6b"), "fail": ("FAIL", "#d64545"), "review": ("REVIEW", "#d99a1e")}[res["overall"]]
    rows = []
    for p in res["parts"]:
        g = p.get("geometry") or {}
        rows.append(f"""<tr><td>{p['stencil']}</td><td><b>{_e(p['display'])}</b><div class=mut>{_e(p['name'])}</div></td>
        <td>{_e(p.get('location'))}</td><td>{_e(p.get('joint') or '')}</td>
        <td><span class=pill style="background:{VCOL[p['verdict']]}">{VLABEL[p['verdict']]}{(' · ' + _e(p['sub'])) if p.get('sub') else ''}</span></td>
        <td>{'' if p.get('confidence') is None else f"{p['confidence']*100:.0f}%"}</td>
        <td>{_e(g.get('status', '').replace('_', ' '))}{f" ({g['differential_pct']}%)" if g else ''}</td></tr>""")
    defects = [p for p in res["parts"] if p["verdict"] in ("absent", "changed", "review")]
    cards = []
    for p in defects:
        imgs = "".join(f"<figure><img src='{b64(rdir / 'parts' / f'{p['stencil']}_{k}.jpg')}'><figcaption>{lab}</figcaption></figure>"
                       for k, lab in (("cad", "CAD expects"), ("real", "Photo shows"), ("erased", "If absent"), ("golden", "Golden sample"))
                       if (rdir / "parts" / f"{p['stencil']}_{k}.jpg").exists())
        reasons = "".join(f"<li>{_e(r)}</li>" for r in p.get("reasons", []))
        cards.append(f"""<div class=card><h3><span class=pill style="background:{VCOL[p['verdict']]}">{VLABEL[p['verdict']]}</span>
        {_e(p['display'])} <span class=mut>· {_e(p.get('location'))}</span></h3><div class=imgs>{imgs}</div><ul>{reasons}</ul></div>""")
    tickets = "".join(f"<li><b>[{_e(t['priority'])}]</b> {_e(t['action'])}</li>" for t in res["tickets"]) or "<li>None</li>"
    integ = res["integrity"]
    findings = "".join(f"<li>{_e(f['text'])}</li>" for f in integ["findings"]) or "<li>No signs of editing.</li>"
    q = res["quality"]
    qrows = "".join(f"<li>{_e(ch['label'])}: <b>{ch['status']}</b>. {_e(ch['advice'])}</li>" for ch in q["checks"])
    joints = "".join(f"<li><b>{j['id']}</b> ({_e(j['location'])}): {j['status']}: " + ", ".join(f"{_e(m['display'])} {VLABEL[m['verdict']].lower()}" for m in j["members"]) + "</li>" for j in res["joints"]) or "<li>None in this view</li>"
    return f"""<!doctype html><html><head><meta charset=utf-8><title>CADSight report · {_e(res['image'])}</title>
<style>
html{{background:#fff;color-scheme:light}} body{{background:#fff;font:13px/1.5 -apple-system,Segoe UI,Inter,sans-serif;color:#1b2430;margin:32px auto;max-width:980px;padding:0 20px}}
h1{{font-size:22px;margin:0}} h2{{font-size:15px;margin:28px 0 8px;border-bottom:1px solid #dde3ea;padding-bottom:4px}}
h3{{font-size:14px;margin:0 0 8px}} .mut{{color:#6b7684;font-size:11px}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #eef1f4;padding:5px 6px;text-align:left;vertical-align:top}} th{{font-size:11px;color:#6b7684;text-transform:uppercase}}
.pill{{color:#fff;border-radius:10px;padding:1px 8px;font-size:11px;font-weight:600;white-space:nowrap}}
.hdr{{display:flex;justify-content:space-between;align-items:flex-start;gap:20px}} .big{{font-size:28px;font-weight:800;color:{overall[1]}}}
.kpis{{display:flex;gap:18px;margin-top:12px}} .kpi b{{display:block;font-size:20px}} .card{{border:1px solid #dde3ea;border-radius:8px;padding:12px;margin:10px 0;break-inside:avoid}}
.imgs{{display:flex;gap:8px}} figure{{margin:0;text-align:center}} figure img{{width:150px;height:150px;object-fit:cover;border-radius:4px;border:1px solid #dde3ea}}
figcaption{{font-size:10px;color:#6b7684}} .ov img{{width:100%;border-radius:6px}} @media print{{body{{margin:0}}}}
</style></head><body>
<div class=hdr><div><h1>CADSight inspection report</h1>
<div class=mut>Run {res['run_id']} · {res['timestamp']} · engine v{res['version']} · case {_e(res['case'])}</div>
<div class=mut>Photo {_e(res['image'])} · SHA-256 {res['image_sha256'][:16]}… · golden reference: {_e(res.get('golden') or 'none (CAD-only mode)')}</div></div>
<div style="text-align:right"><div class=big>{overall[0]}</div><div class=mut>{_e(res.get('overall_note') or '')}</div></div></div>
<div class=kpis><div class=kpi><b>{c['present']}</b>present</div><div class=kpi><b style="color:#d64545">{c['absent']}</b>missing</div>
<div class=kpi><b style="color:#8a5cf6">{c['changed']}</b>changed</div><div class=kpi><b style="color:#d99a1e">{c['review']}</b>review</div>
<div class=kpi><b style="color:#8892a0">{c['not_visible'] + c['too_small']}</b>not verifiable here</div>
<div class=kpi><b>{res['coverage']*100:.0f}%</b>view coverage</div><div class=kpi><b>{q['score']}</b>capture score</div>
<div class=kpi><b>{_e(integ['level'])}</b>photo integrity</div></div>
<h2>Annotated photo</h2><div class=ov><img src="{b64(rdir / 'annotated.jpg') or b64(rdir / 'real.jpg')}"></div>
<h2>Rework actions</h2><ol>{tickets}</ol>
<h2>Findings with evidence</h2>{''.join(cards) or '<p>No defects found.</p>'}
<h2>Fastener stacks</h2><ul>{joints}</ul>
<h2>Bill of materials, part by part</h2><table><tr><th>#</th><th>Part</th><th>Location</th><th>Stack</th><th>Verdict</th><th>Conf.</th><th>Placement</th></tr>{''.join(rows)}</table>
<h2>Photo integrity</h2><ul>{findings}</ul>
<h2>Capture quality</h2><ul>{qrows}</ul>
<p class=mut>Parts marked "not visible" are occluded in this CAD viewpoint. They are neither passed nor failed and need another photo.
Verdicts are produced by measured image evidence. AI text is advisory only.</p>
</body></html>"""
