/* CADSight front-end — vanilla JS, no build step. */
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const VC = {present:"var(--ok)", absent:"var(--bad)", changed:"var(--chg)", review:"var(--rev)", not_visible:"var(--hid)", too_small:"var(--hid)"};
const VHEX = {present:"#2fbf84", absent:"#ff5d5d", changed:"#a17cff", review:"#f2b134", not_visible:"#7b8799", too_small:"#7b8799"};
const VL = {present:"Present", absent:"Missing", changed:"Changed", review:"Review", not_visible:"Not visible", too_small:"Too small"};

const S = {cases:[], caseId:null, image:null, res:null, sel:null, mode:"overlay", tab:"summary", filter:"issues",
           zoom:1, panX:0, panY:0, W:1600, H:1200, chat:[], thumbStatus:{}, swipeX:.5};

async function api(path, opts={}) {
  const r = await fetch(path, {headers: opts.body && !(opts.body instanceof FormData) ? {"Content-Type":"application/json"} : {}, ...opts});
  if (!r.ok) { let t = await r.text(); try { t = JSON.parse(t).detail || t } catch {} ; throw new Error(t) }
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
}
function toast(msg, ms=2600){ const t=$("#toast"); t.textContent=msg; t.style.display="block"; clearTimeout(t._h); t._h=setTimeout(()=>t.style.display="none", ms) }
const pct = v => v==null ? "–" : Math.round(v*100)+"%";
const chip = v => `<span class="chip c-${v}">${VL[v]||v}</span>`;

/* ------------------------------------------------------------ boot */
async function boot(){
  const d = await api("/api/cases");
  S.cases = d.cases;
  $("#caseSel").innerHTML = S.cases.map(c => `<option value="${esc(c.id)}">${esc(c.id.replace(/__/g," / "))} · ${c.reals.length} photo(s)</option>`).join("");
  const saved = JSON.parse(localStorage.getItem("cs_state")||"{}");
  S.caseId = S.cases.find(c=>c.id===saved.caseId)?.id || S.cases[0]?.id;
  $("#caseSel").value = S.caseId;
  ["tolPos","tolScale","pxmm"].forEach(k=>{ if(saved[k]!=null) $("#"+k).value = saved[k] });
  selectCase(S.caseId, saved.image);
  loadLLM();
}
function persist(){ localStorage.setItem("cs_state", JSON.stringify({caseId:S.caseId, image:S.image, tolPos:$("#tolPos").value, tolScale:$("#tolScale").value, pxmm:$("#pxmm").value})) }
const curCase = () => S.cases.find(c=>c.id===S.caseId);

function selectCase(id, img){
  S.caseId = id; S.res = null; S.sel = null; S.thumbStatus = {};
  const c = curCase();
  const pick = img && c.reals.find(r=>r.name===img) ? img : (c.reals.find(r=>r.name!==c.golden_name)?.name || c.reals[0].name);
  renderStrip(); selectImage(pick);
}
function renderStrip(){
  const c = curCase();
  $("#strip").innerHTML = c.reals.map(r => {
    const st = S.thumbStatus[r.name];
    return `<div class="thumb ${r.name===S.image?"on":""}" data-img="${esc(r.name)}">
      <img loading="lazy" src="/api/thumb?case=${encodeURIComponent(c.id)}&image=${encodeURIComponent(r.name)}&w=256">
      ${r.name===c.golden_name?'<span class="gold">GOLDEN</span>':""}
      ${st?`<span class="st" style="background:${st==="pass"?"var(--ok)":st==="fail"?"var(--bad)":"var(--rev)"}">${st.toUpperCase()}</span>`:""}
      <div class="nm">${esc(r.name)}</div></div>`}).join("") +
    `<div class="thumb add" id="addThumb">＋ add photo<br><span style="font-size:10px">or new assembly</span></div>`;
  $$("#strip .thumb[data-img]").forEach(t=>t.onclick=()=>selectImage(t.dataset.img));
  $("#addThumb").onclick = ()=>$("#mUpload").classList.add("on");
}
function selectImage(name){
  S.image = name; S.res = null; S.sel = null; persist();
  $$("#strip .thumb").forEach(t=>t.classList.toggle("on", t.dataset.img===name));
  const src = `/api/thumb?case=${encodeURIComponent(S.caseId)}&image=${encodeURIComponent(name)}&w=1600`;
  const im = $("#imgReal"); im.onload = ()=>{ if(!S.res){ S.W = im.naturalWidth; S.H = im.naturalHeight; layout(); fit(); } };
  im.src = src; $("#imgTop").style.opacity = 0; $("#ovl").innerHTML = "";
  $("#empty").style.display = "grid";
  $("#pane").innerHTML = `<div class="mut">Press <b>▶ Inspect</b> to verify <b>${esc(name)}</b> against the CAD part map.</div>` + caseIntro();
  $("#nParts").textContent = "0";
}
function caseIntro(){
  const c = curCase();
  return `<div class="sec">This assembly</div><div class="card">
   <div style="display:flex;gap:6px"><img src="/api/thumb?case=${encodeURIComponent(c.id)}&image=${encodeURIComponent(c.reals[0].name)}&kind=cad&w=200" style="width:48%;border-radius:6px">
   <img src="/api/thumb?case=${encodeURIComponent(c.id)}&image=${encodeURIComponent(c.reals[0].name)}&kind=mask&w=200" style="width:48%;border-radius:6px"></div>
   <div class="hint">CAD render and stencil mask (each colour = one part from the JSON part map).
   Golden sample: <b>${esc(c.golden_name||"none, so CAD-only mode")}</b>.</div></div>`;
}

/* ------------------------------------------------------------ run */
const STEPS = ["Registering CAD render to photo","Cleaning stencil mask (fringe removal)","Counterfactual erasure per part","Sampling bare-surface null distribution",
  "Matching CAD edges · sibling consensus","Golden-sample comparison","Trained verifier + rule ensemble","Segmenting real parts (placement)","Photo integrity & capture quality"];
async function runInspect(force=false){
  if(!S.image) return;
  $("#pipe").classList.add("on"); $("#btnRun").disabled = true;
  let i = 0; const draw = () => $("#pipeSteps").innerHTML = STEPS.map((s,k)=>`<div class="step ${k<i?"done":k===i?"on":""}"><i></i>${s}</div>`).join("");
  draw(); const timer = setInterval(()=>{ if(i<STEPS.length-1){ i++; draw() } }, 1050);
  try{
    const res = await api("/api/inspect", {method:"POST", body: JSON.stringify({case:S.caseId, image:S.image, use_golden:$("#optGolden").checked,
      use_model:$("#optModel").checked, position_tol_pct:+$("#tolPos").value||20, scale_tol_pct:+$("#tolScale").value||25,
      px_per_mm: +$("#pxmm").value || null, force})});
    i = STEPS.length; draw();
    showResult(res);
  }catch(e){ toast("Inspection failed: "+e.message, 6000) }
  finally{ clearInterval(timer); setTimeout(()=>$("#pipe").classList.remove("on"), 250); $("#btnRun").disabled = false }
}
function showResult(res){
  S.res = res; S.sel = null; S.chat = [];
  S.thumbStatus[res.image] = res.overall; renderStrip();
  S.W = res.image_size[0]; S.H = res.image_size[1];
  $("#empty").style.display = "none";
  const im = $("#imgReal"); im.src = `/runs/${res.run_id}/real.jpg`;
  layout(); fit(); setMode(S.mode); renderTab();
  $("#nParts").textContent = res.parts.filter(p=>["absent","changed","review"].includes(p.verdict)).length || res.parts.length;
}

/* ------------------------------------------------------------ viewer */
function layout(){ const c=$("#canvas"); c.style.width=S.W+"px"; c.style.height=S.H+"px"; $("#ovl").setAttribute("viewBox",`0 0 ${S.W} ${S.H}`); applyT() }
function applyT(){ $("#canvas").style.transform = `translate(${S.panX}px,${S.panY}px) scale(${S.zoom})`; $("#ovl").style.setProperty("--z", S.zoom); placeSwipe() }
function fit(){
  const st = $("#stage").getBoundingClientRect();
  let x0=0,y0=0,w=S.W,h=S.H;
  if(S.res){ const b=S.res.audit.assembly_bbox; const pad=.18; x0=Math.max(0,b[0]-b[2]*pad); y0=Math.max(0,b[1]-b[3]*pad); w=Math.min(S.W-x0,b[2]*(1+2*pad)); h=Math.min(S.H-y0,b[3]*(1+2*pad)) }
  S.zoom = Math.min(st.width/w, st.height/h)*.98; S.panX = (st.width - w*S.zoom)/2 - x0*S.zoom; S.panY = (st.height - h*S.zoom)/2 - y0*S.zoom; applyT();
}
function zoomAt(f, cx, cy){ const st=$("#stage").getBoundingClientRect(); cx ??= st.width/2; cy ??= st.height/2;
  const nz = Math.max(.05, Math.min(8, S.zoom*f)); S.panX = cx - (cx-S.panX)*nz/S.zoom; S.panY = cy - (cy-S.panY)*nz/S.zoom; S.zoom = nz; applyT() }
function focusPart(p){
  if(!p.bbox || !p.bbox[2]) return; const st=$("#stage").getBoundingClientRect();
  const [x,y,w,h]=p.bbox; const m=Math.max(w,h)*2.2; S.zoom=Math.min(st.width,st.height)/m;
  S.panX = st.width/2 - (x+w/2)*S.zoom; S.panY = st.height/2 - (y+h/2)*S.zoom; applyT();
}
(function(){
  const st=$("#stage"); let drag=null;
  st.addEventListener("wheel", e=>{ e.preventDefault(); const r=st.getBoundingClientRect(); zoomAt(e.deltaY<0?1.15:1/1.15, e.clientX-r.left, e.clientY-r.top) }, {passive:false});
  st.addEventListener("mousedown", e=>{ if(e.target.id==="swipe") return; drag={x:e.clientX,y:e.clientY,px:S.panX,py:S.panY,moved:false}; st.classList.add("drag") });
  window.addEventListener("mousemove", e=>{ if(!drag) return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y; if(Math.abs(dx)+Math.abs(dy)>3) drag.moved=true; S.panX=drag.px+dx; S.panY=drag.py+dy; applyT() });
  window.addEventListener("mouseup", ()=>{ if(drag){ st.classList.remove("drag"); st._moved = drag.moved; drag=null } });
  $("#zIn").onclick=()=>zoomAt(1.3); $("#zOut").onclick=()=>zoomAt(1/1.3); $("#zFit").onclick=fit;
  window.addEventListener("resize", ()=>{ fit() });
  // swipe handle
  const sw=$("#swipe"); let sd=false;
  sw.addEventListener("mousedown", e=>{ sd=true; e.stopPropagation() });
  window.addEventListener("mousemove", e=>{ if(!sd) return; const r=st.getBoundingClientRect(); S.swipeX=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)); placeSwipe() });
  window.addEventListener("mouseup", ()=>sd=false);
})();
function placeSwipe(){
  if(S.mode!=="swipe") return; const st=$("#stage").getBoundingClientRect(); const xs = S.swipeX*st.width;
  $("#swipe").style.left = (xs-1)+"px";
  const xc = (xs - S.panX)/S.zoom; const pctc = Math.max(0,Math.min(100, xc/S.W*100));
  $("#imgTop").style.clipPath = `inset(0 0 0 ${pctc}%)`;
}
function setMode(m){
  S.mode = m; $$("#modeSeg button").forEach(b=>b.classList.toggle("on", b.dataset.m===m));
  const top=$("#imgTop"), op=$("#opac").value/100; top.style.clipPath="none"; $("#swipe").style.display="none";
  const r=S.res;
  if(!r){ top.style.opacity=0; return }
  const src = {swipe:`/runs/${r.run_id}/cad.jpg`, ghost:`/runs/${r.run_id}/cad.jpg`, diff:`/runs/${r.run_id}/diff.jpg`,
               mask:`/api/thumb?case=${encodeURIComponent(S.caseId)}&image=${encodeURIComponent(S.image)}&kind=mask&w=1600`}[m];
  if(m==="diff" && !r.golden){ toast("Change heat needs a golden reference photo"); }
  if(src){ top.src = src; top.style.opacity = m==="swipe"?1:op } else top.style.opacity = 0;
  if(m==="swipe"){ $("#swipe").style.display="block"; placeSwipe() }
  drawOverlay();
}
function drawOverlay(){
  const r=S.res, svg=$("#ovl"); if(!r){ svg.innerHTML=""; return }
  const showL = $("#optLabels").checked; let h="";
  if(S.mode==="placement"){
    const items = r.geometry.items, byId={};
    r.parts.forEach(p=>byId[p.stencil]=p);
    items.forEach(it=>{
      const col = it.status==="ok"?VHEX.present:it.status==="low_reliability"?VHEX.not_visible:VHEX.absent;
      it.members.forEach(s=>{ (byId[s].contour||[]).forEach(poly=>{ h+=`<polygon points="${poly.map(p=>p.join(",")).join(" ")}" fill="none" stroke="#4cc2ff" stroke-dasharray="10 8" stroke-width="2" vector-effect="non-scaling-stroke" opacity=".85"/>` }) });
      h+=`<polygon points="${it.real_contour.map(p=>p.join(",")).join(" ")}" fill="${col}" fill-opacity=".12" stroke="${col}" stroke-width="2.5" vector-effect="non-scaling-stroke"/>`;
      const [cx,cy]=it.cad_centroid, k=6, dx=it.differential_px[0]*k, dy=it.differential_px[1]*k;
      h+=`<line x1="${cx}" y1="${cy}" x2="${cx+dx}" y2="${cy+dy}" stroke="${col}" stroke-width="3" vector-effect="non-scaling-stroke" marker-end="url(#arr)"/>`;
      h+=`<circle cx="${cx}" cy="${cy}" r="6" fill="#4cc2ff"/>`;
      if(showL) h+=`<text class="lbl" x="${cx+it.cad_diam_px*.55}" y="${cy}" fill="${col}" font-size="${Math.max(22,it.cad_diam_px*.16)}">${it.differential_pct}% · ${it.scale_err_pct>0?"+":""}${it.scale_err_pct}%</text>`;
    });
    svg.innerHTML = `<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="#fff"/></marker></defs>`+h;
    return;
  }
  const order = r.parts.filter(p=>p.contour&&p.contour.length).sort((a,b)=>b.px-a.px); const labelled=new Set();
  for(const p of order){
    const col = VHEX[p.verdict]; const isStruct = p.structural;
    const dim = S.sel && S.sel!==p.stencil && !isStruct;
    for(const poly of p.contour){
      h += `<polygon class="poly ${S.sel===p.stencil?"sel":""} ${dim?"dim":""}" data-s="${p.stencil}" points="${poly.map(q=>q.join(",")).join(" ")}"
        fill="${isStruct?"none":col}" stroke="${isStruct?"#4cc2ff55":col}" ${isStruct?'stroke-dasharray="14 10" style="pointer-events:none"':""}/>`;
    }
    if(showL && !isStruct && ["absent","changed","review"].includes(p.verdict) && !(p.joint && labelled.has(p.joint+p.verdict))){
      if(p.joint) labelled.add(p.joint+p.verdict);
      const [x,y,w]=p.bbox; h += `<text class="lbl" x="${x+w+12}" y="${y+20}" fill="${col}" font-size="${Math.max(26,w*.17)}">${VL[p.verdict].toUpperCase()}</text>`;
    }
  }
  if(r.integrity.alpha_box && S.mode==="overlay"){ const [x0,y0,x1,y1]=r.integrity.alpha_box;
    h+=`<rect x="${x0}" y="${y0}" width="${x1-x0}" height="${y1-y0}" fill="none" stroke="#ff5dd2" stroke-width="2" stroke-dasharray="6 6" vector-effect="non-scaling-stroke"/>`;
    if(showL) h+=`<text class="lbl" x="${x0}" y="${y0-10}" fill="#ff5dd2" font-size="26">edited pixels</text>` }
  svg.innerHTML = h;
  $$("#ovl .poly").forEach(el=>{
    el.addEventListener("mousemove", e=>{ const p=r.parts.find(q=>q.stencil==el.dataset.s); const t=$("#tip");
      t.innerHTML = `<b>${esc(p.display)}</b> ${chip(p.verdict)}<div class="mut">${esc(p.location||"")} · ${esc(p.kind)}${p.confidence!=null?" · "+pct(p.confidence)+" confidence":""}</div><div class="mut" style="margin-top:3px">${esc((p.reasons||[])[0]||"")}</div>`;
      t.style.display="block"; t.style.left=(e.clientX+14)+"px"; t.style.top=(e.clientY+14)+"px" });
    el.addEventListener("mouseleave", ()=>$("#tip").style.display="none");
    el.addEventListener("click", ()=>{ if($("#stage")._moved) return; selectPart(+el.dataset.s) });
  });
}
function selectPart(stencil, zoom=false){
  S.sel = stencil; const p = S.res.parts.find(q=>q.stencil===stencil);
  if(S.mode==="placement") setMode("overlay"); else drawOverlay();
  S.tab="parts"; S.filter = "all"; renderTab(); if(zoom) focusPart(p);
  setTimeout(()=>{ $("#pane").scrollTop = 0 }, 0);
}

/* ------------------------------------------------------------ side tabs */
$$("#tabs button").forEach(b=>b.onclick=()=>{ S.tab=b.dataset.t; renderTab() });
function renderTab(){
  $$("#tabs button").forEach(b=>b.classList.toggle("on", b.dataset.t===S.tab));
  if(!S.res){ return }
  const f = {summary:tabSummary, parts:tabParts, stacks:tabStacks, place:tabPlace, trust:tabTrust, copilot:tabCopilot}[S.tab];
  $("#pane").innerHTML = f(); bindTab();
}
function tabSummary(){
  const r=S.res, c=r.counts;
  const big = {pass:"PASS",fail:"FAIL",review:"REVIEW"}[r.overall];
  const sub = r.overall==="pass" ? "Every verifiable CAD part is present"+(r.golden?" and matches the golden sample.":".")
            : r.overall==="fail" ? `${c.absent} missing · ${c.changed} changed` : `${c.review} part(s) need a human look`;
  return `<div class="verdict ${r.overall}"><div class="big">${big}</div><div><div><b>${esc(r.image)}</b></div><div class="mut">${sub}</div>
     ${r.overall_note?`<div style="color:#ff9bd6;margin-top:3px">⚠ ${esc(r.overall_note)}</div>`:""}</div></div>
   <div class="kgrid">
     <div class="k"><b style="color:var(--ok)">${c.present}</b><span>present</span></div>
     <div class="k"><b style="color:var(--bad)">${c.absent}</b><span>missing</span></div>
     <div class="k"><b style="color:var(--chg)">${c.changed}</b><span>present but changed</span></div>
     <div class="k"><b style="color:var(--rev)">${c.review}</b><span>needs review</span></div>
     <div class="k" title="Listed in the JSON but occluded in this CAD view"><b style="color:var(--hid)">${c.not_visible+c.too_small}</b><span>not verifiable from this view</span></div>
     <div class="k"><b>${Math.round(r.coverage*100)}%</b><span>of BOM covered by this photo</span></div>
   </div>
   <div class="sec">Rework actions</div>
   ${r.tickets.length ? r.tickets.map(t=>`<div class="ticket ${t.priority}" data-s="${t.stencil}"><b>${esc(t.part)}</b> <small>· ${esc(t.location)} · ${t.priority}</small><div>${esc(t.action)}</div></div>`).join("") : `<div class="mut">Nothing to rework.</div>`}
   ${c.not_visible ? `<div class="card" style="margin-top:8px"><b>${c.not_visible} parts can't be judged from this angle.</b> <span class="mut">They're listed in the part map but hidden in this CAD view (0 clean mask pixels). CADSight reports them as <i>not verifiable</i> rather than "missing": naive pixel checks would count them as ${c.not_visible} false rejects.</span></div>`:""}
   <div class="sec">AI briefs</div>
   <div class="op"><button class="btn sm" data-brief="operator">Operator rework brief</button><button class="btn sm" data-brief="supervisor">Shift report</button><button class="btn sm" data-brief="customer">Customer conformity note</button></div>
   <div id="briefOut"></div>
   <div class="sec">Export</div>
   <div class="op"><a class="btn sm" target="_blank" href="/api/report/${r.run_id}">🖨 Printable report</a><a class="btn sm" href="/api/export/${r.run_id}.json">JSON record</a><a class="btn sm" href="/api/export/${r.run_id}.csv">CSV</a></div>
   <div class="hint">Engine v${r.version} · ${r.golden?"golden: "+esc(r.golden):"CAD-only mode"} · ${r.model?"trained verifier ("+r.model.n_samples+" synthetic samples)":"rule engine"} · ${r.timings.total}s · run ${r.run_id}</div>`;
}
function partRow(p){
  const conf = p.confidence!=null ? `<span class="bar"><i style="width:${p.confidence*100}%;background:${VC[p.verdict]}"></i></span> ${pct(p.confidence)}` : "";
  return `<div class="prow ${S.sel===p.stencil?"sel":""}" data-s="${p.stencil}"><span class="nm">${esc(p.display)}</span>${chip(p.verdict)}
     <div class="mt"><span>${esc(p.location||"—")}</span>${p.joint?`<span>stack ${p.joint}</span>`:""}<span>${conf}</span>${p.operator?`<span>✓ operator: ${p.operator}</span>`:""}</div></div>`;
}
function inspector(p){
  const r=S.res, base=`/runs/${r.run_id}/parts/${p.stencil}`;
  if(!p.evidence || p.structural){
    return `<div class="card"><div style="display:flex;justify-content:space-between;align-items:center"><b>${esc(p.display)}</b>${chip(p.verdict)}</div>
      <div class="mut mono">${esc(p.name)} · stencil ${p.stencil} · ${p.px} px (raw ${p.raw_px}, fringe removed ${p.fringe_px})</div>
      <ul class="reasons">${(p.reasons||[]).map(x=>`<li>${esc(x)}</li>`).join("")}</ul></div>`;
  }
  const sc=p.scores||{}, g=p.geometry;
  const meter=(lab,v,col)=> v==null?"":`<div class="meter"><span>${lab}</span><span class="bar"><i style="width:${Math.min(100,v*100/1.25*1.25)}%;background:${col}"></i></span><span>${(+v).toFixed(2)}</span></div>`;
  return `<div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px"><b style="font-size:14px">${esc(p.display)}</b><span>${chip(p.verdict)} ${p.sub?`<span class="mut">${esc(p.sub)}</span>`:""}</span></div>
    <div class="mut mono">${esc(p.name)} · stencil ${p.stencil} · ${esc(p.location)} ${p.joint?"· stack "+p.joint:""}</div>
    <div class="crops">
      <figure><img src="${base}_cad.jpg"><figcaption>CAD expects</figcaption></figure>
      <figure><img src="${base}_real.jpg"><figcaption>Photo shows</figcaption></figure>
      <figure><img src="${base}_erased.jpg"><figcaption>"If absent" (counterfactual)</figcaption></figure>
      ${r.golden?`<figure><img src="${base}_golden.jpg"><figcaption>Golden sample</figcaption></figure>`:`<figure style="display:grid;place-items:center;border:1px dashed var(--line2);border-radius:6px;aspect-ratio:1"><span class="mut" style="font-size:10px;padding:4px">no golden<br>(CAD-only)</span></figure>`}
    </div>
    ${meter("Something there", sc.something, "var(--acc)")}${meter("CAD outline match", sc.shape, "var(--acc)")}${meter("Sibling consensus", sc.peer, "var(--acc)")}
    ${meter("Rule engine P", sc.rule_p, "#7aa2ff")}${meter("Trained model P", sc.model_p, "#a17cff")}
    ${meter("Combined presence", p.presence, VC[p.verdict])}
    <ul class="reasons">${(p.reasons||[]).map(x=>`<li>${esc(x)}</li>`).join("")}</ul>
    ${g?`<div class="mut">Placement: <b style="color:var(--tx)">${g.status.replace("_"," ")}</b> · offset ${g.differential_pct}% of Ø · size ${g.scale_err_pct>0?"+":""}${g.scale_err_pct}% · IoU ${g.iou}</div>`:""}
    <div class="op">
      <button class="btn sm" data-fb="present">✓ Actually present</button><button class="btn sm" data-fb="absent">✗ Actually missing</button>
      <button class="btn sm" id="btnSO">✦ AI second opinion</button><button class="btn sm" id="btnAskPart">Ask copilot</button><button class="btn sm" id="btnZoom">⌖ Zoom to part</button>
    </div><div id="soOut"></div>
    <div class="hint">Corrections are stored as labelled examples and weigh 5× the next time the verifier is retrained (Model page).</div></div>`;
}
function tabParts(){
  const r=S.res; const F={all:()=>true, issues:p=>["absent","changed","review"].includes(p.verdict), present:p=>p.verdict==="present", hidden:p=>["not_visible","too_small"].includes(p.verdict)};
  const rank={absent:0,changed:1,review:2,present:3,too_small:4,not_visible:5};
  let list = r.parts.filter(F[S.filter]).sort((a,b)=>rank[a.verdict]-rank[b.verdict] || a.stencil-b.stencil);
  const sel = S.sel!=null ? r.parts.find(p=>p.stencil===S.sel) : null;
  const n = k => r.parts.filter(F[k]).length;
  return `${sel?inspector(sel):""}
   <div class="fl">${["issues","all","present","hidden"].map(k=>`<button data-f="${k}" class="${S.filter===k?"on":""}">${{issues:"Issues",all:"All",present:"Present",hidden:"Not verifiable"}[k]} (${n(k)})</button>`).join("")}</div>
   ${list.length?list.map(partRow).join(""):`<div class="mut">No parts in this filter${S.filter==="issues"?". Nothing to fix 🎉":""}.</div>`}`;
}
function tabStacks(){
  const r=S.res;
  const stacks = r.joints.map(j=>`<div class="card"><div style="display:flex;justify-content:space-between"><b>Stack ${j.id} · ${esc(j.location)}</b>
     <span class="chip c-${{complete:"present",empty:"absent",incomplete:"changed",review:"review"}[j.status]}">${j.status}</span></div>
     <div class="op">${j.members.map(m=>`<span style="cursor:pointer" data-s="${m.stencil}">${chip(m.verdict)} <span class="mut">${esc(m.display)}</span></span>`).join(" ")}</div></div>`).join("")
     || `<div class="mut">No multi-part fastener stacks in this view.</div>`;
  const bom = `<table class="t"><tr><th>Family</th><th>Listed</th><th style="color:var(--ok)">✓</th><th style="color:var(--bad)">✗</th><th style="color:var(--chg)">≠</th><th style="color:var(--rev)">?</th><th style="color:var(--hid)">hidden</th></tr>
     ${r.bom.map(b=>`<tr><td>${esc(b.family)}</td><td>${b.listed}</td><td>${b.present||""}</td><td>${b.absent||""}</td><td>${b.changed||""}</td><td>${b.review||""}</td><td>${(b.not_visible+b.too_small)||""}</td></tr>`).join("")}</table>`;
  const a=r.audit;
  return `<div class="sec" style="margin-top:0">Fastener stacks (auto-grouped)</div><div class="hint" style="margin:-4px 0 8px">Concentric parts (washer + nut/bolt head) are grouped automatically, so a stack with a washer but no nut is reported as <b>incomplete</b>, not just as two unrelated rows.</div>${stacks}
    <div class="sec">Bill of materials roll-up</div>${bom}
    <div class="sec">Part-map &amp; mask audit</div><div class="card">
    <div>${a.listed} parts listed · <b>${a.visible}</b> visible · ${a.sliver} slivers · <b>${a.hidden}</b> hidden in this view</div>
    <div>${a.fringe_px_removed.toLocaleString()} stray anti-aliasing pixels removed from ${a.parts_with_fringe.length} part masks</div>
    ${a.unlisted_stencil_values.length?`<div style="color:var(--rev)">Stencil values without a JSON entry: ${a.unlisted_stencil_values.join(", ")}</div>`:""}
    <div class="hint">CAD stencil exports leave 1–3 px fringes on the silhouettes of other parts. Taken at face value, those fringes make hidden parts look visible and inflate bounding boxes. Removing them is what makes the "not visible" call trustworthy.</div></div>`;
}
function tabPlace(){
  const g=S.res.geometry;
  const rows = g.items.map(it=>`<tr data-s="${it.members[0]}" style="cursor:pointer"><td>${esc(it.label)}<div class="mut">${esc(it.location)}</div></td>
     <td><span class="chip c-${{ok:"present",misplaced:"absent",wrong_size:"changed",low_reliability:"not_visible"}[it.status]}">${it.status.replace("_"," ")}</span></td>
     <td>${it.differential_pct}%${it.differential_mm!=null?`<div class="mut">${it.differential_mm} mm</div>`:""}</td><td>${it.scale_err_pct>0?"+":""}${it.scale_err_pct}%</td><td>${it.iou}</td></tr>`).join("");
  return `<div class="card"><b>Problem 2 prototype: location &amp; size vs CAD</b>
    <div class="hint">Each present part / stack is segmented in the photo (GrabCut seeded by the CAD silhouette) and compared with its CAD footprint.
    The offset shared by all parts is <b>camera-pose error</b> and is removed. Only the remainder is judged as misplacement.</div></div>
    <div class="card"><b>Common-mode (camera) offset:</b> ${g.common_mode_px.join(", ")} px<div class="mut">${esc(g.common_mode_note)}</div></div>
    <table class="t"><tr><th>Part / stack</th><th>Status</th><th>Offset (Ø%)</th><th>Size</th><th>IoU</th></tr>${rows}</table>
    <div class="hint">Tolerance: position ≤ ${g.tolerance_pct}% of part diameter, size ±${g.scale_tolerance_pct}% (Settings). Switch the viewer to <b>Placement</b> to see the CAD footprint (dashed), the real outline, and offset arrows magnified 6×.
    The self-test on the Model page measures how accurately injected displacements are recovered.</div>
    <div class="op"><button class="btn sm" id="goPlace">Show placement view</button><button class="btn sm" id="goArch">Full Problem 2 architecture →</button></div>`;
}
function tabTrust(){
  const r=S.res, q=r.quality, it=r.integrity;
  const ringCol = q.score>=75?"var(--ok)":q.score>=50?"var(--rev)":"var(--bad)";
  const lvl = {clean:["var(--ok)","Clean"],suspicious:["var(--rev)","Suspicious"],edited:["var(--bad)","Edited"]}[it.level];
  const sw = it.metadata.software||[];
  return `<div class="sec" style="margin-top:0">Capture quality: judged before the parts</div>
    <div class="gauge"><div class="ring" style="background:conic-gradient(${ringCol} ${q.score*3.6}deg, var(--line) 0)"><div style="background:var(--bg2);width:50px;height:50px;border-radius:50%;display:grid;place-items:center">${q.score}</div></div>
    <div><b style="text-transform:uppercase">${q.verdict}</b><div class="mut">A bad photo is caught while the technician is still at the station, not after the report bounces.</div></div></div>
    ${q.checks.map(c=>`<div class="chk"><span class="ic ${c.status}-ic">${c.status==="pass"?"✓":c.status==="warn"?"!":"✗"}</span><div><b>${esc(c.label)}</b> <span class="mut mono">${esc(typeof c.value==="object"?JSON.stringify(c.value):c.value)}</span><div class="mut">${esc(c.advice)}</div></div></div>`).join("")}
    <div class="sec">Photo integrity: is this evidence genuine?</div>
    <div class="verdict" style="border-color:${lvl[0]};background:transparent;padding:10px"><div class="big" style="color:${lvl[0]};font-size:18px">${lvl[1]}</div>
     <div class="mut">An AI verdict on a doctored photo is worse than no verdict. Regulators have suspended installers for faked verification photos.</div></div>
    <div style="margin-top:8px">${it.findings.map(f=>`<div class="find ${f.severity}"><b>${f.code}</b><div>${esc(f.text)}</div></div>`).join("") || `<div class="mut">No editing traces, no transparency anomalies.</div>`}</div>
    <div class="hint">Metadata blocks: ${esc((it.metadata.keys||[]).join(", ")||"none")} ${sw.length?"· software: "+esc(sw.join(", ")):""}</div>
    <div class="sec">Registration</div><div class="mut mono">${esc(JSON.stringify(r.registration))}</div>`;
}
function tabCopilot(){
  const prov = S.llm?.provider || "offline";
  const sugs = ["Summarise this inspection","What should the operator fix?","Why is a part flagged?","Which parts can't be verified from this angle?","Is this photo genuine?","Are parts in the right place?"];
  return `<div class="chat"><div class="mut" style="margin-bottom:6px">✦ Copilot · <b>${esc(prov)}</b>${prov==="offline"?' · <a href="#" id="goSettings">add a free Gemini/Groq key</a> for full LLM answers':""}. It answers only from this inspection record.</div>
    <div class="msgs" id="msgs">${S.chat.map(m=>`<div class="msg ${m.role==="user"?"u":"a"}">${md(m.content)}${m.provider?`<div class="pv">${esc(m.provider)}</div>`:""}</div>`).join("")}</div>
    <div class="sugs">${sugs.map(s=>`<button data-q="${esc(s)}">${esc(s)}</button>`).join("")}</div>
    <div class="ask"><input type="text" id="askIn" placeholder="Ask about this inspection…"><button class="btn pri" id="askGo">Send</button></div></div>`;
}
function md(t){ return esc(t).replace(/\*\*(.+?)\*\*/g,"<b>$1</b>").replace(/_\((.+?)\)_/g,"<i>($1)</i>").replace(/^- /gm,"• ") }
async function ask(q){
  if(!q) return; S.chat.push({role:"user", content:q}); renderTab();
  $("#msgs").insertAdjacentHTML("beforeend", `<div class="msg a" id="thinking">…</div>`); $("#msgs").scrollTop=1e9;
  try{ const hist = S.chat.slice(0,-1).map(m=>({role:m.role, content:m.content}));
    const a = await api("/api/ask",{method:"POST", body:JSON.stringify({run_id:S.res.run_id, question:q, history:hist})});
    S.chat.push({role:"assistant", content:a.answer, provider:a.provider});
  }catch(e){ S.chat.push({role:"assistant", content:"Error: "+e.message}) }
  renderTab(); $("#msgs").scrollTop=1e9;
}
function bindTab(){
  const p=$("#pane");
  p.querySelectorAll(".ticket,[data-s]").forEach(el=>{ if(el.closest("#ovl")) return; el.onclick=()=>selectPart(+el.dataset.s, true) });
  p.querySelectorAll(".prow").forEach(el=>el.onclick=()=>selectPart(+el.dataset.s, true));
  p.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{ S.filter=b.dataset.f; renderTab() });
  p.querySelectorAll("[data-brief]").forEach(b=>b.onclick=async()=>{ $("#briefOut").innerHTML=`<div class="card mut">Drafting…</div>`;
    const a=await api(`/api/brief?run_id=${S.res.run_id}&audience=${b.dataset.brief}`,{method:"POST"});
    $("#briefOut").innerHTML=`<div class="card" style="white-space:pre-wrap">${md(a.text)}<div class="hint">${esc(a.provider)}</div></div>` });
  p.querySelectorAll("[data-fb]").forEach(b=>b.onclick=async()=>{ const a=await api("/api/feedback",{method:"POST", body:JSON.stringify({run_id:S.res.run_id, stencil:S.sel, label:b.dataset.fb})});
    S.res.parts.find(q=>q.stencil===S.sel).operator=b.dataset.fb; toast(a.message, 4000); renderTab() });
  const so=$("#btnSO"); if(so) so.onclick=async()=>{ $("#soOut").innerHTML=`<div class="mut">Asking vision model…</div>`;
    const a=await api(`/api/second_opinion?run_id=${S.res.run_id}&stencil=${S.sel}`,{method:"POST"});
    $("#soOut").innerHTML = a.available ? `<div class="card" style="margin-top:8px">✦ <b>${esc(a.verdict)}</b> (${pct(a.confidence)}) <span class="mut">${esc(a.provider)}</span><div>${esc(a.why)}</div><div class="hint">Advisory only. The verdict stays with the measured evidence.</div></div>`
      : `<div class="hint">${esc(a.text)}</div>` };
  const ap=$("#btnAskPart"); if(ap) ap.onclick=()=>{ const n=S.res.parts.find(q=>q.stencil===S.sel).display; S.tab="copilot"; renderTab(); ask(`Why is ${n} marked the way it is?`) };
  const bz=$("#btnZoom"); if(bz) bz.onclick=()=>focusPart(S.res.parts.find(q=>q.stencil===S.sel));
  p.querySelectorAll("[data-q]").forEach(b=>b.onclick=()=>ask(b.dataset.q));
  const ag=$("#askGo"); if(ag){ ag.onclick=()=>{ ask($("#askIn").value.trim()) }; $("#askIn").onkeydown=e=>{ if(e.key==="Enter") ask(e.target.value.trim()) } }
  const gp=$("#goPlace"); if(gp) gp.onclick=()=>setMode("placement");
  const ga=$("#goArch"); if(ga) ga.onclick=()=>showView("arch");
  const gs=$("#goSettings"); if(gs) gs.onclick=e=>{ e.preventDefault(); showView("settings") };
}

/* ------------------------------------------------------------ views */
function showView(v){
  $$(".rail button[data-view]").forEach(b=>b.classList.toggle("on", b.dataset.view===v));
  $$(".view").forEach(s=>s.style.display = s.id==="view-"+v ? (v==="inspect"?"flex":"block") : "none");
  if(v==="inspect") setTimeout(fit, 30);
  if(v==="model") loadModel();
  if(v==="audit") loadAudit();
  if(v==="arch") window.renderArch && renderArch($("#archOut"));
  if(v==="batch") loadBatchLast();
}
$$(".rail button[data-view]").forEach(b=>b.onclick=()=>showView(b.dataset.view));

async function poll(jid, prog, msg){
  return new Promise((res, rej)=>{ const t=setInterval(async()=>{ try{ const j=await api("/api/jobs/"+jid);
    prog.style.display="block"; prog.querySelector("i").style.width=(j.progress*100)+"%"; msg.textContent=j.message;
    if(j.status==="done"){ clearInterval(t); res(j.result) } if(j.status==="error"){ clearInterval(t); rej(new Error(j.message)) } }catch(e){ clearInterval(t); rej(e) } }, 700) });
}

/* batch */
async function loadBatchLast(){ if(!S.batch || S.batch.case!==S.caseId) $("#batchOut").innerHTML = `<div class="mut">Runs every photo of <b>${esc(S.caseId)}</b> (cached runs are instant).</div>`; else renderBatch(S.batch) }
$("#btnBatch").onclick = async()=>{
  const {job} = await api(`/api/batch?case=${encodeURIComponent(S.caseId)}&use_golden=${$("#optGolden").checked}`,{method:"POST"});
  try{ S.batch = await poll(job, $("#batchProg"), $("#batchMsg")); renderBatch(S.batch); S.batch.images.forEach(i=>S.thumbStatus[i.image]=i.overall); renderStrip() }catch(e){ toast(e.message) }
};
function renderBatch(b){
  const parts = b.parts.filter(p=>p.visibility==="visible");
  const head = b.images.map(i=>`<th style="text-align:center;min-width:110px"><a href="#" data-open="${esc(i.image)}">${esc(i.image)}</a><div>${chip(i.overall==="pass"?"present":i.overall==="fail"?"absent":"review").replace(/Present|Missing|Review/, i.overall.toUpperCase())}</div>
    <div class="mut" style="font-weight:400">integrity: ${i.integrity} · capture ${i.quality}</div></th>`).join("");
  const rows = parts.map(p=>`<tr><td>${esc(p.display)}</td>${b.images.map(i=>{const v=i.verdicts[p.stencil]; return `<td><span class="cell" title="${VL[v]}" style="background:${VHEX[v]}"></span></td>`}).join("")}</tr>`).join("");
  const hidden = b.parts.length - parts.length;
  $("#batchOut").innerHTML = `<table class="t mat"><tr><th>Part</th>${head}</tr>${rows}</table><div class="hint">${hidden} further parts are not visible from this viewpoint in any photo.</div>`;
  $$("#batchOut [data-open]").forEach(a=>a.onclick=e=>{ e.preventDefault(); showView("inspect"); selectImage(a.dataset.open); runInspect() });
}

/* model */
async function loadModel(){
  $("#benchMsg").textContent = "";
  const last = await api("/api/benchmark/"+encodeURIComponent(S.caseId)).catch(()=>null);
  renderBench(last);
  const m = await api("/api/model"); renderModel(m);
}
function renderBench(b){
  if(!b){ $("#benchOut").innerHTML = `<div class="hint">Erases every part one at a time (clean surface), punches an empty bore for nuts and bolts, and shifts each fastener stack by 8/15/25% of its diameter. Takes ~30–60 s.</div>`; return }
  const s=b.summary, P=v=>v==null?"–":Math.round(v*100)+"%";
  $("#benchOut").innerHTML = `<div class="grid3" style="margin-top:8px">
     <div class="stat"><b>${P(s.erase_recall)}</b><span>erased parts caught as missing</span><div class="mut">${P(s.erase_flag_rate)} flagged (missing or review)</div></div>
     <div class="stat"><b>${P(s.hole_recall)}</b><span>empty bores caught as missing</span><div class="mut">${P(s.hole_flag_rate)} flagged</div></div>
     <div class="stat"><b>${s.shift_mae_pct??"–"}%</b><span>mean error recovering injected shifts (of Ø)</span><div class="mut">${P(s.shift_accuracy)} correct in/out-of-tolerance calls</div></div></div>
   <div class="hint">${s.parts_tested} parts tested on ${esc(b.image)} in ${s.seconds}s${s.excluded_not_present_in_baseline?.length?` · excluded (already missing in this photo): ${esc(s.excluded_not_present_in_baseline.join(", "))}`:""}.
   The trained verifier learns from the same generator, so this is an in-sample check; see leave-one-assembly-out on the right for generalisation.</div>
   <details style="margin-top:8px"><summary class="mut">Per-part results (${b.rows.length})</summary><table class="t">${b.rows.map(r=>`<tr><td>${esc(r.part)}</td><td>${r.defect}</td><td>${chip(r.verdict)}</td><td>${r.caught?"✓":r.flagged?"~":"✗"}</td></tr>`).join("")}</table></details>
   <details><summary class="mut">Displacement tests (${b.shifts.length})</summary><table class="t"><tr><th>Stack</th><th>Injected</th><th>Measured</th><th>Flagged</th></tr>${b.shifts.map(x=>`<tr><td>${esc(x.label)}</td><td>${x.injected_pct}%</td><td>${x.measured_pct}%</td><td>${x.flagged?"yes":"no"}</td></tr>`).join("")}</table></details>`;
}
function renderModel(d){
  const m=d.model;
  if(!m){ $("#modelOut").innerHTML = `<div class="hint">No trained model yet. Click retrain (~1 min). Until then the rule engine decides alone.</div>`; return }
  const P=v=>v==null?"–":Math.round(v*100)+"%"; const mx=Math.max(...m.weights.map(w=>Math.abs(w[1])));
  const lo = Object.entries(m.leave_one_assembly_out||{}).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${P(v.missing_caught)}</td><td>${P(v.false_reject)}</td><td>${P(v.review_rate)}</td></tr>`).join("");
  $("#modelOut").innerHTML = `<div class="grid3" style="margin-top:8px"><div class="stat"><b>${m.n_samples}</b><span>synthetic samples</span><div class="mut">${m.positives} good · ${m.negatives} defects</div></div>
     <div class="stat"><b>${d.feedback}</b><span>operator corrections</span><div class="mut">weighted 5× on retrain</div></div>
     <div class="stat"><b>${P(m.train_fit?.missing_caught)}</b><span>defects caught (train fit)</span><div class="mut">${P(m.train_fit?.false_reject)} false rejects</div></div></div>
   <div class="sec">What the model relies on (standardised weights)</div>
   ${m.weights.map(([k,w])=>`<div class="meter"><span class="mono">${esc(k)}</span><span class="bar"><i style="width:${Math.abs(w)/mx*100}%;background:${w>0?"var(--ok)":"var(--bad)"}"></i></span><span>${w>0?"+":""}${w}</span></div>`).join("")}
   ${lo?`<div class="sec">Leave-one-assembly-out (never saw that assembly)</div><table class="t"><tr><th>Held-out assembly</th><th>Defects caught</th><th>False rejects</th><th>Sent to review</th></tr>${lo}</table>
   <div class="hint">With only two assemblies this is a small-sample estimate. It's why the trained model is ensembled with the rule engine instead of trusted alone.</div>`:""}
   <div class="hint">Trained ${esc(m.trained_at)} on ${esc(m.cases.join(", "))} in ${m.seconds}s.</div>`;
}
$("#btnBench").onclick = async()=>{ const {job}=await api(`/api/benchmark?case=${encodeURIComponent(S.caseId)}`,{method:"POST"});
  try{ renderBench(await poll(job, $("#benchProg"), $("#benchMsg"))) }catch(e){ toast(e.message) } };
$("#btnTrain").onclick = async()=>{ const {job}=await api(`/api/train`,{method:"POST"});
  try{ await poll(job, $("#trainProg"), $("#trainMsg")); renderModel(await api("/api/model")); toast("Verifier retrained. New inspections use it.") }catch(e){ toast(e.message) } };

/* audit */
async function loadAudit(){
  const h = await api("/api/history");
  $("#auditOut").innerHTML = h.runs.length ? `<table class="t"><tr><th>Time</th><th>Assembly</th><th>Photo</th><th>Result</th><th>Missing</th><th>Changed</th><th>Integrity</th><th>Capture</th><th>SHA-256</th><th></th></tr>
   ${h.runs.map(r=>`<tr><td>${esc(r.timestamp)}</td><td>${esc(r.case)}</td><td>${esc(r.image)}</td><td>${r.overall.toUpperCase()}</td><td>${r.counts.absent}</td><td>${r.counts.changed}</td><td>${r.integrity}</td><td>${r.quality}</td>
   <td class="mono">${r.sha256.slice(0,12)}…</td><td><a href="#" data-run="${r.run_id}">open</a> · <a target="_blank" href="/api/report/${r.run_id}">report</a></td></tr>`).join("")}</table>` : `<div class="mut">No inspections yet.</div>`;
  $$("#auditOut [data-run]").forEach(a=>a.onclick=async e=>{ e.preventDefault(); const r=await api("/api/run/"+a.dataset.run);
    showView("inspect"); if(S.caseId!==r.case){ $("#caseSel").value=r.case; S.caseId=r.case; renderStrip() } S.image=r.image; renderStrip(); showResult(r) });
}

/* settings */
async function loadLLM(){ S.llm = await api("/api/llm"); $("#llmStatus").innerHTML = `Active: <b>${esc(S.llm.provider)}</b> · model ${esc(S.llm.model)} · keys: ${Object.entries(S.llm.configured).map(([k,v])=>k+(v?" ✓":" –")).join(" · ")}`; if(S.llm.provider!=="offline") $("#llmProv").value=S.llm.provider }
$("#btnLLM").onclick = async()=>{ await api("/api/llm",{method:"POST", body:JSON.stringify({provider:$("#llmProv").value, key:$("#llmKey").value||null, model:$("#llmModel").value||null})}); $("#llmKey").value=""; await loadLLM(); toast("AI provider saved") };
["tolPos","tolScale","pxmm"].forEach(k=>$("#"+k).onchange=persist);

/* upload */
$("#btnUpload").onclick=()=>$("#mUpload").classList.add("on");
$("#upClose").onclick=()=>$("#mUpload").classList.remove("on");
$("#upPhoto").onclick=()=>$("#fileIn").click();
$("#fileIn").onchange=async e=>{ const f=e.target.files[0]; if(!f) return; const fd=new FormData(); fd.append("case",S.caseId); fd.append("file",f);
  const r=await api("/api/upload_photo",{method:"POST", body:fd}); $("#mUpload").classList.remove("on");
  const d=await api("/api/cases"); S.cases=d.cases; renderStrip(); selectImage(r.image); toast("Photo added. Press Inspect."); e.target.value="" };
$("#ncGo").onclick=async()=>{ const fd=new FormData(); fd.append("name",$("#ncName").value||"assembly");
  for(const [k,id] of [["cad","#ncCad"],["mask","#ncMask"],["partmap","#ncJson"],["photo","#ncPhoto"]]){ const f=$(id).files[0]; if(!f){ toast("Please choose all four files"); return } fd.append(k,f) }
  try{ const r=await api("/api/upload_case",{method:"POST", body:fd}); const d=await api("/api/cases"); S.cases=d.cases;
    $("#caseSel").innerHTML = S.cases.map(c=>`<option value="${esc(c.id)}">${esc(c.id.replace(/__/g," / "))} · ${c.reals.length} photo(s)</option>`).join("");
    $("#caseSel").value=r.case; selectCase(r.case); $("#mUpload").classList.remove("on"); toast("Assembly created") }catch(e){ toast(e.message, 5000) } };

/* wiring */
$("#caseSel").onchange=e=>selectCase(e.target.value);
$("#btnRun").onclick=()=>runInspect();
$$("#modeSeg button").forEach(b=>b.onclick=()=>setMode(b.dataset.m));
$("#opac").oninput=()=>{ if(["ghost","diff","mask"].includes(S.mode)) $("#imgTop").style.opacity=$("#opac").value/100 };
$("#optLabels").onchange=drawOverlay;
["optGolden","optModel"].forEach(k=>$("#"+k).onchange=()=>{ if(S.res) runInspect() });
document.addEventListener("keydown", e=>{ if(e.target.tagName==="INPUT") return;
  if(e.key==="Enter" && (e.metaKey||e.ctrlKey)) runInspect();
  if(e.key==="f") fit(); if(e.key==="Escape" && S.res){ S.sel=null; drawOverlay(); renderTab() }
  const ims=curCase()?.reals||[]; const i=ims.findIndex(r=>r.name===S.image);
  if(e.key==="ArrowRight" && i<ims.length-1) selectImage(ims[i+1].name); if(e.key==="ArrowLeft" && i>0) selectImage(ims[i-1].name) });
boot();
