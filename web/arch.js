/* Problem 2 architecture page (rendered client-side). */
window.renderArch = function (el) {
  const B = (x, y, w, h, t, s, built, col) => `
    <g><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="${built ? "#0f2a20" : "#161d27"}" stroke="${col || (built ? "#2fbf84" : "#30405a")}" stroke-width="1.5" ${built ? "" : 'stroke-dasharray="5 4"'}/>
    <text x="${x + 12}" y="${y + 22}" fill="#e6edf5" font-size="13" font-weight="700">${t}</text>
    ${s.map((l, i) => `<text x="${x + 12}" y="${y + 40 + i * 15}" fill="#a7b4c4" font-size="11">${l}</text>`).join("")}
    ${built ? `<rect x="${x + w - 58}" y="${y + 8}" width="48" height="17" rx="8" fill="#2fbf84"/><text x="${x + w - 34}" y="${y + 20}" fill="#0d1117" font-size="10" font-weight="800" text-anchor="middle">BUILT</text>` : ""}</g>`;
  const A = (x1, y1, x2, y2) => `<path d="M${x1} ${y1} L${x2} ${y2}" stroke="#4cc2ff" stroke-width="1.6" fill="none" marker-end="url(#ah)"/>`;
  const svg = `<svg viewBox="0 0 1180 640" style="width:100%;min-width:980px;font-family:Inter,sans-serif">
   <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#4cc2ff"/></marker></defs>
   <text x="10" y="22" fill="#7486a0" font-size="11" letter-spacing="1.5">INPUTS</text>
   ${B(10, 34, 250, 92, "CAD from PLM (released rev)", ["mesh + part tree + PMI / GD&T tolerances", "revision ID pinned to the work order", "→ no 'built to the old drawing'"], false)}
   ${B(10, 140, 250, 92, "Viewpoint planner", ["picks camera poses that make every", "BOM part visible ≥ once (coverage)", "today: 'not verifiable' list per view"], false)}
   ${B(10, 246, 250, 92, "Capture + quality gate", ["calibrated camera (K, distortion)", "blur / exposure / viewpoint checks", "photo integrity forensics"], true)}
   ${B(10, 352, 250, 92, "Optional sensors", ["depth / structured light → point cloud", "DC torque tool log (vision can't", "see torque)"], false)}

   <text x="300" y="22" fill="#7486a0" font-size="11" letter-spacing="1.5">ALIGN THE WORLDS</text>
   ${B(300, 34, 270, 104, "6-DoF assembly pose", ["coarse: fiducials or PnP on CAD corners", "fine: render-and-compare on edges", "(today: 2D ECC refine + silhouette", "agreement score)"], false)}
   ${B(300, 156, 270, 92, "Re-render CAD in that pose", ["stencil (part IDs) + depth + normals", "+ expected edges per part", "today: given stencil + render"], true)}
   ${B(300, 266, 270, 92, "Problem 1: presence", ["counterfactual erasure + null dist.", "CAD edges · sibling consensus", "trained verifier ⊕ rules · golden"], true)}

   <text x="610" y="22" fill="#7486a0" font-size="11" letter-spacing="1.5">MEASURE EACH PART</text>
   ${B(610, 34, 270, 104, "Per-part localisation", ["CAD-seeded segmentation (GrabCut;", "SAM-class model at scale)", "→ centroid, outline, IoU, scale", "→ in-plane rotation (golden / hex)"], true)}
   ${B(610, 156, 270, 92, "Common-mode removal", ["median offset of reliable parts =", "camera / pose error, removed;", "remainder = real misplacement"], true)}
   ${B(610, 266, 270, 104, "Metric lift (px → mm)", ["GSD from depth render: mm = px·Z/f", "planar faces: homography rectify", "today: % of part Ø + optional px/mm"], false, "#4cc2ff")}
   ${B(610, 388, 270, 92, "Dimensional features", ["fit circles (holes), lines (edges),", "slots in rectified face → sizes,", "pitch, hole-to-edge distances"], false)}

   <text x="920" y="22" fill="#7486a0" font-size="11" letter-spacing="1.5">DECIDE & CLOSE THE LOOP</text>
   ${B(920, 34, 250, 104, "Uncertainty budget", ["σ from GSD, segmentation IoU,", "pose covariance, blur", "→ every number has ± attached"], false)}
   ${B(920, 156, 250, 104, "Decision rules (ISO 14253-1)", ["conform / non-conform /", "INDETERMINATE (guard band)", "→ indeterminate → re-shoot or human"], false)}
   ${B(920, 278, 250, 92, "Report · MES · audit", ["printable record, SHA-256, rework", "tickets, BOM roll-up", "today: JSON/CSV/HTML + audit log"], true)}
   ${B(920, 388, 250, 92, "Learning loop", ["synthetic defects from CAD + photos", "operator corrections ×5 weight", "drift monitor on null distributions"], true)}

   ${A(260, 80, 300, 80)}${A(260, 292, 300, 200)}${A(435, 138, 435, 156)}${A(435, 248, 435, 266)}
   ${A(570, 312, 610, 90)}${A(745, 138, 745, 156)}${A(745, 248, 745, 266)}${A(745, 370, 745, 388)}
   ${A(880, 430, 920, 90)}${A(1045, 138, 1045, 156)}${A(1045, 260, 1045, 278)}${A(1045, 370, 1045, 388)}
   ${A(260, 186, 300, 186)}${A(260, 398, 610, 420)}
   <rect x="10" y="520" width="1160" height="104" rx="10" fill="#121821" stroke="#263244"/>
   <text x="26" y="546" fill="#e6edf5" font-size="13" font-weight="700">Why this order</text>
   <text x="26" y="566" fill="#a7b4c4" font-size="11.5">1. Presence before geometry: measuring the position of a missing part produces confident nonsense. 2. Pose before parts: one camera error moves every part, so remove it once and don't blame each part.</text>
   <text x="26" y="584" fill="#a7b4c4" font-size="11.5">3. Relative before absolute: tolerances as % of part size work with an uncalibrated phone today. Calibration or depth later upgrades the same numbers to mm without changing the logic.</text>
   <text x="26" y="602" fill="#a7b4c4" font-size="11.5">4. Every measurement carries ±σ, and the decision has a third state (indeterminate). That is how false rejects are kept low enough that operators keep trusting the system.</text>
  </svg>`;
  el.innerHTML = svg + `
  <div class="grid2" style="margin-top:16px">
   <div class="card"><div class="sec" style="margin-top:0">What already runs (try it)</div>
    <ul class="reasons">
     <li><b>Placement tab / view</b>: per-stack real outline vs CAD footprint, offset (% of Ø), size error, IoU, reliability flag.</li>
     <li><b>Camera vs part error split</b>: the common-mode offset (~10 px down on the sample photo) is pose error and is removed before judging.</li>
     <li><b>Rotation</b>: with a golden photo, a fastener that matches only after rotating is flagged "rotated / possibly loosened" (the vision analogue of a torque stripe).</li>
     <li><b>Validated</b>: the self-test physically shifts stacks by 8/15/25 % of Ø and reports recovery error and in/out-of-tolerance accuracy.</li>
    </ul></div>
   <div class="card"><div class="sec" style="margin-top:0">Scaling it up</div>
    <ul class="reasons">
     <li><b>Pose</b>: PnP from fiducials or CAD keypoints → render-and-compare refinement (edge distance + silhouette IoU) → 6-DoF pose with covariance.</li>
     <li><b>Depth render</b> gives mm per pixel for every part, so 3D deviations (standoff height, missing washer under a nut) become measurable from 2–3 views by triangulation.</li>
     <li><b>Dimensions</b>: rectify each planar CAD face by its homography, fit holes, slots and edges, compare with PMI tolerances.</li>
     <li><b>Segmentation</b>: swap GrabCut for a promptable segmenter, prompted with the CAD box/mask. The interface stays the same.</li>
     <li><b>Integration</b>: CAD revision pinned from PLM (prevents wrong-revision builds), torque-tool logs fused per fastener, results to MES.</li>
    </ul></div>
  </div>`;
};
