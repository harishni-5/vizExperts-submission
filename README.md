# CADSight: is every CAD part really there?

**VizExperts AI Developer Intern assignment.** Problem 1 (working code) and Problem 2 (architecture, plus a working 2D core).

CADSight takes a real photo of an assembly, the CAD render from the same viewpoint, the CAD stencil mask and the
JSON part map. For **every part in the JSON** it decides, with visible evidence, whether it is

| Verdict | Meaning |
|---|---|
| 🟢 **present** | the part is in the photo |
| 🔴 **missing** | the CAD expects it here; the photo shows bare surface or an empty hole |
| 🟣 **changed** | something is there but it isn't the known-good part (substituted, rotated, tampered); needs a golden photo |
| 🟡 **review** | borderline evidence, sent to a human instead of a false reject |
| ⚪ **not visible** | listed in the JSON but hidden in this camera view, so it can't be judged from this photo |

…then measures whether each present part sits where the CAD says, at the right size (Problem 2).

---

## Results at a glance

Green = present in CAD and photo · red = absent from the photo · purple = present but changed.

| | |
|---|---|
| ![Test 1](screenshots/Case1_BG_00_TestImage.jpg) | ![TestCase2](screenshots/TestCase2_BG_00.jpg) |
| ![Test 2](screenshots/Case1_BG_00_TestImage2.jpg) | ![Test 3](screenshots/Case1_BG_00_TestImage3.jpg) |

## 1. Starting from real complaints, not the brief

Before building, I researched problems people report with automated visual inspection and neighbouring areas
(assembly QA, field-installation photo checks, fastener inspection). Each feature below answers one of them:

| Real-world problem (source) | CADSight feature |
|---|---|
| False rejects make operators ignore or bypass vision systems; at a 1% defect rate most rejects can be false alarms ([DEV](https://dev.to/dreamyman/is-ai-visual-inspection-worth-it-for-small-manufacturers-calculate-these-3-hidden-costs-before-1oph), [PowerArena](https://www.powerarena.com/blog/visual-inspection-in-manufacturing-methods-limits-and-what-the-camera-still-misses/)) | Hidden parts are **not verifiable**, never "missing". Borderline cases go to **review**. Two independent judges must agree. |
| No defect images exist on day one; vendors still need samples ([Siemens Inspekto](https://siemens.com/en-us/company/artificial-intelligence/industrial-ai/inspekto-ai-inspection)) | **Zero defect data**: a counterfactual "what if it were missing" test, plus a verifier trained on **defects the system manufactures itself** |
| Operators don't trust black-box AI; explainability is a core requirement ([Sensors 2026](https://eprints.whiterose.ac.uk/id/eprint/237260/1/sensors-26-00911.pdf), [SolderNet](https://arxiv.org/pdf/2211.10274)) | Every verdict shows *CAD expects / photo shows / if absent / golden* crops, scored evidence bars and plain-language reasons. Model weights are shown. |
| Regulator suspended 21 solar installers; fake verification photos ([ecoticias](https://www.ecoticias.com/en/australias-clean-energy-regulator-suspended-21-solar-companies-at-once-and-the-artificial-intelligence-now-checking-battery-photographs-is-what-households-should-understand-before-signing-a-rooftop/35669/), [now.solar](https://now.solar/2026/07/25/regulator-crackdown-on-dodgy-solar-installers-fake-selfies-solarquotes/)) | **Photo-integrity forensics**. It found GIMP edit history in test images 1 & 2 and 304 pasted semi-transparent pixels in image 2. |
| 60% of installers go back to site just to retake photos ([Timemark](https://www.timemark.com/blog/the-solar-installers-photo-documentation-guide)) | **Capture-quality gate** (blur, exposure, viewpoint, resolution) with "retake because…" advice at the station |
| Reflections and lighting changes break fixed-threshold diffing ([HF forum](https://discuss.huggingface.co/t/help-reliable-detection-on-reflective-metal-surface-raspberry-pi-opencv/169914)) | Thresholds are **self-calibrated per photo**: an empty-surface null distribution sampled from the same image, and comparison against sibling parts |
| Vision can't verify torque; loosening is seen as nut rotation ([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10181730/), [Nature Sci. Rep.](https://www.nature.com/articles/s41598-024-62560-8)) | **Rotation check** vs golden ("matches only after rotating −30°, so it may have loosened"); torque-tool fusion in the Problem 2 design |
| Wrong-grade / substituted fasteners pass visual checks ([DOE](https://www.energy.gov/sites/default/files/2014/06/f16/SCI_Training_Manual.pdf)) | **Changed** verdict when a part is present but differs from the golden sample |
| Shop floor builds from an outdated revision ([Autodesk](https://www.autodesk.com/blogs/design-and-manufacturing/engineering-change-management-process/), [Cetec](https://cetecerp.com/blog/part-mgmt/how-to-manage-bom-revisions-without-breaking-production/)) | Problem 2 design pins the CAD revision from PLM to the work order. Each record stores image SHA-256, engine version and settings. |

## 2. What I found in the data (before writing any detector)

* File names differ from the brief: `BG_*` = real photo, `FG_*` = CAD render, `Mask_*.bmp` = stencil (red channel),
  and the JSON top-level key doesn't always match the mask file name. Discovery is content-based.
* **18 of 32 listed parts (view 1) and 24 of 32 (TestCase2) have no clean pixels in the mask**: they are hidden from
  this camera. A naive "no pixels / no match → absent" approach reports them all as missing.
* **Mask fringe**: anti-aliasing leaves 1–3 px stray pixels of hidden parts on other parts' silhouettes
  (`small_washer_2` owns 700 px spread over 1,500 px). 9,610 such pixels are removed in view 1.
* The CAD render is pose-matched to the photo to within ~10 px; a shared offset remains (camera pose).
* Ground truth: Test 1: top-right bolt + washer erased · Test 2: top-right bolt replaced by a pasted, rotated one ·
  Test 3: top-left bolt head scribbled · TestCase2: top two plate bolts genuinely missing (empty holes).

## 3. How it works

```
photo ─┐
CAD  ──┼─► register ─► mask hygiene ─► per part: ① counterfactual erasure vs empty-surface null
mask ──┤                                          ② CAD edge match (local shift search)
JSON ──┘                                          ③ sibling consensus   ④ golden NCC + rotation
                                   ─► rule fusion ⊕ trained verifier ─► verdict + confidence + reasons
                                   ─► fastener stacks · BOM roll-up · rework tickets
                                   ─► placement (Problem 2) · capture quality · photo integrity
```

1. **Counterfactual erasure.** Each part is erased from the photo with a *surface model*: a robust 2nd-order
   shading fit to the surface the part sits on, chosen from the stencil labels. How much the photo changes (ΔE in
   CIELAB) is compared with the same measurement at empty spots on the same surface. Missing part → it looks like
   the empty spots.
2. **Geometry.** Edges of the CAD render are searched for in the photo's edges, allowing a small local shift.
3. **Sibling consensus.** Repeated parts (5 washers, 4 bolts) should look alike; an empty bore among bright zinc
   heads is an outlier. Yardsticks only use similar-sized siblings.
4. **Two judges.** A rule fusion and a **trained logistic-regression verifier** are averaged. The verifier is trained on
   defects the system generates: parts erased with the surface model, empty bores, and photometric augmentation
   (exposure, gamma, blur, noise, JPEG). It never sees the real test photos. Operator corrections feed back in at 5× weight.
5. **Golden sample (optional).** Masked NCC vs a known-good photo catches *present but wrong* parts; a rotation
   search tells "rotated / loosened" apart from "different part".
6. **Stacks.** Concentric parts are grouped into fastener stacks (washer + nut). A stack with a washer but a
   bad nut is reported as *incomplete*.

## 4. Results

### Real photos (held out: never used to tune or train the verifier)

| Photo | CAD-only mode | With golden photo | Truth |
|---|---|---|---|
| BG_00 | PASS | PASS | complete |
| Test 1 | washer #1 + nut #021 **missing** (99%) | same | erased |
| Test 2 | PASS (something *is* there) | washer #1 + nut #021 **changed** | substituted |
| Test 3 | PASS (something *is* there) | nut #017 **changed** | tampered |
| TestCase2 | Bolt M8 #1, #2 **missing** (80–85%) | n/a (no golden) | missing |

Zero false alarms on any photo. Photo integrity: Tests 1 & 2 **edited** (GIMP traces; pasted alpha in 2), Test 3 **suspicious**
(different save pipeline), originals **clean**.

### Self-test (synthetic defects, CAD-only, Model page)

| Synthetic defect | Assembly 1 (13 parts) | TestCase2 (4 present parts) |
|---|---|---|
| Part erased → called **missing** | 69% | 75% |
| Part erased → **flagged** (missing *or* review) | **100%** | 75% |
| Empty bore → missing / flagged | 75% / 75% | 0% / 75% |
| Stack shifted 0/8/15/25% of Ø → measured error | **4.0%** of Ø | **3.4%** of Ø |
| Correct in/out-of-tolerance call (20% tol.) | 94% | 78% |
| False alarms on the clean photo | 0 | n/a (2 bolts really missing) |

"Flagged" matters most in practice: a review flag still stops a missing part from shipping, without a false reject.
The empty-bore case on TestCase2 is the hardest (a dark hole is "something"); it lands in *review* rather than *pass*.

### Trained verifier: leave-one-assembly-out

| Trained on | Tested on (never seen) | Defects caught | False rejects |
|---|---|---|---|
| TestCase2 only | Assembly 1 | 100% | 44% |
| Assembly 1 only | TestCase2 | 54% | 0% |
| Both (fit) | Both | 93% | 2% |

138 synthetic samples (51 good, 87 defects), trained in ~1 minute.

These are small-sample numbers (two assemblies). That is why the model is averaged with the rule engine and
never trusted alone.

## 5. Problem 2: location and dimensions

See **[ARCHITECTURE.md](ARCHITECTURE.md)** and the in-app **Design** page. Already running:

* Per-part / per-stack segmentation in the photo seeded by the CAD silhouette. The prior is re-centred iteratively,
  so a moved part is not pulled back toward the CAD position.
* **Camera error vs part error**: the offset shared by all parts (pose error, ≈ 5, 9 px here) is removed. Only the
  remainder counts as misplacement.
* Offset as % of part diameter, size error, IoU, low-reliability flag. Tolerances (default 20% position, 25% size)
  are **calibrated on the known-good photos**, where CAD-vs-photo deviation reaches ~17%.

## 6. Run it

```bash
pip install -r requirements.txt gdown
gdown --folder "https://drive.google.com/drive/folders/1Jp_nGoG2EEFBWZ1fMJTdEDb9Kz5BJzCa" -O data
python server.py            # → http://localhost:8000
python tools/make_screenshots.py   # regenerates screenshots/
```
Data is read from `./data` (the assignment's Drive folder, not committed here). Optional: `python -m cadsight.verifier data` retrains the
verifier (~1 min). The app can also do this from the Model page.

**AI copilot.** Works offline out of the box (a deterministic assistant that answers from the inspection record).
Paste a free **Gemini** (aistudio.google.com) or **Groq** (console.groq.com) key in Settings for full LLM answers,
shift reports, customer notes and a vision "second opinion" on any part. The LLM explains; it never decides a verdict.

### App tour
* **Inspect**: verdict overlay, CAD ⟷ photo swipe, CAD ghost, placement view, change heat-map, stencil. Click any
  part for evidence crops, scores, reasons, *Actually present / missing* corrections, AI second opinion.
  Tabs: Summary (rework tickets, AI briefs, exports), Parts, Stacks & BOM (+ mask audit), Placement, Trust
  (capture quality + photo integrity), Copilot.
* **Batch**: every photo × every part in one matrix.
* **Model**: run the self-test, retrain, see what the model relies on.
* **Audit**: every inspection with SHA-256, printable report.
* **Design**: Problem 2 architecture.
* Upload your own photo, or a whole new assembly (CAD render + mask + JSON + photo).

## 7. Code map

| File | Role |
|---|---|
| `cadsight/dataset.py` | content-based discovery, part-map / stencil loading |
| `cadsight/parts.py` | mask hygiene, name normalisation, families, locations, fastener stacks |
| `cadsight/align.py` | CAD↔photo registration (ECC on gradients, accept-if-better) |
| `cadsight/evidence.py` | surface model, counterfactual erasure, null distribution, edge match, golden NCC |
| `cadsight/inspect.py` | fusion, verdicts, stacks, BOM, rework, orchestration |
| `cadsight/verifier.py` | synthetic-defect training data, logistic verifier, feedback |
| `cadsight/benchmark.py` | self-test: erase / hole / shift |
| `cadsight/geometry.py` | Problem 2: segmentation, common-mode removal, tolerances |
| `cadsight/quality.py`, `forensics.py` | capture gate, photo integrity |
| `cadsight/llm.py` | Gemini / Groq / Claude over REST + offline grounded copilot |
| `server.py`, `report.py`, `web/` | FastAPI app, printable report, UI |

## 8. Honest limitations

* Two assemblies is not enough to claim general accuracy; the self-test and leave-one-out numbers are shown so a reviewer can judge.
* CAD-only mode answers "is *something* there?". Telling a wrong part from the right one needs a golden photo (or, at
  scale, a part-appearance library).
* Thin parts seen edge-on are flagged low-reliability for placement rather than judged.
* Single view: out-of-plane errors need the multi-view / depth extension described in ARCHITECTURE.md.
