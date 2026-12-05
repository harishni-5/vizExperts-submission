# Problem 2: Is each present part in the right place, at the right size?

Problem 1 asks *"is the part there?"*. Problem 2 asks *"is it where the CAD says, at the dimensions the CAD says?"*.
This document gives the high-level architecture. Its 2D core **already runs** in the prototype (Placement tab
and view, plus the displacement self-test).

## Design principles

1. **Presence before geometry.** Measuring the position of a missing part produces confident nonsense, so
   geometry runs only on parts Problem 1 has confirmed present (or present-but-changed).
2. **Pose before parts.** A camera that is 1° off moves *every* part. That error is estimated once and removed,
   so no individual part is blamed for it.
3. **Relative before absolute.** Tolerances are expressed as % of part diameter, which works with an
   uncalibrated phone today. Calibration or depth later turns the same numbers into millimetres
   without changing the logic.
4. **Every number carries ±σ, and every decision has a third state.** "Indeterminate" sends the part to
   re-shoot or human review instead of a false reject. False rejects are the #1 reason operators stop
   trusting vision systems.

## Pipeline

```mermaid
flowchart LR
  subgraph IN[Inputs]
    CAD[CAD from PLM<br/>mesh + part tree + PMI/GD&T<br/>revision pinned to work order]
    VP[Viewpoint planner<br/>choose views so every BOM part<br/>is visible at least once]
    CAP[Capture + quality gate ✅<br/>calibrated camera, blur/exposure/<br/>viewpoint checks, integrity forensics]
    SEN[Optional sensors<br/>depth / structured light,<br/>torque-tool log]
  end
  subgraph AL[Align the worlds]
    POSE[6-DoF assembly pose<br/>PnP on fiducials or CAD corners<br/>→ render-and-compare refinement]
    RR[Re-render CAD in that pose ✅<br/>stencil + depth + normals + edges]
    P1[Problem 1: presence ✅]
  end
  subgraph MEAS[Measure each part]
    LOC[Per-part localisation ✅<br/>CAD-seeded segmentation<br/>centroid · outline · scale · rotation]
    CM[Common-mode removal ✅<br/>shared offset = pose error]
    MM[Metric lift px → mm<br/>mm = px · Z / f from depth render;<br/>homography for planar faces]
    DIM[Dimensional features<br/>fit holes, slots, edges in rectified<br/>faces → sizes, pitch, edge distances]
  end
  subgraph DEC[Decide & close the loop]
    UNC[Uncertainty budget<br/>GSD, segmentation IoU,<br/>pose covariance, blur]
    RULE[Decision rules ISO 14253-1<br/>conform / non-conform / indeterminate]
    OUT[Report · MES · audit ✅]
    LRN[Learning loop ✅<br/>synthetic defects + operator corrections]
  end
  CAD --> POSE; VP --> CAP; CAP --> POSE; POSE --> RR --> P1 --> LOC --> CM --> MM --> DIM --> UNC --> RULE --> OUT
  SEN --> MM; RULE --> LRN
```
✅ = implemented in this prototype (2D version).

## Components

| Stage | What it does | Prototype status |
|---|---|---|
| **CAD from PLM** | Pull the *released* revision with its tolerances (PMI). Pinning the revision to the work order prevents "built to the old drawing" errors, a common shop-floor failure. | Static CAD render + stencil + JSON |
| **Viewpoint planner** | Render candidate camera poses and choose the fewest that make every BOM part visible. | Each view reports which parts are *not verifiable* from it (18 of 32 in view 1). |
| **Capture gate** | Reject blurred, badly exposed or misaligned photos *at the station*; flag edited photos. | ✅ capture score + integrity forensics |
| **6-DoF pose** | Coarse PnP (fiducials / CAD keypoints) → refine by render-and-compare (edge distance + silhouette IoU) → pose + covariance. | 2D ECC refinement with an accept-only-if-better guard; silhouette agreement score |
| **Re-render** | Render stencil, **depth** and expected edges in the estimated pose. | Uses the given render and stencil |
| **Per-part localisation** | Segment the real part using the CAD silhouette as the prior (GrabCut today, a promptable segmenter at scale). The prior is re-centred iteratively, so a displaced part isn't pulled back toward its CAD position. Outputs centroid, outline, equivalent-diameter scale, IoU, and in-plane rotation (vs golden). | ✅ |
| **Common-mode removal** | Median offset of reliable parts = camera/pose error, which is subtracted. Only the remainder (differential offset) is judged. | ✅ (≈ 5, 9 px on the sample photos) |
| **Metric lift** | Depth render gives mm-per-pixel per part (`mm = px · Z / f`). Planar faces are rectified with their homography. Several views allow triangulation of out-of-plane errors (standoff height, missing washer under a nut). | % of diameter; optional px/mm setting gives mm |
| **Dimensional features** | In the rectified face, fit circles (holes), lines (edges) and slots, then compare with PMI: diameter, pitch, hole-to-edge distance. | Designed |
| **Uncertainty + decision** | σ from ground sample distance, segmentation IoU, pose covariance and blur. Decision with a guard band; "indeterminate" goes to re-shoot or review. | Low-reliability flag (IoU < 0.5 or < 90 px) |
| **Integration** | Torque-tool logs fused per fastener (vision cannot see torque), results to MES, audit trail. | JSON/CSV/HTML report + audit log |

## Validation (built into the prototype)

The self-test moves real fastener stacks in a known-good photo by 8 / 15 / 25 % of their diameter in different
directions, then measures them again. See README for the measured error. Tolerance defaults: position ≤ 12 % of
diameter, size ±15 %; both can be changed in Settings.

## Known limits and how the design addresses them

* **Single 2D view:** out-of-plane errors are invisible. Multiple views plus the depth render handle this.
* **Thin edge-on parts** (side bolts seen from the side) segment poorly. They are flagged *low reliability* instead
  of being judged; the viewpoint planner should add a view where they face the camera.
* **Scale without calibration:** relative tolerances today. Once a part with a known dimension (e.g. washer Ø) is in
  view, px/mm is set automatically per photo.
