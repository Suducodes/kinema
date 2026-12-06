# KINEMA Spine: architecture

> Working name: **KINEMA Spine**. One phone or laptop camera, a 416-muscle full-body model, and live estimates of
> lumbar disc load (L5/S1, L4/L5) while someone lifts, bends or sits. Rendered as translucent anatomy with the
> loaded structures glowing. Runs entirely on the device.

Built on what already exists: the full-body twin (`web/src/fullbody/`, MyoFullBody on MuJoCo WASM), the Motion Twin
shell (PWA, phone layouts, camera handling) and pilot mode (on-device capture, rater measurement, statistics).

---

## 1. Why this direction

- **Need.** Low-back pain is the leading cause of years lived with disability worldwide. Lifting technique and
  sustained flexed postures are the everyday levers people, physios and ergonomists actually work on.
- **Gap.** Spinal load estimates today need motion capture, force plates and offline OpenSim, or a manual posture
  entry tool (3DSSPP). Nothing does it live from one camera on any device.
- **Fit.** The model already has a lumbar spine (Christophy-type: sacrum, L5 to L1, thorax) with multifidus, erector
  spinae (iliocostalis, longissimus), quadratus lumborum, psoas, obliques and rectus abdominis.
  The engine already does inverse dynamics and static optimisation over all 416 muscles in about 2 ms.
- **Visual.** "See the load move through your spine" is exactly the kind of render in the reference image.

### Research claim

> Camera-only, real-time estimation of lumbar spinal loading with a full-body musculoskeletal model in a web browser,
> with stated uncertainty, validated against in-vivo posture patterns and an established OpenSim lifting model.

The claim is about **relative** loads, rankings and trends with a stated band, **not** an individual's exact disc force.

---

## 2. What exists and what is new

| Piece | State |
|---|---|
| Camera, MediaPipe pose, One Euro filtering, framing, PWA, phone layouts | Exists (Motion Twin) |
| Full-body IK, inverse dynamics, ground force, static optimisation (416 muscles) | Exists (`engine.ts`) |
| On-device capture, measurement, Bland-Altman / ICC, zip export | Exists (pilot mode) |
| **Disc load engine** (compression, shear at L5/S1, L4/L5) | New: M1 |
| **Passive spine tissue term, hand-held load, bracing band** | New: M1 / M2 |
| **Lift Lab, Desk Check, What-if, Report** | New: M2, M4 |
| **Anatomical muscle meshes driven by the simulation** | New: M3 |
| **Validation scripts and paper figures** | New: M5 |

---

## 3. System overview

```
 camera ─► MediaPipe Pose ─► One Euro ─► framing / side-on check
                                             │
                     user inputs: height, mass, held load (kg), support (none / backrest / arms on desk)
                                             ▼
 ┌──────────────────────── FullBodyEngine (exists) ──────────────────────────┐
 │ IK (37 dofs, lumbopelvic prior) → qvel/qacc (QuadFit) → inverse dynamics   │
 │ → ground/seat force → static optimisation (416 muscles)                    │
 └───────────────┬───────────────────────────────────────────────────────────┘
                 ▼
 ┌──────────── SpineLoads (new, web/src/spine/loads.ts) ─────────────────────┐
 │ top-down net load on the subtree above L5/S1 and L4/L5                     │
 │ + muscle forces crossing each level (line of action from tendon paths)     │
 │ + passive tissue moment (literature curve)                                 │
 │ → compression, AP shear, lateral shear, in the disc frame                  │
 └───────────────┬───────────────────────────────────────────────────────────┘
                 ▼
 ┌──── Band (new, band.ts, 5 Hz) ────┐     ┌──── Modes (new) ──────────────────┐
 │ trunk angle ±σ, lumbopelvic split, │ ──► │ Lift Lab · Desk Check · What-if    │
 │ bracing floor 0 / on, load ±       │     │ · Report (on-device, export)       │
 └────────────────────────────────────┘     └───────────────┬────────────────────┘
                                                            ▼
 ┌──── AnatomyView (new, M3) ────────────────────────────────────────────────────┐
 │ MyoFullBody bones + Z-Anatomy muscle meshes skinned to the simulation's own    │
 │ tendon paths (GPU), translucent layered shader, discs coloured by load,        │
 │ selective glow, LODs for phone/laptop                                          │
 └────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Modules

### 4.1 Capture (mostly exists)

- **Side-on camera** is the default for Lift Lab and Desk Check, because forward bending is what drives lumbar load and
  is best seen from the side. The framing bar from pilot mode is reused. Required in view: ear, shoulder, hip, knee,
  ankle and the hands.
- **Held load**: the user enters the box mass. The camera cannot weigh it.
- **Support**: none, backrest or forearms on desk. This decides what can be claimed (see 4.3).
- **Head-forward angle** (ear relative to shoulder) is shown as an angle only. The model has no neck joints (the
  MyoFullBody neck joints are commented out), so there is no neck load.

### 4.2 Pose to model (exists, small changes)

- The lumbar spine has 3 independent motions at L5/S1 (`flex_extension`, `lat_bending`, `axial_rotation`); L4/L5 to
  L1/L2 follow through the model's couplings (`*_con` joints). The camera sees only the shoulder-to-hip line, so how
  trunk lean is split between **pelvis tilt** and **lumbar flexion** is not observable.
  - **Change:** replace the current fixed lumbar prior with an explicit **lumbopelvic rhythm** prior (ratio of lumbar
    to pelvic contribution as a function of trunk flexion, from the literature, chosen in M1). Its spread is one input
    to the uncertainty band.
- **Hand-held load**: add the box mass to the two hand bodies (`lunate_r`, `lunate_l`), split by which hands hold it.
  Inverse dynamics then includes the box's weight and inertia automatically. The masses are already rescaled per
  person in `setPerson`, so this reuses that path.

### 4.3 Spine load engine (new: `web/src/spine/loads.ts`)

For each level (L5/S1 = joint between `sacrum` and `lumbar5`; L4/L5 = between `lumbar5` and `lumbar4`):

1. **Net load from above (top-down).** The wrench the lower spine must supply to everything above the level:
   gravity and inertia of the subtree (lumbar vertebrae above, abdomen, thorax, head, arms, held load). Taken from MuJoCo
   (`mj_rnePostConstraint` → `cfrc_int`), converted to the joint frame, and cross-checked against an explicit
   Newton-Euler sum in the self-check.
   - **Top-down matters:** foot and seat forces act **below** the level, so errors in them do not enter. The same
     holds for sitting on a seat with no backrest. A **backrest** or **forearms on a desk** act **above** the
     level and are not observed, so those cases are shown as "not supported: upper bound only".
2. **Muscle forces crossing the level.** For each actuator, find the tendon-path segment that crosses from a body
   below the level to a body above it (`ten_wrapadr`, `wrap_obj`, `site_bodyid`). Its force acts along that segment.
   Precompute the crossing list once per level; there are roughly 150 trunk fascicles in the model.
3. **Passive tissue.** The model has no spine stiffness, and passive muscle force is switched off. Ligaments and
   stretched tissue carry a real share of the moment in deep flexion. **Add a published passive lumbar flexion
   moment-angle curve** (chosen and cited in M1) as a generalised force on the lumbar dofs before static optimisation.
   It is shown separately ("passive tissue: 18%").
4. **Joint reaction** = −(net load from above) − Σ(muscle forces crossing). Expressed in the **disc frame**:
   normal from the `lumbar5` body frame, checked against the mesh endplate in M1. Outputs:
   - compression (N, body weights)
   - anterior-posterior shear
   - lateral shear
   - the flexion moment and its split into muscles vs passive tissue
5. **Reference lines**: NIOSH action limit **3,400 N** and maximum permissible limit **6,400 N** compression. Shown as
   context, never as a verdict on a person.

**Known bias (stated in the UI):** static optimisation picks the least-effort muscle pattern, so it leaves out
co-contraction (bracing) and intra-abdominal pressure. That tends to **underestimate** compression.

### 4.4 Uncertainty band (new: `web/src/spine/band.ts`)

Every number has a range. Running at about 5 Hz, re-solve the pose with:

| Input | Spread |
|---|---|
| Trunk flexion | ±σ, σ measured in the pilot (start with 5°) |
| Lumbopelvic split | Literature range |
| Bracing | Off, or a minimum abdominal and back activation floor (for example 10%), which gives the upper bound |
| Held load | ±10% if the user estimated it |

- **Cost:** each re-solve is about 2 ms, so 4 to 6 per 200 ms is affordable.
- **Same MjData:** reuse the one MjData and save and restore qpos, qvel and qacc. A second MjData runs out of WASM
  memory.
- **UI:** "Compression 2,400–2,900 N (≈ 3.4–4.1 × body weight)", with a shaded band on every plot.

### 4.5 Modes

**Lift Lab** (M2, the demo and the paper's main task)
- Pick a box mass and lift: squat, stoop or free. The app detects each lift (trunk flexion and hand height) and
  logs its peak compression, peak shear, peak moment and time above 3,400 N.
- **Compare** two lifts side by side: the same anatomy view twice, a ratio card ("stoop ≈ 1.4× squat") and
  overlaid curves.
- The spine and discs glow by load as it happens.

**Desk Check** (M4)
- Laptop webcam or phone side-on. Shows trunk flexion, head-forward angle and L5/S1 compression with no backrest.
- Records time in each posture band, plus a gentle break reminder if the user turns it on.
- With a backrest it switches to "upper bound only" (see 4.3).

**What-if** (M4, education)
- Freeze a pose, then drag sliders: trunk lean, knee bend, how far out the load is held, load mass.
- Disc load and muscles update instantly. No camera needed, so it works for teaching and in talks.

**Report** (M4)
- Session timeline, lift table and posture time. Exported on the device as PDF/CSV/JSON (reuses pilot-mode
  export and store).
- Carries the build stamp, model hashes and every assumption made (support, load, bracing).

### 4.6 Anatomy visuals (M3): towards the reference image

**Assets, built offline in Blender** (`blender/anatomy/*.py`, via the Blender MCP)
1. Import the **Z-Anatomy** muscles (from BodyParts3D, **CC BY-SA 4.0**). Take about 100–140 major muscle meshes,
   not one per fascicle actuator.
2. **Fit to MyoFullBody.** Match bony landmarks on both skeletons. Warp Z-Anatomy onto MyoFullBody's neutral pose
   region by region (thin-plate spline), and apply the same warp to the muscles.
3. **Map muscles to actuators.** For example, multifidus ← 50 `MF_m*` fascicles, latissimus ← `LAT*`, and
   erector spinae ← `IL_*` and `LTp*`. Stored as `anatomy_map.json`.
4. **Bind each vertex to its actuators' tendon paths.** For each vertex store up to 4 nearest paths of its mapped
   actuators, with weights, the position `u` along the path and an offset in the path's local frame. These are
   vertex attributes.
5. Export glTF with meshopt compression and quantisation, plus KTX2 textures. Two LODs: laptop about 400k triangles,
   phone about 120k.

**Runtime** (`web/src/spine/anatomy.ts`)
- **Path-driven muscle skinning on the GPU:**
  - Each frame, upload the tendon-path samples already computed for the current tube view (416 paths × 12 points)
    as a float texture.
  - The vertex shader rebuilds each vertex from its paths: position on the path at `u`, plus the offset in the path
    frame.
  - The offset is scaled for **volume-preserving bulge**: thicker when shorter, plus extra with activation.
  - Muscles therefore move, shorten and bulge exactly as the simulation does, and stay a measurement, not
    decoration.
- **Bones:** MyoFullBody's own meshes (already aligned), with a bone material.
- **Materials:**
  - Translucent layered flesh (fresnel rim, approximate subsurface, fibre streaks along `u`).
  - Glossy tendon and fascia.
  - Activation shown as warm tint and inner glow.
- **Discs:** small elliptic cylinders between the vertebrae, coloured by compression against the NIOSH lines.
- **Highlight system:** any structure (spine, a disc, one muscle) gets a selective bloom glow. That is the green spine
  of the reference image.
- **Polish:** studio lighting, soft shadow, depth of field on laptop only, optional chair and desk props.
  Phone runs LOD 1, no depth of field and half-resolution bloom, with a 30 fps target.

**Licence:** the anatomy files sit in `web/public/anatomy/` with their own CC BY-SA licence and notice. The code stays
under the project licence.

### 4.7 Files

```
web/spine.html                    new page (PWA scope shared with live.html)
web/src/spine/loads.ts            disc load engine (4.3)
web/src/spine/passive.ts          passive lumbar moment curve
web/src/spine/band.ts             uncertainty band (4.4)
web/src/spine/lift.ts             lift detection, peaks, compare
web/src/spine/desk.ts             posture bands, timers
web/src/spine/whatif.ts           slider-driven pose
web/src/spine/report.ts           export (reuses pilot/store, pilot/zip)
web/src/spine/anatomy.ts          path-skinned muscle view + materials
web/src/spine/selftest.ts         synthetic checks (5)
blender/anatomy/*.py              fit, map, bind, export
live/spine_crosscheck.py          OpenSim JointReaction on the same pose (5)
paper/spine/                      figures + tables, regenerated by script
```

---

## 5. Validation and paper

| Step | What | Pass criterion |
|---|---|---|
| V1 Synthetic | (a) quiet standing: L5/S1 compression ≈ upper-body weight + muscle forces, shear ≈ 0; (b) static hold of a known mass at a known reach against a hand-computed 2D link-segment model; (c) top-down check: changing the foot/seat force split leaves the disc load unchanged; (d) `cfrc_int` vs explicit Newton-Euler | (b) within 5% for the net moment; (c), (d) to numerical precision |
| V2 Posture pattern | Standard postures (standing, upright and relaxed unsupported sitting, forward bend, lifting with flexed vs straight back, load close vs far) vs the in-vivo intradiscal pressure pattern of Wilke et al. 1999 (values transcribed from the paper in M5) | Rank order matches; ratios reported with r |
| V3 Model cross-check | The same poses and loads through an established OpenSim lumbar lifting model (candidate: Beaucage-Gauvreau et al. 2019, from the same Christophy lineage; to verify in M5) and, if licensable, 3DSSPP | Compression agreement (bias, limits of agreement, %) |
| V4 Human pilot | Volunteers (codes only) do light lifts (≤ 5 kg) squat vs stoop and set postures. Stickers at C7, greater trochanter and lateral malleolus; trunk angle measured on clean photos, like the knee pilot | Trunk-angle agreement (Bland-Altman, ICC); within-person stoop/squat ratio consistency |

- **V4 needs ethics clearance and written consent** through the department before any data collection. Keep loads
  light and the protocol non-strenuous.
- **Venue:** EMBC-style conference paper first (system + V1–V3 + early V4), then an ergonomics or rehab journal with
  the full pilot.
- **Integrity:** figures regenerated by script, held-out pilot data not used for tuning, and every limit from 4.3 and 4.4
  in the paper.

---

## 6. Milestones

| # | Milestone | Done when | Suggested model |
|---|---|---|---|
| M0 | Groundwork: merge `pilot-mode` + `fullbody` into `main`; `spine.html` shell from the full-body page; mesh compression of the bones | First load under 8 MB, main builds and deploys | Sonnet |
| M1 | Spine load engine: crossing muscles, top-down net load, disc frame, passive curve, lumbopelvic prior, self-test V1 | V1 passes; under 1 ms extra per frame | **Opus, high** |
| M2 | Lift Lab + uncertainty band + compare view (on the current tube visuals) | Squat vs stoop demo works on laptop and phone; band shown everywhere | Sonnet |
| M3 | Anatomy visuals: Blender pipeline + path skinning + materials + glow + LODs | Phone ≥ 30 fps, laptop ≥ 60 fps; looks like the reference | **Opus, high** |
| M4 | Desk Check, What-if, Report | All three usable; report exports on the device | Sonnet |
| M5 | Validation V2–V4 + paper draft | Tables and figures from scripts; draft written | Opus |
| M6 (optional) | Marker assist: two coloured stickers (T12, sacrum) tracked by colour in the side view to measure lumbar curvature directly; RTX "lab mode" pose model | Lumbar split measured, not assumed | later |

Order rationale: M1–M2 produce the science and a working demo on the existing visuals. M3 is the biggest single chunk
and can start in parallel once M1's interface (loads per level, highlights) is fixed.

---

### M1 status (2026-12-06): done

Built as planned, with three changes found while testing:
- **Per-level muscle balance.** With the model's couplings folded, muscles only balanced the sum of the five lumbar levels'
  moments, so up to 12 N m at L5/S1 was carried by the kinematic constraint and compression was under-counted.
  The engine now keeps the coupled motion but asks muscles to balance each level (`FullBodyEngine.unfold`); the
  abdomen's coupled rotation is treated as locked (`lockDeps`).
- **Lumbar residual allowance 1 N m** (was 5): with 5 the sharing preferred leaving moment unbalanced.
- **Reserve extensor.** The model's back extensors reach about 130-150 N m; past capacity the rest is carried by a
  reserve 5 cm behind the disc (10 cm in front for flexion), shown in the UI with its added compression.
Also fixed: MuJoCo's cached subtree masses were not updated when segment masses were scaled to the person, which
shifted the centre of mass (and the foot share) on the full-body page.

### M2 status (2026-12-06): done

Built: the band (`band.ts`), Lift Lab (`lift.ts`, Lifts tab), lift demo performers, and engine support (activation floor, scenario re-solve).
Differences from the plan above:
- **Band method.** One-at-a-time scenarios combined root-sum-square, up and down separately, and labelled a sensitivity range (not a
  confidence interval). Trunk angle +/-5 deg is a placeholder until V4 measures it. The lumbar-share scenario scales the lumbar
  flexion the passive curve sees to 23.9-60 deg against the 41.6 mean (Esola et al. 1996 abstract); it only matters when the back is
  flexed. Bracing is a 10% floor on the 162 muscles crossing the lower back and only raises the load (about +490 N in a stoop lift).
- **Compare** shows the ratio of peaks and its spread over the same scenarios (so errors common to both lifts cancel), plus overlaid
  curves. Side-by-side anatomy replay moves to M3 (it needs the new visuals).
- Demo lifts reach a 0.4 m box (low shelf), not the floor; the performer's arms do not reach lower at these joint settings.
- Camera path not tested yet: lift detection uses the model's hand heights relative to the standing carrying height.

### M3 status (2026-12-06): done, with deferrals

Built: `blender/anatomy/extract.py` (Blender, headless), `web/scripts/anatomy/{model_dump,build}.ts`, `web/src/spine/anatomy.ts`
(+ `anatomy_check.ts`), assets in `web/public/anatomy/` with their CC BY-SA notice. Differences from the plan above:
- **Fit.** One similarity transform per model body from bone ICP (model bone mesh -> Z-Anatomy bones, trimmed, scale held within
  15% of the global fit), blended near the bones (Gaussian in distance excess, 2.5 cm), instead of a thin-plate spline on
  landmarks. Median residuals 2-5 mm on all 28 fitted bodies. The neutral pose is the app's own (couplings applied, feet on the floor):
  the raw `qpos0` left the patellae 58 mm off, which the new neutral-pose check caught.
- **Skinning.** Two paths per vertex (not four), plus a two-bone linear blend taken from where the primary path runs at that point;
  the path's displacement from that rigid prediction is added, then the vertex bulges about the path centre
  (sqrt of rest/current length, 0.9-1.18, +14% at full activation). The tendon paths are resampled to 16 points.
- **Muscles without actuators** (30 of 112 kinds) follow the nearest trunk/girdle or limb bones (Shepard weights) and are drawn
  without colour; transversus abdominis, spinalis/semispinalis thoracis and serratus posterior inferior borrow a neighbour's paths for motion only.
- **Bones** are Z-Anatomy meshes moved rigidly with their body (hands, feet distal of the tarsals and patellae keep the model's own).
- **Discs**: T12-L1 to L5-S1, blended between their two vertebrae by height; only L5/S1 and L4/L5 are coloured by computed load.
- **Glow**: emissive activation and an additive glass shader in X-ray mode; selective bloom, depth of field and props are deferred.
- **Performance** (this laptop, in-app browser): LOD 0 at 1600x1000 renders at 60 fps (median frame 16.5 ms, p95 24.8 ms);
  the anatomy update costs 0.6 ms CPU. Not yet measured on a phone.
- **Stretch**: in the self-test stoop the 99th percentile triangle edge stretch is about 1.5x; most of it is latissimus, rhomboids
  and adductor magnus lengthening with the arms forward and the hips flexed.

### M3b: the same anatomy on the Motion Twin (2026-12-06)

The Motion Twin (`live.html`) runs a different skeleton (Lenhart 2015, 49 segments, 88 muscle routes), so the Spine meshes cannot be
imported as they are. Instead `build.ts live` refits the same Z-Anatomy extraction to that skeleton and binds it to its routes:
- `web/scripts/anatomy/live_dump.ts` (`npm run anatomy-dump-live`) dumps the standing pose, bone meshes and routes the way the page
  calibrates them; `npm run anatomy-build-live` writes `web/public/anatomy/live/` (fit residual 2.3-4.9 mm).
- `web/src/spine/anatomy.ts` now takes an `AnatomySource` (bodies, paths, scale); `fullBodySource` is the MuJoCo one, `web/src/live/anatomy.ts`
  `liveSource` is the Motion Twin one (segment poses incl. uniform scale; route points fixed in segments, right side mirrored in z).
- The live twin is y-up, so the quantisation box is per twin (a MuJoCo-frame box clamped the upper body into a line: caught on the first render).
- The page's tube muscles and the replaced bones are hidden when the anatomy is ready; the softbox environment, floor, shadows and X-ray
  layers are the page's own. The torso is one rigid segment there (L5/S1), no arm or trunk routes, no discs.
- **Rigging in Blender.** The first live build bound each vertex to two bodies by distance, which folded poorly (knee tendons stayed
  straight, finger tendons trailed past the fingertips). `blender/anatomy/rig.py` now makes an armature from the 49 segments and
  binds the fitted muscle meshes with automatic weights (about 3 s for 130k vertices; 830 vertices in 7 muscles the solver cannot
  reach fall back to capsule-distance weights). The build masks each muscle to the bones it can follow (leg: pelvis, thigh, shin,
  foot of its side; arm: torso, arm and finger segments; head muscles: head), keeps four bones per vertex and writes `sb`/`sw`;
  vertices left with under 35% of their weight after masking use the two-body blend. Finger tendons are first laid along the
  twin's finger chains (`relayFinger`). The Spine page keeps the two-body format (no `sb`).
- Checks after the change: spine self-test 20/20 (10 reported), full-body page knee 2.9 deg / hip 3.6 deg / ankle 0.9 deg / standing 1.00 BW,
  `spine-test` passes, `tsc` clean; live demo ran at about 35 fps in the small in-app pane (LOD 1). Phone not yet measured.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Lumbopelvic split unobservable | Explicit prior plus spread in the band; M6 marker assist; V4 measures the trunk angle we do see |
| Static optimisation underestimates compression (no bracing, no intra-abdominal pressure) | Bracing upper bound in the band; stated; V3 compares with a model of the same type |
| Christophy coupling: L1–L4 follow L5/S1, so upper levels are not balanced independently | Report only L5/S1 and L4/L5; state it |
| Z-Anatomy fit looks off at extreme poses | Path skinning keeps muscles on their real lines; cap bulge; review in Blender at the pose library |
| Phone performance | LODs, half-res bloom, band at 5 Hz, worker-side MediaPipe stays as is |
| Over-reading by users | Ranges not single numbers; NIOSH lines as context; footer "Model estimate for research use; not a diagnostic measurement" |
| Licences | Z-Anatomy CC BY-SA kept separate with notice; MoBL-ARMS non-commercial noted; 3DSSPP only if its licence allows |

---

## 8. Honest UI text (always shown in the relevant place)

- "Model estimate for research use; not a diagnostic measurement."
- "Disc load assumes no backrest and no arm support." (Desk Check when support = none)
- "Backrest or arm support detected/selected: shown as an upper bound."
- "Least-effort muscle pattern: bracing would raise these values." (band tooltip)
- "Head-forward is an angle only: this model has no neck joints."
- "Held load entered by you: the camera cannot weigh it."
