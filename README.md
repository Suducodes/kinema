# KINEMA · Twin Walkers

Two walkers on two treadmills: the same body at the same speed, except that one has calf
muscles at 40% of normal strength. Neither walker is motion-captured or animated. Each one
is an **OpenSim Moco predictive simulation**: the optimiser invents the whole gait by
minimising muscle effort. The weak twin's limp (lost push-off, heel-dominant stance, the
thigh and hip taking over) emerges from the physics.

**Live viewer:** https://suducodes.github.io/kinema/

## In the viewer

- **Weakness dial:** drag calf strength from 100% to 20%. The solved levels are 100 / 80 / 60 / 40 / 20%; between them the walker is blended at matched gait phase.
- **Compensation atlas:** one card per weakened muscle group (40%), each its own predictive simulation, with an activation fingerprint against the healthy walker. Click a card to make it walk.
- **Muscle map:** heat strips of every right-leg muscle across the gait cycle, healthy against the right twin.
- **X-ray load:** glass bones, muscles coloured by tendon force, and ground reaction force arrows.
- **Intro:** a short camera move with three captions on first visit.

## Motion Twin (live.html): real-time skeleto-muscular twin

A webcam drives the full-body Lenhart 2015 OpenSim skeleton with 88 leg muscles, entirely in the browser:

1. MediaPipe Pose Landmarker (33 3D points), One Euro smoothing.
2. Each OpenSim bone placed by aligning its body frame to the points, chained joint to joint with lengths calibrated to the user's height.
3. Ground force from Newton's second law over all segments, centre of pressure from the whole-body angular-momentum balance.
4. 3D Newton-Euler inverse dynamics up each leg; static optimisation (sum of squared activations) across 44 muscles per leg with OpenSim moment arms. The quadriceps' leverage through the patella comes from a solved OpenSim JAM knee-bending run (0-130 deg).
5. Coach (reps, depth, knee valgus, unevenness, tempo, landing softness), X-ray, record and CSV export, a demo performer, and a built-in self-check against known truth.

Hands: MediaPipe Hand Landmarker aims the model's own 15 finger bones per hand; the radius rolls over the ulna about the radioulnar axis (pronation/supination) and wrist angles are measured. A Visuals panel switches optional layers: muscle firing, deep muscles, hologram skin, load paths, angle arcs, motion trails, foot pressure, X-ray mirror (the anatomy drawn inside the person's own outline in the live video, each limb fitted to the tracked joints; check the fit maths with `npm run warp-test`) and bullet-time replay.

It installs as an app (web manifest + service worker; works offline once loaded): portrait camera view with auto-framing, a skeleton-only mode, phone layouts with front/back camera, and the whole skeleton scaled by one factor from the user's height.

`live/export_twin.py` builds `web/public/live/` (bones GLB, muscle routes, moment-arm tables). Self-check on a synthetic squat: knee 0.5 deg, hip 2.2 deg, ankle 0.7 deg mean error; standing ground force 1.00 body weight.

## Full-body twin (fullbody.html, beta)

The same camera pipeline on a full-body model: MuscleMimic's **MyoFullBody** (416 Hill-type muscles: legs, pelvis, lumbar
spine, shoulder girdles, arms, hands; the body DiffNeuSim uses) running in the browser on Google DeepMind's official
**MuJoCo** WebAssembly build. Every frame:

1. Pose: damped least-squares inverse kinematics of the model's joint centres onto targets rebuilt from the landmark
   directions with the model's own bone lengths (37 independent motions; 51 coupled joints follow the model's couplings).
2. Velocities and accelerations from a causal quadratic fit.
3. Ground force: the external wrench MuJoCo inverse dynamics needs at the root, put on the feet (centre of pressure from
   the moment balance, shared by where the centre of mass sits); joint torques = inverse dynamics minus J'F at each foot.
4. Muscles: static optimisation over all 416 (min sum a^2 + sum (residual/sigma)^2) with MuJoCo moment arms and force-length.

Person size: the model keeps its geometry; height scales results (gravity g/k in model space, forces x k, torques x k^2).
Self-check (synthetic squat): knee 2.9, hip 3.6, ankle 0.9 deg mean error (the performer comes from a different skeleton),
standing ground force 1.00 BW, about 2 ms per frame for pose + physics + muscles on a laptop.
Limits: passive muscle force is left out (several MyoFullBody muscles are passively stretched at neutral standing and the
model balances them with joint springs); the synthetic jump is not ballistic, so its flight phase shows a large residual.
Licences: MyoFullBody Apache-2.0 (NOTICE in web/public/fullbody), derived from OpenSim models including MoBL-ARMS
(non-commercial use); MuJoCo Apache-2.0.

Loading: the model files are shipped as one `pack.bin` (gzip; STL meshes stored as unique vertices + indices, byte-for-byte the same triangles), 2.7 MB instead of 10 MB. Rebuild it with `node web/scripts/pack_fullbody.mjs` after changing files in `web/public/fullbody/`; without it the loader falls back to the individual files.

## Spine (spine.html, in development)

KINEMA Spine: live lower-back disc load from one camera (plan: `docs/SPINE_ARCHITECTURE.md`). M1, the disc-load engine, is in:

- **Loads at L5/S1 and L4/L5**: compression and shear in the upper vertebra's frame. Net load of everything above the level from MuJoCo (`cfrc_int`: gravity, motion, held load; top-down, so foot forces do not enter) + the force of each muscle whose path crosses the level (162 at L5/S1) + passive tissue tension.
- **Muscles balance each lumbar level** (the couplings fix how the levels move together, not who carries the load), with a 1 N m allowance; if the model's back muscles are at capacity, the rest goes to a shown reserve extensor 5 cm behind the disc.
- **Lumbopelvic prior**: the camera sees trunk lean, not the lumbar curve; the split follows Esola et al. 1996 (Spine 21:71-78; 41.6 deg lumbar of a 111 deg forward bend, phase ratios 1.9/0.9/0.4).
- **Passive tissue**: Watt et al. 2022 (Med Biol Eng Comput 60:2133-2157) flexion stiffness quartiles 0.34/0.65/1.28/2.36 N m/deg, as a tension 5 cm behind the disc.
- **Held load**: entered by the user, a point mass at the palms.
- V1 self-tests (Spine tab, or `npm run spine-test` in `web/`): net force and moment vs explicit sums (exact), the held load's moment (exact), foot-share invariance (exact), net force vs mass x centre-of-mass acceleration while moving (0.000%), muscle + passive balance at L5/S1 (within 1 N m), 0.03 ms per frame.
  Example values: standing 374 N (0.54 BW); stoop (pelvis 35 deg, lumbar 15 deg) 2,003 N; the same holding 10 kg 2,657 N.
- **Ranges (M2)**: each disc load comes with a sensitivity range: the frame is re-solved with one input changed at a time (trunk angle +/-5 deg, a placeholder until the pilot measures the camera's error; lumbar share of the bend 23.9-60 deg against the 41.6 mean, Esola et al. 1996; muscles braced at 10% of strength, upper side only; held load +/-10%) and the effects are combined root-sum-square, up and down separately. Not a confidence interval; about 15 ms per update, run 3-4 times a second.
- **Lift Lab (M2)**: finds each lift (hands go down to a load and back up, relative to the standing carrying height), reads the technique from the knees at the bottom (squat >= 70 deg, stoop <= 45 deg), and logs peak L5/S1 compression with its range, shear, moment, time above 3,400 N, and trunk lean. Pick two lifts to compare: ratio of peaks, its spread over the same scenarios (common errors cancel), and the overlaid load curves. Demo performers: Lift: squat, Lift: stoop (10 kg box). CSV export.
- **Anatomy (M3)**: Z-Anatomy muscle, bone and lumbar disc meshes (CC BY-SA 4.0, from BodyParts3D; licence in `web/public/anatomy/LICENSE.txt`) fitted to the MyoFullBody skeleton (one similarity fit per bone, 2-5 mm median residual) and driven by the simulation on the GPU: each muscle vertex follows the two nearest paths of that muscle's actuators (position along the path, plus the blend of the two bones the path runs between), bulges with shortening and activation, and glows with the simulated activation. Muscles the model lacks (trapezius, serratus, rhomboids, transversus abdominis...) follow the bones and stay uncoloured. The L5/S1 and L4/L5 discs are coloured by computed compression; X-ray mode shows the lumbar spine and discs through glass muscles. Laptop 260k triangles (3.6 MB), phone 80k (1.7 MB).
  Rebuild: `blender -b .zanatomy/blend/Startup.blend --python blender/anatomy/extract.py -- .zanatomy` (the Z-Anatomy file is downloaded into `.zanatomy/`, not committed), then `npm run anatomy-dump` and `npm run anatomy-build` in `web/`. The spine self-test adds: neutral pose reproduces the fit (0.00 mm), triangle stretch in a stoop (99th percentile about 1.5x, mostly latissimus, rhomboids and adductor magnus lengthening).
- **Anatomy on the Motion Twin (M3b)**: the same Z-Anatomy meshes are refitted to the Motion Twin's Lenhart skeleton (per-bone fit, 2.3-4.9 mm median residual) and bound to its 88 muscle routes, so the live page shows the full body (muscles, bones, X-ray) with its softbox lighting, floor and contact shadows; firing bands run along the working fibres. Arm, trunk and head muscles have no routes there, so they follow their bones and stay uncoloured; there are no discs in the live twin. The muscle skin weights come from a Blender rig: `blender/anatomy/rig.py` builds an armature from the twin's 49 segments and binds every muscle with Blender's automatic weights (bone heat diffusion), four bones per vertex, masked to the bones a muscle can follow; the browser blends the four bone matrices (`aS`/`aSW` attributes). Rebuild: `npm run anatomy-dump-live`, `npm run anatomy-build-live` (writes the meshes for Blender), `blender -b --python blender/anatomy/rig.py -- .zanatomy/live 0 1`, then `npm run anatomy-build-live` again (writes `web/public/anatomy/live/`, about 3.9 MB; the phone-size preview uses the 80k-triangle level).
- **Cut-open knee (Motion Twin, "Knee cutaway" button)**: a sagittal slice through the right knee on a dark studio background, with the camera locked on the joint from the lateral side, labelled parts with leader lines and a live flexion readout. The slice is two planes (thigh side follows the femur, shank side the tibia, blended across the joint) so it bends with the knee; the cut faces are drawn by back-face colouring (muscle red with fibre bundles, bone cancellous ivory), not by real capping. The joint parts come from Z-Anatomy at full detail (femur, tibia, fibula, patella, both menisci, ACL, PCL, collaterals, capsule ligaments, fat pad), fitted and skinned to femur/patella/tibia like the muscles; articular cartilage, patellar ligament, quadriceps tendon, popliteal vessels and tibial/fibular nerves are **procedural and schematic** (not from a scan) and are starred in the page. It follows the smoothed twin, and shows a notice when camera tracking is weak. Rebuild: `blender -b .zanatomy/blend/Startup.blend --python blender/anatomy/knee_extract.py -- .zanatomy`, then `blender -b --python blender/anatomy/knee_build.py -- <absolute path>/.zanatomy`, then `npm run anatomy-build-live` (writes `web/public/anatomy/live/knee.bin`, about 2 MB, fetched only when the button is first pressed). Next joints (hip, ankle, shoulder, elbow, spine, wrist and hand) reuse the same module.
- Not yet: intra-abdominal pressure, backrest support, neck, side-by-side anatomy replay, selective bloom. Central estimates are least-effort sharing; the range's bracing side shows how far co-contraction could raise them.

## Pilot measurement mode (knee-angle validation)

Opt-in screen in the Motion Twin (top bar **Pilot**, or the menu). It collects knee-angle validation data on a laptop webcam
in about 10 minutes per volunteer, with no goniometer: the reference angle is measured on a clean photo the app saves at
each hold. Everything stays on the device (IndexedDB); nothing is uploaded.

For the student running it:

1. **Set up.** Laptop on a table at the volunteer's hip height, 2.5 to 3 m away, side-on to their **right** leg. Put small
   stickers on the right hip (side bony point), knee (side) and ankle (outer bony bump). Open the app, press **Pilot**.
2. **Volunteer.** Enter a code (P01, P02... suggested; never a name), age, sex, height, weight. Press **Start camera** and
   adjust until the framing bar turns green (right hip, knee, ankle, foot and head in view; side-on).
3. **Capture.** Press **Start protocol**. The volunteer holds, in order, A standing straight, B half squat, C deep squat, then
   all three again. Each hold is captured by itself after the knee stays within ±2° for 3 s (a beep); the app saves a clean
   photo, an overlay screenshot and the physics of that window. If a hold goes wrong, pick its thumbnail and press **Redo**.
4. **Measure.** Open **Measure**, enter your rater ID (R1, a second person R2). For each photo click the hip, knee and ankle
   sticker centres (zoom with the wheel, drag points, arrow keys to nudge). Blind mode hides KINEMA's angle until you save.
   If a sticker is hidden, press **Stickers not visible** and recapture that hold. **Measure next unmeasured photo** moves on.
5. **Results.** Once 10 pairs exist the summary appears: bias, SD of differences, 95% limits of agreement, RMSE, MAE,
   Pearson r, ICC(2,1), a Bland-Altman plot, and the split by position; inter-rater ICC once R2 has measured 10 photos.
6. **Export** CSV, photos (zip), JSON (with clicked points) and physics (zip) after every session, then use **Delete all
   pilot data** when the data is safely copied.

Angle convention: knee **flexion**, straight leg = 0. Reference = 180° minus the interior hip-knee-ankle angle on the photo.
The physics files (one per hold) carry the app's OpenSim-named joint angles, ground force and centre of pressure, joint
moments, all 44 muscle activations per leg, the optimiser cost, segment poses, the app commit and the model file hashes.
`live/opensim_crosscheck.py` runs OpenSim Inverse Dynamics and Static Optimization on one such file and compares (see
the script's header; it lists every way the two computations are not identical). `npm run physics-sample` (in `web/`)
writes synthetic-performer physics files to `live/samples/` for trying it without a camera.

Self-tests: open `live.html` and run `await (await __pilot.load()).pilotSelfTest(__pilot.host)` in the console: the
synthetic performer goes through the protocol in front of a synthetic side-on camera (separate database).

## Status

| Part | State |
|---|---|
| Simulation pipeline (Moco, 2D model) | Working; reproduces the official OpenSim example bit-for-bit (objective 0.13507) |
| Gastrocnemius path fix (`sim/fix_gastroc.py`) | Done; knee moment arm at 90° flexion −2.21 cm vs reference −1.61 cm (bug: −0.14 cm) |
| Final twins (`sb_*`: wide joints, pelvis ±5°, trunk-stability weight 0.003, 1.2 m/s) | Done; 6/6 converged, alternate guess and 2× mesh agree within 0.3%; weak/healthy effort 3.15× |
| Validation vs real walkers (`sim/validate.py`, Fukuchi 2018, n = 23) | Healthy twin: hip 10.6°, knee 14.1°, ankle 3.4° RMSE; hip moment r = 0.97 |
| Self-selected speed | Dropped for now: an effort-only cost makes the walker creep (~0.45 m/s); needs a metabolic cost with a resting term |
| Viewer data | Final twins, plus the weakness-dial levels and atlas runs |

## Pipeline

```
sim/predict.py      Moco predictive gait (official example, parameterised; --regression checks it)
sim/fix_gastroc.py  condyle wrap + origin fix for the 2D model's gastrocnemius
sim/batch.py        4 conditions x (base, alternate initial guess, 2x mesh)
sim/validate.py     simulated healthy gait vs Fukuchi 2018 (RMSE, r, % within ±1/±2 SD)
sim/sweep_stability.py  trunk-stability weight calibration (healthy twin only)
sim/atlas.py        weakness-dial levels + atlas groups (same settings as the twins)
sim/export_web.py   run -> web/public/data/*.bin + *.json (seamless loop, interpolated)
sim/export_atlas.py dial + atlas runs -> viewer clips, fingerprints in manifest.json
blender/            Cycles film (render_film.ps1 runs build_twins.py, render_anim.py, encode_v2.py), bones.glb bake
web/                Vite + three.js viewer
```

Environment: `env/environment.yml` (conda, OpenSim 4.6). On Windows, put the env's
`Library\bin` on PATH or CasADi cannot load IPOPT.

## Limits (stated, not hidden)

- 2D model: sagittal motion only, so no side-to-side compensation, no arms, one trunk segment.
- Weakness is modelled as lost maximum force only (no tendon, sensory or control changes).
- Effort-minimising walkers; people may not choose the least-effort gait.

## Credits and licences

- OpenSim / Moco (Stanford, Apache 2.0). `sim/models/2D_gait.osim` and the reference files are
  from the opensim-core `example2DWalking` (Falisse et al. 2019; derived from gait10dof18musc).
  That example notes a gastrocnemius path issue, which `sim/fix_gastroc.py` addresses.
- Validation data: Fukuchi, Fukuchi & Duarte (2018), *A public dataset of overground and treadmill
  walking kinematics and kinetics in healthy individuals*, PeerJ 6:e4640, CC BY 4.0
  (figshare 10.6084/m9.figshare.5722711). Only the needed files are fetched, via `sim/remote_zip.py`.
- Comparison literature: van der Krogt et al. 2012; Ong et al. 2019; Falisse et al. 2019.
