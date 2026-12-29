# Raíces de Luz — TouchDesigner Dev Notes & Handoff

**Last Updated:** 2026-12-28
**Project:** *Raíces de Luz* (Soluna Productions — Bass Coast Festival 2027)
**Proposal Doc:** `https://docs.google.com/document/d/1PttBGW5We_e6Yfckz7QuDWucc4xuPBtj9YbVjKx9uyI/edit`
**TouchDesigner Build:** `2025.33230` (TDMCP plugin `v1.1.64` connected on port `13316`)

---

## 1. Installation Vision & Hard Constraints
- **Interactive tree-canopy projection mapping** honoring Alejandro's family (Glitza María, Daniel, Glitza Daniela) and pets (Luna & Sol).
- **Aesthetic:** Bass Coast 2027 *Neon Mixtape* (soft pencil sketch → glowing neon cyan/pink/violet lines; Dalí & Frida Kahlo surreal florals; human ↔ cat/dog morphs; calm & dreamlike, not beat-synced).
- **Hard Privacy Safeguard:** **No raw webcam image ever reaches the trees** — only stylized, face-only visuals and particles leave TouchDesigner.
- **Interaction:** Kinect USB 3 podium presence detection (**no buttons**), 30-second timeout fading smoothly back to the default family portrait loop.
- **Show Hardware:** Single RTX 4080 show PC running TouchDesigner + StreamDiffusion/TouchDiffusion → **Spout** → **Resolume Arena** → 18,500-lumen Christie D20HD-HS projector + 21 RGBW Art-Net par cans.

---

## 2. Saved Projects & Reusable `.tox` Components

### Active Project (Recommended Show Architecture — MediaPipe CPU + GPU POPs)
- **Working `.toe`:** `G:\Cursor AI Files\Touch Designer\RAÍZ DE LUCES_mediapipe.4.toe`
- **Snapshot:** `G:\Cursor AI Files\Touch Designer\RAÍZ DE LUCES\baselines\RAIZ_DE_LUCES_mediapipe.toe`

### Saved Backups (`baselines/`)
- `RAIZ_DE_LUCES_mediapipe.toe` — Current MediaPipe Face+Hands + 2D/3D Render + 24k GPU POP Particle Face & Hand-Chasing Cat.
- `RAIZ_DE_LUCES_gnm_2d_and_3d.toe` — Google GNM (2D GLR Contours + stabilized 3D GNM Head + 68 OpenXR blendshapes).
- `RAIZ_DE_LUCES_baseline_gnm_tracking.toe` — Protected original GNM baseline (do not overwrite).

### Reusable Components (`components/`)
- `mediapipe_face_tracker.tox` — CPU Face (478 3D pts + 52 ARKit blendshapes + 6DoF pose) + 2 Hands (42 3D pts + 24 gesture/velocity metrics).
- `mediapipe_face_render.tox` — GPU 2D/3D Face renderer (`3D Shaded Mesh` 854 CCW tris, `Neon Contours` 157 edges with nose, `3D Wireframe + Dots`).
- `mp_particles.tox` — 24,000-particle GPU POP system: crisp contour-anchored particle face + auto-morphing glowing Particle Cat that chases your hand + canopy pollen & dual-hand force fields.
- `gnm_face_tracker.tox`, `gnm_face_3d.tox`, `gnm_face_2d.tox` — Saved Google GNM alternative modules.

---

## 3. What's Built & Verified (0 Errors, 0 Overlaps)

### A. `/project1/mediapipe_face_tracker` (`MPTracker`)
- **Backend:** Isolated Python 3.12 venv at `mediapipe_tracker\.venv` running `mediapipe_tracker\mp_worker.py` over localhost TCP (port `13520`, parent-PID watchdog).
- **Models:** `mediapipe_tracker\models\face_landmarker.task` (3.76 MB) & `hand_landmarker.task` (7.82 MB) running **in parallel on CPU (XNNPACK)** — **~7–13 ms total, 0% GPU/VRAM used**, leaving ~100% of the RTX GPU free for StreamDiffusion + POPs + Resolume.
- **Synced TD Scripts (`code/py/mediapipe_face_tracker/`):** `MPTrackerExt.py`, `parexec_mp.py`, `exec_frame.py`, `script_mp_chop_callbacks.py`.
- **Outputs in `/project1`:**
  - `null_mp_preview` — Live Logitech BRIO feed + cyan face dots + pink hand dots.
  - `null_mp_tracking` — 16 channels (`face_detected`, `worker_fps`, `infer_ms`, bbox, head center/scale, 6DoF `tx/ty/tz/rx/ry/rz`).
  - `null_mp_blendshapes` — All **52 ARKit blendshapes**.
  - `null_mp_landmarks` — **478 3D points** (`u, v, z, px, py, pz`).
  - `null_mp_hands` — **42 3D points** (`0..20` Left, `21..41` Right; `u, v, z, px, py, pz, hand_id, detected`).
  - `null_mp_hand_metrics` — **24 channels** (`hands_detected`, `hand_distance`, plus `left_*`/`right_*` palm `cx/cy/cz`, `vx/vy/speed`, `openness`, `pinch`, `index_x/y`).

### B. `/project1/mediapipe_face_render` (`MPFaceRender`)
- **Output:** `/project1/null_mp_render` (transparent RGBA over black, aspect-aware ortho framing).
- **Styles (`Style` menu):**
  - `3D Shaded Mesh` — 854 CCW-oriented triangles with warm key + cyan rim lights (great Depth/Normal ControlNet input).
  - `Neon Contours` — 157 glowing edges (oval, brows, eyes, irises, nose bridge, nostrils, lips) + neon bloom.
  - `3D Wireframe + Dots` — Full tessellation wireframe + 478 dots.
- **Files:** `mediapipe_tracker\mp_face_topology.json`, `code\py\mediapipe_face_render\script_mp_topo_callbacks.py`, `code\glsl\mediapipe_face_render\glsl_deform_mp_compute.glsl`.

### C. `/project1/mp_particles` (`MPParticles`)
- **Output:** `/project1/null_mp_particles` (transparent RGBA over black, ready as Spout 2 `TD_Particles_FX`).
- **Performance:** **~0.25 ms total GPU** (`0.009 ms` compute for 24,000 particles!).
- **Behavior:**
  - **60% (14,400 pts)** spring-anchored along the **157 facial contour edges** so the human face reads razor-sharp.
  - **40% (9,600 pts)** ambient canopy pollen + fingertip velocity trails + dual-hand force field (vortex swirl, velocity fling, **pinch attracts**, **open palm fans**).
  - **Human ↔ Particle Cat Morph & Hand Chase:** Raise/wave a hand (`Automorph = On`, `Chasehand = On`) or drag `Catmorph` (`0..1`) to swirl into a **512-point sculpted glowing Particle Cat** (pointed perking ears, golden-amber almond slit eyes that blink with live blendshapes, pink nose/mouth opening with `jawOpen`, sweeping whiskers bending opposite chase velocity) that leaps off your face to chase your fingertip with spring-damper physics.
- **Files:** `mediapipe_tracker\mp_cat_template.json`, `mediapipe_tracker\export_cat_template.py`, `code\glsl\mp_particles\glsl_particles_compute.glsl`, `code\py\mp_particles\cat_chase_exec.py`, `code\py\mp_particles\script_templates_callbacks.py`, `code\py\mp_particles\parexec_particles.py`.

---

## 4. Production Signal Flow (TD → Spout → Resolume)

```text
[TouchDesigner — Generative & Interactive Engine]
  Webcam / Kinect RGB ──► MediaPipe CPU Worker (Face + 2 Hands, ~11 ms, 0% GPU)
  Kinect USB 3 Depth  ──► 30s Podium Presence State Machine (IDLE → ENTRY → MORPH)
                             ├──► Spout 1: TD_Hero_Face     (Family loop / Neon sketch / StreamDiffusion / Cat)
                             ├──► Spout 2: TD_Particles_FX  (24k GPU POP face, chasing cat, hand trails)
                             └──► OSC:     Show state & palette energy cues

[Resolume Arena — Projection Mapping & Art-Net Lighting]
  • Slice 1 (Canopy Hero):   TD_Hero_Face warped/feathered onto foliage
  • Slice 2 (Trunks/Roots):  TD_Particles_FX spilling across trunks & branches
  • 21 RGBW Par Cans:        Driven by Resolume Art-Net fixture map (single DMX owner)
```

---

## 5. Next Steps (Pick Up Here)

1. **Step 3 — Hero Face Engine (`hero_face_engine.tox`):**
   - Build the **30-second podium presence state machine** (`IDLE_FAMILY` → `ENTRY_NEON_SKETCH` → `ACTIVE_SURREAL_MORPH` → `FADE_OUT_30S`), ready to take either Kinect USB 3 depth presence or MediaPipe `face_detected` as fallback.
   - Add the **Family Portrait Idle Loop** slot (Alejandro's family & pets Luna/Sol with gentle breathing glow/parallax).
   - Wire the **StreamDiffusion / TouchDiffusion** hook (feeding `null_mp_render` 3D mesh/contours — never raw camera — for Dalí/Frida florals & surreal animal morphs).
2. **Step 4 — Resolume Handoff (`resolume_out.tox`):**
   - Add `spoutoutTOP` for `TD_Hero_Face` and `TD_Particles_FX` (pure black/alpha, privacy-gated).
   - Add `oscoutCHOP` for state/energy/palette cues to Resolume.
3. **Optional Upgrades:**
   - Generate a custom sculpted 3D Luna/Sol cat or dog head via the installed **Meshy** plugin and drive it with `null_mp_blendshapes` (52 ARKit channels).
   - Test **NVIDIA `facetrackCHOP`** if/when the NVIDIA AR SDK (Blackwell build for RTX 5070 Ti / Ada build for RTX 4080) is installed.

---

## 6. Technical Gotchas to Remember
- **Project Root vs Workspace:** TD's `project.folder` is `G:/Cursor AI Files/Touch Designer` (one level above `RAÍZ DE LUCES/`), so relative paths inside TD parameters start with `RAÍZ DE LUCES/...`.
- **Accented Path (`RAÍZ DE LUCES`):** Avoid `fileinPOP` on paths containing `Í`; use `scriptSOP → soptoPOP` or `fileinSOP → soptoPOP` instead.
- **Timeline Playback:** Make sure TouchDesigner's timeline is playing (`root.time.play = True`) so `exec_frame` and `exec_cat_chase` (`onFrameEnd`) tick every frame.
- **GNM Alternative Notes:** `gnm_tracker\` (Python 3.12 venv, `numpy==2.2.6`, WebGPU D3D12 runtime staged to `%TEMP%\litert_gpu_rt`) is fully intact if you ever want to use GNM 3D for pre-rendered hero family loops.
