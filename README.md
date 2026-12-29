# Raíces de Luz — MediaPipe Face + Hands & GPU POP Particle Cat

Real-time **CPU MediaPipe Face + Hands** tracking (`~7–13 ms`, **0% GPU/VRAM**), GPU **2D/3D Face Renderer**, and **24,000-particle GPU POP system** (crisp contour-anchored particle face + hand-chasing glowing Particle Cat) for TouchDesigner `2025.30000+`.

Keeping tracking 100% on CPU leaves your RTX GPU free for **StreamDiffusion / TouchDiffusion**, GPU particles, and **Resolume Arena** projection mapping.

---

## What's Included

- **`mediapipe_tracker/`** — Parallel CPU Face + 2-Hand TCP worker (`mp_worker.py`, port `13520`), both `.task` models (`face_landmarker.task`, `hand_landmarker.task`), facial/hand topology JSONs, and the 512-point sculpted cat template (`mp_cat_template.json`).
- **`components/`** — Drop-in `.tox` modules:
  - `mediapipe_face_tracker.tox` — 478 3D face landmarks, **52 ARKit blendshapes**, 6DoF pose, 42 3D hand landmarks, and 24 hand gesture/velocity channels (`openness`, `pinch`, `speed`, `index_x/y`).
  - `mediapipe_face_render.tox` — Switchable `3D Shaded Mesh` (854 CCW tris), `Neon Contours` (157 edges with nose), and `3D Wireframe + Dots`.
  - `mp_particles.tox` — 24k GPU POP particles (`~0.25 ms` total GPU): readable particle face + auto-morphing glowing Particle Cat that chases your hand with live blinks, jaw opening, and perking ears.
- **`baselines/RAIZ_DE_LUCES_mediapipe.toe`** — Complete ready-to-run TouchDesigner project snapshot.
- **`code/py/` & `code/glsl/`** — All synced Python extensions, callbacks, and GLSL compute shaders.

---

## 1. Quick Setup (Windows)

### Prerequisites
- **TouchDesigner `2025.30000+`** (uses native POPs: `glslPOP`, `feedbackPOP`, `pointgeneratorPOP`, `choptoPOP`, `soptoPOP`).
- **`uv`** (fast Python package manager): install via `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` if not already installed.

### Install the Python 3.12 MediaPipe Environment (~15 seconds)
Run from the root of this cloned repo in PowerShell:

```powershell
uv venv --python 3.12 mediapipe_tracker\.venv
uv pip install --python mediapipe_tracker\.venv\Scripts\python.exe mediapipe numpy pillow
```

> Both MediaPipe model files (`face_landmarker.task` and `hand_landmarker.task`) are already committed in `mediapipe_tracker\models\` — no extra downloads needed.

---

## 2. Open in TouchDesigner & Select Your Camera

1. Open **`baselines/RAIZ_DE_LUCES_mediapipe.toe`** in TouchDesigner `2025.30000+` (or drag-and-drop the `.tox` files from `components/` into your own project).
2. Make sure the **TouchDesigner timeline is playing** (Spacebar / Play button) so `onFrameEnd` ticks the tracker and cat-chase controller.
3. **Select your webcam:** dive inside `/project1/mediapipe_face_tracker`, select `videodevicein_default`, and choose your camera in the `Device` dropdown.
   - `Worker Python` and `Worker Script` auto-resolve relative to `project.folder` (`mediapipe_tracker\.venv\Scripts\python.exe` and `mediapipe_tracker\mp_worker.py`), so you don't need to edit paths unless you moved folders.
4. **Test the Particle Cat:**
   - Look at `/project1/null_mp_particles` — your face renders in crisp glowing neon particles.
   - **Raise or wave a hand** → your face swirls into a glowing **Particle Cat** that chases your fingertip (`Automorph` & `Chasehand` are On by default).
   - Or select `/project1/mp_particles` and drag **`Cat Morph (Manual)`** (`0 → 1`) directly.

---

## 3. Connect TouchDesigner MCP (`tdmcp.tox`) to an AI Agent

To let an AI coding assistant (such as **Google Antigravity** or another MCP-compatible client) inspect and edit your live TouchDesigner network:

1. **Install `tdmcp.tox` in TouchDesigner:**
   - Download Derivative's official **`TDMCP-2025.30000`** package and extract `tdmcp.tox`.
   - Drag `tdmcp.tox` into `/project1` (named `tdmcp`).
   - On `/project1/tdmcp`, turn **Active = On**.
   - Default endpoint: **`http://127.0.0.1:13316/mcp`** (Streamable HTTP transport, port `13316`).
2. **Connect in Antigravity (or your MCP client):**
   - Install the **`touchdesigner`** plugin (pointing `mcp_config.json` to `http://127.0.0.1:13316/mcp`) — or copy the plugin bundle from Derivative's TDMCP zip into `~/.gemini/config/plugins/touchdesigner/`.
   - Open **Plugins Manager**, enable the **TouchDesigner** plugin, and complete the one-click **OAuth sign-in** prompt while TouchDesigner is running with `tdmcp` Active.
3. **Verify:** Ask the agent to check `project_info` or `get_errors` on `/project1`.

> **Tip:** Never delete `/project1/tdmcp` while working with the agent, or the live MCP connection will drop.

---

## 4. Sending to Resolume Arena (Spout)

- Keep the raw webcam trapped inside TouchDesigner (**privacy safeguard**: never send `videodevicein_default` or `null_mp_preview` to Spout).
- Route only stylized RGBA layers with transparent/black backgrounds via `spoutoutTOP`:
  - **`TD_Hero_Face`** ← `/project1/null_mp_render` (or your StreamDiffusion / family portrait switcher)
  - **`TD_Particles_FX`** ← `/project1/null_mp_particles` (24k face/cat particles & hand trails)

See `PROJECT_NOTES.md` for the full *Raíces de Luz* architecture and roadmap.
