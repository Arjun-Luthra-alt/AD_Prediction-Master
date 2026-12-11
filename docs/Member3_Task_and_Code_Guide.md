# NeuroScan AI — Team Member 3 Complete Study Material, 360° 3D Skull Guide & Color Customization Reference

**Role:** Frontend UI/UX, 360° Interactive 3D WebGL & Data Visualization Lead  
**Files Owned:**  
- **3D WebGL Engine:** `static/js/brain3d.js` (1,425 Lines)  
- **SVG Chart Library & UI Helpers:** `static/js/charts.js` (243 Lines), `static/js/app.js` (17 Lines)  
- **Design System & Responsive CSS:** `static/css/style.css` (994 Lines)  
- **HTML / Jinja2 Pages (8 Templates):** `base.html` (115), `login.html` (117), `signup.html` (115), `dashboard.html` (312), `mri.html` (287), `clinical.html` (281), `analytics.html` (134), `history.html` (117)  
- **Anatomical Atlas Images:** `static/images/brain_3d_skull_atlas.jpg`, `static/images/brain_sagittal_atlas.jpg`  
**Frontend Stack:** HTML5, CSS3 (Grid + Flexbox + CSS Variables + `@media print`), Vanilla ES6+ JavaScript, **WebGL1 + Custom GLSL Shaders + 2D HTML5 Canvas**, **Custom Zero-Dependency SVG Charts (`NeuroCharts`)**, Jinja2 `3.1.5` (`| tojson`), Asynchronous `fetch()` REST Calls — **100% Zero External CDN Dependencies**.

---

## 1. Member 3 Task Overview (Easy Explanation)

While Member 1 built the AI models and Member 2 built the Flask + SQLite backend, **Member 3 builds everything the user and evaluator actually see, click, rotate, and inspect in the browser**:

1. **Responsive Clinical Shell & Auth Experience (`base.html`, `login.html`, `signup.html`, `style.css`, `app.js`):** Dark-navy clinical sidebar (`#0b132b`), responsive mobile drawer, flash banners, split-screen login/signup showcase with real MRI class thumbnails, password eye-toggles, and a 1-click **Auto-Fill & Sign In as Evaluator** button.
2. **Centerpiece 360° Interactive WebGL Skull, Brain, Muscles & Cross-Section Explorer (`brain3d.js` + `dashboard.html`):** Built cleanly in raw **WebGL1 + GLSL shaders** without Three.js. Evaluators can drag 360°, scroll to zoom, switch **4 visual modes** (`3D Brain + Blue Skull`, `Sagittal Cross-Section`, `In-Skull + Muscles`, `Full Skull + Muscles`), simulate **4 dementia stages** (`Healthy` → `Moderate AD`), and click **6 glowing deficiency corner points**.
3. **Custom Zero-CDN SVG Visualization Suite (`charts.js`):** Renders razor-sharp interactive gauges, horizontal/vertical comparison bars, 50-epoch dual-axis training curves, donut breakdowns, and dynamic heatmapped confusion matrices.
4. **Diagnostic Studio & Audit Pages (`mri.html`, `clinical.html`, `analytics.html`, `history.html`):** Drag-and-drop MRI uploads + 8 dataset test tiles showing side-by-side gradient saliency overlays, 4-tab 32-feature clinical form + batch CSV/ZIP table + `window.print()` clinical reports, and history deletion/CSV export.

---

## 2. How the 360° Rotating 3D Skull, Brain & Muscles Explorer Works (`brain3d.js`)

Evaluators love asking how the 360° skull centerpiece works. Here is the exact pipeline step by step:

### Step 1: Dual Stacked Canvases (`dashboard.html` L72–75 & `style.css` L793–810)
Inside `.canvas-stack`, **two `<canvas>` elements sit directly on top of each other** at identical responsive pixel sizes (Device Pixel Ratio capped at `2` in `resizeCanvases()`, `brain3d.js` L1116):
- **Bottom Layer (`#brain3dCanvas` — WebGL1 Context):** Draws the lit 3D sculpted skull, cortical brain, muscles, venous sinuses, and sagittal cross-section plane in GPU memory at 60 FPS using `gl.DEPTH_TEST`.
- **Top Transparent Layer (`#brain3dHud` — 2D Canvas Context):** Captures mouse/touch drag, wheel zoom, and hover/click events, and draws crisp floating hotspot rings, pulsing dots, and pill labels directly over the 3D scene (`position: absolute; z-index: 2`).

### Step 2: Procedural 3D Anatomy Built in Pure Math (`L198–832`)
Instead of downloading external `.obj` or `.glb` files (which could fail offline), `MeshBuilder` (`L211–362`) builds watertight triangle meshes programmatically:
- **Sculpted Cranium, Jaw, Teeth, Eyes & Spine (`buildCraniumAndJawMesh`, L413–441):** Deforms a sphere into the human vault, temporal fossa, brow ridge, hollow eye orbits, cheek bones, nasal cavity, hinged mandible, 18 tooth spheres (`mat 4`), glossy eyes (`mat 3`), and 5 cervical vertebrae (`mat 7`).
- **9 Striated Facial & Neck Muscles (`buildMusclesMesh`, L443–506):** Sweeps tubular spline ribbons (`addRibbon`, `mat 2`) for Sternocleidomastoid, Masseter, Trapezius, 3-fan Temporalis, Frontalis, Orbicularis Oculi (`eyeRing`), Zygomaticus, Buccinator, and Occipitalis.
- **Convoluted Cortex & Glowing Vessels (`buildSculptedBrainMesh`, L509–637):** Warps `96×64` vertices using the 3D folding field `gyriHeight(x, y, z)` (`L198–208`) to sculpt real cerebral gyri, deep sulci, Sylvian fissure, cerebellar folia (`mat 8`), Pons/Medulla (`mat 9`), glowing cyan sagittal/Sylvian venous sinuses (`mat 5`), and amber cranial nerve filaments (`mat 10`).
- **Live 1024×1024 Sagittal Texture (`createSagittalTexture`, L676–828):** Draws the spongy diploë bone rim, cingulate/central/calcarine sulci, ivory Corpus Callosum, Cerebellum *Arbor Vitae*, Thalamus/Pons, expanding cyan lateral ventricle, and stage-colored Hippocampus onto an offscreen canvas uploaded as `uSagTex`.

### Step 3: 4 Visual Modes Controlled by GLSL Shader Uniforms (`L858–1007` & `L1328–1350`)

| Mode Pill (`data-mode`) | Uniform Settings & Draw Order (`drawFrame`) | Visual Effect |
| :--- | :--- | :--- |
| **`glossy`** (`3D Brain + Blue Skull`) | Clear dark black `(0.01, 0.015, 0.03)`; draw `brainFullBufs[stage]` opaque; enable `gl.BLEND`, `depthMask(false)`, set `uXraySkull=1.0`, draw `skullBuf` + translucent `haloBuf`. | Translucent Fresnel blue X-ray skull (`pow(1.0 - abs(dot(N, V)), 1.9)`) glowing around a glossy cortex with cyan sinuses. |
| **`sagittal`** (`Sagittal Cross-Section`) | Set `uHalfSkull=1.0`; draw half `skullBuf` + `brainRightBufs[stage]` + `sagPlaneBuf`. | Fragment shader discards left skull vertices (`vPosObj.x < -0.005`), exposing the live `1024×1024` midsagittal anatomy texture! |
| **`cutaway`** (`In-Skull + Muscles`) | Set `uCutaway=1.0`; draw `skullBuf` + `musclesCutBuf` + `brainFullBufs[stage]`. | Cuts a smooth elliptical window out of the left parietal/temporal bone (`ellipseR < 1.0`) with a warm diploë cut rim revealing the brain inside. |
| **`full`** (`Full Skull + Muscles`) | Draw opaque `skullBuf` + `musclesFullBuf`. | Complete bilateral outer cranium, jaw, teeth, cervical spine, and all striated muscles. |

### Step 4: 4 Dementia Stages & Real Structural Morphing (`STAGES`, L10–51 & `L1070–1074`)
At startup, `brain3d.js` pre-builds 4 GPU brain meshes and 4 sagittal textures (`healthy`, `very_mild`, `mild`, `moderate`). Switching stages shrinks `brainShrink` (`1.0 → 0.925`), enlarges `ventricleScale` (`0.72 → 1.52`), shrinks `hippoScale` (`1.06 → 0.58`), increases `uRisk` (`0.14 → 0.96`), and recalculates every region's Deficiency Risk bar (`L1139`).

### Step 5: How 360° Rotation & Clickable Corner Points Align Perfectly (`L1303–1415`)
1. Clicking or dragging updates `yaw` (unlimited 360° horizontal spin) and clamped `pitch` (`[-1.35, 1.35]` rad). Mouse wheel updates `zoom` (`[0.72, 1.55]`). Clicking a hotspot chip or point sets `targetYaw`/`targetPitch` for smooth animated camera fly-to (`L1287–1296`).
2. Each frame builds the 4×4 Model-View matrix `mv` and Model-View-Projection matrix `mvp = proj * mv` (`L1303–1310`).
3. Every hotspot's 3D coordinate `[x, y, z, 1]` is multiplied by `mvp` (`mat4TransformVec4`, `L1355`), perspective-divided (`c[0]/c[3]`, `-c[1]/c[3]`), and mapped onto pixel `(sx, sy)` on `#brain3dHud`.
4. Hovering or clicking within `24 px` (`Math.hypot(h.sx - mx, h.sy - my) < 24`, `L1257, L1271`) selects that corner, fires camera focus, shifts the 3D surface glow (`uHighlightPos`), and updates the right-hand Pathology Inspector!

---

## 3. How to Change Color of Points, Hotspots & 3D Anatomy in Code (Complete Guide)

All point/hotspot colors live in **`static/js/brain3d.js`** (with matching inspector badge/chip styles in **`templates/dashboard.html`** and **`static/css/style.css`**). Here is **every single color control** and how to customize it:

### Method A — Change the 2D HUD Point Colors by Risk Level (`brain3d.js` Line 1365–1383)

Currently, points turn Red (High Risk `>= 70%`), Amber (Moderate Risk `42%–69%`), or Green (Low Risk `< 42%`), and the **selected** outer pulsing ring is Cyan (`#38bdf8`).

```javascript
// FILE: static/js/brain3d.js (Lines 1365–1383)
const sev = (0.35 + 0.65 * st.riskMultiplier) * hs.baseSeverity;

// 1. CHANGE THESE 3 HEX CODES to recolor High / Medium / Low risk dots:
const nodeColor = sev >= 0.70 ? "#ef4444"   // High risk dot fill & ring (Red)
                : (sev >= 0.42 ? "#f59e0b"  // Moderate risk dot (Amber)
                : "#10b981");               // Low risk dot (Green)

// 2. CHANGE "#38bdf8" to recolor the SELECTED outer pulsing ring:
hud.strokeStyle = isSelected ? "#38bdf8" : nodeColor;
hud.lineWidth = isSelected ? 2.4 : 1.5;

// 3. Center dot fill & crisp border ring:
hud.fillStyle = nodeColor;
// ...
hud.strokeStyle = "#ffffff"; // Inner white ring around the dot
```

### Method B — Give Each Brain Corner Point Its Own Unique Color (`HOTSPOTS`, Lines 53–138 & Line 1366)

If you want each of the 6 anatomical points to always have its own fixed color (e.g., Hippocampus Purple, Ventricles Electric Blue, Prefrontal Gold), add a `color` field inside `HOTSPOTS` (`L53–138`) and prefer `hs.color` on Line 1366:

```javascript
// STEP 1 — In HOTSPOTS (static/js/brain3d.js, Lines 53–138), add `color` per corner:
{
  id: "hippocampus",
  name: "Hippocampus",
  color: "#a855f7",   // Custom Purple point
  pos: [-0.35, -0.10, 0.08],
  // ...
},
{
  id: "ventricles",
  name: "Lateral Ventricles",
  color: "#06b6d4",   // Custom Cyan point
  pos: [-0.14, 0.14, 0.04],
  // ...
}

// STEP 2 — In drawFrame() (static/js/brain3d.js, Line 1366), use hs.color with fallback:
const severityColor = sev >= 0.70 ? "#ef4444" : (sev >= 0.42 ? "#f59e0b" : "#10b981");
const nodeColor = hs.color || severityColor;
```

### Method C — Change the Floating Label Pill Colors (`brain3d.js` Lines 1391–1405)

```javascript
// Selected label box vs unselected label box:
hud.fillStyle = isSelected ? "rgba(2, 132, 199, 0.96)"   // Selected pill background
                           : "rgba(11, 19, 43, 0.88)";   // Normal dark pill background
// Selected pill outline & text color:
hud.strokeStyle = "#ffffff";
hud.fillStyle = "#ffffff"; // Text color
```

### Method D — Change the 3D Glowing Spotlight Painted Directly on the Brain Mesh (`brain3d.js` Lines 958–963)

When a point is clicked, the WebGL Fragment Shader (`FS_SRC`) paints a soft 3D Gaussian heat glow directly onto the folded cortex around `uHighlightPos` (`hs.pos`). Colors in GLSL use **decimal RGB (`0.0` to `1.0`)** — divide standard `0–255` RGB values by `255.0`:

```glsl
// FILE: static/js/brain3d.js (Lines 958–963 inside FS_SRC)
float dHot = length(vPosObj - uHighlightPos);
float hotMask = exp(-dHot * dHot * 7.5); // Smaller 7.5 (e.g. 4.0) = wider glow radius
// Mix between Healthy glow color (teal-green) and High-risk glow color (red):
vec3 riskTint = mix(vec3(0.12, 0.78, 0.55), vec3(0.96, 0.22, 0.20), uRisk);
baseColor = mix(baseColor, riskTint, hotMask * (0.24 + 0.24 * uRisk));
```
*Tip: To highlight in bright Gold (`#facc15` = `1.0, 0.80, 0.08`) or Purple (`0.66, 0.33, 0.97`), replace `vec3(0.96, 0.22, 0.20)` with your target `vec3(r, g, b)`!*

### Method E — Change Sagittal Hippocampus Point, Inspector UI Bar & 3D Skull/Brain Colors

| Target Element | File & Exact Line | Current Value & How to Change |
| :--- | :--- | :--- |
| **Sagittal Hippocampus Dot** | `brain3d.js` `L816`, `L831` | `stageKeyColor()` returns `"rgba(239, 68, 68, 0.85)"` / `"rgba(245, 158, 11, 0.85)"` / `"rgba(16, 185, 129, 0.85)"` |
| **Sagittal Lateral Ventricle** | `brain3d.js` `L751`, `L754` | Fill `"#7dd3fc"` / `"#bae6fd"`, border `"#0284c7"` |
| **Right Panel Risk Bar** | `brain3d.js` `L1157` | `bar.style.background` sets `"#ef4444"` / `"#f59e0b"` / `"#10b981"` |
| **Active Corner Button Pill** | `style.css` `L912–916` | `.region-chip.active` uses background `#0b132b` and text `#38bdf8` |
| **Translucent X-Ray Skull** | `brain3d.js` `L889` | `mix(vec3(0.06, 0.42, 0.88), vec3(0.36, 0.88, 1.0), fresnel)` |
| **Cortex Gyri & Sulci** | `brain3d.js` `L951–955` | `sulcusDeep` (`0.24, 0.05, 0.08`), `gyrusMid`, `gyrusCrown` |
| **Striated Muscle Tissue** | `brain3d.js` `L967` | `mix(vec3(0.54, 0.13, 0.14), vec3(0.79, 0.27, 0.25), ...)` |
| **Cyan Venous Sinuses & Nerve Fibres** | `brain3d.js` `L982`, `L995` | Sinuses `vec3(0.14, 0.72, 0.98)`, spinal nerves `vec3(0.98, 0.56, 0.16)` |

---

## 4. Other Core Frontend Technologies — Explained Simply

### A. Custom SVG Chart Library (`NeuroCharts` in `static/js/charts.js`)
Instead of importing Chart.js or D3 from external CDNs, `NeuroCharts` builds inline `<svg viewBox="...">` elements directly from JavaScript arrays:
- Why SVG? Scales crisply at any monitor zoom or print resolution, requires zero network requests, and updates cleanly with `el.innerHTML = ...`.
- Security: Uses `NeuroCharts.escapeHtml(text)` (`L4–9`) on every label before placing text inside SVG markup to prevent XSS.

### B. Responsive CSS System (`static/css/style.css`, 994 Lines)
- Uses global `:root` CSS custom properties (`L1–17`: `--primary: #0ea5e9`, `--accent: #14b8a6`, `--bg-sidebar: #0b132b`, `--success: #10b981`, `--warning: #f59e0b`, `--danger: #ef4444`).
- Multi-column responsive CSS Grids (`.grid-4`, `.grid-2`, `.grid-asym`, `.explorer-grid`, `.fields-grid`) collapse cleanly across breakpoints at `1100px`, `860px`, and `560px` (`L949–988`).
- `@media print` (`L990–994`) automatically hides the sidebar, topbar, and `.no-print` buttons so clicking **Print Report** outputs a clean diagnostic PDF/paper sheet!

### C. Jinja2 Inheritance & Flask → JS Data Flow
- All 7 authenticated/inner pages or structural views inherit `base.html` via `{% extends "base.html" %}` (`dashboard.html`, `mri.html`, `clinical.html`, `analytics.html`, `history.html`), while `login.html` and `signup.html` use a standalone split `.auth-page` layout.
- Static page metrics (`mri_metrics`, `clinical_metrics`, `mri_counts`) travel safely from Flask via `{{ mri_metrics | tojson }}`. Live predictions travel asynchronously via `fetch()` using `FormData` (file uploads) or JSON payloads.

---

## 5. Line-by-Line Code Walkthrough of All Member 3 Files

### File 1: `static/js/brain3d.js` (Lines 1–1425)

- **Lines 1–8:** Module header documenting the 4 visualization modes (`glossy`, `sagittal`, `cutaway`, `full`).
- **Lines 9–51 (`STAGES`):** Configuration object for `healthy`, `very_mild`, `mild`, and `moderate` with morph factors (`ventricleScale`, `hippoScale`, `brainShrink`, `riskMultiplier`), badge CSS class, and anatomical summary.
- **Lines 53–138 (`HOTSPOTS`):** Array of 6 deficiency corners (`hippocampus`, `entorhinal`, `prefrontal`, `parietal`, `ventricles`, `precuneus`) holding exact 3D `pos`, camera fly-to targets (`yawTarget`, `pitchTarget`), `baseSeverity`, linked `biomarkers`, pathology, symptoms, and MRI cues.
- **Lines 140–208 (Math & Folding):** `mat4Multiply`, `mat4Perspective`, `mat4RotateY`, `mat4RotateX`, `mat4Translate`, `mat4TransformVec4` (4×4 matrix/vector column-major operations); `clamp`, `smoothstep`, `mix`; `gyriHeight(x, y, z)` domain-warped trigonometric heightfield forming plump gyri and sharp V-shaped sulci.
- **Lines 210–362 (`class MeshBuilder`):**
  - `L220–231`: `addVertex` & `addTriangle` populate flat vertex arrays (`pos`, `norm`, `uv`, `mat`, `idx`).
  - `L233–293`: `addGrid(uSteps, vSteps, evalFn, materialId, uvOverrideFn)` samples any parametric 3D surface, averages triangle face cross-products to compute smooth vertex normals, and connects quad indices.
  - `L295–332`: `addRibbon(...)` computes local tangent/normal/binormal sweep frames along a 3D spline to build organic muscle bellies, brainstem, venous sinuses, and nerve filaments.
  - `L334–361`: `addSphere(...)` for eyes, teeth, vertebrae; `toBuffers(gl)` uploads `Float32Array` VBOs and `Uint16Array` element index buffer to GPU memory.
- **Lines 365–506 (Skull & Muscle Builders):** `evalCraniumPoint` (`L365–411`) sculpts cranium profile, temporal recess, brow ridge, eye sockets, cheekbones, nasal bridge/cavity, and jaw taper; `buildCraniumAndJawMesh` (`L413–441`) adds mandible, 18 teeth, 2 eyeballs, and 5 cervical vertebrae; `buildMusclesMesh(cutaway)` (`L443–506`) builds symmetric or cutaway head/neck muscle ribbons.
- **Lines 509–655 (Brain & Cranial Halo):** `buildSculptedBrainMesh` (`L509–637`) builds hemispheres (`96×64`, displaced by `gyriHeight` + Sylvian fissure), cerebellum (`34×24`), brainstem, sagittal/Sylvian cyan venous sinuses, and 8 amber neural plexus tracts; `buildCranialHaloShell` (`L640–655`) creates the outer translucent meningeal shell (`mat 11`).
- **Lines 658–832 (Sagittal Cross-Section & Texture):** `buildSagittalPlaneMesh` (`L658–673`) builds the midsagittal textured quad; `createSagittalTexture(gl, stage)` (`L676–828`) paints the 1024×1024 anatomical diagram (bone rim, sulci, ventricle, corpus callosum, thalamus/pons, arbor vitae cerebellum, hippocampus) onto a WebGL texture; `stageKeyColor` (`L830–832`) maps risk multiplier to green/amber/red.
- **Lines 835–1029 (Shaders & Compilation):** `VS_SRC` (`L835–856`) transforms geometry and passes object/view coordinates + `vMat` to `FS_SRC` (`L858–1007`), which handles sagittal discard (`m == 12`), X-ray Fresnel skull (`uXraySkull`), half-skull discard (`uHalfSkull`), cutaway oval clipping + diploë rim (`uCutaway`), procedural gyri/muscle fibers/sutures, Gaussian `uHighlightPos` heatmap (`L958–963`), and Phong + rim lighting. `compileShader` & `createProgram` (`L1009–1029`) link the GPU program.
- **Lines 1031–1134 (`window.initBrain3DExplorer` Setup):** Acquires WebGL1 + 2D HUD contexts, looks up shader attributes/uniforms (`L1045–1059`), uploads static and stage-cached GPU buffers/textures (`L1061–1074`), defines `drawMesh` (`L1076–1095`), initializes `viewMode` (`"glossy"` or `?mode=sagittal`), `stageKey = "mild"`, `selectedId = "hippocampus"`, and binds responsive DPR-aware `resizeCanvases` (`L1114–1134`).
- **Lines 1136–1281 (UI Binding & Input Handling):** `updateInspector()` (`L1136–1173`) updates HTML card text, risk % bar color, stage badge, biomarker tags, and active chip state; listeners (`L1180–1281`) wire region chips, stage pills, mode pills, `[data-cam]` camera presets, spin toggle, mouse drag rotation, 24px hover/click hotspot picking, mouse wheel zoom, and single-finger touch gestures.
- **Lines 1283–1424 (`drawFrame` Loop):** Advances `tick`, applies auto-rotation or smooth camera fly-to (`L1285–1296`), clears viewport, computes `mv`/`mvp`, uploads uniforms (`L1315–1326`), renders the active mode's 3D pass (`L1328–1350`), projects all 6 hotspots to `(sx, sy)` sorted back-to-front by `vz` (`L1354–1360`), draws pulsing rings, colored dots, and label pills (`L1362–1408`), updates `#hudAngles` (`L1410–1415`), and schedules next frame via `requestAnimationFrame`.

### File 2: `static/js/charts.js` (Lines 1–243)

- **Lines 1–9:** Defines `NeuroCharts` namespace and `escapeHtml(text)` escaping `&`, `<`, `>` for safe SVG/HTML insertion.
- **Lines 11–44 (`renderHorizontalBars`):** Generates `viewBox="0 0 560 H"` horizontal rounded bars used for Top Clinical Predictors and 4-Class MRI Probabilities.
- **Lines 46–101 (`renderVerticalBarComparison`):** Draws dashed horizontal gridlines, color-coded grouped vertical bars with hover `<title>` tooltips, top value labels, and top legend (used for Dashboard benchmark and Clinical patient-vs-cohort chart).
- **Lines 103–156 (`renderDualLineChart`):** Plots left Y-axis validation accuracy (`0–100%`, `#0ea5e9` blue SVG `<path>`) and right Y-axis training loss (`#f59e0b` amber SVG `<path>`) over the 50 AlexNet epochs.
- **Lines 158–195 (`renderDonutChart`):** Uses SVG `<circle>` `stroke-dasharray` and `stroke-dashoffset` rotated `-90°` to render class distributions with center total count and side percentage legend.
- **Lines 197–216 (`renderGauge`):** Draws a semicircular SVG arc (`max-width: 260px`) dynamically colored Green (`< 0.35`), Amber (`0.35–0.64`), or Red (`>= 0.65`) from prediction probability.
- **Lines 218–242 (`renderConfusionMatrix`):** Renders color-scaled confusion matrix tables where diagonal cells scale blue intensity (`rgba(14, 165, 233, ...)`) and off-diagonal errors scale red intensity (`rgba(239, 68, 68, ...)`), with white text auto-contrast when ratio `> 0.55`.

### File 3: `static/js/app.js` (Lines 1–17) & `static/css/style.css` (Lines 1–994)

- **`app.js` Lines 1–8:** Toggles `.open` on `#sidebar` when mobile `#menuToggle` is clicked.
- **`app.js` Lines 10–16:** Wires every `[data-toggle-pw]` eye icon button to flip `<input type="password">` ↔ `"text"`.
- **`style.css` L1–158:** `:root` color/shadow variables, global reset, and split gradient `.auth-page` hero + white `.auth-panel`.
- **`style.css` L160–347:** Fixed 264px dark `.sidebar`, gradient active nav highlight, user avatar badge, and sticky `.topbar`.
- **`style.css` L349–770:** Grid helpers (`.grid-4`, `.grid-2`, `.grid-asym`), KPI cards + icon tones, button variants, status badges, password eye wrap, dashed `.dropzone`, 4-column `.sample-grid`, MRI frames, clinical `.tabs`/`.tab-panel`, `.fields-grid`, tables, and `.cm-cell`.
- **`style.css` L772–994:** `.explorer-card` & `.explorer-grid` (`1.35fr 0.85fr`), `.canvas-stack` stacking `#brain3dCanvas` and `#brain3dHud`, blurred glass `.hud-chip`, `.ctrl-pill` / `.region-chip` states, animated `.risk-meter-fill`, `.spinner` keyframe, responsive queries (`1100px`, `860px`, `560px`), and `@media print`.

### Files 4–11: All 8 Jinja2 HTML Templates (`templates/*.html`)

- **`base.html` (`L1–115`):** Master layout with 5 sidebar links (`active_page` highlight), user initials avatar, Sign Out link, mobile menu button, sticky action buttons, Flask `get_flashed_messages`, `{% block content %}`, and includes `charts.js` + `app.js` + `{% block scripts %}`.
- **`login.html` (`L1–117`) & `signup.html` (`L1–115`):** Split auth screens showing KPI summary cards (`98.54%`, `95.35%`, `8,549` records), 4 public MRI stage preview tiles (`/public-sample-mri/...`), flashed alerts, password eye toggles, and `fillDemoLogin()` in `login.html` (`L110–115`).
- **`dashboard.html` (`L1–312`):** 4 KPI cards (`L7–59`); 360° 3D Skull & Brain Explorer card (`L62–158`) with stage buttons, view modes, camera presets, hotspot chips, and risk inspector; Model Benchmark grouped bars (`#dashModelChart`), 6,400-scan Donut (`#dashDonutChart`), Top 6 Clinical Predictors (`#dashFeatChart`), Recent Screening table (`mri_rows`/`clin_rows`, `L212–245`), and `initBrain3DExplorer()` + `NeuroCharts` initialization (`L251–311`).
- **`mri.html` (`L1–287`):** Drag-and-drop dropzone + hidden file input (`L25–33`), 8 clickable real dataset sample tiles (`L38–44`), side-by-side Original vs. Gradient Saliency result panel (`L79–119`), **Anatomical In-Skull & MRI Cross-Section Reference Atlas** using `brain_3d_skull_atlas.jpg` and `brain_sagittal_atlas.jpg` (`L124–154`), and async `fetch('/api/predict-mri')` JS (`L159–285`).
- **`clinical.html` (`L1–281`):** Mode switcher tabs (`Single Patient Assessment` vs `Batch CSV / ZIP Screening`, `L7–10`), `Load Healthy Sample` / `Load High-Risk Sample` buttons calling `/api/clinical-sample/<kind>`, 4 dynamic Jinja2 field tabs iterating `groups` (`CLINICAL_GROUPS`, `L34–62`), JSON `fetch('/api/predict-clinical')` rendering Risk Gauge + Patient vs. Cohort comparison (`L181–234`), and Batch `FormData` upload calling `/api/predict-clinical-csv` (`L236–279`).
- **`analytics.html` (`L1–134`):** Handwritten inline SVG Dual-Modality Architecture Diagram (`L19–59`), 50-Epoch AlexNet Training Curve (`L68, L121`), Top 10 Clinical Predictors (`L75, L129`), 4×4 MRI & 2×2 Clinical Confusion Matrices (`L84, L91, L131–132`), and Jinja2 per-class Precision/Recall/F1/Support table (`L94–110`).
- **`history.html` (`L1–117`):** Export History CSV & New MRI buttons (`L7–8`), MRI History table with saved original + saliency thumbnails (`L17–48`), Clinical History table (`L59–96`), and async `deleteRec(kind, id)` (`L105–115`) calling `/api/history/delete` and removing the DOM `<tr>` row immediately without page reload.

---

## 6. Integration, 30-Second Spoken Pitch & Viva Q&A for Member 3

### How Member 3 Connects With Member 1 & Member 2
- **Receives from Member 1 (via Member 2):** Saved benchmark metrics (`mri_metrics.json` for epoch curve + 4×4 confusion matrix, `clinical_metrics.json` for top 10 features + 2×2 confusion matrix), live prediction probabilities, and Grad/Input Saliency PNG overlays.
- **Communicates with Member 2:** Consumes Jinja2 context variables (`samples`, `groups`, `mri_rows`, `clin_rows`, `| tojson` metrics) and sends AJAX `fetch()` requests to `/api/predict-mri`, `/api/clinical-sample/<kind>`, `/api/predict-clinical`, `/api/predict-clinical-csv`, and `/api/history/delete`.

### 30-Second Spoken Pitch to Evaluators

> "Hello Sir/Ma'am, I am Team Member 3, responsible for the frontend UI/UX, data visualizations, and 360° 3D Skull & Brain Explorer of NeuroScan AI. Using Jinja2 templates, modular CSS Grid styling, and Vanilla JS, I built all 8 pages with zero external CDN dependencies so everything runs reliably offline. At the center of the Dashboard, I engineered a native WebGL1 + GLSL 3D explorer (`brain3d.js`) featuring a translucent Fresnel skull, sculpted cortical gyri, striated muscles, a live 1024×1024 sagittal cross-section, 4 dementia stage morphs, and 6 aligned clickable corner hotspots projected through the live MVP matrix. Alongside that, I built our custom SVG chart engine (`charts.js`) and interactive AJAX diagnostic workflows for MRI saliency, 32-feature clinical scoring, batch CSV screening, analytics, and audit history."

### Quick Viva Q&A (Plus Color Customization Ready!)

- **Q1: Why build `brain3d.js` in raw WebGL1 and `charts.js` in raw SVG instead of Three.js / Chart.js?**  
  *Using raw WebGL1 and custom SVG gives us zero external CDN dependencies—the platform works identically in offline college labs, renders crisp vector charts at any DPI, and keeps total frontend JS tiny.*

- **Q2: How do the 2D hotspot circles stay locked onto the rotating 3D brain when spinning 360°?**  
  *`#brain3dHud` (2D canvas) sits directly over `#brain3dCanvas` (`z-index: 2`). Every animation frame, each 3D coordinate `[x, y, z, 1]` inside `HOTSPOTS` is multiplied by the exact same 4×4 `mvp` matrix used by WebGL, then converted to screen pixels `(sx, sy)` (`L1354–1360`).*

- **Q3: How does the translucent blue X-ray skull (`3D Brain + Blue Skull` mode) work?**  
  *First WebGL draws the opaque sculpted brain (`DEPTH_TEST` on). Then we enable alpha blending (`gl.BLEND`), freeze depth writes (`depthMask(false)`), and enable `uXraySkull = 1.0`. The fragment shader (`L888–892`) computes the Fresnel view-angle rim `pow(1.0 - abs(dot(N, V)), 1.9)`, keeping facing glass transparent while silhouettes glow electric blue.*

- **Q4: How does the `Sagittal Cross-Section` mode create that detailed slice?**  
  *Setting `uHalfSkull = 1.0` discards left cranium vertices in the fragment shader (`L897`), renders only the right cerebral hemisphere (`brainRightBufs`), and draws `sagPlaneBuf` textured with a dynamically painted 1024×1024 HTML5 canvas (`createSagittalTexture`) whose ventricle size, cortex scale, and hippocampus color adapt to the selected dementia stage.*

- **Q5: If the evaluator asks you to change the color of the hotspot points live in code, where do you edit?**  
  *In `static/js/brain3d.js`: edit `nodeColor` hex thresholds at **Line 1366** (or add `hs.color` inside `HOTSPOTS` **Lines 53–138**) for the 2D dot fill, edit `isSelected ? "#38bdf8"` at **Line 1371** for the pulsing selection halo, edit `FS_SRC` `riskTint` **Line 961** for the 3D surface spotlight on the cortex, and edit `bar.style.background` **Line 1157** for the right-side meter.*

- **Q6: How does the MRI page (`mri.html`) switch between uploaded files and dataset sample tiles?**  
  *Clicking a sample tile sets `chosenSample = { cls, file }`, clears `imageInput.value`, and triggers `runPrediction()`. `FormData` removes any empty file field and appends `sample_class` + `sample_file` before `POST`ing to `/api/predict-mri` (`L215–228`).*

- **Q7: How do you prevent Cross-Site Scripting (XSS) when injecting dynamic labels into SVG charts and tables?**  
  *`NeuroCharts.escapeHtml()` (`charts.js` `L4–9`) converts `&`, `<`, and `>` to HTML entities before building SVG/DOM strings, and Jinja2 auto-escapes template expressions by default.*

- **Q8: How does the **Print Report** feature work cleanly without printing the dark sidebar or buttons?**  
  *`style.css` (`L990–994`) defines `@media print` rules that set `display: none !important` on `.sidebar`, `.topbar`, and `.no-print`, resetting `.main-wrap` margin to `0`.*
