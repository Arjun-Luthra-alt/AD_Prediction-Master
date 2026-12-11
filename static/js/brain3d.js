/**
 * NeuroScan AI — 360° High-Detail WebGL Brain, Skull, Cross-Section & Muscles Explorer
 * Modes:
 *  1. "glossy"    — High-gloss 3D convoluted brain + glowing cyan venous sinuses & cranial shell + neural filaments
 *  2. "sagittal"  — Midsagittal skull & brain cross-section (Corpus Callosum, Arbor Vitae, Pons, Ventricles)
 *  3. "cutaway"   — Cutaway ivory cranium + striated head/neck muscles + exposed glossy brain inside skull
 *  4. "full"      — Full bilateral skull + striated head & neck muscles
 */
(function () {
  const STAGES = {
    healthy: {
      name: "Non-Demented (Healthy)",
      badgeClass: "badge-success",
      ventricleScale: 0.72,
      hippoScale: 1.06,
      brainShrink: 1.0,
      riskMultiplier: 0.14,
      atrophyLabel: "Normal Cortical Volume",
      summary: "Plump cortical gyri, narrow sulci, compact lateral ventricles, and full hippocampal volume."
    },
    very_mild: {
      name: "Very Mild Dementia",
      badgeClass: "badge-info",
      ventricleScale: 0.94,
      hippoScale: 0.88,
      brainShrink: 0.985,
      riskMultiplier: 0.48,
      atrophyLabel: "Early Medial Temporal Drift",
      summary: "Subtle entorhinal/hippocampal thinning and early episodic memory decline."
    },
    mild: {
      name: "Mild Dementia (Early AD)",
      badgeClass: "badge-warning",
      ventricleScale: 1.24,
      hippoScale: 0.74,
      brainShrink: 0.96,
      riskMultiplier: 0.76,
      atrophyLabel: "Temporal-Parietal Atrophy",
      summary: "Widened sulcal crevices inside the cranial shell, hippocampal shrinkage, and ventricle dilation."
    },
    moderate: {
      name: "Moderate Dementia (Progressed AD)",
      badgeClass: "badge-danger",
      ventricleScale: 1.52,
      hippoScale: 0.58,
      brainShrink: 0.925,
      riskMultiplier: 0.96,
      atrophyLabel: "Severe Diffuse Atrophy",
      summary: "Marked gyral thinning, widened subarachnoid CSF space, and pronounced ventricular expansion."
    }
  };

  const HOTSPOTS = [
    {
      id: "hippocampus",
      name: "Hippocampus",
      shortName: "Hippocampus",
      corner: "Medial Temporal Core",
      pos: [-0.35, -0.10, 0.08],
      yawTarget: 1.08,
      pitchTarget: 0.10,
      baseSeverity: 0.95,
      biomarkers: ["MemoryComplaints", "Forgetfulness", "MMSE"],
      pathology: "Earliest and sharpest gray-matter atrophy (15-30% volume reduction). Disrupts conversion of short-term experiences into long-term memory.",
      symptoms: "Repeated questions, forgetting recent conversations, difficulty navigating familiar places.",
      mriCue: "Widened temporal horn and medial temporal cleft visible on axial MRI slices."
    },
    {
      id: "entorhinal",
      name: "Entorhinal Cortex",
      shortName: "Entorhinal Cortex",
      corner: "Inferior-Anterior Temporal Corner",
      pos: [-0.46, -0.22, 0.28],
      yawTarget: 0.85,
      pitchTarget: 0.08,
      baseSeverity: 0.90,
      biomarkers: ["MemoryComplaints", "MMSE", "FunctionalAssessment"],
      pathology: "Origin site of hyperphosphorylated Tau neurofibrillary tangles (Braak Stages I-II) severing hippocampal-cortical input.",
      symptoms: "Subtle spatial disorientation and word-finding hesitation years before severe dementia.",
      mriCue: "Inferior temporal cortical thinning near the middle cranial fossa."
    },
    {
      id: "prefrontal",
      name: "Prefrontal Cortex",
      shortName: "Prefrontal Cortex",
      corner: "Anterior Frontal Corner",
      pos: [-0.26, 0.24, 0.58],
      yawTarget: 0.45,
      pitchTarget: 0.18,
      baseSeverity: 0.78,
      biomarkers: ["FunctionalAssessment", "ADL", "DifficultyCompletingTasks"],
      pathology: "Amyloid-beta plaque burden impairs executive circuits controlling planning, judgment, and multi-step daily routines.",
      symptoms: "Trouble managing finances, poor decision-making, personality shifts, and reduced ADL independence.",
      mriCue: "Increased CSF gap behind the frontal bone inside the anterior vault."
    },
    {
      id: "parietal",
      name: "Parietal Lobe",
      shortName: "Parietal Lobe",
      corner: "Superior-Posterior Crown Corner",
      pos: [-0.36, 0.44, -0.22],
      yawTarget: 1.85,
      pitchTarget: 0.30,
      baseSeverity: 0.80,
      biomarkers: ["Disorientation", "Confusion", "ADL"],
      pathology: "Parietal cortical thinning disrupts visuospatial mapping, motor sequencing (praxis), and sensory integration.",
      symptoms: "Getting lost in familiar neighborhoods, confusion with time/place, and dressing apraxia.",
      mriCue: "Widening of post-central and intraparietal sulcal spaces."
    },
    {
      id: "ventricles",
      name: "Lateral Ventricles",
      shortName: "Lateral Ventricles",
      corner: "Deep Central CSF Chambers",
      pos: [-0.14, 0.14, 0.04],
      yawTarget: 1.45,
      pitchTarget: 0.14,
      baseSeverity: 0.88,
      biomarkers: ["MRI SpatialPCA-SVC", "AlexNet2D conv5"],
      pathology: "Compensatory CSF expansion (hydrocephalus ex vacuo) as surrounding white and gray matter degenerates.",
      symptoms: "Indirect structural marker strongly correlated with dementia stage progression.",
      mriCue: "Primary high-contrast central butterfly signal learned by our 98.54% MRI Ensemble."
    },
    {
      id: "precuneus",
      name: "Precuneus / Posterior Cingulate",
      shortName: "Precuneus",
      corner: "Posterior-Medial Corner",
      pos: [-0.20, 0.30, -0.52],
      yawTarget: 2.38,
      pitchTarget: 0.22,
      baseSeverity: 0.74,
      biomarkers: ["Confusion", "BehavioralProblems", "MMSE"],
      pathology: "Early amyloid deposition and glucose hypometabolism in the brain's Default Mode Network hub.",
      symptoms: "Impaired autobiographical recall, apathy, and reduced attentional switching.",
      mriCue: "Posterior interhemispheric fissure widening beneath the occipital vault."
    }
  ];

  // ---------- Matrix Math Utilities ----------
  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0
    ]);
  }

  function mat4RotateY(angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
  }

  function mat4RotateX(angle) {
    const c = Math.cos(angle), s = Math.sin(angle);
    return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
  }

  function mat4Translate(x, y, z) {
    return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]);
  }

  function mat4TransformVec4(m, v) {
    const x = v[0], y = v[1], z = v[2], w = v[3];
    return [
      m[0] * x + m[4] * y + m[8] * z + m[12] * w,
      m[1] * x + m[5] * y + m[9] * z + m[13] * w,
      m[2] * x + m[6] * y + m[10] * z + m[14] * w,
      m[3] * x + m[7] * y + m[11] * z + m[15] * w
    ];
  }

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function smoothstep(e0, e1, x) {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  }
  function mix(a, b, t) { return a + (b - a) * t; }

  // Domain-warped 3D Gyri/Sulci folding field (sharp sulcal crevices, plump convoluted gyri)
  function gyriHeight(x, y, z) {
    const wx = x + 0.11 * Math.sin(y * 12.5 + z * 10.5) + 0.055 * Math.cos(z * 17.0 - y * 9.0);
    const wy = y + 0.11 * Math.sin(z * 13.0 - x * 11.5) + 0.055 * Math.cos(x * 16.0 + z * 8.0);
    const wz = z + 0.11 * Math.sin(x * 12.0 + y * 13.5) + 0.055 * Math.cos(y * 15.0 - x * 10.0);
    const foldA = Math.sin(wx * 19.0 + Math.cos(wy * 13.0) * 1.45) * Math.cos(wz * 17.5 + Math.sin(wy * 11.0) * 1.25);
    const foldB = Math.sin(wz * 23.0 - Math.sin(wx * 14.0) * 1.3) * Math.cos(wy * 20.0);
    const combined = foldA * 0.68 + foldB * 0.32;
    // Narrow V-shaped valleys near zero, smooth bulbous ridges away from zero
    const absRidge = Math.abs(combined);
    return Math.pow(clamp(absRidge * 1.22, 0.0, 1.0), 0.52);
  }

  // ---------- Procedural 3D Mesh Builder ----------
  class MeshBuilder {
    constructor() {
      this.pos = [];
      this.norm = [];
      this.uv = [];
      this.mat = [];
      this.idx = [];
    }

    addVertex(p, n, u, v, m) {
      const id = this.pos.length / 3;
      this.pos.push(p[0], p[1], p[2]);
      this.norm.push(n[0], n[1], n[2]);
      this.uv.push(u, v);
      this.mat.push(m);
      return id;
    }

    addTriangle(a, b, c) {
      this.idx.push(a, b, c);
    }

    addGrid(uSteps, vSteps, evalFn, materialId, uvOverrideFn) {
      const grid = new Array((uSteps + 1) * (vSteps + 1)).fill(-1);
      const pts = new Array((uSteps + 1) * (vSteps + 1));

      for (let iv = 0; iv <= vSteps; iv++) {
        const v = iv / vSteps;
        for (let iu = 0; iu <= uSteps; iu++) {
          const u = iu / uSteps;
          pts[iv * (uSteps + 1) + iu] = evalFn(u, v);
        }
      }

      const normals = new Float32Array(pts.length * 3);
      for (let iv = 0; iv < vSteps; iv++) {
        for (let iu = 0; iu < uSteps; iu++) {
          const i00 = iv * (uSteps + 1) + iu;
          const i10 = i00 + 1;
          const i01 = i00 + (uSteps + 1);
          const i11 = i01 + 1;
          const addTriNorm = (ia, ib, ic) => {
            const A = pts[ia], B = pts[ib], C = pts[ic];
            const ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2];
            const vx = C[0] - A[0], vy = C[1] - A[1], vz = C[2] - A[2];
            const nx = uy * vz - uz * vy;
            const ny = uz * vx - ux * vz;
            const nz = ux * vy - uy * vx;
            for (const id of [ia, ib, ic]) {
              normals[id * 3] += nx;
              normals[id * 3 + 1] += ny;
              normals[id * 3 + 2] += nz;
            }
          };
          addTriNorm(i00, i10, i11);
          addTriNorm(i00, i11, i01);
        }
      }

      for (let iv = 0; iv <= vSteps; iv++) {
        const v = iv / vSteps;
        for (let iu = 0; iu <= uSteps; iu++) {
          const u = iu / uSteps;
          const k = iv * (uSteps + 1) + iu;
          let nx = normals[k * 3], ny = normals[k * 3 + 1], nz = normals[k * 3 + 2];
          const len = Math.hypot(nx, ny, nz) || 1;
          const pt = pts[k];
          const uv = uvOverrideFn ? uvOverrideFn(pt, u, v) : [u, v];
          grid[k] = this.addVertex(pt, [nx / len, ny / len, nz / len], uv[0], uv[1], materialId);
        }
      }

      for (let iv = 0; iv < vSteps; iv++) {
        for (let iu = 0; iu < uSteps; iu++) {
          const i00 = iv * (uSteps + 1) + iu;
          const i10 = i00 + 1;
          const i01 = i00 + (uSteps + 1);
          const i11 = i01 + 1;
          this.addTriangle(grid[i00], grid[i10], grid[i11]);
          this.addTriangle(grid[i00], grid[i11], grid[i01]);
        }
      }
    }

    addRibbon(pathPts, widthFn, thickFn, materialId, radialSegs = 12) {
      const n = pathPts.length;
      const frames = [];
      for (let i = 0; i < n; i++) {
        const pPrev = pathPts[Math.max(0, i - 1)];
        const pNext = pathPts[Math.min(n - 1, i + 1)];
        let tx = pNext[0] - pPrev[0], ty = pNext[1] - pPrev[1], tz = pNext[2] - pPrev[2];
        const tLen = Math.hypot(tx, ty, tz) || 1;
        tx /= tLen; ty /= tLen; tz /= tLen;

        const p = pathPts[i];
        let nx = p[0], ny = p[1] * 0.45, nz = p[2];
        const dotTN = tx * nx + ty * ny + tz * nz;
        nx -= dotTN * tx; ny -= dotTN * ty; nz -= dotTN * tz;
        let nLen = Math.hypot(nx, ny, nz);
        if (nLen < 1e-4) { nx = 1; ny = 0; nz = 0; nLen = 1; }
        nx /= nLen; ny /= nLen; nz /= nLen;

        const bx = ty * nz - tz * ny;
        const by = tz * nx - tx * nz;
        const bz = tx * ny - ty * nx;
        frames.push({ p, n: [nx, ny, nz], b: [bx, by, bz] });
      }

      this.addGrid(radialSegs, n - 1, (u, v) => {
        const fi = clamp(Math.round(v * (n - 1)), 0, n - 1);
        const f = frames[fi];
        const ang = u * Math.PI * 2;
        const w = widthFn(v);
        const th = thickFn(v);
        const ca = Math.cos(ang), sa = Math.sin(ang);
        return [
          f.p[0] + f.b[0] * ca * w + f.n[0] * sa * th,
          f.p[1] + f.b[1] * ca * w + f.n[1] * sa * th,
          f.p[2] + f.b[2] * ca * w + f.n[2] * sa * th
        ];
      }, materialId);
    }

    addSphere(cx, cy, cz, rx, ry, rz, materialId, uSegs = 20, vSegs = 14) {
      this.addGrid(uSegs, vSegs, (u, v) => {
        const theta = u * Math.PI * 2;
        const phi = (v - 0.5) * Math.PI;
        return [
          cx + rx * Math.cos(phi) * Math.cos(theta),
          cy + ry * Math.sin(phi),
          cz + rz * Math.cos(phi) * Math.sin(theta)
        ];
      }, materialId);
    }

    toBuffers(gl) {
      const mk = (arr, target) => {
        const b = gl.createBuffer();
        gl.bindBuffer(target, b);
        gl.bufferData(target, arr, gl.STATIC_DRAW);
        return b;
      };
      return {
        posBuf: mk(new Float32Array(this.pos), gl.ARRAY_BUFFER),
        normBuf: mk(new Float32Array(this.norm), gl.ARRAY_BUFFER),
        uvBuf: mk(new Float32Array(this.uv), gl.ARRAY_BUFFER),
        matBuf: mk(new Float32Array(this.mat), gl.ARRAY_BUFFER),
        idxBuf: mk(new Uint16Array(this.idx), gl.ELEMENT_ARRAY_BUFFER),
        count: this.idx.length
      };
    }
  }

  // ---------- High-Detail Anatomical Geometry Builders ----------
  function evalCraniumPoint(u, v) {
    const theta = (u - 0.5) * Math.PI * 2;
    const phi = -0.44 * Math.PI + v * 0.94 * Math.PI;
    const cp = Math.cos(phi), sp = Math.sin(phi);
    const st = Math.sin(theta), ct = Math.cos(theta);

    let x = 0.78 * cp * st;
    let y = 0.85 * sp + 0.08;
    let z = 0.98 * cp * ct;

    const frontFactor = smoothstep(0.0, 0.85, ct);
    x *= 1.0 - 0.14 * frontFactor + 0.06 * smoothstep(-0.7, -0.1, ct) * smoothstep(-0.1, 0.4, sp);

    const tempMask = smoothstep(0.45, 0.80, Math.abs(st)) * smoothstep(-0.4, 0.35, y) * (1.0 - smoothstep(0.25, 0.65, y)) * smoothstep(-0.25, 0.55, ct);
    x *= 1.0 - 0.12 * tempMask;

    const brow = Math.exp(-Math.pow((y - 0.14) / 0.09, 2)) * smoothstep(0.65, 0.95, ct) * (1.0 - smoothstep(0.32, 0.58, Math.abs(x)));
    z += 0.075 * brow;

    for (const side of [-1, 1]) {
      const dx = (x - side * 0.25) / 0.145;
      const dy = (y - (-0.02)) / 0.13;
      const d2 = dx * dx + dy * dy;
      if (ct > 0.56 && d2 < 1.8) {
        z -= 0.24 * Math.exp(-d2 * 1.55);
      }
    }

    const cheek = Math.exp(-Math.pow((y + 0.19) / 0.11, 2)) * Math.exp(-Math.pow((Math.abs(x) - 0.48) / 0.17, 2)) * smoothstep(0.20, 0.85, ct);
    x += Math.sign(x) * 0.075 * cheek;
    z += 0.055 * cheek;

    const nasalBridge = Math.exp(-Math.pow(x / 0.085, 2)) * Math.exp(-Math.pow((y - 0.01) / 0.10, 2)) * smoothstep(0.75, 0.98, ct);
    z += 0.08 * nasalBridge;
    const nasalCav = Math.exp(-Math.pow(x / 0.09, 2)) * Math.exp(-Math.pow((y + 0.20) / 0.11, 2)) * smoothstep(0.70, 0.98, ct);
    z -= 0.15 * nasalCav;

    if (y < -0.15 && ct > 0.1) {
      const jawTaper = smoothstep(-0.15, -0.55, y);
      x *= 1.0 - 0.34 * jawTaper * smoothstep(0.0, 0.8, ct);
      z = mix(z, 0.66, jawTaper * 0.35 * smoothstep(0.3, 1.0, ct));
    }
    if (y < -0.35 && ct < 0.2) {
      y = mix(y, -0.36, smoothstep(-0.35, -0.65, y) * 0.72);
    }
    return [x, y, z];
  }

  function buildCraniumAndJawMesh() {
    const mb = new MeshBuilder();
    mb.addGrid(96, 64, evalCraniumPoint, 0);

    // Mandible
    mb.addGrid(36, 12, (u, v) => {
      const ang = (u - 0.5) * Math.PI * 1.15;
      const side = Math.sin(ang), fwd = Math.cos(ang);
      const ramusRise = smoothstep(0.45, 0.98, Math.abs(side));
      const x = side * (0.56 - 0.04 * v) * (1.0 - 0.22 * Math.pow(fwd, 3));
      const y = mix(mix(-0.48, -0.14, ramusRise), mix(-0.84, -0.62, ramusRise), v);
      const z = mix(0.06, 0.74, smoothstep(-0.1, 1.0, fwd)) - 0.04 * (1 - v) * (1 - ramusRise);
      return [x, y, z];
    }, 0);

    for (let i = -4; i <= 4; i++) {
      const a = (i / 5.5) * 0.85;
      const tx = 0.24 * Math.sin(a);
      const tz = 0.62 + 0.14 * Math.cos(a);
      mb.addSphere(tx, -0.45, tz, 0.025, 0.032, 0.022, 4, 8, 6);
      mb.addSphere(tx * 0.95, -0.52, tz - 0.015, 0.023, 0.030, 0.020, 4, 8, 6);
    }
    mb.addSphere(0.24, -0.02, 0.64, 0.076, 0.076, 0.076, 3, 14, 10);
    mb.addSphere(-0.24, -0.02, 0.64, 0.076, 0.076, 0.076, 3, 14, 10);
    for (let k = 0; k < 5; k++) {
      mb.addSphere(0, -0.52 - k * 0.16, -0.24 - k * 0.035, 0.16, 0.072, 0.15, 7, 14, 8);
    }
    return mb;
  }

  function buildMusclesMesh(cutaway) {
    const mb = new MeshBuilder();
    for (const side of [-1, 1]) {
      mb.addRibbon(
        [[side * 0.56, -0.24, -0.18], [side * 0.52, -0.52, -0.06], [side * 0.40, -0.84, 0.10], [side * 0.22, -1.16, 0.28], [side * 0.10, -1.36, 0.38]],
        (v) => 0.085 + 0.035 * Math.sin(v * Math.PI),
        (v) => 0.050 + 0.022 * Math.sin(v * Math.PI),
        2
      );
      mb.addRibbon(
        [[side * 0.62, -0.20, 0.28], [side * 0.60, -0.38, 0.24], [side * 0.55, -0.58, 0.18]],
        (v) => 0.145 * (1.0 - 0.12 * Math.abs(v - 0.5)),
        (v) => 0.048 + 0.025 * Math.sin(v * Math.PI),
        2
      );
      mb.addRibbon(
        [[side * 0.34, -0.34, -0.56], [side * 0.36, -0.68, -0.50], [side * 0.44, -1.04, -0.44], [side * 0.58, -1.36, -0.36]],
        (v) => 0.14 + 0.12 * v,
        (v) => 0.065 + 0.02 * Math.sin(v * Math.PI),
        2
      );
    }

    const sides = cutaway ? [1] : [-1, 1];
    for (const side of sides) {
      const tempFans = [
        [[side * 0.62, 0.34, 0.36], [side * 0.72, 0.08, 0.30], [side * 0.63, -0.18, 0.26]],
        [[side * 0.66, 0.38, 0.06], [side * 0.75, 0.10, 0.12], [side * 0.64, -0.18, 0.20]],
        [[side * 0.64, 0.28, -0.24], [side * 0.72, 0.04, -0.04], [side * 0.63, -0.18, 0.14]]
      ];
      for (const path of tempFans) {
        mb.addRibbon(path, (v) => mix(0.14, 0.065, v), (v) => 0.032 + 0.018 * Math.sin(v * Math.PI), 2);
      }
      mb.addRibbon(
        [[side * 0.22, 0.68, 0.56], [side * 0.25, 0.49, 0.78], [side * 0.26, 0.23, 0.91]],
        (v) => 0.155 * (0.9 + 0.1 * Math.sin(v * Math.PI)),
        () => 0.028,
        2
      );
      const eyeRing = [];
      for (let i = 0; i <= 16; i++) {
        const a = (i / 16) * Math.PI * 2;
        eyeRing.push([side * (0.28 + 0.125 * Math.cos(a)), -0.03 + 0.11 * Math.sin(a), 0.835 - 0.045 * Math.abs(Math.cos(a))]);
      }
      mb.addRibbon(eyeRing, () => 0.036, () => 0.022, 2, 8);
      mb.addRibbon(
        [[side * 0.48, -0.18, 0.72], [side * 0.36, -0.32, 0.74], [side * 0.20, -0.45, 0.75]],
        () => 0.040, () => 0.024, 2
      );
      mb.addRibbon(
        [[side * 0.50, -0.32, 0.42], [side * 0.40, -0.40, 0.58], [side * 0.22, -0.46, 0.72]],
        () => 0.065, () => 0.024, 2
      );
    }

    if (cutaway) {
      mb.addRibbon([[-0.64, -0.08, 0.22], [-0.65, -0.15, 0.22], [-0.62, -0.22, 0.24]], () => 0.12, () => 0.024, 2);
      mb.addRibbon([[-0.46, -0.18, 0.72], [-0.35, -0.32, 0.74], [-0.20, -0.45, 0.75]], () => 0.038, () => 0.024, 2);
      mb.addRibbon([[-0.50, -0.32, 0.42], [-0.40, -0.40, 0.58], [-0.22, -0.46, 0.72]], () => 0.060, () => 0.024, 2);
    }

    mb.addRibbon([[0, 0.10, -0.96], [0, -0.14, -0.94], [0, -0.32, -0.80]], () => 0.34, () => 0.026, 2);
    return mb;
  }

  // Sculpted High-Detail Convoluted Brain (with optional left-hemisphere hidden for Sagittal Cross-Section!)
  function buildSculptedBrainMesh(stage, onlyRightHemisphere = false) {
    const mb = new MeshBuilder();
    const s = stage.brainShrink;
    const sides = onlyRightHemisphere ? [1] : [-1, 1];

    for (const side of sides) {
      mb.addGrid(
        96,
        64,
        (u, v) => {
          const theta = u * Math.PI * 2;
          const phi = (v - 0.5) * Math.PI;
          const cp = Math.cos(phi), sp = Math.sin(phi);
          const ct = Math.cos(theta), st = Math.sin(theta);

          // Hemisphere silhouette with medial sagittal wall
          let hx = cp * ct;
          hx = side * (0.018 + Math.abs(hx) * 0.34 * (hx * side < 0 ? 0.06 : 1.0));
          let hy = 0.53 * sp + 0.16;
          let hz = 0.77 * cp * st;

          const front = smoothstep(0.15, 0.88, hz);
          hx *= 1.0 - 0.12 * front;
          const tempBulge = Math.exp(-Math.pow((hz - 0.08) / 0.28, 2)) * smoothstep(0.15, -0.34, hy);
          hx += side * 0.12 * tempBulge;
          hy -= 0.13 * tempBulge;

          // Sylvian fissure indentation separating temporal & frontal/parietal lobes
          const sylvian = Math.exp(-Math.pow((hy - (-0.02 - 0.12 * hz)) / 0.042, 2)) * smoothstep(0.0, 0.45, hz + 0.12) * smoothstep(0.18, 0.42, Math.abs(hx));
          hx -= side * 0.055 * sylvian;

          // Real 3D Gyri & Sulci displacement!
          const g = gyriHeight(hx, hy, hz);
          const lateralMask = smoothstep(0.025, 0.12, Math.abs(hx));
          const disp = 1.0 + (g - 0.55) * 0.068 * lateralMask;

          return [hx * s * disp, (hy - 0.16) * s * disp + 0.16, hz * s * disp];
        },
        1,
        // Store gyrus height in uv.x so fragment shader darkens sulcal crevices & shines gyri!
        (pt) => [gyriHeight(pt[0], pt[1], pt[2]), 0.5]
      );

      // Cerebellum with horizontal cerebellar folia ridges
      mb.addGrid(
        34,
        24,
        (u, v) => {
          const theta = u * Math.PI * 2;
          const phi = (v - 0.5) * Math.PI;
          const folia = 1.0 + 0.025 * Math.sin(v * 70.0);
          return [
            side * (0.21 + 0.19 * Math.cos(phi) * Math.cos(theta)) * s * folia,
            -0.28 + 0.15 * Math.sin(phi) * s * folia,
            -0.44 * s + 0.21 * Math.cos(phi) * Math.sin(theta) * s * folia
          ];
        },
        8,
        (pt, u, v) => [0.5 + 0.5 * Math.sin(v * 70.0), v]
      );
    }

    // Brainstem (Pons bulge + Medulla) & spinal tract
    mb.addRibbon(
      [[0, -0.08, -0.10], [0, -0.24, -0.12], [0, -0.45, -0.18], [0, -0.78, -0.24], [0, -1.18, -0.28]],
      (v) => (v > 0.15 && v < 0.45 ? 0.135 : mix(0.10, 0.055, v)),
      (v) => (v > 0.15 && v < 0.45 ? 0.135 : mix(0.095, 0.055, v)),
      9,
      16
    );

    if (!onlyRightHemisphere) {
      // Glowing Cyan Venous Sinuses & Vascular Tracts (Image 2 style!)
      // Superior Sagittal Sinus running along top midline
      const sagSinus = [];
      for (let i = 0; i <= 22; i++) {
        const a = -0.30 * Math.PI + (i / 22) * 1.18 * Math.PI;
        sagSinus.push([0, 0.14 + 0.59 * Math.cos(a) * s, 0.80 * Math.sin(a) * s]);
      }
      mb.addRibbon(sagSinus, (v) => 0.022 + 0.012 * v, () => 0.018, 5, 8);

      // Lateral Sylvian Venous Sinuses branching into deep temporal/brainstem junction (Image 2 signature!)
      for (const side of [-1, 1]) {
        mb.addRibbon(
          [
            [side * 0.45, 0.16, 0.26],
            [side * 0.46, 0.02, 0.05],
            [side * 0.36, -0.08, -0.08],
            [side * 0.12, -0.16, -0.12],
            [side * 0.06, -0.56, -0.18],
            [side * 0.04, -1.16, -0.26]
          ],
          (v) => (v > 0.45 && v < 0.72 ? 0.036 : 0.022),
          (v) => 0.020,
          5,
          8
        );
        mb.addRibbon(
          [
            [side * 0.38, -0.22, 0.42],
            [side * 0.42, -0.14, 0.18],
            [side * 0.34, -0.07, -0.06]
          ],
          () => 0.018,
          () => 0.016,
          5,
          8
        );
        // Orange-amber cranial nerve & vascular filaments descending from base (Image 2 contrast!)
        for (let k = 0; k < 4; k++) {
          const zOff = -0.14 + k * 0.06;
          mb.addRibbon(
            [
              [side * (0.06 + k * 0.02), -0.30 - k * 0.04, zOff],
              [side * (0.11 + k * 0.025), -0.62, zOff - 0.06],
              [side * (0.07 + k * 0.02), -0.95, zOff - 0.09],
              [side * (0.10 + k * 0.018), -1.24, zOff - 0.11]
            ],
            () => 0.009,
            () => 0.009,
            10,
            6
          );
        }
      }
    }

    return mb;
  }

  // Translucent Outer Meningeal / Cranial Halo Shell (glowing blue outline around the glossy brain like Image 2!)
  function buildCranialHaloShell() {
    const mb = new MeshBuilder();
    mb.addGrid(52, 36, (u, v) => {
      const theta = (u - 0.5) * Math.PI * 2;
      const phi = -0.34 * Math.PI + v * 0.84 * Math.PI;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      const st = Math.sin(theta), ct = Math.cos(theta);
      let x = 0.56 * cp * st;
      let y = 0.62 * sp + 0.16;
      let z = 0.84 * cp * ct;
      const front = smoothstep(0.1, 0.9, ct);
      x *= 1.0 - 0.10 * front;
      return [x, y, z];
    }, 11);
    return mb;
  }

  // Midsagittal Cross-Section Textured Plane (Image 1 anatomical diagram inside 3D skull!)
  function buildSagittalPlaneMesh() {
    const mb = new MeshBuilder();
    mb.addGrid(
      1,
      1,
      (u, v) => {
        // u=0 (-Z occiput, left on screen at yaw=+90deg) .. u=1 (+Z face, right on screen)
        const z = mix(-1.06, 1.06, u);
        const y = mix(-0.74, 0.98, v);
        return [0.005, y, z];
      },
      12,
      (pt, u, v) => [u, 1.0 - v]
    );
    return mb;
  }

  // Draw crisp Image-1-grade Sagittal Brain & Skull Cross-Section Texture dynamically!
  function createSagittalTexture(gl, stage) {
    const size = 1024;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const g = c.getContext("2d");

    g.fillStyle = "#060d1f";
    g.fillRect(0, 0, size, size);

    // Non-mirrored coordinate mapping: -Z (occiput) -> left, +Z (face) -> right
    const sx = (z) => ((z + 1.06) / 2.12) * size;
    const sy = (y) => ((0.98 - y) / 1.72) * size;

    // 1. Spongy Cranial Bone Cross-Section Rim fitting snugly inside 3D skull shell
    g.save();
    g.beginPath();
    g.ellipse(sx(-0.04), sy(0.18), 400, 355, 0.03, 0, Math.PI * 2);
    g.fillStyle = "#e8dac0";
    g.fill();
    g.lineWidth = 22;
    g.strokeStyle = "#c99482";
    g.stroke();

    // Inner subarachnoid cranial cavity
    g.beginPath();
    g.ellipse(sx(-0.04), sy(0.18), 370, 326, 0.03, 0, Math.PI * 2);
    g.fillStyle = "#162642";
    g.fill();
    g.restore();

    // 2. Cerebral Cortex Sagittal Slice (convoluted gyri around cingulate & superior lobes)
    const sh = stage.brainShrink;
    g.save();
    g.translate(sx(0), sy(0.18));
    g.scale(sh, sh);
    g.translate(-sx(0), -sy(0.18));

    g.beginPath();
    g.moveTo(sx(-0.72), sy(0.02));
    g.bezierCurveTo(sx(-0.76), sy(0.45), sx(-0.42), sy(0.70), sx(0.0), sy(0.71));
    g.bezierCurveTo(sx(0.46), sy(0.70), sx(0.74), sy(0.44), sx(0.72), sy(0.02));
    g.bezierCurveTo(sx(0.68), sy(-0.14), sx(0.44), sy(-0.12), sx(0.22), sy(-0.06));
    g.bezierCurveTo(sx(-0.15), sy(-0.08), sx(-0.48), sy(-0.08), sx(-0.72), sy(0.02));
    g.closePath();
    const gradBrain = g.createRadialGradient(sx(0.0), sy(0.26), 40, sx(0.0), sy(0.26), 340);
    gradBrain.addColorStop(0, "#f5dcd4");
    gradBrain.addColorStop(0.72, "#eab9ad");
    gradBrain.addColorStop(1, "#c7857e");
    g.fillStyle = gradBrain;
    g.fill();

    // Sulci lines radiating cleanly across medial hemisphere
    g.strokeStyle = "#7a393b";
    g.lineWidth = 4.5;
    g.lineCap = "round";
    const sulciPaths = [
      [[-0.58, 0.16], [-0.42, 0.25], [-0.18, 0.34], [0.08, 0.37], [0.36, 0.33], [0.50, 0.18]], // cingulate sulcus
      [[0.02, 0.70], [-0.04, 0.54], [0.0, 0.41]], // central sulcus
      [[-0.36, 0.61], [-0.28, 0.45], [-0.22, 0.26]], // parieto-occipital sulcus
      [[0.44, 0.55], [0.35, 0.42], [0.30, 0.31]],
      [[-0.62, 0.34], [-0.44, 0.24]],
      [[-0.68, 0.12], [-0.48, 0.08], [-0.34, 0.05]], // calcarine sulcus
      [[0.56, 0.36], [0.46, 0.30]]
    ];
    for (const sp of sulciPaths) {
      g.beginPath();
      sp.forEach(([z, y], idx) => (idx === 0 ? g.moveTo(sx(z), sy(y)) : g.lineTo(sx(z), sy(y))));
      g.stroke();
    }

    // 3. Lateral Ventricle (cyan CSF chamber scaling with dementia stage!)
    const vs = stage.ventricleScale;
    g.beginPath();
    g.ellipse(sx(0.02), sy(0.18), 110 * vs, 40 * vs, 0.05, Math.PI * 0.95, Math.PI * 2.05);
    g.fillStyle = stage.riskMultiplier > 0.65 ? "#7dd3fc" : "#bae6fd";
    g.fill();
    g.lineWidth = 3;
    g.strokeStyle = "#0284c7";
    g.stroke();

    // 4. Corpus Callosum (distinct ivory white-matter arch!)
    g.beginPath();
    g.moveTo(sx(-0.30), sy(0.13));
    g.bezierCurveTo(sx(-0.34), sy(0.30), sx(0.22), sy(0.34), sx(0.28), sy(0.15));
    g.bezierCurveTo(sx(0.22), sy(0.22), sx(-0.24), sy(0.23), sx(-0.26), sy(0.11));
    g.closePath();
    g.fillStyle = "#fff5eb";
    g.fill();
    g.lineWidth = 2.5;
    g.strokeStyle = "#b07d73";
    g.stroke();

    // 5. Thalamus, Pons & Medulla Oblongata
    g.beginPath();
    g.ellipse(sx(-0.04), sy(0.06), 74, 50, -0.08, 0, Math.PI * 2);
    g.fillStyle = "#f2cabf";
    g.fill();
    g.strokeStyle = "#9d625a";
    g.stroke();

    g.beginPath();
    g.moveTo(sx(0.04), sy(-0.04));
    g.bezierCurveTo(sx(0.14), sy(-0.14), sx(0.10), sy(-0.34), sx(0.0), sy(-0.42));
    g.lineTo(sx(-0.04), sy(-0.68));
    g.lineTo(sx(-0.16), sy(-0.68));
    g.lineTo(sx(-0.12), sy(-0.12));
    g.closePath();
    g.fillStyle = "#f5dfd6";
    g.fill();
    g.stroke();

    // 6. Cerebellum with Arbor Vitae (tree of life white-matter branches!)
    g.beginPath();
    g.ellipse(sx(-0.38), sy(-0.22), 112, 88, 0.14, 0, Math.PI * 2);
    g.fillStyle = "#b5746e";
    g.fill();
    g.strokeStyle = "#7a393b";
    g.stroke();

    g.strokeStyle = "#fff3eb";
    g.lineWidth = 4;
    const arbor = [
      [[-0.24, -0.22], [-0.36, -0.18], [-0.46, -0.14]],
      [[-0.24, -0.22], [-0.39, -0.24], [-0.51, -0.25]],
      [[-0.24, -0.22], [-0.37, -0.32], [-0.44, -0.38]],
      [[-0.36, -0.18], [-0.34, -0.11]],
      [[-0.39, -0.24], [-0.45, -0.19]],
      [[-0.37, -0.32], [-0.32, -0.39]]
    ];
    for (const br of arbor) {
      g.beginPath();
      br.forEach(([z, y], idx) => (idx === 0 ? g.moveTo(sx(z), sy(y)) : g.lineTo(sx(z), sy(y))));
      g.stroke();
    }

    // Hippocampus / Temporal Medial highlight
    const hs = stage.hippoScale;
    g.beginPath();
    g.ellipse(sx(0.04), sy(-0.10), 42 * hs, 18 * hs, 0.2, 0, Math.PI * 2);
    g.fillStyle = stageKeyColor(stage.riskMultiplier);
    g.fill();
    g.restore();

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  function stageKeyColor(r) {
    return r >= 0.7 ? "rgba(239, 68, 68, 0.85)" : (r >= 0.4 ? "rgba(245, 158, 11, 0.85)" : "rgba(16, 185, 129, 0.85)");
  }

  // ---------- WebGL Shaders ----------
  const VS_SRC = `
    attribute vec3 aPos;
    attribute vec3 aNorm;
    attribute vec2 aUv;
    attribute float aMat;
    uniform mat4 uMvp;
    uniform mat4 uMv;
    varying vec3 vNormView;
    varying vec3 vPosObj;
    varying vec3 vPosView;
    varying vec2 vUv;
    varying float vMat;
    void main() {
      vec4 pv = uMv * vec4(aPos, 1.0);
      vPosView = pv.xyz;
      vPosObj = aPos;
      vNormView = mat3(uMv) * aNorm;
      vUv = aUv;
      vMat = aMat;
      gl_Position = uMvp * vec4(aPos, 1.0);
    }
  `;

  const FS_SRC = `
    precision mediump float;
    varying vec3 vNormView;
    varying vec3 vPosObj;
    varying vec3 vPosView;
    varying vec2 vUv;
    varying float vMat;
    uniform float uRisk;
    uniform vec3 uHighlightPos;
    uniform float uTime;
    uniform float uCutaway;
    uniform float uHalfSkull;
    uniform float uXraySkull;
    uniform sampler2D uSagTex;

    void main() {
      int m = int(vMat + 0.5);

      if (m == 12) {
        vec4 tex = texture2D(uSagTex, vUv);
        if (tex.r < 0.05 && tex.g < 0.08 && tex.b < 0.14) discard;
        gl_FragColor = tex;
        return;
      }

      if (uXraySkull > 0.5) {
        if (m == 3) discard; // Leave eye orbits hollow on X-ray skull
        vec3 N = normalize(vNormView);
        if (!gl_FrontFacing) N = -N;
        vec3 V = normalize(-vPosView);
        float fresnel = pow(1.0 - abs(dot(N, V)), 1.9);
        vec3 xrayCol = mix(vec3(0.06, 0.42, 0.88), vec3(0.36, 0.88, 1.0), fresnel);
        if (m == 4) xrayCol = mix(xrayCol, vec3(0.55, 0.90, 1.0), 0.35);
        float alpha = clamp(0.05 + fresnel * 0.66, 0.0, 0.78);
        gl_FragColor = vec4(xrayCol, alpha);
        return;
      }

      float cutDist = 1.0;
      if ((m == 0 || m == 3 || m == 4 || m == 9) && uHalfSkull > 0.5 && vPosObj.x < -0.005) {
        discard;
      }
      if (m == 9 && uHalfSkull > 0.5) {
        discard;
      }
      if (m == 0 && uCutaway > 0.5 && vPosObj.y > -0.18 && vPosObj.x < 0.02) {
        float dZ = (vPosObj.z + 0.06) / 0.72;
        float dY = (vPosObj.y - 0.34) / 0.52;
        float ellipseR = sqrt(dZ * dZ + dY * dY);
        if (ellipseR < 1.0 && vPosObj.x < -0.01 && vPosObj.y > -0.05) {
          discard;
        }
        cutDist = max(abs(1.0 - ellipseR), abs(vPosObj.y + 0.05));
      }

      vec3 N = normalize(vNormView);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(-vPosView);
      vec3 L1 = normalize(vec3(0.55, 0.78, 0.85));
      vec3 L2 = normalize(vec3(-0.78, -0.32, 0.42));

      float diff1 = max(dot(N, L1), 0.0);
      float diff2 = max(dot(N, L2), 0.0) * 0.42;
      vec3 H1 = normalize(L1 + V);
      float spec1 = pow(max(dot(N, H1), 0.0), 42.0);
      float rim = pow(1.0 - max(dot(N, V), 0.0), 2.4);

      if (m == 11) {
        // Translucent Glowing Cyan Cranial/Meningeal Shell (Image 2 signature outer shell!)
        float fresnel = pow(1.0 - abs(dot(N, V)), 2.2);
        vec3 shellCol = mix(vec3(0.05, 0.45, 0.85), vec3(0.32, 0.86, 1.0), fresnel);
        float alpha = clamp(0.05 + fresnel * 0.78, 0.0, 0.84);
        gl_FragColor = vec4(shellCol, alpha);
        return;
      }

      vec3 baseColor = vec3(0.85);
      float specStrength = 0.25;
      vec3 rimCol = vec3(0.25, 0.72, 0.98) * rim * 0.28;

      if (m == 0) {
        float suture = sin(vPosObj.z * 26.0 + vPosObj.x * 8.0) * sin(vPosObj.y * 18.0);
        vec3 outerBone = vec3(0.91, 0.86, 0.75) - 0.04 * abs(suture);
        vec3 innerBone = vec3(0.68, 0.58, 0.45);
        baseColor = gl_FrontFacing ? outerBone : innerBone;
        if (uCutaway > 0.5 && vPosObj.x < 0.02 && vPosObj.y > -0.10 && cutDist < 0.045) {
          baseColor = vec3(0.76, 0.55, 0.46);
        }
        specStrength = gl_FrontFacing ? 0.28 : 0.08;
      } else if (m == 1) {
        // High-gloss Sculpted Gyri & Deep Sulcal Crevices (Image 2 aesthetic!)
        float gyrus = vUv.x;
        float vein = smoothstep(0.88, 0.99, abs(sin(vPosObj.z * 38.0 + vPosObj.y * 28.0) * cos(vPosObj.x * 34.0)));
        vec3 sulcusDeep = vec3(0.24, 0.05, 0.08);
        vec3 gyrusMid = vec3(0.82, 0.47, 0.49);
        vec3 gyrusCrown = vec3(0.96, 0.72, 0.72);
        baseColor = mix(sulcusDeep, gyrusMid, smoothstep(0.08, 0.52, gyrus));
        baseColor = mix(baseColor, gyrusCrown, smoothstep(0.52, 0.95, gyrus));
        baseColor = mix(baseColor, vec3(0.18, 0.42, 0.72), vein * 0.22);

        // Alzheimer's corner highlight
        float dHot = length(vPosObj - uHighlightPos);
        float hotMask = exp(-dHot * dHot * 7.5);
        vec3 riskTint = mix(vec3(0.12, 0.78, 0.55), vec3(0.96, 0.22, 0.20), uRisk);
        baseColor = mix(baseColor, riskTint, hotMask * (0.24 + 0.24 * uRisk));
        specStrength = mix(0.06, 0.88, gyrus);
        rimCol = vec3(0.98, 0.46, 0.22) * rim * 0.32 + vec3(0.20, 0.75, 1.0) * rim * 0.16;
      } else if (m == 2) {
        float fiber = 0.5 + 0.5 * sin(vUv.x * 68.0 + sin(vUv.y * 14.0) * 1.2);
        vec3 muscleCol = mix(vec3(0.54, 0.13, 0.14), vec3(0.79, 0.27, 0.25), fiber * 0.75 + 0.2);
        float tendonMask = 1.0 - smoothstep(0.04, 0.17, vUv.y) * (1.0 - smoothstep(0.83, 0.96, vUv.y));
        baseColor = mix(muscleCol, vec3(0.86, 0.79, 0.71), tendonMask * 0.78);
        specStrength = 0.34;
      } else if (m == 3) {
        float dEye = length(vPosObj.xy - vec2(sign(vPosObj.x) * 0.24, -0.02));
        float frontEye = step(0.64, vPosObj.z);
        baseColor = mix(vec3(0.93, 0.92, 0.91), vec3(0.18, 0.36, 0.54), smoothstep(0.044, 0.035, dEye) * frontEye);
        baseColor = mix(baseColor, vec3(0.04), smoothstep(0.020, 0.014, dEye) * frontEye);
        specStrength = 0.90;
      } else if (m == 4) {
        baseColor = vec3(0.95, 0.93, 0.87);
        specStrength = 0.45;
      } else if (m == 5) {
        // Glowing Electric Cyan-Blue Sinuses & Vessels (Image 2!)
        baseColor = vec3(0.14, 0.72, 0.98);
        specStrength = 0.95;
        rimCol = vec3(0.55, 0.92, 1.0) * 0.35;
      } else if (m == 8) {
        // Cerebellum folia
        baseColor = mix(vec3(0.52, 0.24, 0.28), vec3(0.84, 0.58, 0.56), vUv.x);
        specStrength = 0.42;
      } else if (m == 9) {
        // Brainstem / Spinal cord (bluish-silver like Image 2 core)
        baseColor = mix(vec3(0.45, 0.62, 0.78), vec3(0.75, 0.84, 0.92), diff1);
        specStrength = 0.55;
      } else if (m == 10) {
        // Warm Orange-Amber Neural Plexus Strands (Image 2 base!)
        baseColor = vec3(0.98, 0.56, 0.16);
        specStrength = 0.75;
        rimCol = vec3(1.0, 0.70, 0.28) * 0.30;
      } else {
        baseColor = vec3(0.82, 0.77, 0.67);
        specStrength = 0.20;
      }

      vec3 ambient = baseColor * 0.26;
      vec3 lit = ambient + baseColor * (diff1 * 0.85 + diff2) + vec3(1.0) * spec1 * specStrength + rimCol;
      gl_FragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
    }
  `;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  }

  function createProgram(gl) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, VS_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FS_SRC);
    if (!vs || !fs) return null;
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    return prog;
  }

  window.initBrain3DExplorer = function () {
    const glCanvas = document.getElementById("brain3dCanvas");
    const hudCanvas = document.getElementById("brain3dHud");
    if (!glCanvas || !hudCanvas) return;

    const gl = glCanvas.getContext("webgl", { antialias: true, alpha: false }) ||
               glCanvas.getContext("experimental-webgl", { antialias: true, alpha: false });
    const hud = hudCanvas.getContext("2d");
    if (!gl) return;

    const prog = createProgram(gl);
    gl.useProgram(prog);
    gl.enable(gl.DEPTH_TEST);

    const loc = {
      aPos: gl.getAttribLocation(prog, "aPos"),
      aNorm: gl.getAttribLocation(prog, "aNorm"),
      aUv: gl.getAttribLocation(prog, "aUv"),
      aMat: gl.getAttribLocation(prog, "aMat"),
      uMvp: gl.getUniformLocation(prog, "uMvp"),
      uMv: gl.getUniformLocation(prog, "uMv"),
      uRisk: gl.getUniformLocation(prog, "uRisk"),
      uHighlightPos: gl.getUniformLocation(prog, "uHighlightPos"),
      uTime: gl.getUniformLocation(prog, "uTime"),
      uCutaway: gl.getUniformLocation(prog, "uCutaway"),
      uHalfSkull: gl.getUniformLocation(prog, "uHalfSkull"),
      uXraySkull: gl.getUniformLocation(prog, "uXraySkull"),
      uSagTex: gl.getUniformLocation(prog, "uSagTex")
    };

    const skullBuf = buildCraniumAndJawMesh().toBuffers(gl);
    const musclesCutBuf = buildMusclesMesh(true).toBuffers(gl);
    const musclesFullBuf = buildMusclesMesh(false).toBuffers(gl);
    const haloBuf = buildCranialHaloShell().toBuffers(gl);
    const sagPlaneBuf = buildSagittalPlaneMesh().toBuffers(gl);

    const brainFullBufs = {};
    const brainRightBufs = {};
    const sagTextures = {};
    Object.keys(STAGES).forEach((k) => {
      brainFullBufs[k] = buildSculptedBrainMesh(STAGES[k], false).toBuffers(gl);
      brainRightBufs[k] = buildSculptedBrainMesh(STAGES[k], true).toBuffers(gl);
      sagTextures[k] = createSagittalTexture(gl, STAGES[k]);
    });

    function drawMesh(buf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.posBuf);
      gl.enableVertexAttribArray(loc.aPos);
      gl.vertexAttribPointer(loc.aPos, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, buf.normBuf);
      gl.enableVertexAttribArray(loc.aNorm);
      gl.vertexAttribPointer(loc.aNorm, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, buf.uvBuf);
      gl.enableVertexAttribArray(loc.aUv);
      gl.vertexAttribPointer(loc.aUv, 2, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, buf.matBuf);
      gl.enableVertexAttribArray(loc.aMat);
      gl.vertexAttribPointer(loc.aMat, 1, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.idxBuf);
      gl.drawElements(gl.TRIANGLES, buf.count, gl.UNSIGNED_SHORT, 0);
    }

    const urlMode = new URLSearchParams(window.location.search).get("mode");
    let yaw = urlMode === "sagittal" ? Math.PI * 0.48 : 0.92;
    let pitch = urlMode === "sagittal" ? 0.04 : 0.10;
    let zoom = 1.12;
    let targetYaw = null;
    let targetPitch = null;
    let autoRotate = urlMode ? false : true;
    let viewMode = ["glossy", "sagittal", "cutaway", "full"].includes(urlMode) ? urlMode : "glossy";
    let stageKey = "mild";
    let selectedId = "hippocampus";
    let hoveredId = null;
    let dragging = false;
    let lastX = 0, lastY = 0;
    let projectedHotspots = [];
    let tick = 0;
    let viewW = 640, viewH = 460;

    function resizeCanvases() {
      const rect = glCanvas.parentElement.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      viewW = Math.max(320, Math.floor(rect.width));
      viewH = Math.max(440, Math.floor(rect.height));

      glCanvas.width = viewW * dpr;
      glCanvas.height = viewH * dpr;
      glCanvas.style.width = viewW + "px";
      glCanvas.style.height = viewH + "px";
      gl.viewport(0, 0, glCanvas.width, glCanvas.height);

      hudCanvas.width = viewW * dpr;
      hudCanvas.height = viewH * dpr;
      hudCanvas.style.width = viewW + "px";
      hudCanvas.style.height = viewH + "px";
      hud.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    resizeCanvases();
    window.addEventListener("resize", resizeCanvases);

    function updateInspector() {
      const hs = HOTSPOTS.find((h) => h.id === selectedId) || HOTSPOTS[0];
      const st = STAGES[stageKey];
      const effectiveRisk = Math.min(99, Math.round((0.35 + 0.65 * st.riskMultiplier) * hs.baseSeverity * 100));

      const setEl = (id, txt) => {
        const el = document.getElementById(id);
        if (el) el.textContent = txt;
      };
      setEl("inspName", hs.name);
      setEl("inspCorner", hs.corner);
      setEl("inspPathology", hs.pathology);
      setEl("inspSymptoms", hs.symptoms);
      setEl("inspMriCue", hs.mriCue);
      setEl("inspRiskPct", effectiveRisk + "% Deficiency Risk");
      setEl("inspStageSummary", st.summary);
      setEl("inspAtrophyTag", st.atrophyLabel);

      const bar = document.getElementById("inspRiskBar");
      if (bar) {
        bar.style.width = effectiveRisk + "%";
        bar.style.background = effectiveRisk >= 70 ? "#ef4444" : (effectiveRisk >= 42 ? "#f59e0b" : "#10b981");
      }
      const badge = document.getElementById("inspStageBadge");
      if (badge) {
        badge.className = "badge " + st.badgeClass;
        badge.textContent = st.name;
      }

      const tagsEl = document.getElementById("inspBiomarkers");
      if (tagsEl) {
        tagsEl.innerHTML = hs.biomarkers.map((b) => `<span class="badge badge-info" style="margin:2px;">${b}</span>`).join("");
      }

      document.querySelectorAll(".region-chip").forEach((chip) => {
        chip.classList.toggle("active", chip.dataset.region === selectedId);
      });
    }

    function syncSpinBtn() {
      const spinBtn = document.getElementById("toggleSpinBtn");
      if (spinBtn) spinBtn.textContent = autoRotate ? "Pause 360° Spin" : "Resume 360° Spin";
    }

    document.querySelectorAll(".region-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        selectedId = chip.dataset.region;
        const hs = HOTSPOTS.find((h) => h.id === selectedId);
        if (hs) {
          targetYaw = hs.yawTarget;
          targetPitch = hs.pitchTarget;
          autoRotate = false;
          syncSpinBtn();
        }
        updateInspector();
      });
    });

    document.querySelectorAll(".stage-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        document.querySelectorAll(".stage-pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        stageKey = pill.dataset.stage;
        updateInspector();
      });
    });

    document.querySelectorAll(".mode-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        document.querySelectorAll(".mode-pill").forEach((p) => p.classList.remove("active"));
        pill.classList.add("active");
        viewMode = pill.dataset.mode;
        if (viewMode === "sagittal") {
          targetYaw = Math.PI * 0.48;
          targetPitch = 0.04;
          autoRotate = false;
          syncSpinBtn();
        }
      });
    });

    document.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.dataset.cam;
        autoRotate = false;
        syncSpinBtn();
        if (preset === "front") { targetYaw = 0; targetPitch = 0.08; }
        else if (preset === "left") { targetYaw = 1.48; targetPitch = 0.08; }
        else if (preset === "right") { targetYaw = -1.48; targetPitch = 0.08; }
        else if (preset === "top") { targetYaw = 0.35; targetPitch = 1.22; }
        else if (preset === "back") { targetYaw = Math.PI; targetPitch = 0.12; }
      });
    });

    const spinBtn = document.getElementById("toggleSpinBtn");
    if (spinBtn) {
      spinBtn.addEventListener("click", () => {
        autoRotate = !autoRotate;
        if (autoRotate) { targetYaw = null; targetPitch = null; }
        syncSpinBtn();
      });
    }

    function pointerDown(x, y) {
      dragging = true;
      lastX = x; lastY = y;
      autoRotate = false;
      targetYaw = null; targetPitch = null;
      syncSpinBtn();
    }

    function pointerMove(x, y, rect) {
      if (dragging) {
        yaw += (x - lastX) * 0.009;
        pitch = clamp(pitch + (y - lastY) * 0.009, -1.35, 1.35);
        lastX = x; lastY = y;
        return;
      }
      const mx = x - rect.left, my = y - rect.top;
      let hit = null, best = 24;
      for (const h of projectedHotspots) {
        const d = Math.hypot(h.sx - mx, h.sy - my);
        if (d < best) { best = d; hit = h.id; }
      }
      hoveredId = hit;
      hudCanvas.style.cursor = hit ? "pointer" : "grab";
    }

    hudCanvas.addEventListener("mousedown", (e) => { hudCanvas.style.cursor = "grabbing"; pointerDown(e.clientX, e.clientY); });
    window.addEventListener("mouseup", () => { if (dragging) { dragging = false; hudCanvas.style.cursor = hoveredId ? "pointer" : "grab"; } });
    hudCanvas.addEventListener("mousemove", (e) => pointerMove(e.clientX, e.clientY, hudCanvas.getBoundingClientRect()));
    hudCanvas.addEventListener("click", (e) => {
      const rect = hudCanvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      for (const h of projectedHotspots) {
        if (Math.hypot(h.sx - mx, h.sy - my) < 24) {
          selectedId = h.id;
          updateInspector();
          break;
        }
      }
    });
    hudCanvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom = clamp(zoom - e.deltaY * 0.0008, 0.72, 1.55); }, { passive: false });
    hudCanvas.addEventListener("touchstart", (e) => { if (e.touches.length === 1) pointerDown(e.touches[0].clientX, e.touches[0].clientY); }, { passive: true });
    hudCanvas.addEventListener("touchmove", (e) => { if (e.touches.length === 1 && dragging) { e.preventDefault(); pointerMove(e.touches[0].clientX, e.touches[0].clientY, hudCanvas.getBoundingClientRect()); } }, { passive: false });
    hudCanvas.addEventListener("touchend", () => { dragging = false; });

    function drawFrame() {
      tick += 0.035;
      if (autoRotate && !dragging) {
        yaw += 0.0062;
      } else if (targetYaw !== null && targetPitch !== null) {
        let dyaw = targetYaw - yaw;
        while (dyaw > Math.PI) dyaw -= Math.PI * 2;
        while (dyaw < -Math.PI) dyaw += Math.PI * 2;
        yaw += dyaw * 0.11;
        pitch += (targetPitch - pitch) * 0.11;
        if (Math.abs(dyaw) < 0.01 && Math.abs(targetPitch - pitch) < 0.01) {
          targetYaw = null; targetPitch = null;
        }
      }

      // Pure deep studio black for Glossy Brain mode, deep radiology navy for Skull/Cutaway
      if (viewMode === "glossy") gl.clearColor(0.01, 0.015, 0.03, 1.0);
      else gl.clearColor(0.032, 0.068, 0.155, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      const proj = mat4Perspective((42 * Math.PI) / 180, viewW / Math.max(viewH, 1), 0.1, 25.0);
      const camDist = (viewMode === "sagittal" ? 3.50 : 3.65) / zoom;
      const shiftY = 0.16;
      const mv = mat4Multiply(
        mat4Multiply(mat4Translate(0, 0, -camDist), mat4Multiply(mat4RotateX(pitch), mat4RotateY(yaw))),
        mat4Translate(0, shiftY, 0)
      );
      const mvp = mat4Multiply(proj, mv);

      const st = STAGES[stageKey];
      const activeHotspot = HOTSPOTS.find((h) => h.id === selectedId) || HOTSPOTS[0];

      gl.uniformMatrix4fv(loc.uMv, false, mv);
      gl.uniformMatrix4fv(loc.uMvp, false, mvp);
      gl.uniform1f(loc.uRisk, st.riskMultiplier);
      gl.uniform3fv(loc.uHighlightPos, new Float32Array(activeHotspot.pos));
      gl.uniform1f(loc.uTime, tick);
      gl.uniform1f(loc.uCutaway, viewMode === "cutaway" ? 1.0 : 0.0);
      gl.uniform1f(loc.uHalfSkull, viewMode === "sagittal" ? 1.0 : 0.0);
      gl.uniform1f(loc.uXraySkull, 0.0);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, sagTextures[stageKey]);
      gl.uniform1i(loc.uSagTex, 0);

      if (viewMode === "glossy") {
        drawMesh(brainFullBufs[stageKey]);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.uniform1f(loc.uXraySkull, 1.0);
        drawMesh(skullBuf);
        gl.uniform1f(loc.uXraySkull, 0.0);
        drawMesh(haloBuf);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      } else if (viewMode === "sagittal") {
        drawMesh(skullBuf);
        drawMesh(brainRightBufs[stageKey]);
        drawMesh(sagPlaneBuf);
      } else if (viewMode === "cutaway") {
        drawMesh(skullBuf);
        drawMesh(musclesCutBuf);
        drawMesh(brainFullBufs[stageKey]);
      } else {
        drawMesh(skullBuf);
        drawMesh(musclesFullBuf);
      }

      // Synchronized 2D HUD Overlay
      hud.clearRect(0, 0, viewW, viewH);
      projectedHotspots = HOTSPOTS.map((hs) => {
        const c = mat4TransformVec4(mvp, [hs.pos[0], hs.pos[1], hs.pos[2], 1.0]);
        const sx = (c[0] / c[3] * 0.5 + 0.5) * viewW;
        const sy = (-c[1] / c[3] * 0.5 + 0.5) * viewH;
        const viewPos = mat4TransformVec4(mv, [hs.pos[0], hs.pos[1], hs.pos[2], 1.0]);
        return { ...hs, sx, sy, vz: viewPos[2] };
      }).sort((a, b) => a.vz - b.vz);

      for (const hs of projectedHotspots) {
        const isSelected = hs.id === selectedId;
        const isHovered = hs.id === hoveredId;
        const sev = (0.35 + 0.65 * st.riskMultiplier) * hs.baseSeverity;
        const nodeColor = sev >= 0.70 ? "#ef4444" : (sev >= 0.42 ? "#f59e0b" : "#10b981");
        const pulse = 1 + 0.40 * Math.sin(tick * 2.2 + hs.pos[0] * 5);

        hud.save();
        hud.globalAlpha = hs.vz > -3.5 ? 0.96 : 0.48;
        hud.strokeStyle = isSelected ? "#38bdf8" : nodeColor;
        hud.lineWidth = isSelected ? 2.4 : 1.5;
        hud.beginPath();
        hud.arc(hs.sx, hs.sy, (isSelected ? 13 : 9) * pulse, 0, Math.PI * 2);
        hud.stroke();

        hud.fillStyle = nodeColor;
        hud.beginPath();
        hud.arc(hs.sx, hs.sy, isSelected || isHovered ? 7.2 : 5.4, 0, Math.PI * 2);
        hud.fill();
        hud.strokeStyle = "#ffffff";
        hud.lineWidth = 1.6;
        hud.stroke();

        if (isSelected || isHovered || hs.vz > -3.35) {
          const pinLabel = hs.shortName || hs.name;
          hud.font = isSelected ? "bold 12px Segoe UI, sans-serif" : "600 11px Segoe UI, sans-serif";
          const tw = hud.measureText(pinLabel).width;
          const bx = hs.sx + 12;
          const by = hs.sy - 11;
          hud.fillStyle = isSelected ? "rgba(2, 132, 199, 0.96)" : "rgba(11, 19, 43, 0.88)";
          if (typeof hud.roundRect === "function") {
            hud.beginPath();
            hud.roundRect(bx, by, tw + 14, 22, 6);
            hud.fill();
            if (isSelected) {
              hud.strokeStyle = "#ffffff";
              hud.lineWidth = 1.2;
              hud.stroke();
            }
          } else {
            hud.fillRect(bx, by, tw + 14, 22);
          }
          hud.fillStyle = "#ffffff";
          hud.fillText(pinLabel, bx + 7, by + 15);
        }
        hud.restore();
      }

      const hudAngles = document.getElementById("hudAngles");
      if (hudAngles) {
        const degY = (((yaw * 180) / Math.PI) % 360 + 360) % 360;
        const degP = Math.round((pitch * 180) / Math.PI);
        hudAngles.textContent = `360° Yaw: ${Math.round(degY)}° • Pitch: ${degP}° • Zoom: ${Math.round(zoom * 100)}%`;
      }

      requestAnimationFrame(drawFrame);
    }

    updateInspector();
    syncSpinBtn();
    document.querySelectorAll(".mode-pill").forEach((p) => p.classList.toggle("active", p.dataset.mode === viewMode));
    requestAnimationFrame(drawFrame);
  };
})();
