# NeuroScan AI — Team Member 2 Complete Study Material & Line-by-Line Code Guide

**Role:** Backend, Database, Security & Explainable AI Integration Lead  
**Primary File Owned:** `app.py` (878 Lines)  
**Database & Runtime Artifacts Owned:** `instance/ad_platform.db` (`users`, `mri_records`, `clinical_records`), `instance/.secret_key`, `uploads/` (`_orig.png`, `_sal.png`)  
**Stack & Verified Versions:** Python `3.13.1`, Flask `3.1.3`, Werkzeug `3.1.6`, Jinja2 `3.1.5`, SQLite3 `3.45.3`, PyTorch `2.15.0+cpu`, scikit-learn `1.7.2`, joblib `1.5.2`, Pandas `2.2.3`, NumPy `2.1.3`, Pillow `11.0.0`, Matplotlib `3.10.6` (`Agg` backend)

---

## 1. Member 2 Task Overview (Easy Explanation)

Think of **NeuroScan AI** like a hospital diagnostic center:
- **Member 1** trained the medical AI brains (`mri_alexnet_model.pth`, `mri_spatial_svc.joblib`, `clinical_ad_model.joblib`) and saved their accuracy reports (`mri_metrics.json`, `clinical_metrics.json`).
- **Member 3** designed the reception desk, 3D skull display, charts, and forms in the browser (`templates/` + `static/`).
- **Member 2 (You)** runs the entire **hospital backend, security guard desk, filing room (database), and live XAI lab (`app.py`)** that sits in the middle and makes everything actually work together!

### Your 5 Core Responsibilities as Member 2

1. **Web Server & Page Routing (`Flask 3.1.3`):** Listen on `127.0.0.1:5000`, handle user navigation (`/`, `/login`, `/signup`, `/dashboard`, `/mri`, `/clinical`, `/analytics`, `/history`), and inject server data safely into Member 3's Jinja2 HTML templates.
2. **Authentication & Session Security (`Werkzeug 3.1.6` + Cookies):** Register users safely with salted **PBKDF2 password hashes**, manage cryptographic login sessions backed by a persistent secret key (`instance/.secret_key`), and protect every private page and `/api/*` endpoint with `@login_required`.
3. **Relational Database Persistence (`SQLite3` — `instance/ad_platform.db`):** Design and initialize 3 linked tables (`users`, `mri_records`, `clinical_records`), enforce ownership (`user_id`), prevent SQL injection with parameterized `?` queries, and support delete + CSV export.
4. **Thread-Safe AI Model Hosting (`ModelRegistry`):** Load Member 1's heavy AI models (`27.95 MB` AlexNet checkpoint, `12.11 MB` PCA-SVC bundle, `0.72 MB` HistGradientBoosting model) **once** in memory under a `threading.Lock()` so every web prediction runs in sub-second time.
5. **Live Explainable AI (XAI) & REST JSON APIs:** Generate live **AlexNet input-gradient saliency heatmaps** showing *which brain pixels triggered the MRI prediction*, run single and batch (up to 500 patients) clinical predictions, and guard uploads against invalid files and path-traversal attacks.

---

## 2. Core Technologies, Architecture & Key Concepts — Explained Simply

### A. Backend Framework: Flask + Werkzeug + Jinja2

| Tool | Version | Why We Used It (Easy Viva Explanation) |
| :--- | :---: | :--- |
| **Flask** | `3.1.3` | Lightweight Python-native web framework. Unlike Node.js or Java backends, Flask runs **in the same Python process** as PyTorch (`torch`) and scikit-learn (`joblib`), so predictions happen directly without a separate AI microservice. |
| **Werkzeug** | `3.1.6` | Flask's underlying WSGI & security toolkit. Gives us `generate_password_hash` / `check_password_hash` (salted PBKDF2 password hashing) and `secure_filename` (strips `../` and unsafe characters from uploaded filenames). |
| **Jinja2** | `3.1.5` | Server-side HTML templating engine. Lets Member 2 pass Python lists/dicts (`mri_rows`, `mri_metrics`, `groups`) directly into HTML pages cleanly. |

---

### B. Relational Database Schema: SQLite3 (`instance/ad_platform.db`)

SQLite stores the entire relational database in one zero-configuration file (`instance/ad_platform.db`). Connections are opened lazily per HTTP request in `get_db()` (`flask.g.db`) with `sqlite3.Row` (allowing dictionary-style column access like `user["email"]`) and closed automatically by `@app.teardown_appcontext`.

1. **`users` Table** — Stores login accounts:
   - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`) — Unique user ID.
   - `full_name` (`TEXT NOT NULL`), `email` (`TEXT NOT NULL UNIQUE`), `role` (`TEXT NOT NULL DEFAULT 'Student'`).
   - `password_hash` (`TEXT NOT NULL`) — Salted PBKDF2 hash (never plaintext).
   - `created_at` (`TEXT NOT NULL`).
   - *Seeded Demo Account:* `init_db()` automatically creates `evaluator@neuroscan.ai` (password: `Password@123`, role: `Project Evaluator`) if not already present.

2. **`mri_records` Table** — Saves every MRI scan diagnosis run by a user:
   - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`), `user_id` (`INTEGER NOT NULL`, `FOREIGN KEY(user_id) REFERENCES users(id)`).
   - `patient_ref`, `image_filename` (`_orig.png`), `saliency_filename` (`_sal.png`), `predicted_class`, `confidence` (`REAL`), `probabilities_json`, `alexnet_probs_json`, `svc_probs_json`, `notes`, `created_at`.

3. **`clinical_records` Table** — Saves every single-patient clinical risk assessment:
   - `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`), `user_id` (`INTEGER NOT NULL`, `FOREIGN KEY(user_id) REFERENCES users(id)`).
   - `patient_ref`, `predicted_diagnosis` (`0` or `1`), `predicted_label`, `ad_probability` (`REAL`), `mmse`, `functional_assessment`, `adl`, `age`, `payload_json` (all 32 numeric fields stored as JSON), `created_at`.

---

### C. Thread-Safe Lazy Model Loading (`ModelRegistry`, Lines 159–228)

If we loaded `mri_alexnet_model.pth` (`27.95 MB`), `mri_spatial_svc.joblib` (`12.11 MB`), and `clinical_ad_model.joblib` (`0.72 MB`) inside every `/api/predict-*` call, each click would waste seconds on disk I/O and RAM. On the other hand, loading PyTorch weights at server import time slows startup even if a user only visits `/login`.

**Solution (`ModelRegistry` Singleton Pattern):**
- Uses a `threading.Lock()` mutex (`self._lock`) so two simultaneous browser requests cannot load the same model twice.
- **`ensure_mri()`** loads AlexNet + PCA-SVC on the very first MRI inference and caches them in RAM (`self.mri_loaded = True`). Notice `pretrained_backbone=False` is passed because `.pth` already stores every trained weight.
- **`ensure_clinical()`** loads the `HistGradientBoosting` bundle and pre-computes healthy (`Diagnosis == 0`) vs. Alzheimer's (`Diagnosis == 1`) mean values across 7 key metrics (`MMSE`, `FunctionalAssessment`, `ADL`, `Age`, `BMI`, `CholesterolTotal`, `SystolicBP`) for comparison charts.

---

### D. Explainable AI (XAI): Live AlexNet Input-Gradient Saliency (Lines 391–408)

Evaluators ask: *"How do we know the MRI CNN isn't just guessing randomly?"* Member 2 proves what the network looks at using **Input-Gradient Saliency** in `run_mri_inference_with_saliency()`:

1. **Enable input gradients:** `tensor_x.requires_grad_(True)` tells PyTorch to record math operations all the way back to the `(1, 3, 224, 224)` input image.
2. **Forward pass:** Compute `logits = registry.alexnet(tensor_x)` and find winning stage `pred_idx = int(np.argmax(ens_probs))`.
3. **Backward pass (sensitivity derivative):** Call `logits[0, pred_idx].backward()`. Now `tensor_x.grad` holds `∂logit_c / ∂pixel` — how strongly changing each pixel changes the winning stage score.
4. **Channel collapse & robust normalization:** Take `abs()` and max across the 3 channels (`(224, 224)`), clip outliers between the **5th** and **99.2nd percentiles**, and rescale to `[0.0, 1.0]`.
5. **Jet Colormap Overlay:** Colorize using `matplotlib.cm.jet` (red/yellow = high attention, blue = low attention) and alpha-blend over the grayscale slice (`alpha_mask = 0.55 * sal_norm`). Notice line 17 runs `matplotlib.use("Agg")` so Matplotlib renders offscreen PNGs cleanly without opening GUI windows!

---

### E. Complete Route & REST API Map (All 18 Endpoints in `app.py`)

| Route | Methods | Auth | Purpose & Key Operation | Code Lines |
| :--- | :---: | :---: | :--- | :---: |
| `/` | `GET` | Public | Redirects logged-in users to `/dashboard`, others to `/login` | `L431–435` |
| `/login` | `GET, POST` | Public | Renders login hero; verifies email + `check_password_hash`, sets session | `L438–455` |
| `/signup` | `GET, POST` | Public | Validates form, checks duplicate email, hashes password, creates session | `L458–501` |
| `/logout` | `GET` | Public | Calls `session.clear()` and redirects to `/login` | `L504–507` |
| `/sample-mri/<cls>/<filename>` | `GET` | `@login_required` | Serves full sample MRI scan after `basename` + `STAGE_INFO` check | `L510–518` |
| `/public-sample-mri/<cls>/<filename>` | `GET` | Public | Serves only the 8 cataloged login/signup preview thumbnails | `L521–531` |
| `/uploads/<filename>` | `GET` | `@login_required` | Serves saved `_orig.png` and `_sal.png` from `uploads/` safely | `L534–537` |
| `/dashboard` | `GET` | `@login_required` | Loads 5 recent MRI + clinical rows, user totals, metrics, class counts | `L540–565` |
| `/mri` | `GET` | `@login_required` | Passes 8 MRI samples + `mri_metrics` to `mri.html` | `L568–577` |
| `/api/predict-mri` | `POST` | `@login_required` | Runs ensemble + XAI saliency on upload/sample, inserts `mri_records`, returns JSON | `L580–645` |
| `/clinical` | `GET` | `@login_required` | Passes 32-field `CLINICAL_GROUPS` + `clinical_metrics` to `clinical.html` | `L648–657` |
| `/api/clinical-sample/<kind>` | `GET` | `@login_required` | Returns real `healthy` or `high_risk` CSV patient JSON to pre-fill form | `L660–675` |
| `/api/predict-clinical` | `POST` | `@login_required` | Validates 32 floats, runs HistGB, inserts `clinical_records`, returns JSON | `L678–745` |
| `/api/predict-clinical-csv` | `POST` | `@login_required` | Parses uploaded CSV/ZIP batch (max 500 rows), deletes temp file, returns JSON | `L748–801` |
| `/analytics` | `GET` | `@login_required` | Renders evaluation metrics, epoch curves, confusion matrices & counts | `L804–814` |
| `/history` | `GET` | `@login_required` | Fetches all MRI & Clinical audit records belonging to `session["user_id"]` | `L817–833` |
| `/api/history/delete` | `POST` | `@login_required` | Deletes record strictly scoped by `WHERE id = ? AND user_id = ?` | `L836–851` |
| `/api/history/export` | `GET` | `@login_required` | Streams combined MRI & Clinical history as `neuroscan_history.csv` | `L854–870` |

---

## 3. Six Security Defenses Implemented by Member 2

1. **Salted PBKDF2 Password Hashing (`L304`, `L447`, `L489`):** Passwords use Werkzeug's `generate_password_hash()` and `check_password_hash()` — never plaintext or unsalted MD5/SHA.
2. **Persistent Signed Session Secret (`L137–151`):** `_load_or_create_secret_key()` loads `NEUROSCAN_SECRET_KEY` or persists a 64-hex random key in `instance/.secret_key`, keeping Flask cookie signatures valid across restarts without hardcoding secrets in code.
3. **Authentication Guard (`@login_required`, `L312–321`):** Returns HTTP `401 JSON` for unauthenticated AJAX `/api/*` calls (so JS `fetch()` handles errors cleanly) and redirects browser page routes to `/login`.
4. **Parameterized SQL Queries Everywhere (`?`):** Every `SELECT`, `INSERT`, and `DELETE` binds values with `?` placeholders (`(email,)`, `(rec_id, uid)`), blocking SQL injection.
5. **Upload & Path-Traversal Defense:** `MAX_CONTENT_LENGTH = 16 MB` (`L156`), `secure_filename()` (`L591`, `L756`), `ALLOWED_IMAGE_EXT` check (`L592`), full pixel verification via `Image.open().load()` (`L595–596`), `os.path.basename()` sanitization (`L513–514`, `L537`, `L600–601`), and `STAGE_INFO` / sample allowlists (`L515`, `L528`).
6. **IDOR / Ownership Scoping (`L845`, `L847`, `L862–865`):** Every history fetch, CSV export, and delete filters by `user_id = session["user_id"]`, so one logged-in user cannot read or delete another user's patient scans.

---

## 4. Complete Line-by-Line Code Explanation: `app.py` (Lines 1–878)

### A. Imports, Paths, Stage Labels & Clinical Schema (Lines 1–134)

- **Line 1:** Module docstring describing the NeuroScan AI Flask platform.
- **Lines 3–11:** Standard library imports: `csv` and `io` (in-memory CSV export), `json` (serialize metrics & JSON columns), `os` (paths & env vars), `sqlite3` (database), `threading` (thread lock for model loading), `uuid` (unique upload filenames & random secret key), `datetime` (record timestamps), `wraps` (preserves original route function names in decorators).
- **Line 13:** `os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")` — prevents `joblib`/`scikit-learn` Windows CPU core-detection subprocess warnings.
- **Lines 15–21:** Scientific stack imports: `joblib`, `matplotlib` forced to headless `"Agg"` backend **before** importing `matplotlib.cm as cm` (prevents GUI/Tkinter crashes inside web server worker threads), `numpy`, `pandas`, and `torch`.
- **Lines 22–38:** Imports Flask utilities (`Flask`, `Response`, `flash`, `g`, `jsonify`, `redirect`, `render_template`, `request`, `send_from_directory`, `session`, `url_for`), Pillow `Image`, `torchvision.transforms`, and Werkzeug security/filename helpers.
- **Lines 40–41:** **Member 1 integration imports** — brings `load_clinical_dataframe` from `train_clinical.py` (reused for batch CSV/ZIP uploads) and `AlexNetMRIModel` from `train_mri.py` (reused to reconstruct the MRI PyTorch network).
- **Lines 43–52:** Builds absolute directory constants relative to `app.py` (`BASE_DIR`, `data/`, `data/Alzheimer_MRI`, `alzheimers_disease_data.csv`, `models/`, `instance/`, `uploads/`, `instance/ad_platform.db`) and defines `ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}`.
- **Lines 54–75 (`STAGE_INFO`):** Lookup dictionary mapping the 4 MRI classes (`Non_Demented`, `Very_Mild_Demented`, `Mild_Demented`, `Moderate_Demented`) to readable titles, color CSS badge classes (`badge-success` to `badge-danger`), and short clinical summaries.
- **Lines 77–134 (`CLINICAL_GROUPS`):** Declarative UI schema for Member 3's `clinical.html` form: groups all **32** clinical inputs into 4 clean tabs (`cognitive` = 10 fields, `demographics` = 10 fields, `history` = 6 fields, `vitals` = 6 fields) with `type`, `min`, `max`, `step`, dropdown `options`, and healthy `default` values.

### B. Secret Key, App Configuration & `ModelRegistry` (Lines 137–228)

- **Lines 137–151 (`_load_or_create_secret_key`):** Ensures `instance/` exists; checks env var `NEUROSCAN_SECRET_KEY`; if absent, reads `instance/.secret_key`; if missing/empty, generates a 64-character hex string (`uuid.uuid4().hex + uuid.uuid4().hex`), writes it to disk, and returns it.
- **Lines 154–156:** Creates the Flask app pointing to `templates/` and `static/`, assigns `app.secret_key`, and sets `MAX_CONTENT_LENGTH = 16 * 1024 * 1024` (rejects HTTP uploads above 16 MB automatically with `413`).
- **Lines 159–174 (`ModelRegistry.__init__`):** Initializes `self._lock = threading.Lock()`, boolean flags (`mri_loaded`, `clinical_loaded`), model caches (`alexnet`, `svc_bundle`, `clinical_bundle`), default `mri_img_size = 224` and `alpha = 0.4`, plus `mri_metrics`, `clinical_metrics`, and `clinical_refs`.
- **Lines 176–184 (`get_metrics`):** Acquires lock and caches `models/mri_metrics.json` and `models/clinical_metrics.json` on first call, returning both dicts to `/dashboard`, `/mri`, `/clinical`, and `/analytics`.
- **Lines 186–211 (`ensure_mri`):** Under lock, returns immediately if `self.mri_loaded` is `True`. Otherwise loads `mri_alexnet_model.pth` on CPU (`map_location="cpu"`, `weights_only=False`), extracts `classes` and `img_size`, constructs `AlexNetMRIModel(..., pretrained_backbone=False)`, loads saved weights via `load_state_dict()`, switches to `.eval()` mode (disables Dropout/BatchNorm randomness), loads `mri_spatial_svc.joblib` if present, reads `ensemble_alexnet_weight` (default `0.4`) from `mri_metrics.json`, and marks `mri_loaded = True`.
- **Lines 213–225 (`ensure_clinical`):** Under lock, loads `models/clinical_ad_model.joblib` (`model` + `features` list). If `alzheimers_disease_data.csv` exists, computes mean values for 7 biomarkers (`MMSE`, `FunctionalAssessment`, `ADL`, `Age`, `BMI`, `CholesterolTotal`, `SystolicBP`) across `Diagnosis == 0` (`healthy`) and `Diagnosis == 1` (`ad`) to power patient-vs-cohort bar charts.
- **Line 228:** Instantiates global singleton `registry = ModelRegistry()`.

### C. SQLite Connection Lifecycle, Schema Initialization & `@login_required` (Lines 231–321)

- **Lines 231–236 (`get_db`):** Uses Flask's request-scoped `g` object so one request opens only one SQLite connection (`sqlite3.connect(DB_PATH)`), sets `g.db.row_factory = sqlite3.Row` for dict-like column lookups (`r["confidence"]`), and reuses it across queries in the same request.
- **Lines 239–243 (`@app.teardown_appcontext def close_db`):** Runs automatically when any HTTP request ends (even on errors), popping `g.pop("db", None)` and closing the connection cleanly so file locks never leak.
- **Lines 246–309 (`init_db`):**
  - **Lines 247–250:** Creates `instance/` and `uploads/`, opens SQLite connection, and executes `CREATE TABLE IF NOT EXISTS` script.
  - **Lines 252–291:** Defines `users`, `mri_records` (with `FOREIGN KEY(user_id) REFERENCES users(id)`), and `clinical_records` (with `FOREIGN KEY(user_id) REFERENCES users(id)`).
  - **Lines 294–309:** Checks whether `evaluator@neuroscan.ai` exists; if not, inserts `Dr. Demo Evaluator` with PBKDF2-hashed `"Password@123"`, commits, and closes the startup connection.
- **Lines 312–321 (`def login_required(view)`):** Decorator wrapping protected routes: checks `"user_id" not in session`. If the URL starts with `"/api/"`, returns JSON `{"error": "Authentication required"}` with status `401`; otherwise redirects browser users to `/login`.

### D. MRI Helpers & Ensemble + Saliency Inference Engine (Lines 324–428)

- **Lines 324–341 (`get_sample_mri_catalog`):** Scans `data/Alzheimer_MRI/` subfolders sorted alphabetically and grabs up to 2 valid image filenames per class (`8` sample cards total) with display label and `/sample-mri/<cls>/<fname>` URL.
- **Lines 344–351 (`get_mri_dataset_counts`):** Counts files inside each dementia stage directory (`3200`, `2240`, `896`, `64`) for Dashboard and Analytics distribution charts.
- **Lines 354–428 (`run_mri_inference_with_saliency(pil_img, prefix)`):**
  - **Lines 356–366:** Ensures MRI models are loaded (`registry.ensure_mri()`), converts image to grayscale `"L"`, and builds the identical `224×224` 3-channel ImageNet normalization pipeline used during training.
  - **Lines 367–372:** Adds batch dim (`unsqueeze(0)` -> `(1, 3, 224, 224)`), sets `tensor_x.requires_grad_(True)`, clears old AlexNet gradients (`zero_grad()`), runs forward pass `logits`, and takes `softmax` probabilities `alex_probs`.
  - **Lines 374–384:** If `svc_bundle` is available, resizes `"L"` scan to `48×48` (`Image.BILINEAR`), flattens to `(1, 2304)`, scales `/ 255.0`, and gets `svc_probs` from `SpatialPCA_SVC`.
  - **Lines 386–389:** Computes weighted ensemble `ens_probs = alpha * alex_probs + (1.0 - alpha) * svc_probs`, finding winning `pred_idx` and `pred_class`.
  - **Lines 391–396:** Computes live XAI saliency: runs `logits[0, pred_idx].backward()`, takes `.abs().max(dim=1)` across the 3 channels -> `(224, 224)` sensitivity map, and clips/normalizes between the 5th and 99.2nd percentiles (`np.percentile`) to avoid single outlier pixels washing out the heatmap.
  - **Lines 397–402:** Resizes original scan to `224×224` `[0, 1]`, stacks to RGB gray canvas, maps `sal_norm` through `matplotlib.cm.jet`, and alpha-blends with `0.55 * sal_norm`.
  - **Lines 404–408:** Saves `<prefix>_orig.png` and `<prefix>_sal.png` as crisp PNGs inside `uploads/`.
  - **Lines 410–428:** Packages per-class Ensemble, AlexNet, and SVC probabilities, `alpha`, filenames, and `STAGE_INFO` into the response dictionary.

### E. Authentication & Safe File-Serving Routes (Lines 431–537)

- **Lines 431–435 (`/`):** Sends authenticated users to `/dashboard` and guests to `/login`.
- **Lines 438–455 (`/login`):** On `POST`, normalizes email (`strip().lower()`), queries `users` safely via `?`, checks `check_password_hash(user["password_hash"], password)`, populates 4 session keys (`user_id`, `user_name`, `user_email`, `user_role`), and redirects to `/dashboard`; flashes error on invalid credentials or passes 4 hero MRI samples to `login.html` on `GET`.
- **Lines 458–501 (`/signup`):** On `POST`, trims inputs and validates name length `>= 2`, email contains `@` and `.`, password length `>= 6`, and `password == confirm`. Checks duplicate email; if clear, hashes password with `generate_password_hash`, inserts new user, logs them in immediately using `cur.lastrowid`, flashes welcome banner, and redirects to `/dashboard`.
- **Lines 504–507 (`/logout`):** Calls `session.clear()` to wipe cookie session keys and redirects to `/login`.
- **Lines 510–518 (`/sample-mri/<cls>/<filename>`):** Protected by `@login_required`; strips folder tricks via `os.path.basename()`, checks `safe_cls in STAGE_INFO`, and calls Flask's `send_from_directory()`.
- **Lines 521–531 (`/public-sample-mri/<cls>/<filename>`):** Public route strictly limited to the 8 filenames present in `get_sample_mri_catalog()` so only login/signup hero thumbnails are publicly reachable without login.
- **Lines 534–537 (`/uploads/<filename>`):** Protected by `@login_required`; strips directory paths with `os.path.basename()` and serves generated MRI/saliency PNGs from `UPLOAD_DIR`.

### F. Dashboard & MRI Diagnostic API Routes (Lines 540–645)

- **Lines 540–565 (`/dashboard`):** Queries current user's 5 most recent MRI records, 5 most recent clinical records, lifetime counts (`SELECT COUNT(*)`), model benchmark JSONs (`registry.get_metrics()`), and folder image counts (`get_mri_dataset_counts()`), then renders `dashboard.html`.
- **Lines 568–577 (`/mri`):** Fetches sample catalog and MRI metrics, rendering `mri.html`.
- **Lines 580–645 (`/api/predict-mri`, `POST`):**
  - **Lines 583–586:** Extracts truncated `patient_ref` (max 60 chars), `notes` (max 300 chars), and optional sample selector fields.
  - **Lines 588–610:** Branch 1 handles file uploads (`secure_filename`, checks `ALLOWED_IMAGE_EXT`, verifies actual image readability with `Image.open(f.stream)` + `.load()`, returning HTTP 400 JSON on failure). Branch 2 handles sample tile clicks (`basename`, `STAGE_INFO` allowlist, file existence check, updates default `patient_ref` to `Sample (<cls>)`). Returns HTTP 400 if neither is provided.
  - **Lines 612–613:** Generates unique file prefix `u{user_id}_{10-hex}` and runs `run_mri_inference_with_saliency()`.
  - **Lines 615–638:** Inserts the diagnosis, filenames, and serialized probability JSON strings into `mri_records` using parameterized SQL and commits.
  - **Lines 640–645:** Enriches the result dict with `record_id`, `patient_ref`, `created_at`, and `url_for("serve_upload", ...)` links, returning JSON to the frontend.

### G. Clinical Assessment, Presets & Batch CSV Routes (Lines 648–801)

- **Lines 648–657 (`/clinical`):** Loads `clinical_metrics` and passes `CLINICAL_GROUPS` to `clinical.html`.
- **Lines 660–675 (`/api/clinical-sample/<kind>`):** Ensures clinical bundle is loaded, reads `alzheimers_disease_data.csv`, picks a genuine healthy patient (`Diagnosis == 0`, row 0) or high-risk patient (`Diagnosis == 1`, row 5), rounds the exact 32 `features` to 2 decimals, attaches `Sample #<PatientID>`, and returns JSON for 1-click form auto-fill.
- **Lines 678–745 (`/api/predict-clinical`, `POST`):**
  - **Lines 681–693:** Calls `registry.ensure_clinical()`, reads JSON payload (falling back to form data), validates every one of the 32 required `features` is present and converts cleanly to `float` (returning HTTP 400 JSON with the exact column name if missing/invalid).
  - **Lines 695–700:** Builds a single-row ordered DataFrame `pd.DataFrame([row_dict])[features]`, computes positive probability `clf.predict_proba(df_in)[0, 1]`, binary diagnosis (`prob >= 0.5`), human label, and risk tier (`High Risk >= 0.65`, `Moderate Risk >= 0.35`, else `Low Risk`).
  - **Lines 702–725:** Inserts patient record + key metrics (`MMSE`, `FunctionalAssessment`, `ADL`, `Age`) + full 32-feature JSON string into `clinical_records` and commits.
  - **Lines 727–745:** Returns JSON containing `record_id`, `risk_tier`, `ad_probability`, `patient_key_metrics`, and cohort `references` (`healthy` vs. `ad` averages) for comparison bar charts.
- **Lines 748–801 (`/api/predict-clinical-csv`, `POST`):**
  - **Lines 751–766:** Checks `csv_file` upload, sanitizes filename with `secure_filename`, saves temporary file in `uploads/batch_<8-hex>_<name>`, parses CSV **or ZIP** via Member 1's `load_clinical_dataframe(tmp_path)`, and deletes the temporary upload inside a `finally` block so disk never fills up.
  - **Lines 768–776:** Validates all 32 model columns exist (listing up to 6 missing columns on HTTP 400), caps batch size to `df.head(500)` for fast browser responsiveness, and computes batch `predict_proba[:, 1]` and binary classes.
  - **Lines 777–801:** Builds per-patient summary dicts (including optional ground-truth `actual` Diagnosis if present in the uploaded CSV), counts `ad_positive` vs `ad_negative`, calculates `mean_probability`, and returns JSON (`rows` capped to first `100` for clean table rendering).

### H. Analytics, History Audit, Delete, Export & Entrypoint (Lines 804–878)

- **Lines 804–814 (`/analytics`):** Fetches cached `mri_metrics`, `clinical_metrics`, and `mri_counts`, rendering `analytics.html`.
- **Lines 817–833 (`/history`):** Queries all `mri_records` and `clinical_records` ordered newest-first (`ORDER BY id DESC`) filtered by `user_id = ?`, rendering `history.html`.
- **Lines 836–851 (`/api/history/delete`, `POST`):** Reads `kind` (`"mri"` or `"clinical"`) and `id` from JSON, executes `DELETE FROM ... WHERE id = ? AND user_id = ?` (preventing unauthorized deletion of another user's records), commits, and returns `{"deleted": True}`.
- **Lines 854–870 (`/api/history/export`):** Uses Python's in-memory `io.StringIO()` and `csv.writer()` to write unified rows across both `mri_records` and `clinical_records` for the logged-in user, returning a Flask `Response` with `mimetype="text/csv"` and `Content-Disposition: attachment; filename=neuroscan_history.csv`.
- **Lines 873–878:** Calls `init_db()` at module load time (ensuring DB tables & demo evaluator exist under any WSGI runner or `flask run`) and runs the Werkzeug server at `http://127.0.0.1:5000` (`PORT` env overridable, `debug=False`) when launched via `python app.py`.

---

## 5. How Member 2 Connects With Member 1 & Member 3

| Connected Partner | Direction | Exact Interface Used in `app.py` |
| :--- | :--- | :--- |
| **Member 1 (AI / ML)** | `Member 1 → Member 2` | Imports `AlexNetMRIModel` (`train_mri.py`, `L41`) & `load_clinical_dataframe` (`train_clinical.py`, `L40`); loads `.pth`, `.joblib`, and `.json` files from `models/` (`L176–225`). |
| **Member 3 (Frontend)** | `Member 2 → Member 3` | Renders 8 HTML templates passing Python state (`mri_metrics`, `clinical_metrics`, `groups`, `samples`, `mri_rows`, `clin_rows`); responds to `fetch()` calls with JSON predictions, saliency PNG URLs, and CSV downloads. |

---

## 6. 30-Second Spoken Pitch & Quick Viva Q&A for Member 2

### 30-Second Spoken Pitch to Evaluators

> "Hello Sir/Ma'am, I am Team Member 2, responsible for the backend server, relational database, security, and live AI integration of NeuroScan AI inside `app.py`. I built an 18-route Flask 3.1 web server backed by a 3-table SQLite database (`users`, `mri_records`, `clinical_records`) with foreign keys, salted PBKDF2 password hashing, and parameterized SQL queries. To keep predictions fast, my thread-safe `ModelRegistry` lazy-loads Member 1's PyTorch AlexNet, PCA-SVC, and HistGradientBoosting models once in RAM. For MRI explainability, I implemented live AlexNet input-gradient backpropagation to generate per-scan `jet` saliency heatmaps, alongside validated single-patient and batch CSV/ZIP clinical REST APIs consumed by Member 3's frontend."

### Quick Viva Q&A

- **Q1: Why use Flask + SQLite instead of Django or PostgreSQL?**  
  *Flask is Python-native and lightweight, letting us call PyTorch and scikit-learn directly in-process with zero microservice overhead. SQLite gives us full relational foreign keys (`user_id -> users.id`) in a single portable file (`instance/ad_platform.db`) with zero external DB server setup during college evaluation.*

- **Q2: Why call `matplotlib.use("Agg")` on Line 17 before importing `matplotlib.cm`?**  
  *Default Matplotlib backends expect a GUI desktop loop, which crashes inside multi-threaded Flask requests. Setting `"Agg"` renders PNG heatmaps cleanly offscreen without GUI windows.*

- **Q3: How do you avoid reloading the 28 MB PyTorch model on every scan?**  
  *`ModelRegistry` (`L159–228`) acts as a singleton protected by `threading.Lock()`. `ensure_mri()` and `ensure_clinical()` load weights once on first inference and keep them cached in memory.*

- **Q4: How does `@login_required` behave differently for HTML pages vs `/api/*` endpoints?**  
  *In `L312–321`, if `request.path.startswith("/api/")`, it returns JSON `{"error": "Authentication required"}` with HTTP `401` instead of an HTML redirect, so JavaScript `fetch()` can detect unauthorized calls cleanly.*

- **Q5: How do you prevent SQL injection, password leaks, and IDOR attacks?**  
  *All SQL statements bind arguments with `?` placeholders; passwords use Werkzeug's salted PBKDF2 `generate_password_hash` / `check_password_hash`; queries and deletions enforce `user_id = session["user_id"]`.*

- **Q6: How do you block path traversal like `../../app.py` and fake image uploads?**  
  *`MAX_CONTENT_LENGTH` caps uploads at `16 MB`, `secure_filename()` cleans filenames, `ALLOWED_IMAGE_EXT` + `Image.open().load()` verify genuine decoded image bytes, and file routes strip directories via `os.path.basename()` plus `STAGE_INFO` / catalog allowlists.*

- **Q7: Explain the AlexNet Saliency Map calculation in 2 lines.**  
  *We set `requires_grad_(True)` on the normalized `224×224` input tensor and call `logits[0, pred_idx].backward()`. Taking the channel-max absolute gradient, clipping between the 5th and 99.2nd percentiles, and blending `cm.jet` at `0.55` weight reveals which brain areas drove the diagnosis.*

- **Q8: Why persist `instance/.secret_key` instead of using `os.urandom(32)` in memory?**  
  *If a random key lived only in memory, restarting `python app.py` would immediately log out all active evaluators by invalidating Flask's signed session cookies.*

- **Q9: How does `app.py` prevent uploaded batch CSV/ZIP files from cluttering disk?**  
  *In `/api/predict-clinical-csv` (`L758–766`), after Member 1's `load_clinical_dataframe(tmp_path)` finishes reading into Pandas, a `finally:` block guarantees `os.remove(tmp_path)` deletes the temporary file even if parsing fails.*

- **Q10: Why is `init_db()` called at module scope on Line 873 as well as supporting `python app.py`?**  
  *Calling `init_db()` on import guarantees all 3 SQLite tables and the demo evaluator account exist whether someone starts the server with `python app.py`, `flask run`, or a WSGI server like Waitress/Gunicorn.*
