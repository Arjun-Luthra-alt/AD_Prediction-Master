"""NeuroScan AI: Full-stack Flask web platform for Alzheimer's MRI & Clinical prediction."""

import csv
import io
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime
from functools import wraps

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import pandas as pd
import torch
from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from PIL import Image
from torchvision import transforms
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from train_clinical import load_clinical_dataframe
from train_mri import AlexNetMRIModel

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MRI_DATA_DIR = os.path.join(DATA_DIR, "Alzheimer_MRI")
CLINICAL_CSV_PATH = os.path.join(DATA_DIR, "alzheimers_disease_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.path.join(INSTANCE_DIR, "ad_platform.db")

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STAGE_INFO = {
    "Non_Demented": {
        "label": "Non-Demented (Healthy Control)",
        "badge": "badge-success",
        "summary": "Brain morphology aligns with normal age-expected cortical and hippocampal volume.",
    },
    "Very_Mild_Demented": {
        "label": "Very Mild Dementia (Early MCI / Prodromal)",
        "badge": "badge-info",
        "summary": "Subtle structural cues consistent with early mild cognitive impairment; clinical follow-up advised.",
    },
    "Mild_Demented": {
        "label": "Mild Dementia (Early Alzheimer's Stage)",
        "badge": "badge-warning",
        "summary": "Visible ventricular enlargement and medial temporal atrophy pattern consistent with mild dementia.",
    },
    "Moderate_Demented": {
        "label": "Moderate Dementia (Progressed AD)",
        "badge": "badge-danger",
        "summary": "Pronounced cortical thinning and ventricular dilation requiring comprehensive clinical care.",
    },
}

CLINICAL_GROUPS = [
    {
        "id": "cognitive",
        "title": "Cognitive & Functional Scores",
        "fields": [
            {"name": "MMSE", "label": "MMSE Score (0-30)", "type": "number", "step": "0.1", "min": "0", "max": "30", "default": 24.0},
            {"name": "FunctionalAssessment", "label": "Functional Assessment (0-10)", "type": "number", "step": "0.1", "min": "0", "max": "10", "default": 6.5},
            {"name": "ADL", "label": "Activities of Daily Living (0-10)", "type": "number", "step": "0.1", "min": "0", "max": "10", "default": 6.0},
            {"name": "MemoryComplaints", "label": "Memory Complaints", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "BehavioralProblems", "label": "Behavioral Problems", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "Confusion", "label": "Confusion", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "Disorientation", "label": "Disorientation", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "PersonalityChanges", "label": "Personality Changes", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "DifficultyCompletingTasks", "label": "Difficulty Completing Tasks", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "Forgetfulness", "label": "Forgetfulness", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
        ],
    },
    {
        "id": "demographics",
        "title": "Demographics & Lifestyle",
        "fields": [
            {"name": "Age", "label": "Age (years)", "type": "number", "step": "1", "min": "50", "max": "100", "default": 72},
            {"name": "Gender", "label": "Gender", "type": "select", "options": [(0, "Male / 0"), (1, "Female / 1")], "default": 0},
            {"name": "Ethnicity", "label": "Ethnicity Code (0-3)", "type": "select", "options": [(0, "Group 0"), (1, "Group 1"), (2, "Group 2"), (3, "Group 3")], "default": 0},
            {"name": "EducationLevel", "label": "Education Level (0-3)", "type": "select", "options": [(0, "None (0)"), (1, "High School (1)"), (2, "Bachelor's (2)"), (3, "Higher (3)")], "default": 2},
            {"name": "BMI", "label": "BMI (kg/m²)", "type": "number", "step": "0.1", "min": "14", "max": "45", "default": 25.4},
            {"name": "Smoking", "label": "Smoking", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "AlcoholConsumption", "label": "Alcohol Consumption (units/wk)", "type": "number", "step": "0.1", "min": "0", "max": "30", "default": 5.0},
            {"name": "PhysicalActivity", "label": "Physical Activity (hrs/wk)", "type": "number", "step": "0.1", "min": "0", "max": "15", "default": 5.5},
            {"name": "DietQuality", "label": "Diet Quality (0-10)", "type": "number", "step": "0.1", "min": "0", "max": "10", "default": 6.0},
            {"name": "SleepQuality", "label": "Sleep Quality (4-10)", "type": "number", "step": "0.1", "min": "4", "max": "10", "default": 7.2},
        ],
    },
    {
        "id": "history",
        "title": "Medical History",
        "fields": [
            {"name": "FamilyHistoryAlzheimers", "label": "Family History of Alzheimer's", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "CardiovascularDisease", "label": "Cardiovascular Disease", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "Diabetes", "label": "Diabetes", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "Depression", "label": "Depression", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "HeadInjury", "label": "History of Head Injury", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
            {"name": "Hypertension", "label": "Hypertension", "type": "select", "options": [(0, "No (0)"), (1, "Yes (1)")], "default": 0},
        ],
    },
    {
        "id": "vitals",
        "title": "Vitals & Lipid Panel",
        "fields": [
            {"name": "SystolicBP", "label": "Systolic BP (mmHg)", "type": "number", "step": "1", "min": "80", "max": "200", "default": 128},
            {"name": "DiastolicBP", "label": "Diastolic BP (mmHg)", "type": "number", "step": "1", "min": "50", "max": "130", "default": 78},
            {"name": "CholesterolTotal", "label": "Total Cholesterol (mg/dL)", "type": "number", "step": "0.1", "min": "100", "max": "350", "default": 215.0},
            {"name": "CholesterolLDL", "label": "LDL Cholesterol (mg/dL)", "type": "number", "step": "0.1", "min": "40", "max": "250", "default": 115.0},
            {"name": "CholesterolHDL", "label": "HDL Cholesterol (mg/dL)", "type": "number", "step": "0.1", "min": "15", "max": "120", "default": 58.0},
            {"name": "CholesterolTriglycerides", "label": "Triglycerides (mg/dL)", "type": "number", "step": "0.1", "min": "40", "max": "450", "default": 150.0},
        ],
    },
]


def _load_or_create_secret_key() -> str:
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    secret_file = os.path.join(INSTANCE_DIR, ".secret_key")
    env_key = os.environ.get("NEUROSCAN_SECRET_KEY")
    if env_key:
        return env_key
    if os.path.isfile(secret_file):
        with open(secret_file, "r", encoding="utf-8") as f:
            val = f.read().strip()
            if val:
                return val
    new_key = uuid.uuid4().hex + uuid.uuid4().hex
    with open(secret_file, "w", encoding="utf-8") as f:
        f.write(new_key)
    return new_key


app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = _load_or_create_secret_key()
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


class ModelRegistry:
    """Thread-safe lazy loader for MRI PyTorch/SVC models and Clinical classifier."""

    def __init__(self):
        self._lock = threading.Lock()
        self.mri_loaded = False
        self.clinical_loaded = False
        self.alexnet = None
        self.mri_classes = []
        self.mri_img_size = 224
        self.svc_bundle = None
        self.alpha = 0.4
        self.clinical_bundle = None
        self.mri_metrics = None
        self.clinical_metrics = None
        self.clinical_refs = None

    def get_metrics(self):
        with self._lock:
            if self.mri_metrics is None:
                with open(os.path.join(MODELS_DIR, "mri_metrics.json"), encoding="utf-8") as f:
                    self.mri_metrics = json.load(f)
            if self.clinical_metrics is None:
                with open(os.path.join(MODELS_DIR, "clinical_metrics.json"), encoding="utf-8") as f:
                    self.clinical_metrics = json.load(f)
        return self.mri_metrics, self.clinical_metrics

    def ensure_mri(self):
        with self._lock:
            if self.mri_loaded:
                return
            ckpt = torch.load(
                os.path.join(MODELS_DIR, "mri_alexnet_model.pth"),
                map_location="cpu",
                weights_only=False,
            )
            self.mri_classes = ckpt["classes"]
            self.mri_img_size = ckpt.get("img_size", 224)
            model = AlexNetMRIModel(num_classes=len(self.mri_classes), pretrained_backbone=False)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self.alexnet = model

            svc_path = os.path.join(MODELS_DIR, "mri_spatial_svc.joblib")
            if os.path.isfile(svc_path):
                self.svc_bundle = joblib.load(svc_path)

            metrics_path = os.path.join(MODELS_DIR, "mri_metrics.json")
            if os.path.isfile(metrics_path):
                with open(metrics_path, encoding="utf-8") as f:
                    self.mri_metrics = json.load(f)
                    self.alpha = float(self.mri_metrics.get("ensemble_alexnet_weight", 0.4))
            self.mri_loaded = True

    def ensure_clinical(self):
        with self._lock:
            if self.clinical_loaded:
                return
            self.clinical_bundle = joblib.load(os.path.join(MODELS_DIR, "clinical_ad_model.joblib"))
            if os.path.isfile(CLINICAL_CSV_PATH):
                df = pd.read_csv(CLINICAL_CSV_PATH)
                cols = ["MMSE", "FunctionalAssessment", "ADL", "Age", "BMI", "CholesterolTotal", "SystolicBP"]
                self.clinical_refs = {
                    "healthy": {c: float(df[df["Diagnosis"] == 0][c].mean()) for c in cols},
                    "ad": {c: float(df[df["Diagnosis"] == 1][c].mean()) for c in cols},
                }
            self.clinical_loaded = True


registry = ModelRegistry()


def get_db():
    if "db" not in g:
        os.makedirs(INSTANCE_DIR, exist_ok=True)
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            role TEXT NOT NULL DEFAULT 'Student',
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mri_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            patient_ref TEXT NOT NULL,
            image_filename TEXT NOT NULL,
            saliency_filename TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            probabilities_json TEXT NOT NULL,
            alexnet_probs_json TEXT NOT NULL,
            svc_probs_json TEXT NOT NULL,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS clinical_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            patient_ref TEXT NOT NULL,
            predicted_diagnosis INTEGER NOT NULL,
            predicted_label TEXT NOT NULL,
            ad_probability REAL NOT NULL,
            mmse REAL NOT NULL,
            functional_assessment REAL NOT NULL,
            adl REAL NOT NULL,
            age REAL NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        );
        """
    )
    existing = conn.execute(
        "SELECT id FROM users WHERE email = ?", ("evaluator@neuroscan.ai",)
    ).fetchone()
    if not existing:
        conn.execute(
            "INSERT INTO users (full_name, email, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (
                "Dr. Demo Evaluator",
                "evaluator@neuroscan.ai",
                "Project Evaluator",
                generate_password_hash("Password@123"),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
    conn.commit()
    conn.close()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def get_sample_mri_catalog():
    """Return 2 representative MRI image paths per class for quick testing."""
    samples = []
    if not os.path.isdir(MRI_DATA_DIR):
        return samples
    for cls in sorted(os.listdir(MRI_DATA_DIR)):
        cls_dir = os.path.join(MRI_DATA_DIR, cls)
        if not os.path.isdir(cls_dir):
            continue
        files = [f for f in sorted(os.listdir(cls_dir)) if os.path.splitext(f)[1].lower() in ALLOWED_IMAGE_EXT]
        for fname in files[:2]:
            samples.append({
                "class": cls,
                "label": cls.replace("_", " "),
                "filename": fname,
                "url": f"/sample-mri/{cls}/{fname}",
            })
    return samples


def get_mri_dataset_counts():
    counts = {}
    if os.path.isdir(MRI_DATA_DIR):
        for cls in sorted(os.listdir(MRI_DATA_DIR)):
            cls_dir = os.path.join(MRI_DATA_DIR, cls)
            if os.path.isdir(cls_dir):
                counts[cls] = len(os.listdir(cls_dir))
    return counts


def run_mri_inference_with_saliency(pil_img: Image.Image, prefix: str):
    """Run AlexNet2D + SpatialPCA_SVC ensemble and compute AlexNet input-gradient saliency."""
    registry.ensure_mri()

    im_gray = pil_img.convert("L")
    img_size = registry.mri_img_size
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    tensor_x = tf(im_gray).unsqueeze(0)
    tensor_x.requires_grad_(True)

    registry.alexnet.zero_grad()
    logits = registry.alexnet(tensor_x)
    alex_probs = torch.softmax(logits, dim=1).detach().numpy()[0]

    # Compute SpatialPCA_SVC probabilities
    svc_probs = None
    if registry.svc_bundle is not None:
        spatial_size = registry.svc_bundle.get("spatial_size", 48)
        spatial_vec = (
            np.asarray(im_gray.resize((spatial_size, spatial_size), Image.BILINEAR), dtype=np.float32)
            .ravel()
            .reshape(1, -1)
            / 255.0
        )
        svc_probs = registry.svc_bundle["model"].predict_proba(spatial_vec)[0]

    alpha = registry.alpha if svc_probs is not None else 1.0
    ens_probs = alpha * alex_probs + (1.0 - alpha) * (svc_probs if svc_probs is not None else alex_probs)
    pred_idx = int(np.argmax(ens_probs))
    pred_class = registry.mri_classes[pred_idx]

    # Real AlexNet gradient saliency map wrt predicted class logit
    logits[0, pred_idx].backward()
    grad = tensor_x.grad.detach().abs().max(dim=1)[0].squeeze(0).numpy()  # (224, 224)
    g_lo, g_hi = np.percentile(grad, 5), np.percentile(grad, 99.2)
    sal_norm = np.clip((grad - g_lo) / max(g_hi - g_lo, 1e-8), 0.0, 1.0)

    # Blend saliency heatmap onto 224x224 grayscale MRI
    base_gray = np.asarray(im_gray.resize((img_size, img_size), Image.BILINEAR), dtype=np.float32) / 255.0
    base_rgb = np.stack([base_gray, base_gray, base_gray], axis=-1)
    heat_rgb = cm.jet(sal_norm)[..., :3]
    alpha_mask = (0.55 * sal_norm)[..., None]
    overlay = np.clip((1.0 - alpha_mask) * base_rgb + alpha_mask * heat_rgb, 0.0, 1.0)

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    orig_name = f"{prefix}_orig.png"
    sal_name = f"{prefix}_sal.png"
    im_gray.resize((img_size, img_size), Image.BILINEAR).save(os.path.join(UPLOAD_DIR, orig_name))
    Image.fromarray((overlay * 255).astype(np.uint8)).save(os.path.join(UPLOAD_DIR, sal_name))

    probs_dict = {cls: float(ens_probs[i]) for i, cls in enumerate(registry.mri_classes)}
    alex_dict = {cls: float(alex_probs[i]) for i, cls in enumerate(registry.mri_classes)}
    svc_dict = (
        {cls: float(svc_probs[i]) for i, cls in enumerate(registry.mri_classes)}
        if svc_probs is not None
        else {}
    )

    return {
        "predicted_class": pred_class,
        "confidence": float(ens_probs[pred_idx]),
        "probabilities": probs_dict,
        "alexnet_probabilities": alex_dict,
        "svc_probabilities": svc_dict,
        "alpha": alpha,
        "orig_filename": orig_name,
        "saliency_filename": sal_name,
        "stage_info": STAGE_INFO.get(pred_class, {}),
    }


@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        db = get_db()
        user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_email"] = user["email"]
            session["user_role"] = user["role"]
            return redirect(url_for("dashboard"))
        flash("Invalid email or password. Please check your credentials.", "error")

    return render_template("login.html", samples=get_sample_mri_catalog()[:4])


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        role = request.form.get("role", "BTech CSE Student").strip() or "Student"
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if len(full_name) < 2:
            flash("Please enter your full name.", "error")
        elif "@" not in email or "." not in email:
            flash("Please enter a valid email address.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        else:
            db = get_db()
            existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                flash("An account with that email already exists. Please log in.", "error")
            else:
                cur = db.execute(
                    "INSERT INTO users (full_name, email, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        full_name,
                        email,
                        role,
                        generate_password_hash(password),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
                db.commit()
                session["user_id"] = cur.lastrowid
                session["user_name"] = full_name
                session["user_email"] = email
                session["user_role"] = role
                flash("Account created successfully. Welcome to NeuroScan AI!", "success")
                return redirect(url_for("dashboard"))

    return render_template("signup.html", samples=get_sample_mri_catalog()[:4])


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/sample-mri/<cls>/<filename>")
@login_required
def serve_sample_mri(cls, filename):
    safe_cls = os.path.basename(cls)
    safe_name = os.path.basename(filename)
    if safe_cls not in STAGE_INFO:
        return "Invalid class", 404
    target_dir = os.path.join(MRI_DATA_DIR, safe_cls)
    return send_from_directory(target_dir, safe_name)


@app.route("/public-sample-mri/<cls>/<filename>")
def serve_public_sample_mri(cls, filename):
    """Serve the 4 fixed hero MRI preview thumbnails on login/signup."""
    safe_cls = os.path.basename(cls)
    safe_name = os.path.basename(filename)
    if safe_cls not in STAGE_INFO:
        return "Invalid class", 404
    allowed = {s["filename"] for s in get_sample_mri_catalog() if s["class"] == safe_cls}
    if safe_name not in allowed:
        return "Not found", 404
    return send_from_directory(os.path.join(MRI_DATA_DIR, safe_cls), safe_name)


@app.route("/uploads/<filename>")
@login_required
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, os.path.basename(filename))


@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    uid = session["user_id"]
    mri_rows = db.execute(
        "SELECT * FROM mri_records WHERE user_id = ? ORDER BY id DESC LIMIT 5", (uid,)
    ).fetchall()
    clin_rows = db.execute(
        "SELECT * FROM clinical_records WHERE user_id = ? ORDER BY id DESC LIMIT 5", (uid,)
    ).fetchall()
    mri_total = db.execute("SELECT COUNT(*) FROM mri_records WHERE user_id = ?", (uid,)).fetchone()[0]
    clin_total = db.execute("SELECT COUNT(*) FROM clinical_records WHERE user_id = ?", (uid,)).fetchone()[0]
    mri_metrics, clinical_metrics = registry.get_metrics()

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        mri_rows=mri_rows,
        clin_rows=clin_rows,
        mri_total=mri_total,
        clin_total=clin_total,
        mri_metrics=mri_metrics,
        clinical_metrics=clinical_metrics,
        mri_counts=get_mri_dataset_counts(),
    )


@app.route("/mri")
@login_required
def mri_page():
    mri_metrics, _ = registry.get_metrics()
    return render_template(
        "mri.html",
        active_page="mri",
        samples=get_sample_mri_catalog(),
        mri_metrics=mri_metrics,
    )


@app.route("/api/predict-mri", methods=["POST"])
@login_required
def api_predict_mri():
    patient_ref = (request.form.get("patient_ref") or "MRI-CASE").strip()[:60]
    notes = (request.form.get("notes") or "").strip()[:300]
    sample_class = (request.form.get("sample_class") or "").strip()
    sample_file = (request.form.get("sample_file") or "").strip()

    pil_img = None
    if "image" in request.files and request.files["image"].filename:
        f = request.files["image"]
        ext = os.path.splitext(secure_filename(f.filename))[1].lower()
        if ext not in ALLOWED_IMAGE_EXT:
            return jsonify({"error": f"Unsupported image format '{ext}'. Use JPG, PNG, or BMP."}), 400
        try:
            pil_img = Image.open(f.stream)
            pil_img.load()
        except Exception as exc:
            return jsonify({"error": f"Could not decode image: {exc}"}), 400
    elif sample_class and sample_file:
        safe_cls = os.path.basename(sample_class)
        safe_file = os.path.basename(sample_file)
        sample_path = os.path.join(MRI_DATA_DIR, safe_cls, safe_file)
        if safe_cls not in STAGE_INFO or not os.path.isfile(sample_path):
            return jsonify({"error": "Invalid sample MRI image selection."}), 400
        pil_img = Image.open(sample_path)
        pil_img.load()
        if patient_ref == "MRI-CASE":
            patient_ref = f"Sample ({safe_cls})"
    else:
        return jsonify({"error": "Upload a brain MRI image or choose a sample scan."}), 400

    prefix = f"u{session['user_id']}_{uuid.uuid4().hex[:10]}"
    result = run_mri_inference_with_saliency(pil_img, prefix=prefix)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db = get_db()
    cur = db.execute(
        """
        INSERT INTO mri_records
        (user_id, patient_ref, image_filename, saliency_filename, predicted_class, confidence,
         probabilities_json, alexnet_probs_json, svc_probs_json, notes, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session["user_id"],
            patient_ref,
            result["orig_filename"],
            result["saliency_filename"],
            result["predicted_class"],
            result["confidence"],
            json.dumps(result["probabilities"]),
            json.dumps(result["alexnet_probabilities"]),
            json.dumps(result["svc_probabilities"]),
            notes,
            now,
        ),
    )
    db.commit()

    result["record_id"] = cur.lastrowid
    result["patient_ref"] = patient_ref
    result["created_at"] = now
    result["orig_url"] = url_for("serve_upload", filename=result["orig_filename"])
    result["saliency_url"] = url_for("serve_upload", filename=result["saliency_filename"])
    return jsonify(result)


@app.route("/clinical")
@login_required
def clinical_page():
    _, clinical_metrics = registry.get_metrics()
    return render_template(
        "clinical.html",
        active_page="clinical",
        groups=CLINICAL_GROUPS,
        clinical_metrics=clinical_metrics,
    )


@app.route("/api/clinical-sample/<kind>")
@login_required
def api_clinical_sample(kind):
    registry.ensure_clinical()
    if not os.path.isfile(CLINICAL_CSV_PATH):
        return jsonify({"error": "Clinical dataset CSV not found."}), 404
    df = pd.read_csv(CLINICAL_CSV_PATH)
    target = 1 if kind == "high_risk" else 0
    subset = df[df["Diagnosis"] == target]
    if subset.empty:
        return jsonify({"error": "No matching sample found."}), 404
    row = subset.iloc[0] if target == 0 else subset.iloc[min(5, len(subset) - 1)]
    features = registry.clinical_bundle["features"]
    payload = {col: round(float(row[col]), 2) for col in features}
    payload["patient_ref"] = f"Sample #{int(row['PatientID'])} ({'High Risk' if target == 1 else 'Healthy'})"
    return jsonify(payload)


@app.route("/api/predict-clinical", methods=["POST"])
@login_required
def api_predict_clinical():
    registry.ensure_clinical()
    data = request.get_json(silent=True) or request.form.to_dict()
    features = registry.clinical_bundle["features"]
    patient_ref = str(data.get("patient_ref") or "CLINICAL-CASE").strip()[:60]

    row_dict = {}
    for col in features:
        if col not in data or str(data[col]).strip() == "":
            return jsonify({"error": f"Missing clinical field: {col}"}), 400
        try:
            row_dict[col] = float(data[col])
        except ValueError:
            return jsonify({"error": f"Invalid numeric value for {col}"}), 400

    df_in = pd.DataFrame([row_dict])[features]
    clf = registry.clinical_bundle["model"]
    prob = float(clf.predict_proba(df_in)[0, 1])
    pred = int(prob >= 0.5)
    label = "AD Positive (High Risk)" if pred == 1 else "No AD (Low Risk)"
    tier = "High Risk" if prob >= 0.65 else ("Moderate Risk" if prob >= 0.35 else "Low Risk")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db = get_db()
    cur = db.execute(
        """
        INSERT INTO clinical_records
        (user_id, patient_ref, predicted_diagnosis, predicted_label, ad_probability,
         mmse, functional_assessment, adl, age, payload_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session["user_id"],
            patient_ref,
            pred,
            label,
            prob,
            row_dict["MMSE"],
            row_dict["FunctionalAssessment"],
            row_dict["ADL"],
            row_dict["Age"],
            json.dumps(row_dict),
            now,
        ),
    )
    db.commit()

    return jsonify({
        "record_id": cur.lastrowid,
        "patient_ref": patient_ref,
        "predicted_diagnosis": pred,
        "predicted_label": label,
        "risk_tier": tier,
        "ad_probability": prob,
        "patient_key_metrics": {
            "MMSE": row_dict["MMSE"],
            "FunctionalAssessment": row_dict["FunctionalAssessment"],
            "ADL": row_dict["ADL"],
            "Age": row_dict["Age"],
            "BMI": row_dict["BMI"],
            "CholesterolTotal": row_dict["CholesterolTotal"],
            "SystolicBP": row_dict["SystolicBP"],
        },
        "references": registry.clinical_refs or {},
        "created_at": now,
    })


@app.route("/api/predict-clinical-csv", methods=["POST"])
@login_required
def api_predict_clinical_csv():
    registry.ensure_clinical()
    if "csv_file" not in request.files or not request.files["csv_file"].filename:
        return jsonify({"error": "Please select a CSV or ZIP file."}), 400

    f = request.files["csv_file"]
    raw_name = secure_filename(f.filename)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    tmp_path = os.path.join(UPLOAD_DIR, f"batch_{uuid.uuid4().hex[:8]}_{raw_name}")
    f.save(tmp_path)
    try:
        df = load_clinical_dataframe(tmp_path)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse uploaded file: {exc}"}), 400
    finally:
        if os.path.isfile(tmp_path):
            os.remove(tmp_path)

    features = registry.clinical_bundle["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing required columns: {missing[:6]}"}), 400

    df_eval = df.head(500).copy()
    probs = registry.clinical_bundle["model"].predict_proba(df_eval[features])[:, 1]
    preds = (probs >= 0.5).astype(int)

    rows = []
    for i in range(len(df_eval)):
        item = {
            "row": i + 1,
            "PatientID": int(df_eval.iloc[i]["PatientID"]) if "PatientID" in df_eval.columns else i + 1,
            "Age": float(df_eval.iloc[i]["Age"]),
            "MMSE": round(float(df_eval.iloc[i]["MMSE"]), 2),
            "ADL": round(float(df_eval.iloc[i]["ADL"]), 2),
            "ad_probability": float(probs[i]),
            "predicted_diagnosis": int(preds[i]),
            "predicted_label": "AD" if preds[i] == 1 else "No AD",
        }
        if "Diagnosis" in df_eval.columns:
            item["actual"] = int(df_eval.iloc[i]["Diagnosis"])
        rows.append(item)

    pos_count = int((preds == 1).sum())
    neg_count = int((preds == 0).sum())
    return jsonify({
        "total_evaluated": len(rows),
        "ad_positive": pos_count,
        "ad_negative": neg_count,
        "mean_probability": float(np.mean(probs)),
        "rows": rows[:100],
    })


@app.route("/analytics")
@login_required
def analytics_page():
    mri_metrics, clinical_metrics = registry.get_metrics()
    return render_template(
        "analytics.html",
        active_page="analytics",
        mri_metrics=mri_metrics,
        clinical_metrics=clinical_metrics,
        mri_counts=get_mri_dataset_counts(),
    )


@app.route("/history")
@login_required
def history_page():
    db = get_db()
    uid = session["user_id"]
    mri_rows = db.execute(
        "SELECT * FROM mri_records WHERE user_id = ? ORDER BY id DESC", (uid,)
    ).fetchall()
    clin_rows = db.execute(
        "SELECT * FROM clinical_records WHERE user_id = ? ORDER BY id DESC", (uid,)
    ).fetchall()
    return render_template(
        "history.html",
        active_page="history",
        mri_rows=mri_rows,
        clin_rows=clin_rows,
    )


@app.route("/api/history/delete", methods=["POST"])
@login_required
def api_history_delete():
    data = request.get_json(silent=True) or {}
    kind = data.get("kind")
    rec_id = data.get("id")
    db = get_db()
    uid = session["user_id"]
    if kind == "mri":
        db.execute("DELETE FROM mri_records WHERE id = ? AND user_id = ?", (rec_id, uid))
    elif kind == "clinical":
        db.execute("DELETE FROM clinical_records WHERE id = ? AND user_id = ?", (rec_id, uid))
    else:
        return jsonify({"error": "Invalid record type"}), 400
    db.commit()
    return jsonify({"deleted": True})


@app.route("/api/history/export")
@login_required
def api_history_export():
    db = get_db()
    uid = session["user_id"]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Type", "ID", "PatientRef", "Prediction", "ScoreOrConfidence", "CreatedAt"])
    for r in db.execute("SELECT * FROM mri_records WHERE user_id = ? ORDER BY id DESC", (uid,)):
        writer.writerow(["MRI", r["id"], r["patient_ref"], r["predicted_class"], f"{r['confidence']:.4f}", r["created_at"]])
    for r in db.execute("SELECT * FROM clinical_records WHERE user_id = ? ORDER BY id DESC", (uid,)):
        writer.writerow(["Clinical", r["id"], r["patient_ref"], r["predicted_label"], f"{r['ad_probability']:.4f}", r["created_at"]])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=neuroscan_history.csv"},
    )


init_db()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
