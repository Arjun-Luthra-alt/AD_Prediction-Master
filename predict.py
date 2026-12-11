"""Inference utility for Alzheimer's disease prediction (MRI image and clinical CSV)."""

import argparse
import json
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from train_clinical import load_clinical_dataframe
from train_mri import AlexNetMRIModel


def predict_mri(
    image_path: str,
    alexnet_ckpt: str = "models/mri_alexnet_model.pth",
    svc_path: str = "models/mri_spatial_svc.joblib",
    metrics_path: str = "models/mri_metrics.json",
):
    """Predict dementia stage from a single 2D brain MRI image."""
    ckpt = torch.load(alexnet_ckpt, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    img_size = ckpt.get("img_size", 224)

    model = AlexNetMRIModel(num_classes=len(classes), pretrained_backbone=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    with Image.open(image_path) as im:
        im_gray = im.convert("L")
        tensor_x = tf(im_gray).unsqueeze(0)
        spatial_size = 48
        if os.path.isfile(svc_path):
            svc_bundle = joblib.load(svc_path)
            spatial_size = svc_bundle.get("spatial_size", 48)
            spatial_x = (
                np.asarray(im_gray.resize((spatial_size, spatial_size), Image.BILINEAR), dtype=np.float32)
                .ravel()
                .reshape(1, -1)
                / 255.0
            )
            svc_prob = svc_bundle["model"].predict_proba(spatial_x)[0]
        else:
            svc_prob = None

    with torch.no_grad():
        alex_prob = torch.softmax(model(tensor_x), dim=1).numpy()[0]

    alpha = 0.5
    if os.path.isfile(metrics_path):
        with open(metrics_path, encoding="utf-8") as f:
            alpha = float(json.load(f).get("ensemble_alexnet_weight", 0.5))

    final_prob = alpha * alex_prob + (1.0 - alpha) * svc_prob if svc_prob is not None else alex_prob
    pred_idx = int(np.argmax(final_prob))

    return {
        "image": image_path,
        "predicted_class": classes[pred_idx],
        "confidence": float(final_prob[pred_idx]),
        "probabilities": {cls: float(final_prob[i]) for i, cls in enumerate(classes)},
    }


def predict_clinical(
    clinical_path: str,
    model_path: str = "models/clinical_ad_model.joblib",
):
    """Predict Alzheimer's diagnosis probabilities for one or more clinical records."""
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    features = bundle["features"]

    if clinical_path.lower().endswith(".json"):
        with open(clinical_path, encoding="utf-8") as f:
            raw = json.load(f)
        df = pd.DataFrame(raw if isinstance(raw, list) else [raw])
    else:
        df = load_clinical_dataframe(clinical_path)

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required clinical feature columns: {missing}")

    probs = clf.predict_proba(df[features])[:, 1]
    preds = (probs >= 0.5).astype(int)

    results = []
    for i in range(len(df)):
        row_out = {
            "row_index": i,
            "predicted_diagnosis": int(preds[i]),
            "predicted_label": "AD" if preds[i] == 1 else "No AD",
            "ad_probability": float(probs[i]),
        }
        if "PatientID" in df.columns:
            row_out["PatientID"] = int(df.iloc[i]["PatientID"])
        if "Diagnosis" in df.columns:
            row_out["actual_diagnosis"] = int(df.iloc[i]["Diagnosis"])
        results.append(row_out)
    return results


def main():
    parser = argparse.ArgumentParser(description="Run Alzheimer's disease predictions.")
    parser.add_argument("--image", help="Path to a 2D brain MRI image (.jpg/.png).")
    parser.add_argument("--clinical", help="Path to clinical CSV/zip/JSON patient file.")
    parser.add_argument("--models_dir", default="models", help="Directory containing saved models.")
    parser.add_argument("--limit", default=10, type=int, help="Max clinical rows to print.")
    args = parser.parse_args()

    if not args.image and not args.clinical:
        parser.error("Provide --image <path> and/or --clinical <path>.")

    if args.image:
        res = predict_mri(
            args.image,
            alexnet_ckpt=os.path.join(args.models_dir, "mri_alexnet_model.pth"),
            svc_path=os.path.join(args.models_dir, "mri_spatial_svc.joblib"),
            metrics_path=os.path.join(args.models_dir, "mri_metrics.json"),
        )
        print("=== MRI Prediction ===")
        print(json.dumps(res, indent=2))

    if args.clinical:
        rows = predict_clinical(
            args.clinical,
            model_path=os.path.join(args.models_dir, "clinical_ad_model.joblib"),
        )
        print(f"=== Clinical Predictions (showing {min(len(rows), args.limit)} of {len(rows)}) ===")
        print(json.dumps(rows[: args.limit], indent=2))


if __name__ == "__main__":
    main()
