"""Train and evaluate clinical Alzheimer's disease prediction models on CSV data."""

import argparse
import json
import os
import zipfile

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DROP_COLUMNS = ["PatientID", "Diagnosis", "DoctorInCharge"]


def load_clinical_dataframe(data_path: str) -> pd.DataFrame:
    """Load CSV directly or from a zip archive containing a single CSV."""
    if data_path.lower().endswith(".zip"):
        with zipfile.ZipFile(data_path) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                raise ValueError(f"No CSV file found inside {data_path}")
            with zf.open(csv_names[0]) as f:
                return pd.read_csv(f)
    return pd.read_csv(data_path)


def build_candidates(seed: int) -> dict:
    """Return candidate scikit-learn classifiers for model selection."""
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=seed,
            n_jobs=4,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=seed,
        ),
    }


def evaluate_binary_predictions(y_true, y_pred, y_prob) -> dict:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Train clinical Alzheimer's prediction model.")
    parser.add_argument("--data", default="data/alzheimers_disease_data.csv",
                        help="Path to clinical CSV (or zip containing it).")
    parser.add_argument("--out_dir", default="models",
                        help="Directory to save model artifact and metrics JSON.")
    parser.add_argument("--test_size", default=0.2, type=float)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    df = load_clinical_dataframe(args.data)
    feature_cols = [c for c in df.columns if c not in DROP_COLUMNS]
    X = df[feature_cols]
    y = df["Diagnosis"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    candidates = build_candidates(args.seed)

    cv_summary = {}
    best_name = None
    best_cv_auc = -1.0

    for name, clf in candidates.items():
        scores = cross_validate(
            clf, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"]
        )
        summary = {
            "cv_accuracy": float(scores["test_accuracy"].mean()),
            "cv_f1": float(scores["test_f1"].mean()),
            "cv_roc_auc": float(scores["test_roc_auc"].mean()),
        }
        cv_summary[name] = summary
        print(
            f"[CV] {name:22s} acc={summary['cv_accuracy']:.4f} "
            f"f1={summary['cv_f1']:.4f} auc={summary['cv_roc_auc']:.4f}"
        )
        if summary["cv_roc_auc"] > best_cv_auc:
            best_cv_auc = summary["cv_roc_auc"]
            best_name = name

    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_binary_predictions(y_test, y_pred, y_prob)

    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=10, random_state=args.seed, scoring="roc_auc"
    )
    top_idx = np.argsort(perm.importances_mean)[::-1][:10]
    top_features = [
        {"feature": feature_cols[i], "importance": float(perm.importances_mean[i])}
        for i in top_idx
    ]

    print(f"\nBest model: {best_name}")
    print(f"Test metrics: acc={test_metrics['accuracy']:.4f}, f1={test_metrics['f1']:.4f}, "
          f"auc={test_metrics['roc_auc']:.4f}")
    print("Confusion matrix (rows=true [0,1], cols=pred [0,1]):", test_metrics["confusion_matrix"])
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=["No AD (0)", "AD (1)"]))
    print("Top 10 clinical predictors (permutation ROC-AUC importance):")
    for item in top_features:
        print(f"  {item['feature']:28s} {item['importance']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "clinical_ad_model.joblib")
    metrics_path = os.path.join(args.out_dir, "clinical_metrics.json")

    joblib.dump({"model": best_model, "features": feature_cols, "model_name": best_name}, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_name,
                "dataset_rows": int(len(df)),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "cv_summary": cv_summary,
                "test_metrics": test_metrics,
                "top_features": top_features,
            },
            f,
            indent=2,
        )
    print(f"\nSaved clinical model to {model_path} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
