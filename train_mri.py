"""Train and evaluate 4-class Alzheimer's MRI models on 2D preprocessed scans.

Builds two complementary models on the image folder dataset (e.g. data/Alzheimer_MRI):
1. SpatialPCA_SVC: Normalized 48x48 spatial MRI features + PCA + RBF-SVC.
2. AlexNet2D_Transfer: Pretrained ImageNet AlexNet2D convolutional backbone
   (from AlexNet2D.py) with a class-balanced PyTorch MLP classifier head.
Also evaluates a probability blend of both models on a stratified held-out test set.
"""

import argparse
import json
import os
import time

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

from AlexNet2D import alexnet as build_pretrained_alexnet


class AlexNetMRIHead(nn.Module):
    """Compact regularized classifier head operating on flattened AlexNet conv5 (9216-d)."""

    def __init__(self, in_dim: int = 9216, num_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AlexNetMRIModel(nn.Module):
    """End-to-end 2D MRI classifier wrapping AlexNet features and trained head."""

    def __init__(self, num_classes: int = 4, pretrained_backbone: bool = False):
        super().__init__()
        backbone = build_pretrained_alexnet(pretrained=pretrained_backbone)
        self.features = backbone.features
        self.head = AlexNetMRIHead(in_dim=256 * 6 * 6, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        feats = feats.view(feats.size(0), -1)
        return self.head(feats)


def discover_dataset(data_dir: str):
    """Scan class subdirectories and return sorted paths, integer labels, and class names."""
    classes = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    if not classes:
        raise ValueError(f"No class folders found in {data_dir}")

    paths, labels = [], []
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if os.path.splitext(fname)[1].lower() in valid_ext:
                paths.append(os.path.join(cls_dir, fname))
                labels.append(idx)

    return paths, np.array(labels, dtype=np.int64), classes


def extract_features(paths, cache_path: str | None = None, batch_size: int = 64):
    """Extract both 48x48 spatial vectors and AlexNet2D conv5 (9216-d) embeddings."""
    if cache_path and os.path.isfile(cache_path):
        print(f"Loading cached MRI features from {cache_path}...", flush=True)
        cached = np.load(cache_path)
        return cached["spatial"], cached["conv5"]

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    backbone = build_pretrained_alexnet(pretrained=True).features
    backbone.eval()

    spatial_chunks, conv5_chunks = [], []
    batch_tensors, batch_spatial = [], []
    total = len(paths)
    t0 = time.time()

    for i, path in enumerate(paths, 1):
        with Image.open(path) as im:
            im_gray = im.convert("L")
            arr48 = np.asarray(im_gray.resize((48, 48), Image.BILINEAR), dtype=np.float32).ravel() / 255.0
            batch_spatial.append(arr48)
            batch_tensors.append(tf(im_gray))

        if len(batch_tensors) == batch_size or i == total:
            bx = torch.stack(batch_tensors)
            with torch.no_grad():
                c5 = backbone(bx).view(len(bx), -1).numpy().astype(np.float16)
            conv5_chunks.append(c5)
            spatial_chunks.append(np.asarray(batch_spatial, dtype=np.float32))
            batch_tensors, batch_spatial = [], []

            batch_num = (i + batch_size - 1) // batch_size
            total_batches = (total + batch_size - 1) // batch_size
            if batch_num % 10 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (total - i) / max(rate, 1e-6)
                print(
                    f"[Extract] {i}/{total} images ({elapsed:.1f}s elapsed, ETA {eta:.1f}s)",
                    flush=True,
                )

    X_spatial = np.vstack(spatial_chunks)
    X_conv5 = np.vstack(conv5_chunks)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, spatial=X_spatial, conv5=X_conv5)
        print(f"Saved feature cache to {cache_path}", flush=True)
    return X_spatial, X_conv5


def train_spatial_svc(X_tr, y_tr, X_va, y_va, seed: int):
    """Select C and class weighting on validation set for PCA + RBF-SVC."""
    best_pipe, best_score, best_cfg = None, -1.0, None
    for C in (3.0, 10.0, 20.0):
        for cw in (None, "balanced"):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=300, whiten=True, random_state=seed)),
                ("svc", SVC(kernel="rbf", C=C, class_weight=cw, probability=True, random_state=seed)),
            ])
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_va)
            acc = accuracy_score(y_va, pred)
            mf1 = f1_score(y_va, pred, average="macro")
            score = 0.5 * acc + 0.5 * mf1
            print(f"[SpatialSVC Val] C={C:<4} cw={str(cw):8s} acc={acc:.4f} macro_f1={mf1:.4f}", flush=True)
            if score > best_score:
                best_score = score
                best_pipe = pipe
                best_cfg = {"C": C, "class_weight": cw}
    return best_pipe, best_cfg


def train_alexnet_head(X_tr, y_tr, X_va, y_va, num_classes: int, epochs: int, seed: int):
    """Train AlexNetMRIHead on cached conv5 embeddings using AdamW + cosine schedule."""
    torch.manual_seed(seed)
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    # Softened inverse-sqrt weights boost rare classes without destabilizing overall accuracy.
    weights = (len(y_tr) / (num_classes * np.maximum(counts, 1.0))) ** 0.5
    weights = weights / weights.mean()
    weight_tensor = torch.tensor(weights, dtype=torch.float32)

    X_tr_t = torch.from_numpy(X_tr.astype(np.float32))
    y_tr_t = torch.from_numpy(y_tr)
    X_va_t = torch.from_numpy(X_va.astype(np.float32))

    train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=128, shuffle=True)

    head = AlexNetMRIHead(in_dim=X_tr.shape[1], num_classes=num_classes)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_state = None
    best_score = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        head.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = head(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()

        head.eval()
        with torch.no_grad():
            va_logits = head(X_va_t)
            va_pred = va_logits.argmax(dim=1).numpy()
        va_acc = accuracy_score(y_va, va_pred)
        va_mf1 = f1_score(y_va, va_pred, average="macro")
        score = 0.5 * va_acc + 0.5 * va_mf1
        avg_loss = total_loss / len(y_tr)
        history.append({"epoch": epoch, "train_loss": avg_loss, "val_acc": float(va_acc), "val_macro_f1": float(va_mf1)})

        if score > best_score:
            best_score = score
            best_state = {k: v.clone() for k, v in head.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"[AlexNetHead Epoch {epoch:2d}/{epochs}] loss={avg_loss:.4f} "
                f"val_acc={va_acc:.4f} val_macro_f1={va_mf1:.4f}",
                flush=True,
            )

    head.load_state_dict(best_state)
    head.eval()
    return head, history


def compute_metrics(y_true, y_pred, classes):
    """Return structured multi-class evaluation metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=classes, output_dict=True
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Alzheimer MRI 4-class prediction models.")
    parser.add_argument("--data_dir", default="data/Alzheimer_MRI")
    parser.add_argument("--out_dir", default="models")
    parser.add_argument("--cache_path", default="data/mri_features_cache.npz")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    torch.set_num_threads(min(8, os.cpu_count() or 4))

    paths, y, classes = discover_dataset(args.data_dir)
    print(f"Found {len(paths)} MRI images across {len(classes)} classes: {classes}", flush=True)
    for idx, cls in enumerate(classes):
        print(f"  {cls:20s}: {int((y == idx).sum())}", flush=True)

    X_spatial, X_conv5 = extract_features(paths, cache_path=args.cache_path, batch_size=args.batch_size)

    indices = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        indices, y, test_size=0.30, stratify=y, random_state=args.seed
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=args.seed
    )
    print(f"Split sizes -> train: {len(idx_train)}, val: {len(idx_val)}, test: {len(idx_test)}", flush=True)

    # 1. Spatial PCA-SVC
    svc_pipe, svc_cfg = train_spatial_svc(
        X_spatial[idx_train], y_train, X_spatial[idx_val], y_val, seed=args.seed
    )
    svc_val_prob = svc_pipe.predict_proba(X_spatial[idx_val])
    svc_test_prob = svc_pipe.predict_proba(X_spatial[idx_test])
    svc_test_metrics = compute_metrics(y_test, svc_test_prob.argmax(axis=1), classes)

    # 2. AlexNet2D Transfer Head
    head, history = train_alexnet_head(
        X_conv5[idx_train], y_train, X_conv5[idx_val], y_val,
        num_classes=len(classes), epochs=args.epochs, seed=args.seed,
    )
    with torch.no_grad():
        alex_val_prob = torch.softmax(head(torch.from_numpy(X_conv5[idx_val].astype(np.float32))), dim=1).numpy()
        alex_test_prob = torch.softmax(head(torch.from_numpy(X_conv5[idx_test].astype(np.float32))), dim=1).numpy()
    alex_test_metrics = compute_metrics(y_test, alex_test_prob.argmax(axis=1), classes)

    # 3. Blend weight tuned on validation split
    best_alpha, best_blend_score = 0.5, -1.0
    for alpha in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        blend_pred = (alpha * alex_val_prob + (1.0 - alpha) * svc_val_prob).argmax(axis=1)
        score = 0.5 * accuracy_score(y_val, blend_pred) + 0.5 * f1_score(y_val, blend_pred, average="macro")
        if score > best_blend_score:
            best_blend_score = score
            best_alpha = alpha

    ens_test_prob = best_alpha * alex_test_prob + (1.0 - best_alpha) * svc_test_prob
    ens_test_metrics = compute_metrics(y_test, ens_test_prob.argmax(axis=1), classes)

    print("\n=== HELD-OUT TEST RESULTS (960 MRI images) ===", flush=True)
    for name, m in [
        ("SpatialPCA_SVC", svc_test_metrics),
        ("AlexNet2D_Transfer", alex_test_metrics),
        (f"Ensemble(alpha={best_alpha})", ens_test_metrics),
    ]:
        print(
            f"{name:24s} acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
            f"macro_f1={m['macro_f1']:.4f} weighted_f1={m['weighted_f1']:.4f}",
            flush=True,
        )
    print("\nAlexNet2D_Transfer classification report:\n",
          classification_report(y_test, alex_test_prob.argmax(axis=1), target_names=classes), flush=True)
    print("Ensemble classification report:\n",
          classification_report(y_test, ens_test_prob.argmax(axis=1), target_names=classes), flush=True)

    # Save artifacts
    os.makedirs(args.out_dir, exist_ok=True)
    full_alexnet = AlexNetMRIModel(num_classes=len(classes), pretrained_backbone=True)
    full_alexnet.head.load_state_dict(head.state_dict())
    full_alexnet.eval()

    pth_path = os.path.join(args.out_dir, "mri_alexnet_model.pth")
    torch.save(
        {
            "state_dict": full_alexnet.state_dict(),
            "classes": classes,
            "img_size": 224,
        },
        pth_path,
    )

    svc_path = os.path.join(args.out_dir, "mri_spatial_svc.joblib")
    joblib.dump({"model": svc_pipe, "classes": classes, "spatial_size": 48, "config": svc_cfg}, svc_path)

    metrics_path = os.path.join(args.out_dir, "mri_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": classes,
                "dataset_total": len(paths),
                "split_sizes": {"train": len(idx_train), "val": len(idx_val), "test": len(idx_test)},
                "spatial_svc_config": svc_cfg,
                "ensemble_alexnet_weight": best_alpha,
                "test_metrics": {
                    "SpatialPCA_SVC": svc_test_metrics,
                    "AlexNet2D_Transfer": alex_test_metrics,
                    "Ensemble": ens_test_metrics,
                },
                "alexnet_history": history,
            },
            f,
            indent=2,
        )
    print(f"Saved MRI models to {pth_path} and {svc_path}; metrics to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
