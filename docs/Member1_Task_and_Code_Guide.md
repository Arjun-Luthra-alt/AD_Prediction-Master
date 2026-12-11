# NeuroScan AI — Team Member 1 Complete Guide & Line-by-Line Code Explanation

**Role:** AI / Machine Learning & Deep Learning Lead  
**Files Covered:** `AlexNet2D.py`, `train_mri.py`, `train_clinical.py`, `predict.py`  
**Saved Model Outputs:** `models/mri_alexnet_model.pth`, `models/mri_spatial_svc.joblib`, `models/mri_metrics.json`, `models/clinical_ad_model.joblib`, `models/clinical_metrics.json`

---

## 1. Member 1 Task Overview (Easy Explanation)

In this B.Tech CSE Major Project (**NeuroScan AI**), the system predicts Alzheimer's Disease from **two different types of medical data**:

1. **Brain MRI Scan Images (`data/Alzheimer_MRI`)** — 6,400 grayscale `128×128` brain scan images divided into **4 dementia stages**:
   - `Non_Demented`: 3,200 images (Healthy)
   - `Very_Mild_Demented`: 2,240 images (Early cognitive decline)
   - `Mild_Demented`: 896 images (Early Alzheimer's)
   - `Moderate_Demented`: 64 images (Progressed stage — very small class!)
2. **Clinical Patient Records (`data/alzheimers_disease_data.csv`)** — 2,149 patients with 35 columns (demographics, lifestyle, vitals, cholesterol, memory/functional test scores) predicting binary `Diagnosis`:
   - `0` (No Alzheimer's): 1,389 patients
   - `1` (Alzheimer's Positive): 760 patients

**Your responsibility as Member 1:**
- Clean and split both datasets fairly without data leakage.
- Build and train the Deep Learning + Machine Learning models on CPU.
- Compare competing algorithms and tune hyperparameters on validation splits.
- Save the trained models and metrics JSON files into `models/`.
- Provide `predict.py` for CLI testing and reusable model classes (`AlexNetMRIModel`, `load_clinical_dataframe`) used by Member 2's Flask backend (`app.py`).

---

## 2. All Models Used — Explained Simply

### A. MRI 4-Class Ensemble (`train_mri.py` + `AlexNet2D.py`)

Because we only have 64 scans for `Moderate_Demented`, training a deep CNN from zero fails/overfits. So we combine **two complementary models**:

1. **`AlexNet2D_Transfer` (Deep Learning CNN — 96.88% Test Accuracy)**
   - **Technology:** PyTorch (`torch 2.15.0+cpu`) + ImageNet-pretrained `AlexNet` (`AlexNet2D.py`).
   - **How it works:** We take the convolutional feature extractor (`features`) of `AlexNet` already trained on 1.2M images. Each MRI scan is resized to `224×224`, expanded to 3 channels, and passed through `AlexNet.features` to get **9,216 numerical features** (`256 × 6 × 6`). Then we train a compact 3-layer PyTorch neural network (`AlexNetMRIHead`: `9216 → 512 → 256 → 4`) with `BatchNorm1d`, `ReLU`, `Dropout`, `AdamW`, `CosineAnnealingLR`, and softened inverse square-root class weights so the rare `Moderate_Demented` class is not ignored.

2. **`SpatialPCA_SVC` (Classical Machine Learning — 97.19% Test Accuracy)**
   - **Technology:** Scikit-learn `Pipeline` (`StandardScaler` → `PCA` → `SVC`).
   - **How it works:** Preprocessed brain MRI slices are spatially aligned (ventricles sit in the center; cortex sits around the rim). Resizing each image to `48×48` produces `2,304` brightness numbers telling us *where* tissue shrinkage or fluid expansion occurs. `StandardScaler` standardizes values, `PCA(n_components=300, whiten=True)` compresses `2,304` pixels down to the `300` strongest patterns, and an RBF-kernel Support Vector Classifier (`C=10.0`) draws curved boundaries between the 4 stages.

3. **Weighted Probability Ensemble (`alpha = 0.4` — 98.54% Final Test Accuracy)**
   - **How it works:** Instead of trusting one model alone, we blend both predictions:
     `Final_Prob = 0.4 × AlexNet_Prob + 0.6 × SpatialSVC_Prob`
   - **Verified Held-Out Test Metrics (960 unseen scans):**
     - **Ensemble Accuracy:** **98.54%** | **Balanced Accuracy:** **0.9601** | **Macro F1:** **0.9740** | **Weighted F1:** **0.9854**
     - Per-class F1: `Non_Demented` 0.9906, `Very_Mild_Demented` 0.9792, `Mild_Demented` 0.9851, `Moderate_Demented` 0.9412.

---

### B. Clinical Binary Classification Model (`train_clinical.py`)

We remove `PatientID` (just an ID) and `DoctorInCharge` (constant `'XXXConfid'` for all rows), leaving **32 medical features**. Using **5-fold Stratified Cross-Validation** on the 1,719 training rows, we compare 3 scikit-learn models:

1. **`LogisticRegression`** (with `StandardScaler`) — `83.83%` CV Accuracy, `0.9042` ROC-AUC. Draws a single straight linear formula; misses complex feature interactions.
2. **`RandomForestClassifier`** (`300` decision trees) — `93.89%` CV Accuracy, `0.9561` ROC-AUC. Trains 300 independent trees and takes a majority vote.
3. **`HistGradientBoostingClassifier`** (**Winner!** `max_iter=200`, `learning_rate=0.05`, `max_leaf_nodes=31`) — **`95.17%` CV Accuracy**, **`0.9570` CV ROC-AUC**. Builds trees **one after another**, where each new tree fixes mistakes of earlier trees while binning numbers into fast histograms.
   - **Verified Held-Out Test Metrics (430 unseen patients):** Accuracy **95.35%**, Precision **0.9459**, Recall **0.9211**, F1 **0.9333**, ROC-AUC **0.9541**, Confusion Matrix `[[270, 8], [12, 140]]`.
   - **Permutation Importance Top 5 Predictors:** `FunctionalAssessment` (0.1571), `ADL` (0.1345), `MMSE` (0.1265), `MemoryComplaints` (0.0838), `BehavioralProblems` (0.0675).

---

## 3. Line-by-Line Code Explanation: `AlexNet2D.py` (Lines 1–74)

- **Lines 1–3:** `import torch.nn as nn`, `import torch.utils.model_zoo as model_zoo`, `import math` — Imports PyTorch neural network layers (`nn`), weight downloader/loader (`model_zoo`), and `math` for weight initialization.
- **Line 6:** `__all__ = ['AlexNet', 'alexnet']` — Controls which symbols are exported if someone writes `from AlexNet2D import *`.
- **Lines 9–11:** `model_urls = {'alexnet': 'https://download.pytorch.org/models/alexnet-owt-4df8aa71.pth'}` — Dictionary holding the official PyTorch AlexNet pretrained weights URL (automatically resolved from local cache `~/.cache/torch/hub/checkpoints/` when offline).
- **Lines 14–17:** `class AlexNet(nn.Module):` and `__init__(self, num_classes=1000):` — Defines the AlexNet neural network class inheriting from PyTorch's `nn.Module`.
- **Lines 18–32 (`self.features = nn.Sequential(...)`):** Defines the 5 convolutional feature-extraction layers that read images:
  - **Line 19:** `Conv2d(3, 64, kernel_size=11, stride=4, padding=2)` — Takes 3-channel input (`224×224`) and applies 64 large `11×11` filters jumping 4 pixels at a time.
  - **Line 20:** `ReLU(inplace=True)` — Sets negative values to zero (adds non-linearity so the network learns curves/shapes).
  - **Line 21:** `MaxPool2d(kernel_size=3, stride=2)` — Shrinks feature map size by taking the strongest value in `3×3` windows.
  - **Lines 22–24:** 2nd conv layer (`64 → 192` channels, `5×5` kernel) + `ReLU` + `MaxPool2d`.
  - **Lines 25–28:** 3rd conv (`192 → 384`, `3×3`) + `ReLU`, and 4th conv (`384 → 256`, `3×3`) + `ReLU`.
  - **Lines 29–31:** 5th conv (`256 → 256`, `3×3`, at index `self.features[10]`) + `ReLU` + final `MaxPool2d`, producing a `(batch, 256, 6, 6)` tensor.
- **Lines 33–41 (`self.classifier = nn.Sequential(...)`):** Original ImageNet 3-layer fully connected classifier:
  - **Lines 34–36:** `Dropout()` + `Linear(256 * 6 * 6, 4096)` + `ReLU` (flattens `9,216` features into `4,096`).
  - **Lines 37–40:** `Dropout()` + `Linear(4096, 4096)` + `ReLU` + `Linear(4096, num_classes)`.
- **Lines 43–47 (`forward(self, x)`):** Defines how data flows through AlexNet: runs `self.features(x)`, reshapes (`view`) `(batch, 256, 6, 6)` into `(batch, 9216)`, and passes through `self.classifier(x)`.
- **Lines 50–57 (`def alexnet(pretrained=False, **kwargs):`):** Helper factory function that creates an `AlexNet` object.
- **Lines 58–65:** If `pretrained=True`:
  - **Line 59:** Loads the ImageNet weights into `model`.
  - **Lines 60–61:** Loops over all `model.features` parameters and freezes them (`p.requires_grad = False`) so pretrained edge/texture filters are preserved.
  - **Lines 64–65:** Unfreezes `model.features[10]` (the 5th conv layer) for optional fine-tuning.
- **Lines 67–72:** Appends a 2-class output layer (`fc_out: 1000 → 2`) + `LogSoftmax` with uniform initialization (`1/sqrt(1000)`) used by the original 3D-slice NIfTI script (`main_alexnet.py`). Note: in our updated 4-class `train_mri.py`, we extract `backbone.features` from `alexnet()` and attach our custom 4-class `AlexNetMRIHead`.
- **Line 74:** Returns the constructed `model`.

---

## 4. Line-by-Line Code Explanation: `train_mri.py` (Lines 1–369)

### Header, Imports & Neural Network Classes (Lines 1–73)
- **Lines 1–8:** Module docstring explaining the 3 components: `SpatialPCA_SVC`, `AlexNet2D_Transfer`, and probability blending.
- **Lines 10–15:** Standard library imports (`argparse`, `json`, `os`, `time`). Line 15 sets `LOKY_MAX_CPU_COUNT="4"` so scikit-learn/joblib skips CPU core probing warnings on Windows.
- **Lines 17–37:** Imports `joblib` (saving sklearn models), `numpy`, `torch`, `torch.nn`, `PIL.Image`, scikit-learn utilities (`PCA`, metrics, `train_test_split`, `Pipeline`, `StandardScaler`, `SVC`), PyTorch `DataLoader`/`TensorDataset`, `torchvision.transforms`, and `alexnet` (renamed `build_pretrained_alexnet`) from `AlexNet2D.py`.
- **Lines 40–58 (`class AlexNetMRIHead(nn.Module)`):** Custom 3-layer neural network classifier sitting on top of AlexNet's 9,216 `conv5` features:
  - **Lines 43–55:** Builds `self.net`: `Linear(9216 → 512)` → `BatchNorm1d(512)` (normalizes layer outputs) → `ReLU` → `Dropout(0.4)` (turns off 40% neurons randomly to fight overfitting) → `Linear(512 → 256)` → `BatchNorm1d(256)` → `ReLU` → `Dropout(0.3)` → `Linear(256 → 4)` (4 dementia class scores).
  - **Lines 57–58:** `forward(x)` runs input features `x` through `self.net`.
- **Lines 61–73 (`class AlexNetMRIModel(nn.Module)`):** Complete end-to-end image classifier saved into `.pth`:
  - **Lines 64–68:** Calls `build_pretrained_alexnet(pretrained=pretrained_backbone)`, keeps its `features` block (`self.features`), and attaches `AlexNetMRIHead(in_dim=256*6*6, num_classes=num_classes)`.
  - **Lines 70–73:** `forward(x)` passes an image tensor `(N, 3, 224, 224)` through `self.features(x)`, flattens `(N, 256, 6, 6)` into `(N, 9216)` with `feats.view(feats.size(0), -1)`, and passes it to `self.head(feats)`.

### Dataset Discovery & Feature Extraction (Lines 76–151)
- **Lines 76–94 (`def discover_dataset(data_dir)`):**
  - **Lines 78–83:** Finds all subfolders inside `data_dir` sorted alphabetically (`['Mild_Demented', 'Moderate_Demented', 'Non_Demented', 'Very_Mild_Demented']`); raises error if empty.
  - **Lines 85–94:** Loops through each class folder (`idx = 0, 1, 2, 3`), collects all valid image files (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`), and returns `(paths, labels_numpy_array, classes)`.
- **Lines 97–151 (`def extract_features(paths, cache_path=None, batch_size=64)`):**
  - **Lines 99–102:** Checks if `cache_path` (`data/mri_features_cache.npz`) already exists; if so, loads `spatial` and `conv5` arrays directly instead of recomputing.
  - **Lines 104–109:** Defines PyTorch image transform `tf`: resize to `(224, 224)`, convert 1-channel grayscale to 3 channels (`Grayscale(num_output_channels=3)`), convert to float tensor `[0, 1]`, and normalize with ImageNet mean/std.
  - **Lines 111–117:** Loads pretrained `AlexNet.features`, sets `.eval()` mode (disables dropout/batchnorm randomness), and initializes empty lists and timer.
  - **Lines 119–124:** Opens each image safely (`with Image.open`), converts to grayscale (`"L"`), resizes to `48×48` and divides by `255.0` for `batch_spatial`, and applies `tf` for `batch_tensors`.
  - **Lines 126–143:** Every 64 images (or at the final image), stacks tensors into a batch `bx`, runs `backbone(bx)` inside `with torch.no_grad():` (turns off gradient tracking for speed & low RAM), flattens to `(batch, 9216)`, casts to `float16` to cut storage size in half, and prints progress + ETA every 10 batches.
  - **Lines 145–151:** Vertically stacks all batches into `X_spatial` (`6400 × 2304`) and `X_conv5` (`6400 × 9216`), saves `.npz` cache if requested, and returns both arrays.

### Training Spatial SVC, AlexNet Head & Metrics (Lines 154–250)
- **Lines 154–174 (`def train_spatial_svc(X_tr, y_tr, X_va, y_va, seed)`):**
  - **Lines 156–164:** Loops over regularization `C` in `(3.0, 10.0, 20.0)` and `class_weight` in `(None, "balanced")`. Creates a `Pipeline` of `StandardScaler` (zero mean, unit variance) → `PCA(300, whiten=True)` (top 300 decorrelated components) → `SVC(kernel="rbf", probability=True)`. Fits on training set `X_tr, y_tr`.
  - **Lines 165–174:** Predicts on validation set `X_va`, computes `0.5 * accuracy + 0.5 * macro_f1`, prints each config, and returns the highest-scoring pipeline (`best_pipe`) and settings (`best_cfg`).
- **Lines 177–236 (`def train_alexnet_head(X_tr, y_tr, X_va, y_va, num_classes, epochs, seed)`):**
  - **Lines 179–184:** Fixes random seed (`torch.manual_seed(seed)`), counts samples per class (`np.bincount`), and computes softened inverse square-root class weights `(N / (K * counts)) ** 0.5` normalized to mean 1.0.
  - **Lines 186–190:** Converts NumPy arrays to PyTorch `float32` tensors and wraps training data in a shuffled `DataLoader(batch_size=128)`.
  - **Lines 192–195:** Creates `AlexNetMRIHead`, weighted `CrossEntropyLoss(weight=weight_tensor)`, `AdamW(lr=5e-4, weight_decay=1e-3)` optimizer, and `CosineAnnealingLR` learning-rate schedule.
  - **Lines 197–233:** Epoch loop (`1..50`):
    - **Lines 202–211:** `head.train()` enables Dropout/BatchNorm updates; loops over mini-batches, clears old gradients (`zero_grad()`), runs forward pass (`head(xb)`), computes loss, runs backpropagation (`loss.backward()`), updates weights (`optimizer.step()`), and steps scheduler.
    - **Lines 213–225:** `head.eval()` turns off Dropout; predicts on `X_va_t` without gradients; computes `val_acc` and `val_macro_f1`; clones `head.state_dict()` whenever `0.5 * val_acc + 0.5 * val_macro_f1` sets a new high.
    - **Lines 227–232:** Prints epoch progress every 10 epochs (plus epochs 1 and 50).
  - **Lines 234–236:** Restores `best_state` into `head`, sets `.eval()`, and returns `(head, history)`.
- **Lines 239–250 (`def compute_metrics(y_true, y_pred, classes)`):** Computes `accuracy`, `balanced_accuracy`, `macro_f1`, `weighted_f1`, `confusion_matrix`, and per-class `classification_report` dictionary.

### Main Orchestration Pipeline (Lines 253–369)
- **Lines 253–263:** Parses CLI arguments (`--data_dir`, `--out_dir`, `--cache_path`, `--epochs=50`, `--batch_size=64`, `--seed=42`) and configures up to 8 CPU threads.
- **Lines 265–270:** Calls `discover_dataset`, prints class counts, and calls `extract_features`.
- **Lines 272–279:** Two-step stratified split: first `30%` goes to `idx_temp`, leaving `70%` (`4,480`) in `idx_train`; then `idx_temp` splits `50/50` into `idx_val` (`960` = 15%) and `idx_test` (`960` = 15%).
- **Lines 281–297:** Trains `SpatialPCA_SVC`, gets validation & test probabilities, trains `AlexNet2D` head, and computes validation & test `softmax` probabilities.
- **Lines 299–309:** Searches `alpha` in `(0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0)` on validation probabilities to find optimal ensemble blend (`0.4`), then applies it to held-out test probabilities.
- **Lines 311–325:** Prints test comparison summary and full per-class classification reports.
- **Lines 327–365:** Creates `models/`, packages the full `AlexNetMRIModel(pretrained_backbone=True)` with the trained `head.state_dict()` into `mri_alexnet_model.pth`, dumps `mri_spatial_svc.joblib` (`spatial_size=48`), and writes `mri_metrics.json` (including `alexnet_history` for Member 3's Analytics curve).
- **Lines 368–369:** Entrypoint calling `main()`.

---

## 5. Line-by-Line Code Explanation: `train_clinical.py` (Lines 1–169)

- **Lines 1–28:** Imports `argparse`, `json`, `os`, `zipfile`, sets `LOKY_MAX_CPU_COUNT="4"`, and imports `joblib`, `numpy`, `pandas`, scikit-learn classifiers (`HistGradientBoostingClassifier`, `RandomForestClassifier`, `LogisticRegression`), metrics, `StratifiedKFold`, `cross_validate`, `train_test_split`, `permutation_importance`, `Pipeline`, and `StandardScaler`.
- **Line 30 (`DROP_COLUMNS`):** Lists columns excluded from input features: `["PatientID", "Diagnosis", "DoctorInCharge"]`.
- **Lines 33–42 (`def load_clinical_dataframe(data_path)`):**
  - **Lines 35–41:** If `data_path` ends with `.zip`, opens the archive, finds the first `.csv` entry, and loads it with `pd.read_csv`.
  - **Line 42:** Otherwise reads the `.csv` directly with `pd.read_csv`.
- **Lines 45–63 (`def build_candidates(seed)`):** Returns a dictionary of 3 models to benchmark:
  - **Lines 48–51 (`LogisticRegression`):** Wrapped in `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])` because linear models require scaled features to converge properly.
  - **Lines 52–56 (`RandomForest`):** `RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=4)`.
  - **Lines 57–62 (`HistGradientBoosting`):** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=seed)`.
- **Lines 66–75 (`def evaluate_binary_predictions(y_true, y_pred, y_prob)`):** Computes `accuracy`, `precision`, `recall`, `f1`, `roc_auc` (using predicted probabilities `y_prob`), and `confusion_matrix`.
- **Lines 78–86 (`def main()`):** Parses CLI arguments (`--data`, `--out_dir`, `--test_size=0.2`, `--seed=42`).
- **Lines 88–95:** Loads dataframe, keeps only the 32 non-dropped `feature_cols` as `X`, extracts integer `Diagnosis` as `y`, and performs an 80/20 stratified train/test split (`1,719` train, `430` test).
- **Lines 97–120:** Sets up 5-fold `StratifiedKFold`, runs `cross_validate(..., scoring=["accuracy", "f1", "roc_auc"])` for each candidate on `X_train, y_train`, prints CV averages, and tracks the model with highest `cv_roc_auc` (`HistGradientBoosting`).
- **Lines 122–126:** Fits the winning `best_model` on full `X_train`, predicts classes (`y_pred`) and AD probability (`y_prob = predict_proba[:, 1]`) on held-out `X_test`, and evaluates metrics.
- **Lines 128–135:** Runs `permutation_importance(..., n_repeats=10, scoring="roc_auc")` on `X_test, y_test`, sorts features descending by importance score, and extracts the Top 10 features.
- **Lines 137–144:** Prints final test metrics, confusion matrix, classification report, and Top 10 predictors.
- **Lines 146–165:** Saves `{"model": best_model, "features": feature_cols, "model_name": best_name}` to `models/clinical_ad_model.joblib` and full CV/test metrics + Top 10 features to `models/clinical_metrics.json`.
- **Lines 168–169:** Entrypoint calling `main()`.

---

## 6. Line-by-Line Code Explanation: `predict.py` (Lines 1–148)

- **Lines 1–17:** Imports standard libraries (`argparse`, `json`, `os`), ML libraries (`joblib`, `numpy`, `pandas`, `torch`, `PIL.Image`, `transforms`), plus `load_clinical_dataframe` from `train_clinical` and `AlexNetMRIModel` from `train_mri`.
- **Lines 20–75 (`def predict_mri(image_path, alexnet_ckpt, svc_path, metrics_path)`):**
  - **Lines 27–33:** Loads the saved PyTorch checkpoint (`torch.load(..., map_location="cpu", weights_only=False)`), extracts `classes` and `img_size` (`224`), creates `AlexNetMRIModel(..., pretrained_backbone=False)` (so zero internet/external cache is needed), loads saved weights, and switches to `.eval()` mode.
  - **Lines 35–40:** Creates the exact same `224×224` 3-channel ImageNet normalization transform used during training.
  - **Lines 42–57:** Opens the image as grayscale (`"L"`), builds `tensor_x` `(1, 3, 224, 224)`, and if `mri_spatial_svc.joblib` exists, resizes to `48×48`, flattens to `(1, 2304)`, normalizes `/ 255.0`, and gets `svc_prob`.
  - **Lines 59–60:** Runs `model(tensor_x)` inside `torch.no_grad()` and applies `torch.softmax` to turn raw logits into 4 probabilities summing to `1.0`.
  - **Lines 62–68:** Reads `ensemble_alexnet_weight` (`0.4`) from `mri_metrics.json`, computes `alpha * alex_prob + (1 - alpha) * svc_prob`, and picks the highest probability class index (`np.argmax`).
  - **Lines 70–75:** Returns a dictionary containing `image`, `predicted_class`, `confidence`, and `probabilities` for all 4 stages.
- **Lines 78–114 (`def predict_clinical(clinical_path, model_path)`):**
  - **Lines 83–85:** Loads `clinical_ad_model.joblib`, retrieving the trained `HistGradientBoosting` classifier and exact 32-column `features` list.
  - **Lines 87–92:** If input is `.json`, parses JSON (single object or list) into a DataFrame; otherwise uses `load_clinical_dataframe` for `.csv`/`.zip`.
  - **Lines 94–96:** Checks if any of the 32 required feature columns are missing; raises a clear `ValueError` if incomplete.
  - **Lines 98–99:** Computes AD probability `probs = clf.predict_proba(df[features])[:, 1]` and binary label `preds = (probs >= 0.5).astype(int)`.
  - **Lines 101–114:** Formats each patient's output dict (`row_index`, `predicted_diagnosis`, `predicted_label` `"AD"`/`"No AD"`, `ad_probability`, plus optional `PatientID` and `actual_diagnosis`) and returns the list.
- **Lines 117–144 (`def main()`):**
  - **Lines 118–126:** Sets up CLI flags (`--image`, `--clinical`, `--models_dir="models"`, `--limit=10`); shows usage error if neither `--image` nor `--clinical` is provided.
  - **Lines 128–136:** If `--image` is given, calls `predict_mri` and prints formatted JSON output.
  - **Lines 138–144:** If `--clinical` is given, calls `predict_clinical` and prints JSON for the first `--limit` rows.
- **Lines 147–148:** Entrypoint calling `main()`.

---

## 7. Quick Viva Answers & 30-Second Speech for Member 1

### 30-Second Spoken Pitch to Evaluators

> "Hello Sir/Ma'am, I am Team Member 1, responsible for the AI, Deep Learning, and Machine Learning pipeline of NeuroScan AI. Our project predicts Alzheimer's Disease from two medical modalities. First, on 6,400 preprocessed brain MRI scans across 4 dementia stages, I built an ensemble in `train_mri.py` combining ImageNet-pretrained `AlexNet` transfer learning (`AlexNet2D.py`) with a spatial `PCA + RBF SVM` pipeline, improving held-out test accuracy to **98.54%** and boosting rare `Moderate_Demented` F1 to **0.9412**. Second, on 2,149 clinical patient records, I removed non-predictive IDs and compared 3 models with 5-fold stratified cross-validation in `train_clinical.py`, selecting `HistGradientBoostingClassifier` at **95.35%** test accuracy and **0.9541** ROC-AUC. Finally, I exported the saved weights and `predict.py` inference functions that Member 2 loads inside the Flask backend."

### Quick Viva Q&A

- **Q: Why does `predict.py` set `pretrained_backbone=False` when loading `mri_alexnet_model.pth`?**
  *Because `mri_alexnet_model.pth` already stores the entire `state_dict` (both `features` and `head` weights). Passing `False` prevents PyTorch from trying to download ImageNet weights from the internet during inference.*
- **Q: Why save `conv5` features in `float16` inside `mri_features_cache.npz`?**
  *6,400 × 9,216 floats in `float32` takes ~236 MB, while `float16` cuts the cache file size roughly in half (~169 MB compressed `.npz`) with negligible precision loss.*
- **Q: Why use `CrossEntropyLoss(weight=...)` with `** 0.5` instead of `** 1.0`?**
  *`Non_Demented` has 3,200 scans and `Moderate_Demented` has only 64 (a 50:1 ratio). A 50× loss weight causes too many false alarms for `Moderate_Demented`. Taking the square root (`** 0.5` ≈ 7× boost) improves minority recall while keeping `98.54%` overall accuracy.*
- **Q: How does Member 1's work connect to Member 2 and Member 3?**
  *Member 1 trains and exports `.pth`, `.joblib`, and `.json` files in `models/`. Member 2 loads `AlexNetMRIModel` (`train_mri.py`) and `load_clinical_dataframe` (`train_clinical.py`) inside `app.py` to serve live web predictions and gradient saliency maps, which Member 3 renders in gauges, charts, and tables.*
