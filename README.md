# GlobalFlag AI

**Intelligent National Flag Recognition Using Deep Learning (MobileNetV2 Transfer Learning)**

GlobalFlag AI is an end-to-end computer-vision web application that identifies the country represented by an uploaded national flag image across **195 internationally recognized sovereign states** (193 United Nations Member States + 2 UN General Assembly Permanent Observer States: Holy See / Vatican City and State of Palestine).

---

## 1. Project Overview

Recognizing national flags from arbitrary uploads poses unique challenges compared to generic object recognition:
- Many national flags share near-identical layouts or palettes (e.g., Chad vs. Romania, Indonesia vs. Monaco vs. Poland, Ireland vs. Côte d'Ivoire, Netherlands vs. Luxembourg, Australia vs. New Zealand).
- Real-world photographs introduce folds, shadows, perspective tilt, sky/building backgrounds, and varying resolutions.
- Horizontal/vertical flips or aggressive hue shifts cannot be used during augmentation because they change the actual flag identity (e.g., mirroring Ireland yields Côte d'Ivoire; inverting Indonesia yields Poland).

GlobalFlag AI addresses these challenges with an aspect-ratio-preserving preprocessing pipeline, a leak-free perceptual-hash-clustered dataset split, two-stage MobileNetV2 transfer learning, uncertainty and similar-flag warnings, and a lightweight Flask web application.

---

## 2. Project Objectives

1. Accept uploaded national flag images (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`) in memory without storing user uploads.
2. Validate and preprocess images consistently to `(224, 224, 3)` RGB tensors while preserving flag aspect ratios and proportions.
3. Predict the country using a trained MobileNetV2 transfer-learning classifier.
4. Display predicted country name, confidence percentage, and top-3 candidate matches.
5. Detect visually similar flag pairs and warn users when predictions are uncertain.
6. Reject invalid files and low-confidence / out-of-distribution inputs with `"Unable to identify this flag reliably."`

---

## 3. Features

- **195-Country Coverage:** Strictly aligned with the 193 UN Member States + 2 UN Observer States (`va`, `ps`), documented in [src/countries.py](src/countries.py).
- **Automated Dataset Pipeline:** Downloads official illustrations + real-world flag photos with license tracking, SHA-256 exact deduplication, and perceptual-hash (`pHash`) near-duplicate clustering.
- **Leak-Free 70/15/15 Split:** Splits at the near-duplicate cluster level before applying training-only label-preserving augmentations.
- **Two-Stage MobileNetV2 Transfer Learning:** Trains the classification head first, then selectively fine-tunes the upper layers with `BatchNormalization` frozen and label smoothing (`0.05`).
- **Similar-Flag & Uncertainty Handling:** Flags ambiguous predictions (`< 60%` confidence, `< 15%` top-2 margin, or known visually similar flag pairs) and rejects unreliable inputs (`< 35%` confidence or high normalized entropy).
- **Inference Optimization:** Loads the model once at Flask startup, warms up a `@tf.function` graph, processes uploads purely in memory, and supports TFLite / dynamic-range quantized TFLite benchmarking.
- **Persistent Prediction History (`globalflag.db`):** Automatically records successful predictions in SQLite (`prediction_history` table) with search, confidence/date filtering, total count, top predicted countries, local-timezone rendering, single-record deletion, and confirmed clear history—ready for future multi-user `user_id` scoping.
- **Responsive Web UI:** Drag-and-drop upload, live preview, asynchronous prediction without page reload, loading state, top-3 confidence bars, prediction history table, and mobile/tablet/desktop support.

---

## 4. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11.9 |
| Deep Learning | TensorFlow 2.17.1, Keras 3.6.0 |
| Model Backbone | MobileNetV2 (ImageNet pretrained) |
| Image Processing | Pillow 11.3.0, OpenCV (`opencv-python-headless`) 4.11.0 |
| Numerical & Metrics | NumPy 1.26.4, scikit-learn 1.6.1, ImageHash 4.3.2 |
| Backend | Flask 3.1.3 |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Testing | pytest 8.4.2 |

---

## 5. System Architecture

```text
GlobalFlagAI/
├── app.py                      # Flask backend & startup model loader
├── globalflag.db               # SQLite database (auto-created on startup)
├── requirements.txt            # Pinned compatible dependencies
├── README.md                   # Project documentation
├── model/
│   ├── flag_model.keras        # Production Keras model (25.80 MB)
│   ├── flag_model_backup.keras # Backup copy of best trained model
│   ├── flag_model.tflite       # Float32 TFLite export (9.90 MB)
│   ├── flag_model_quant.tflite # Quantized TFLite export (2.76 MB)
│   ├── class_names.json        # Ordered 195-class index mapping
│   └── model_metadata.json     # Version, preprocessing, thresholds, metrics
├── dataset/                    # Not required at runtime
│   ├── dataset_manifest.json   # Source URLs & per-image licenses
│   ├── raw/                    # Validated original images per country
│   ├── train/                  # 70% split + training-only augmentations
│   ├── validation/             # 15% untouched original images
│   └── test/                   # 15% untouched original images
├── reports/                    # Validation, split, evaluation & benchmark JSON/CSV
├── scripts/
│   ├── download_dataset.py     # Automated FlagCDN + Wikimedia Commons collector
│   ├── validate_dataset.py     # Integrity, duplicate, and coverage audit
│   ├── prepare_dataset.py      # Cluster-level 70/15/15 split & train balancing
│   ├── train_model.py          # Two-stage MobileNetV2 training pipeline
│   ├── evaluate_model.py       # Test evaluation, calibration, similar-flag & stress tests
│   └── benchmark_model.py      # TFLite export & latency/size/accuracy benchmark
├── src/
│   ├── config.py               # Central paths, dimensions, thresholds
│   ├── countries.py            # 195-country registry, special cases, similar pairs
│   ├── dataset_utils.py        # SHA-256, pHash, and JSON helpers
│   ├── preprocessing.py        # In-memory validation, aspect-preserving resize, normalization
│   ├── prediction.py           # Singleton FlagPredictor & uncertainty interpreter
│   └── database.py             # SQLite PredictionHistoryDB repository (parameterized SQL)
├── templates/
│   └── index.html              # Responsive web UI
├── static/
│   ├── css/style.css
│   └── js/script.js
└── tests/
    ├── test_database.py
    ├── test_preprocessing.py
    └── test_prediction.py
```

---

## 6. Dataset Sources, Country Scope, and Licensing

### Sources & Licenses
- **FlagCDN / Flagpedia** (`https://flagcdn.com`): 195 Public Domain official national flag PNGs (`w640`).
- **Wikimedia Commons API** (`https://commons.wikimedia.org/w/api.php`): 1,700 real-world photographs and flag variations collected with per-file permissive license filtering (`CC BY-SA 4.0`, `Public domain`, `CC0`, `CC BY-SA 3.0`, `CC BY 4.0`, `CC BY 2.0`, `CC BY-SA 2.0`, etc.).
- Per-image source URLs, titles, SHA-256 hashes, perceptual hashes, and licenses are recorded in `dataset/dataset_manifest.json`.

### Country Scope & Special Cases
- **Included (195 classes):** All 193 UN Member States + 2 UN Observer States (`va` Holy See / Vatican City, `ps` State of Palestine).
- **Excluded disputed/partially recognized territories:** Territories without UN member/observer status (e.g., Taiwan, Kosovo, Western Sahara, Northern Cyprus) are excluded from the 195-country baseline to keep the label set strictly aligned with UN-recognized sovereign states.
- **Non-rectangular flags:** Nepal (`np`, double-pennant) and square flags (`ch` Switzerland, `va` Holy See) are preserved via neutral mid-gray `(128, 128, 128)` letterboxing rather than aspect-distorting stretches.
- **Dataset counts:** 1,895 valid raw images across 195 countries (`min=4`, `mean=9.72`, `max=14`; 0 corrupted files, 0 within-class duplicates). Split totals: **1,950 train** (1,215 original + 735 label-preserving augmented), **340 validation** (original only), **340 test** (original only).

---

## 7. Dataset Preparation Instructions (Windows PowerShell)

```powershell
cd "D:\Flag detection\GlobalFlagAI"
.\.venv\Scripts\Activate.ps1

# 1. Collect raw flag images across all 195 countries
python scripts\download_dataset.py --target-per-country 10 --similar-target 14 --workers 3

# 2. Validate integrity, duplicates, and class coverage
python scripts\validate_dataset.py --min-recommended 6

# 3. Perform leak-free 70/15/15 cluster-level split and balance training split
python scripts\prepare_dataset.py --train-balance-target 10 --seed 42
```

---

## 8. Model Architecture Explanation

- **Input:** `(224, 224, 3)` RGB tensor, letterbox-resized with mid-gray `(128, 128, 128)` padding and scaled to `[-1.0, 1.0]`.
- **Backbone:** `MobileNetV2` (`alpha=1.0`, `include_top=False`, `weights="imagenet"`).
- **Classification Head:** `GlobalAveragePooling2D` → `Dropout(0.30)` → `Dense(256, relu)` → `BatchNormalization` → `Dropout(0.24)` → `Dense(195, softmax)`.
- **Loss & Optimizer:** `CategoricalCrossentropy(label_smoothing=0.05)` with `Adam`.
- **Flag-Safe Augmentation:** Applied only during training on `[0, 255]` images before scaling: mild rotation (`±10.8°`), translation (`±4%`), zoom (`±6%`), and contrast (`±10%`). Horizontal/vertical flips and hue jitter are intentionally omitted.

---

## 9. Training Instructions (Windows PowerShell)

```powershell
cd "D:\Flag detection\GlobalFlagAI"
.\.venv\Scripts\python.exe scripts\train_model.py --epochs-stage1 10 --epochs-stage2 8 --batch-size 24
```

To resume Stage 2 fine-tuning from a saved Stage 1 checkpoint:

```powershell
.\.venv\Scripts\python.exe scripts\train_model.py --resume-stage2 --epochs-stage2 8 --batch-size 24
```

*CPU Note:* On systems without a CUDA GPU (such as the development machine's 2-core AMD PRO A4-4350B CPU with ~3.84 GB RAM), `train_model.py` preloads compact `uint8` buffers (~327 MB total) and runs CPU-compatible training (~2.5–4.5 min/epoch; ~78 minutes total for 10 + 8 epochs).

---

## 10. Evaluation Instructions & Observed Results

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_model.py --backend keras
```

Measured on the untouched **340-image test split** across **195 classes** (see `reports/evaluation_report.json` and `reports/similar_flags_report.json`):
- **Overall Top-1 Accuracy:** `39.12%`
- **Top-3 Accuracy:** `47.35%`
- **Macro F1 / Weighted F1:** `0.3639` / `0.3571`
- **Expected Calibration Error (ECE):** `0.0949` (empirical accuracy reaches `93.75%` in the `[0.9, 1.0]` confidence bin and `82.61%` in `[0.8, 0.9]`, dropping below `20%` below `0.50`)
- **Controlled Graphics vs. Real-World Scenes:** `55.2%` on official `flagcdn` graphics (`16/29`), `51.1%` on `png_svg` variants (`48/94`), and `31.8%` on real-world `jpg` photographs (`69/217`)
- **Similar-Flag Pair Evaluation (16 pairs, 58 samples):** `27.59%` accuracy with `7` mutual confusions
- **Out-of-Distribution Checks:** `random_noise`, `solid_gray`, and `gradient` images are all rejected as `"Unable to identify this flag reliably."`

---

## 11. Application Installation (Windows PowerShell)

```powershell
cd "D:\Flag detection\GlobalFlagAI"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Important:** The deployed application requires only `app.py`, `src/`, `templates/`, `static/`, and `model/` (`flag_model.keras`, `class_names.json`, `model_metadata.json`). The `dataset/` directory is **not** required at runtime.

---

## 12. Application Execution & Testing

Start the Flask web application:

```powershell
cd "D:\Flag detection\GlobalFlagAI"
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in your browser.

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

---

## 13. API Endpoint Documentation

### `GET /`
Serves the GlobalFlag AI web interface.

### `GET /health`
Returns model readiness metadata:
```json
{
  "status": "ok",
  "model_loaded": true,
  "num_classes": 195,
  "model_version": "1.0.0"
}
```

### `POST /predict`
Accepts `multipart/form-data` with field `file` (or `image`).
- **200 OK (Confident / Uncertain):**
```json
{
  "status": "uncertain",
  "identified": true,
  "predicted_country": "Chad",
  "country_code": "td",
  "confidence": 0.52,
  "confidence_percent": 52.0,
  "message": "Predicted Chad (with uncertainty warning)",
  "uncertainty_warning": "Prediction confidence is moderate/low; please review the top candidate countries. Close match between Chad and Romania. Chad and Romania have visually similar national flags and may be difficult to distinguish depending on lighting, cropping, or resolution.",
  "similar_flag_caution": true,
  "top_predictions": [
    {"country": "Chad", "code": "td", "folder": "td_chad", "confidence": 0.52, "confidence_percent": 52.0},
    {"country": "Romania", "code": "ro", "folder": "ro_romania", "confidence": 0.42, "confidence_percent": 42.0},
    {"country": "Andorra", "code": "ad", "folder": "ad_andorra", "confidence": 0.03, "confidence_percent": 3.0}
  ],
  "normalized_entropy": 0.2814,
  "inference_time_ms": 144.65,
  "model_version": "1.0.0"
}
```
- **200 OK (Unidentifiable):** Returns `"identified": false` and `"message": "Unable to identify this flag reliably."`
- **400 / 413 / 415 / 503:** Clean JSON `{"error": "..."}` without exposing internal stack traces or filesystem paths.

### `GET /history`
Returns filtered prediction history records (`records`, `filtered_count`, `total_count`) and summary analytics (`summary.total_predictions`, `summary.top_countries`).
Query parameters: `q` (country/filename substring), `country`, `min_confidence`, `max_confidence`, `date_from` (`YYYY-MM-DD`), `date_to` (`YYYY-MM-DD`), `limit`, `offset`.

### `DELETE /history/<id>`
Deletes an individual prediction record by ID (`200 OK` or `404 Not Found`).

### `DELETE /history`
Clears all prediction history records for the active user scope (`200 OK` with `deleted_count`).

---

## 14. Model Optimization Details

Benchmark results from `python scripts\benchmark_model.py --latency-runs 40`:

| Artifact | Size | Avg Inference Latency | P95 Latency | Test Accuracy |
|---|---:|---:|---:|---:|
| `flag_model.keras` (Primary) | 25.80 MB | 144.65 ms | 208.78 ms | 39.12% |
| `flag_model.tflite` (Float32) | 9.90 MB | 356.68 ms | 783.85 ms | 39.12% |
| `flag_model_quant.tflite` (Dynamic-Range Quantized) | 2.76 MB | 234.36 ms | 432.68 ms | 39.12% |

`flag_model.keras` with a startup-warmed `@tf.function` call delivers the lowest CPU latency (144.65 ms) via TensorFlow oneDNN/AVX2 kernels, while `flag_model_quant.tflite` reduces model file size by **89.3%** with zero observed accuracy drop.

---

## 15. Known Limitations

1. **Small original sample count per class:** With 4–14 raw images per country across 195 classes (`~6.2` original training images/class), complex real-world outdoor scenes (`31.8%` accuracy) remain substantially harder than clean flag graphics (`55.2%`).
2. **CPU training constraint:** Training ran on a 2-core CPU (~3.84 GB RAM), limiting deeper architecture search and larger batch/epoch budgets.
3. **Visually indistinguishable flags:** Identical or near-identical designs (e.g., Chad vs. Romania, Indonesia vs. Monaco) cannot be reliably separated by color alone when lighting or camera white-balance varies.
4. **No object localization/detection:** GlobalFlag AI performs whole-image classification; flags occupying a tiny region of a busy photograph may not be recognized reliably without manual cropping.
