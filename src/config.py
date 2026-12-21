"""Central configuration for GlobalFlag AI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "model"
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATASET_DIR = DATASET_DIR / "raw"
CURATED_DATASET_DIR = DATASET_DIR / "curated"
NON_FLAG_DATASET_DIR = DATASET_DIR / "non_flag"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = BASE_DIR / "globalflag.db"

MODEL_PATH = MODEL_DIR / "flag_model.keras"
FLAG_DETECTOR_PATH = MODEL_DIR / "flag_detector.keras"
TFLITE_MODEL_PATH = MODEL_DIR / "flag_model.tflite"
TFLITE_QUANT_MODEL_PATH = MODEL_DIR / "flag_model_quant.tflite"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
DATASET_MANIFEST_PATH = DATASET_DIR / "dataset_manifest.json"
CURATED_MANIFEST_PATH = DATASET_DIR / "curated_manifest.json"
VALIDATION_REPORT_PATH = REPORTS_DIR / "dataset_validation_report.json"
QUALITY_REPORT_PATH = REPORTS_DIR / "dataset_quality_report.json"

IMAGE_SIZE = (224, 224)
IMAGE_CHANNELS = 3
INPUT_SHAPE = (*IMAGE_SIZE, IMAGE_CHANNELS)

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Image upload & validation settings
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB
MIN_IMAGE_DIMENSION = 16
MIN_FLAG_CLARITY_DIMENSION = 48

# Perceptual hash threshold (Hamming distance <= threshold indicates near-duplicate)
PHASH_NEAR_DUPLICATE_THRESHOLD = 4

# Inference uncertainty / rejection thresholds (calibrated on validation data)
UNIDENTIFIABLE_CONFIDENCE_THRESHOLD = 0.34
UNCERTAIN_CONFIDENCE_THRESHOLD = 0.46
MARGIN_UNCERTAINTY_THRESHOLD = 0.11
SIMILAR_PAIR_MARGIN_THRESHOLD = 0.12
TOP_K_PREDICTIONS = 3
MODEL_VERSION = "4.1.0"
CLASS_MAPPING_VERSION = "4.1.0"
DATASET_VERSION = "4.1.0-240regions-cleaned"
