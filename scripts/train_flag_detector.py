"""Train and evaluate the lightweight Flag-vs-Non-Flag binary validation classifier.

Uses MobileNetV2 (alpha=0.35) trained on:
- Positive class (1): Diverse national flag images from dataset/train (plus val/test splits).
- Negative class (0): Real-world non-flag photos + synthetic non-flag images from dataset/non_flag/.

Strictly keeps train/validation/test splits separate so threshold calibration and
test metrics reflect unseen generalization.
"""

from __future__ import annotations

import argparse
import gc
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FLAG_DETECTOR_PATH,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    INPUT_SHAPE,
    NON_FLAG_DATASET_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)
from src.dataset_utils import list_class_images, save_json
from src.preprocessing import ImageValidationError, resize_with_aspect_ratio, validate_and_load_image


def _load_tensors_uint8(paths: List[Path]) -> np.ndarray:
    """Preprocess image paths into compact uint8 [0, 255] array to conserve RAM."""
    valid_arrs: List[np.ndarray] = []
    for p in paths:
        try:
            rgb = validate_and_load_image(p)
            try:
                resized = resize_with_aspect_ratio(rgb, target_size=IMAGE_SIZE)
                try:
                    valid_arrs.append(np.asarray(resized, dtype=np.uint8))
                finally:
                    if resized is not rgb:
                        resized.close()
            finally:
                rgb.close()
        except ImageValidationError:
            continue
    if not valid_arrs:
        return np.empty((0, IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS), dtype=np.uint8)
    return np.stack(valid_arrs, axis=0)


def _make_dataset(x_u8: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((x_u8, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(y), seed=RANDOM_SEED)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda xb, yb: (tf.cast(xb, tf.float32) / 127.5 - 1.0, yb), num_parallel_calls=2)
    return ds.prefetch(1)


def collect_flag_and_non_flag_splits(
    seed: int = RANDOM_SEED,
    max_train_flags: int = 585,
) -> Dict[str, Tuple[List[Path], List[int]]]:
    """Gather balanced train/validation/test file lists for flag (1) vs non-flag (0)."""
    rng = random.Random(seed)

    # Flags: sample up to 3 per class from train (585 max), all from val and test
    train_by_cls = list_class_images(TRAIN_DIR)
    train_flags: List[Path] = []
    for folder in sorted(train_by_cls.keys()):
        files = list(train_by_cls[folder])
        rng.shuffle(files)
        train_flags.extend(files[:3])
    rng.shuffle(train_flags)
    train_flags = train_flags[:max_train_flags]

    val_flags = [p for paths in list_class_images(VAL_DIR).values() for p in paths]
    test_flags = [p for paths in list_class_images(TEST_DIR).values() for p in paths]

    # Non-flags: split real and synthetic cleanly 70/15/15
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    real_nf = sorted(
        p for p in (NON_FLAG_DATASET_DIR / "real").glob("*")
        if p.is_file() and p.suffix.lower() in valid_exts
    )
    synth_nf = sorted(
        p for p in (NON_FLAG_DATASET_DIR / "synthetic").glob("*")
        if p.is_file() and p.suffix.lower() in valid_exts
    )
    rng.shuffle(real_nf)
    rng.shuffle(synth_nf)

    def _split_list(items: List[Path]) -> Tuple[List[Path], List[Path], List[Path]]:
        n = len(items)
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        return items[n_test + n_val :], items[n_test : n_test + n_val], items[:n_test]

    r_tr, r_va, r_te = _split_list(real_nf)
    s_tr, s_va, s_te = _split_list(synth_nf)

    train_nf = r_tr + s_tr
    val_nf = r_va + s_va
    test_nf = r_te + s_te

    def _combine(pos: List[Path], neg: List[Path]) -> Tuple[List[Path], List[int]]:
        paths = pos + neg
        labels = [1] * len(pos) + [0] * len(neg)
        paired = list(zip(paths, labels))
        rng.shuffle(paired)
        return [p for p, _ in paired], [l for _, l in paired]

    return {
        "train": _combine(train_flags, train_nf),
        "validation": _combine(val_flags, val_nf),
        "test": _combine(test_flags, test_nf),
    }


def build_flag_detector_model() -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build compact MobileNetV2 (alpha=0.35) binary Flag-vs-Non-Flag classifier."""
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="detector_input")
    base = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE,
        alpha=0.35,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="det_gap")(x)
    x = tf.keras.layers.Dropout(0.30, name="det_drop1")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="det_dense")(x)
    x = tf.keras.layers.Dropout(0.20, name="det_drop2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", dtype="float32", name="flag_prob")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="GlobalFlagAI_FlagDetector")
    return model, base


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Flag-vs-Non-Flag detector.")
    parser.add_argument("--epochs-stage1", type=int, default=10)
    parser.add_argument("--epochs-stage2", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FLAG_DETECTOR_PATH.parent.mkdir(parents=True, exist_ok=True)

    splits = collect_flag_and_non_flag_splits(seed=args.seed)
    x_tr_u8 = _load_tensors_uint8(splits["train"][0])
    y_tr = np.array(splits["train"][1], dtype=np.float32)
    x_va_u8 = _load_tensors_uint8(splits["validation"][0])
    y_va = np.array(splits["validation"][1], dtype=np.float32)
    x_te_u8 = _load_tensors_uint8(splits["test"][0])
    y_te = np.array(splits["test"][1], dtype=np.float32)

    print(
        f"Flag Detector Splits -> train={len(y_tr)} (pos={int(y_tr.sum())}, neg={int((1-y_tr).sum())}), "
        f"val={len(y_va)}, test={len(y_te)}",
        flush=True,
    )

    train_ds = _make_dataset(x_tr_u8, y_tr, args.batch_size, shuffle=True)
    val_ds = _make_dataset(x_va_u8, y_va, args.batch_size, shuffle=False)
    test_ds = _make_dataset(x_te_u8, y_te, args.batch_size, shuffle=False)

    n_pos = max(1.0, float(y_tr.sum()))
    n_neg = max(1.0, float((1.0 - y_tr).sum()))
    total = n_pos + n_neg
    class_weight = {0: total / (2.0 * n_neg), 1: total / (2.0 * n_pos)}

    model, base = build_flag_detector_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")],
    )
    callbacks_1 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_stage1,
        class_weight=class_weight,
        callbacks=callbacks_1,
        verbose=2,
    )

    # Fine-tune top 20 layers gently
    base.trainable = True
    cutoff = max(0, len(base.layers) - 20)
    for idx, layer in enumerate(base.layers):
        if idx < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"), tf.keras.metrics.AUC(name="auc")],
    )
    callbacks_2 = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_stage2,
        class_weight=class_weight,
        callbacks=callbacks_2,
        verbose=2,
    )

    # Calibrate threshold on validation set
    val_probs = model.predict(val_ds, verbose=0).ravel()
    best_thr = 0.50
    best_f1 = -1.0
    for thr in np.linspace(0.35, 0.70, 8):
        preds = (val_probs >= thr).astype(int)
        score = float(f1_score(y_va.astype(int), preds))
        if score > best_f1:
            best_f1 = score
            best_thr = float(round(float(thr), 2))

    # Evaluate on unseen test set
    test_probs = model.predict(test_ds, verbose=0).ravel()
    test_preds = (test_probs >= best_thr).astype(int)
    y_te_int = y_te.astype(int)

    acc = float(accuracy_score(y_te_int, test_preds))
    prec = float(precision_score(y_te_int, test_preds, zero_division=0))
    rec = float(recall_score(y_te_int, test_preds, zero_division=0))
    f1 = float(f1_score(y_te_int, test_preds, zero_division=0))
    non_flag_mask = y_te_int == 0
    non_flag_rejection = float(np.mean(test_preds[non_flag_mask] == 0)) if np.any(non_flag_mask) else 0.0

    model.save(FLAG_DETECTOR_PATH)
    size_mb = round(FLAG_DETECTOR_PATH.stat().st_size / (1024 * 1024), 2)

    report = {
        "model_path": str(FLAG_DETECTOR_PATH),
        "model_size_mb": size_mb,
        "calibrated_threshold": best_thr,
        "train_samples": len(y_tr),
        "val_samples": len(y_va),
        "test_samples": len(y_te),
        "test_metrics": {
            "accuracy": round(acc, 4),
            "precision_flag": round(prec, 4),
            "recall_flag": round(rec, 4),
            "f1_score": round(f1, 4),
            "non_flag_rejection_rate": round(non_flag_rejection, 4),
        },
    }
    save_json(REPORTS_DIR / "flag_detector_report.json", report)
    print(
        f"\nSaved flag detector to {FLAG_DETECTOR_PATH} ({size_mb} MB) | "
        f"thr={best_thr} | test_acc={acc:.4f} | flag_recall={rec:.4f} | non_flag_rej={non_flag_rejection:.4f}",
        flush=True,
    )

    del model, base, x_tr_u8, x_va_u8, x_te_u8, train_ds, val_ds, test_ds
    gc.collect()


if __name__ == "__main__":
    main()
