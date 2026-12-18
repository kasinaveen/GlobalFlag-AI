"""Phase E: Full 195-class training for GlobalFlag AI v3 (flag_model_v3.keras).

Saves strictly to model/flag_model_v3.keras and model/model_metadata_v3.json
without overwriting the existing production model/flag_model.keras (v2.0.0).
Uses memmap storage and float16 cached Stage-1 features to stay within 3.84 GB RAM.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASE_DIR,
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    MODEL_DIR,
    REPORTS_DIR,
    TRAIN_DIR,
    VAL_DIR,
)
from src.dataset_utils import load_json, save_json
from src.preprocessing import preprocess_image_for_inference

V3_MODEL_PATH = MODEL_DIR / "flag_model_v3.keras"
V3_METADATA_PATH = MODEL_DIR / "model_metadata_v3.json"
V3_CKPT_DIR = MODEL_DIR / "v3_checkpoints"
V3_CACHE_DIR = BASE_DIR / "backups" / "v3_memmap_cache"
V3_TRAIN_REPORT_PATH = REPORTS_DIR / "phase_e_v3_training_report.json"

PRIORITY_SIMILAR_CODES: Set[str] = {
    "us", "lr", "au", "nz", "id", "mc", "td", "ro",
    "ie", "ci", "nl", "lu", "ru", "sk", "si", "ml", "gn",
}


def _enumerate_split(
    split_dir: Path,
    class_entries: List[Dict[str, Any]],
) -> Tuple[List[Path], np.ndarray, np.ndarray]:
    """Enumerate files in exact class_names.json index order and compute priority sample weights."""
    paths: List[Path] = []
    labels: List[int] = []
    is_real_jpg: List[bool] = []
    orig_real_counts: Dict[int, int] = {}

    for entry in class_entries:
        idx = int(entry["index"])
        folder = entry["folder"]
        cdir = split_dir / folder
        c_jpg = 0
        if cdir.exists():
            for p in sorted(cdir.iterdir()):
                if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                real_flag = (not p.name.startswith("aug_")) and (p.suffix.lower() in {".jpg", ".jpeg"})
                if real_flag:
                    c_jpg += 1
                paths.append(p)
                labels.append(idx)
                is_real_jpg.append(real_flag)
        orig_real_counts[idx] = c_jpg

    weights = np.ones((len(paths),), dtype=np.float32)
    for i, idx in enumerate(labels):
        code = class_entries[idx]["code"].lower()
        w = 1.0
        if is_real_jpg[i]:
            w *= 1.25  # Emphasize real-world photos over synthetic outdoor augmentations
        if code in PRIORITY_SIMILAR_CODES:
            w *= 1.30  # Emphasize visually similar flag pairs
        elif orig_real_counts.get(idx, 0) <= 2:
            w *= 1.20  # Emphasize weak low-photo-count classes
        weights[i] = w
    # Normalize mean weight to 1.0 so LR scale stays consistent
    weights /= max(float(np.mean(weights)), 1e-6)
    return paths, np.array(labels, dtype=np.int32), weights


def _build_image_memmap(
    paths: List[Path],
    mmap_path: Path,
    image_size: Tuple[int, int],
) -> np.memmap:
    shape = (len(paths), image_size[0], image_size[1], 3)
    mm = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=shape)
    for i, p in enumerate(paths):
        batch = preprocess_image_for_inference(p, target_size=image_size)
        mm[i] = batch[0].astype(np.float16)
        if (i + 1) % 500 == 0 or (i + 1) == len(paths):
            mm.flush()
            print(f"  Preprocessed {i + 1}/{len(paths)} -> {mmap_path.name}", flush=True)
    return mm


def _load_image_array(paths: List[Path], image_size: Tuple[int, int]) -> np.ndarray:
    arr = np.zeros((len(paths), image_size[0], image_size[1], 3), dtype=np.float32)
    for i, p in enumerate(paths):
        arr[i] = preprocess_image_for_inference(p, target_size=image_size)[0]
    return arr


def _create_efficientnet_backbone(img_size: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Input [-1, 1] -> internal Rescaling to [0, 255] -> EfficientNetB0 feature map (7, 7, 1280)."""
    inp = tf.keras.Input(shape=(img_size, img_size, 3), name="flag_image")
    x = tf.keras.layers.Rescaling(scale=127.5, offset=127.5, name="to_uint8_scale")(inp)
    backbone = tf.keras.applications.EfficientNetB0(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    feat = backbone(x)
    return tf.keras.Model(inputs=inp, outputs=feat, name="efficientnet_b0_feat"), backbone


def _build_spatial_head(feat_shape: Tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    f_inp = tf.keras.Input(shape=feat_shape, name="backbone_features")
    proj = tf.keras.layers.Conv2D(256, 1, padding="same", activation="relu")(f_inp)
    proj = tf.keras.layers.LayerNormalization(epsilon=1e-5)(proj)

    gap = tf.keras.layers.GlobalAveragePooling2D()(proj)
    gmp = tf.keras.layers.GlobalMaxPooling2D()(proj)
    grid = tf.keras.layers.Resizing(2, 2, interpolation="bilinear", name="spatial_grid_2x2")(proj)
    grid_flat = tf.keras.layers.Flatten()(grid)

    merged = tf.keras.layers.Concatenate()([gap, gmp, grid_flat])
    merged = tf.keras.layers.Dropout(0.35)(merged)
    x = tf.keras.layers.Dense(256, activation="relu")(merged)
    x = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs=f_inp, outputs=out, name="spatial_flag_head")


class MemmapFeatureSequence(tf.keras.utils.Sequence):
    """Low-RAM sequence yielding float32 feature batches + smooth one-hot labels + sample weights."""

    def __init__(
        self,
        feat_mmap: np.memmap,
        labels: np.ndarray,
        sample_weights: np.ndarray,
        num_classes: int,
        batch_size: int = 32,
        shuffle: bool = True,
        label_smoothing: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.feat_mmap = feat_mmap
        self.labels = labels
        self.sample_weights = sample_weights
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.label_smoothing = label_smoothing
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(labels))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return math.ceil(len(self.labels) / self.batch_size)

    def __getitem__(self, idx: int):
        b_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        x = np.asarray(self.feat_mmap[b_idx], dtype=np.float32)
        y_int = self.labels[b_idx]
        y = np.full((len(b_idx), self.num_classes), self.label_smoothing / self.num_classes, dtype=np.float32)
        y[np.arange(len(b_idx)), y_int] += 1.0 - self.label_smoothing
        w = self.sample_weights[b_idx]
        return x, y, w

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


class Uint8ImageSequence(tf.keras.utils.Sequence):
    """Zero-disk-I/O low-RAM sequence reading from a 528 MB uint8 array (batch_size=16)."""

    def __init__(
        self,
        images_u8: np.ndarray,
        labels: np.ndarray,
        sample_weights: np.ndarray,
        num_classes: int,
        batch_size: int = 16,
        shuffle: bool = True,
        augment: bool = True,
        label_smoothing: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.images_u8 = images_u8
        self.labels = labels
        self.sample_weights = sample_weights
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.label_smoothing = label_smoothing
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(labels))
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __len__(self) -> int:
        return math.ceil(len(self.labels) / self.batch_size)

    def __getitem__(self, idx: int):
        b_idx = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        x = self.images_u8[b_idx].astype(np.float32) / 127.5 - 1.0
        if self.augment:
            scales = self.rng.uniform(0.90, 1.10, size=(len(x), 1, 1, 1)).astype(np.float32)
            shifts = self.rng.uniform(-0.08, 0.08, size=(len(x), 1, 1, 1)).astype(np.float32)
            x = np.clip(x * scales + shifts, -1.0, 1.0)
        y_int = self.labels[b_idx]
        y = np.full((len(b_idx), self.num_classes), self.label_smoothing / self.num_classes, dtype=np.float32)
        y[np.arange(len(b_idx)), y_int] += 1.0 - self.label_smoothing
        w = self.sample_weights[b_idx]
        return x, y, w

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.rng.shuffle(self.indices)


def _extract_features_to_memmap(
    feat_extractor: tf.keras.Model,
    img_mmap: np.memmap,
    feat_mmap_path: Path,
    feat_shape: Tuple[int, int, int],
    batch_size: int = 24,
) -> np.memmap:
    n = img_mmap.shape[0]
    f_mm = np.memmap(feat_mmap_path, dtype=np.float16, mode="w+", shape=(n, *feat_shape))
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        xb = np.asarray(img_mmap[start:end], dtype=np.float32)
        fb = feat_extractor.predict(xb, batch_size=batch_size, verbose=0)
        f_mm[start:end] = fb.astype(np.float16)
        if end % 480 == 0 or end == n:
            f_mm.flush()
            print(f"  Extracted features {end}/{n}", flush=True)
    return f_mm


def train_v3(
    stage1_epochs: int = 24,
    stage2_epochs: int = 6,
    resume_stage2: bool = False,
    reuse_cache: bool = True,
) -> Dict[str, Any]:
    tf.keras.utils.set_random_seed(42)
    t_total = time.perf_counter()

    class_entries = load_json(CLASS_NAMES_PATH)
    num_classes = len(class_entries)
    class_sha = hashlib.sha256(CLASS_NAMES_PATH.read_bytes()).hexdigest()
    img_size = (int(IMAGE_SIZE[0]), int(IMAGE_SIZE[1]))

    train_paths, y_train, w_train = _enumerate_split(TRAIN_DIR, class_entries)
    val_paths, y_val, _ = _enumerate_split(VAL_DIR, class_entries)
    print(f"Dataset enumerated: train={len(train_paths)}, val={len(val_paths)}, classes={num_classes}", flush=True)

    V3_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    V3_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    x_train_mmap_path = V3_CACHE_DIR / "x_train_224_f16.mmap"
    f_train_mmap_path = V3_CACHE_DIR / "f_train_effb0_f16.mmap"
    meta_cache_path = V3_CACHE_DIR / "cache_info.json"

    cache_valid = (
        reuse_cache
        and x_train_mmap_path.exists()
        and f_train_mmap_path.exists()
        and meta_cache_path.exists()
        and (load_json(meta_cache_path, default={}) or {}).get("train_count") == len(train_paths)
    )

    x_val = _load_image_array(val_paths, img_size)
    y_val_oh = np.eye(num_classes, dtype=np.float32)[y_val]

    t_s1 = time.perf_counter()
    resume_src = (
        (V3_CKPT_DIR / "stage2_latest.keras")
        if V3_CKPT_DIR.joinpath("stage2_latest.keras").exists()
        else V3_MODEL_PATH
    )
    if resume_stage2 and resume_src.exists():
        print(f"Resuming directly from Stage 1/2 checkpoint: {resume_src.name}...", flush=True)
        full_model = tf.keras.models.load_model(resume_src, compile=False)
        backbone = None
        s1_hist_summary = {"resumed_from": resume_src.name}
        s1_seconds = 0.0
    else:
        feat_extractor, backbone = _create_efficientnet_backbone(img_size[0])
        feat_shape = tuple(int(v) for v in feat_extractor.output_shape[1:])

        if cache_valid:
            print("Reusing memmap image & feature caches...", flush=True)
            x_train_mm = np.memmap(x_train_mmap_path, dtype=np.float16, mode="r", shape=(len(train_paths), *img_size, 3))
            f_train_mm = np.memmap(f_train_mmap_path, dtype=np.float16, mode="r", shape=(len(train_paths), *feat_shape))
        else:
            print("Building train image memmap...", flush=True)
            x_train_mm = _build_image_memmap(train_paths, x_train_mmap_path, img_size)
            print("Extracting EfficientNetB0 spatial features to memmap...", flush=True)
            backbone.trainable = False
            f_train_mm = _extract_features_to_memmap(feat_extractor, x_train_mm, f_train_mmap_path, feat_shape, batch_size=24)
            save_json(meta_cache_path, {"train_count": len(train_paths), "feat_shape": list(feat_shape)})

        head_model = _build_spatial_head(feat_shape=feat_shape, num_classes=num_classes)
        s1_weights_path = V3_CKPT_DIR / "stage1_best_head.weights.h5"
        f_val = feat_extractor.predict(x_val, batch_size=24, verbose=0).astype(np.float32)
        seq_s1 = MemmapFeatureSequence(
            feat_mmap=f_train_mm,
            labels=y_train,
            sample_weights=w_train,
            num_classes=num_classes,
            batch_size=32,
            shuffle=True,
            label_smoothing=0.05,
        )
        lr_s1 = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=1e-3,
            decay_steps=max(20, stage1_epochs * len(seq_s1)),
            alpha=0.05,
        )
        head_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr_s1),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        print(f"=== Stage 1: Training spatial head ({stage1_epochs} epochs) ===", flush=True)
        h1 = head_model.fit(
            seq_s1,
            validation_data=(f_val, y_val_oh),
            epochs=stage1_epochs,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(s1_weights_path),
                    monitor="val_accuracy",
                    mode="max",
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=0,
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_accuracy",
                    mode="max",
                    patience=6,
                    restore_best_weights=True,
                ),
            ],
            verbose=2,
        )
        if s1_weights_path.exists():
            head_model.load_weights(s1_weights_path)
        s1_val_probs = head_model.predict(f_val, batch_size=24, verbose=0)
        s1_val_acc = float(np.mean(np.argmax(s1_val_probs, axis=1) == y_val))
        s1_top3 = float(np.mean([y_val[i] in np.argsort(s1_val_probs[i])[-3:] for i in range(len(y_val))]))
        s1_seconds = time.perf_counter() - t_s1
        s1_hist_summary = {
            "epochs_run": len(h1.history.get("val_accuracy", [])),
            "best_val_accuracy": round(s1_val_acc, 4),
            "best_val_top3_accuracy": round(s1_top3, 4),
            "seconds": round(s1_seconds, 1),
        }
        print(f"Stage 1 done in {s1_seconds:.1f}s: val_top1={s1_val_acc:.4f}, val_top3={s1_top3:.4f}", flush=True)

        full_out = head_model(feat_extractor.output)
        full_model = tf.keras.Model(inputs=feat_extractor.input, outputs=full_out, name="GlobalFlagAI_v3_EffB0")
        full_model.save(V3_MODEL_PATH)
        del f_val, f_train_mm, x_train_mm, head_model, feat_extractor
        gc.collect()

    # Stage 2: Gentle upper-layer fine-tuning with BatchNorm frozen
    t_s2 = time.perf_counter()
    s2_best_val_acc = s1_hist_summary.get("best_val_accuracy", 0.0)
    s2_hist_summary: Dict[str, Any] = {"skipped": stage2_epochs <= 0}

    if stage2_epochs > 0:
        # Locate inner EfficientNetB0 backbone inside full_model
        eb_layer = next(
            (lyr for lyr in full_model.layers if isinstance(lyr, tf.keras.Model) and "efficientnet" in lyr.name.lower()),
            backbone,
        )
        eb_layer.trainable = True
        n_layers = len(eb_layer.layers)
        freeze_until = int(n_layers * 0.78)
        for lyr in eb_layer.layers[:freeze_until]:
            lyr.trainable = False
        for lyr in eb_layer.layers[freeze_until:]:
            if isinstance(lyr, tf.keras.layers.BatchNormalization):
                lyr.trainable = False

        # Load 528 MB uint8 array once from cached memmap (or disk) and immediately close memmap handle
        n_tr = len(train_paths)
        images_u8 = np.empty((n_tr, img_size[0], img_size[1], 3), dtype=np.uint8)
        if x_train_mmap_path.exists():
            mm_r = np.memmap(x_train_mmap_path, dtype=np.float16, mode="r", shape=(n_tr, *img_size, 3))
            for s in range(0, n_tr, 256):
                e = min(n_tr, s + 256)
                arr_f = np.asarray(mm_r[s:e], dtype=np.float32)
                images_u8[s:e] = np.clip((arr_f + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
            del mm_r
        else:
            for s, p in enumerate(train_paths):
                arr_f = preprocess_image_for_inference(p, target_size=img_size)[0]
                images_u8[s] = np.clip((arr_f + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
        gc.collect()

        seq_s2 = Uint8ImageSequence(
            images_u8=images_u8,
            labels=y_train,
            sample_weights=w_train,
            num_classes=num_classes,
            batch_size=16,
            shuffle=True,
            augment=True,
            label_smoothing=0.05,
        )
        lr_s2 = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=4e-5,
            decay_steps=max(20, stage2_epochs * len(seq_s2)),
            alpha=0.1,
        )
        full_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr_s2),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        # Evaluate Stage-1 baseline on full_model first so we ONLY overwrite V3_MODEL_PATH if val_accuracy improves
        best_val_probs = full_model.predict(x_val, batch_size=16, verbose=0)
        best_val_acc = float(np.mean(np.argmax(best_val_probs, axis=1) == y_val))
        best_val_top3 = float(np.mean([y_val[i] in np.argsort(best_val_probs[i])[-3:] for i in range(len(y_val))]))
        selected_stage = "stage1"
        best_epoch = 0

        total_steps = len(seq_s2)
        print(
            f"=== Stage 2: Fine-tuning top 22% EfficientNetB0 ({stage2_epochs} epochs, "
            f"bs=16, steps={total_steps}, baseline val={best_val_acc:.4f}) ===",
            flush=True,
        )
        step_logger = tf.keras.callbacks.LambdaCallback(
            on_batch_end=lambda b, logs: (
                print(f"    step {b + 1}/{total_steps} loss={logs.get('loss', 0):.4f} acc={logs.get('accuracy', 0):.4f}", flush=True)
                if (b + 1) % 45 == 0 or (b + 1) == total_steps
                else None
            )
        )
        no_improve = 0
        ep_logs = []
        for ep in range(1, stage2_epochs + 1):
            t_ep = time.perf_counter()
            h_ep = full_model.fit(seq_s2, epochs=1, callbacks=[step_logger], verbose=0)
            ep_probs = full_model.predict(x_val, batch_size=12, verbose=0)
            ep_val_acc = float(np.mean(np.argmax(ep_probs, axis=1) == y_val))
            ep_val_top3 = float(np.mean([y_val[i] in np.argsort(ep_probs[i])[-3:] for i in range(len(y_val))]))
            ep_sec = time.perf_counter() - t_ep
            ep_logs.append({
                "epoch": ep,
                "train_acc": round(float(h_ep.history["accuracy"][0]), 4),
                "val_accuracy": round(ep_val_acc, 4),
                "val_top3_accuracy": round(ep_val_top3, 4),
                "seconds": round(ep_sec, 1),
            })
            full_model.save(V3_CKPT_DIR / "stage2_latest.keras")
            print(f"  Stage2 Epoch {ep}/{stage2_epochs}: val_top1={ep_val_acc:.4f}, val_top3={ep_val_top3:.4f} (best={best_val_acc:.4f}, {ep_sec:.1f}s)", flush=True)
            if ep_val_acc > best_val_acc or (ep_val_acc == best_val_acc and ep_val_top3 > best_val_top3):
                best_val_acc = ep_val_acc
                best_val_top3 = ep_val_top3
                selected_stage = "stage2"
                best_epoch = ep
                full_model.save(V3_MODEL_PATH)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 3:
                    print(f"  Early stopping Stage 2 after {ep} epochs (no val improvement for 3 epochs).", flush=True)
                    break

        s2_seconds = time.perf_counter() - t_s2
        s2_hist_summary = {
            "skipped": False,
            "epochs_run": len(ep_logs),
            "best_epoch": best_epoch,
            "best_val_accuracy": round(best_val_acc, 4),
            "best_val_top3_accuracy": round(best_val_top3, 4),
            "selected_stage": selected_stage,
            "seconds": round(s2_seconds, 1),
            "epoch_logs": ep_logs,
        }
    else:
        best_val_acc = s1_hist_summary["best_val_accuracy"]
        best_val_top3 = s1_hist_summary["best_val_top3_accuracy"]
        selected_stage = "stage1"

    total_seconds = time.perf_counter() - t_total
    model_size_mb = round(V3_MODEL_PATH.stat().st_size / (1024 * 1024), 2)

    metadata_v3 = {
        "model_name": "GlobalFlagAI spatial_efficientnet_b0",
        "model_version": "3.0.0",
        "class_mapping_version": "2.0.0",
        "class_mapping_sha256": class_sha,
        "dataset_version": "2.1.0-phase2-cleaned",
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "framework": {
            "tensorflow": tf.__version__,
            "keras": tf.keras.__version__,
            "numpy": np.__version__,
        },
        "architecture": "spatial_efficientnet_b0",
        "num_classes": num_classes,
        "input_shape": [img_size[0], img_size[1], 3],
        "preprocessing": {
            "color_space": "RGB",
            "aspect_ratio_preservation": "letterbox_pad",
            "pad_color_rgb": [128, 128, 128],
            "normalization": "mobilenet_v2_scale_minus1_to_1",
        },
        "training_config": {
            "batch_size_stage1": 32,
            "batch_size_stage2": 24,
            "seed": 42,
            "epochs_stage1_max": stage1_epochs,
            "epochs_stage2_max": stage2_epochs,
            "lr_stage1": 0.001,
            "lr_stage2": 3.5e-05,
            "label_smoothing": 0.05,
            "priority_sample_weighting": True,
            "train_samples": len(train_paths),
            "validation_samples": len(val_paths),
        },
        "validation_summary": {
            "selected_stage": selected_stage,
            "val_accuracy": round(best_val_acc, 4),
            "val_top3_accuracy": round(best_val_top3, 4),
            "stage1": s1_hist_summary,
            "stage2": s2_hist_summary,
        },
        "prediction_thresholds": {
            "unidentifiable_confidence": 0.34,
            "uncertain_confidence": 0.46,
            "margin_uncertainty": 0.11,
            "similar_pair_margin": 0.12,
            "dominance_min_confidence": 0.34,
            "dominance_min_ratio": 2.3,
            "dominance_min_margin": 0.15,
        },
        "flag_validation_thresholds": {
            "flag_presence_threshold": 0.28,
            "unclear_flag_threshold": 0.45,
            "blur_sobel_threshold": 80.0,
        },
        "artifacts": {
            "keras_model": V3_MODEL_PATH.name,
            "keras_model_size_mb": model_size_mb,
            "class_names": CLASS_NAMES_PATH.name,
        },
    }
    save_json(V3_METADATA_PATH, metadata_v3)
    report = {
        "total_seconds": round(total_seconds, 1),
        "model_path": str(V3_MODEL_PATH),
        "metadata_path": str(V3_METADATA_PATH),
        "metadata": metadata_v3,
    }
    save_json(V3_TRAIN_REPORT_PATH, report)
    print(
        f"Training finished in {total_seconds / 60.0:.1f} min -> {V3_MODEL_PATH.name} ({model_size_mb} MB), "
        f"best_val_top1={best_val_acc:.4f}, best_val_top3={best_val_top3:.4f}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GlobalFlag AI v3 (195 classes) into flag_model_v3.keras")
    parser.add_argument("--stage1-epochs", type=int, default=24)
    parser.add_argument("--stage2-epochs", type=int, default=6)
    parser.add_argument("--resume-stage2", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    train_v3(
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        resume_stage2=args.resume_stage2,
        reuse_cache=not args.no_cache,
    )


if __name__ == "__main__":
    main()
