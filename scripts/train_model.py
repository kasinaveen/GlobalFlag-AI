"""Two-stage Spatial-Aware MobileNetV2 transfer-learning training script for GlobalFlag AI.

Key improvements over v1.0.0:
1. Spatial-Aware Classification Head (Global + 3x3 Grid + Top-Left Canton Focus)
   so geometric orientation (Ireland vs Cote d'Ivoire, Indonesia vs Poland) and
   canton star details (USA vs Liberia, Australia vs New Zealand) are preserved.
2. Memory-mapped uint8 buffers (np.memmap) to keep RAM usage minimal on low-RAM CPUs.
3. Optional lightweight architecture selection (--arch spatial_mobilenetv2 | efficientnet_b0 | mobilenetv2_gap)
   for clean empirical comparison on the same validation/test dataset.
4. Strict class-mapping hash and metadata binding (Requirement 12).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_MAPPING_VERSION,
    CLASS_NAMES_PATH,
    DATASET_VERSION,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    INPUT_SHAPE,
    MARGIN_UNCERTAINTY_THRESHOLD,
    METADATA_PATH,
    MODEL_DIR,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    REPORTS_DIR,
    TRAIN_DIR,
    UNCERTAIN_CONFIDENCE_THRESHOLD,
    UNIDENTIFIABLE_CONFIDENCE_THRESHOLD,
    VAL_DIR,
)
from src.countries import get_folder_to_country
from src.dataset_utils import list_class_images, save_json
from src.preprocessing import PAD_COLOR_RGB, resize_with_aspect_ratio, validate_and_load_image


def set_reproducible_seeds(seed: int = RANDOM_SEED) -> None:
    """Configure deterministic seeds across Python, NumPy, and TensorFlow."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def collect_split_samples(
    split_dir: Path, class_folders: List[str]
) -> Tuple[List[str], List[int]]:
    """Collect ordered (file_path, class_index) pairs for a dataset split."""
    folder_to_idx = {folder: idx for idx, folder in enumerate(class_folders)}
    class_images = list_class_images(split_dir)

    file_paths: List[str] = []
    labels: List[int] = []
    for folder in class_folders:
        idx = folder_to_idx[folder]
        for img_path in class_images.get(folder, []):
            file_paths.append(str(img_path))
            labels.append(idx)
    return file_paths, labels


def preload_split_memmap(file_paths: List[str], mmap_path: Path) -> np.memmap:
    """Decode and letterbox-resize split images once into disk-backed uint8 memmap."""
    n = len(file_paths)
    mmap_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.memmap(
        str(mmap_path),
        dtype=np.uint8,
        mode="w+",
        shape=(n, IMAGE_SIZE[0], IMAGE_SIZE[1], IMAGE_CHANNELS),
    )
    for i, path_str in enumerate(file_paths):
        rgb = validate_and_load_image(Path(path_str))
        try:
            resized = resize_with_aspect_ratio(rgb, target_size=IMAGE_SIZE)
            try:
                arr[i] = np.asarray(resized, dtype=np.uint8)
            finally:
                if resized is not rgb:
                    resized.close()
        finally:
            rgb.close()
    arr.flush()
    return arr


def build_light_augmentation_layer() -> tf.keras.Sequential:
    """Gentle label-preserving on-the-fly jitter on [0, 255] images (no flips, no heavy crop)."""
    pad_val = float(PAD_COLOR_RGB[0])
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomTranslation(
                height_factor=0.025,
                width_factor=0.025,
                fill_mode="constant",
                fill_value=pad_val,
            ),
            tf.keras.layers.RandomContrast(factor=0.06),
        ],
        name="flag_light_jitter",
    )


def build_tf_dataset(
    images_uint8: np.ndarray | np.memmap,
    labels: List[int],
    num_classes: int,
    batch_size: int,
    shuffle: bool,
    augment: bool = False,
    class_weights: Dict[int, float] | None = None,
    seed: int = RANDOM_SEED,
    scale_mode: str = "minus1_to_1",
) -> tf.data.Dataset:
    """Create a low-memory tf.data.Dataset backed by memmap uint8 image buffer."""
    n = len(labels)
    indices = np.arange(n, dtype=np.int32)
    weights = np.array(
        [float(class_weights.get(lbl, 1.0)) if class_weights else 1.0 for lbl in labels],
        dtype=np.float32,
    )
    labels_arr = np.array(labels, dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((indices, labels_arr, weights))
    if shuffle:
        ds = ds.shuffle(buffer_size=n, seed=seed, reshuffle_each_iteration=True)

    def _fetch_uint8(idx_tensor: tf.Tensor) -> np.ndarray:
        return np.array(images_uint8[int(idx_tensor.numpy())], dtype=np.float32)

    def map_fn(
        idx_t: tf.Tensor, label: tf.Tensor, weight: tf.Tensor
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        img = tf.py_function(func=_fetch_uint8, inp=[idx_t], Tout=tf.float32)
        img.set_shape(INPUT_SHAPE)
        one_hot = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
        return img, one_hot, weight

    ds = ds.map(map_fn, num_parallel_calls=2)
    ds = ds.batch(batch_size, drop_remainder=False)

    def _scale(x: tf.Tensor) -> tf.Tensor:
        if scale_mode == "0_to_255":
            return x
        return x / 127.5 - 1.0

    if augment:
        aug_layer = build_light_augmentation_layer()
        ds = ds.map(
            lambda x, y, w: (_scale(aug_layer(x, training=True)), y, w),
            num_parallel_calls=2,
        )
    else:
        ds = ds.map(
            lambda x, y, w: (_scale(x), y, w),
            num_parallel_calls=2,
        )
    ds = ds.prefetch(2)
    return ds


def build_flag_model(
    num_classes: int,
    arch: str = "spatial_mobilenetv2",
    dropout_rate: float = 0.35,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build clean inference-ready flag classifier with spatial geometry preservation."""
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="flag_image_input")

    if arch == "efficientnet_b0":
        # EfficientNetB0 expects [0, 255] inputs internally if include_preprocessing=True,
        # or [-1, 1] if we rescale; keep uniform [-1, 1] input tensor by rescaling [-1,1]->[0,255]
        x_in = tf.keras.layers.Rescaling(scale=127.5, offset=127.5, name="to_255")(inputs)
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=INPUT_SHAPE,
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False
        feat = base_model(x_in, training=False)
    else:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=INPUT_SHAPE,
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False
        feat = base_model(inputs, training=False)

    if arch == "mobilenetv2_gap":
        x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(feat)
        x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_1")(x)
        x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
        x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
        x = tf.keras.layers.Dropout(dropout_rate * 0.75, name="head_dropout_2")(x)
    else:
        # Spatial-Aware Head: preserves global context + 3x3 layout + top-left canton focus
        proj = tf.keras.layers.Conv2D(
            192, (1, 1), padding="same", use_bias=False, name="spatial_proj_conv"
        )(feat)
        proj = tf.keras.layers.BatchNormalization(name="spatial_proj_bn")(proj)
        proj = tf.keras.layers.ReLU(max_value=6.0, name="spatial_proj_relu")(proj)

        gap = tf.keras.layers.GlobalAveragePooling2D(name="spatial_gap")(proj)

        grid = tf.keras.layers.AveragePooling2D(
            pool_size=(2, 2), strides=2, name="spatial_grid_pool"
        )(proj)
        grid = tf.keras.layers.Conv2D(
            64, (1, 1), padding="same", activation="relu", name="spatial_grid_conv"
        )(grid)
        grid_flat = tf.keras.layers.Flatten(name="spatial_grid_flat")(grid)

        canton = tf.keras.layers.Cropping2D(
            cropping=((0, 3), (0, 3)), name="canton_crop"
        )(proj)
        canton_gap = tf.keras.layers.GlobalAveragePooling2D(name="canton_gap")(canton)

        combined = tf.keras.layers.Concatenate(name="spatial_concat")(
            [gap, grid_flat, canton_gap]
        )
        x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout_1")(combined)
        x = tf.keras.layers.Dense(
            256,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(1e-4),
            name="head_dense",
        )(x)
        x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
        x = tf.keras.layers.Dropout(dropout_rate * 0.75, name="head_dropout_2")(x)

    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", dtype="float32", name="country_probs"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"GlobalFlagAI_{arch}",
    )
    return model, base_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GlobalFlag AI classifier.")
    parser.add_argument(
        "--arch",
        choices=["spatial_mobilenetv2", "mobilenetv2_gap", "efficientnet_b0"],
        default="spatial_mobilenetv2",
    )
    parser.add_argument("--epochs-stage1", type=int, default=12)
    parser.add_argument("--epochs-stage2", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-stage1", type=float, default=1e-3)
    parser.add_argument("--lr-stage2", type=float, default=8e-5)
    parser.add_argument("--fine-tune-layers", type=int, default=55)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--resume-stage2", action="store_true", help="Resume from saved Stage 1 checkpoint.")
    parser.add_argument("--output-model", type=Path, default=MODEL_PATH)
    parser.add_argument("--skip-save-metadata", action="store_true")
    args = parser.parse_args()

    set_reproducible_seeds(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    folder_to_country = get_folder_to_country()
    train_folders = sorted(list_class_images(TRAIN_DIR).keys())
    val_folders = sorted(list_class_images(VAL_DIR).keys())

    common_folders = sorted(set(train_folders) & set(val_folders) & set(folder_to_country.keys()))
    if not common_folders:
        raise RuntimeError(
            "No valid classes found across dataset/train and dataset/validation. "
            "Run scripts/curate_dataset.py and scripts/prepare_dataset.py first."
        )

    num_classes = len(common_folders)
    print(f"Training {args.arch} across {num_classes} classes (batch_size={args.batch_size})...", flush=True)

    class_entries: List[Dict[str, Any]] = []
    for idx, folder in enumerate(common_folders):
        info = folder_to_country[folder]
        class_entries.append(
            {
                "index": idx,
                "folder": folder,
                "code": info.code,
                "name": info.name,
                "status": info.status,
            }
        )
    if not args.skip_save_metadata:
        save_json(CLASS_NAMES_PATH, class_entries)
    class_mapping_sha256 = hashlib.sha256(CLASS_NAMES_PATH.read_bytes()).hexdigest()

    train_paths, train_labels = collect_split_samples(TRAIN_DIR, common_folders)
    val_paths, val_labels = collect_split_samples(VAL_DIR, common_folders)
    print(f"Train samples: {len(train_paths)} | Validation samples: {len(val_paths)}", flush=True)

    unique_classes = np.unique(train_labels)
    raw_weights = compute_class_weight(
        class_weight="balanced", classes=unique_classes, y=np.array(train_labels)
    )
    class_weight_dict = {
        int(cls): float(min(3.0, w)) for cls, w in zip(unique_classes, raw_weights)
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="gf_memmap_"))
    try:
        train_mmap_path = tmp_dir / "train.dat"
        val_mmap_path = tmp_dir / "val.dat"
        train_images = preload_split_memmap(train_paths, train_mmap_path)
        val_images = preload_split_memmap(val_paths, val_mmap_path)
        print(
            f"Prepared disk-backed memmaps: train={len(train_paths)} imgs, val={len(val_paths)} imgs",
            flush=True,
        )

        train_ds = build_tf_dataset(
            train_images,
            train_labels,
            num_classes,
            batch_size=args.batch_size,
            shuffle=True,
            augment=True,
            class_weights=class_weight_dict,
            seed=args.seed,
        )
        val_ds = build_tf_dataset(
            val_images,
            val_labels,
            num_classes,
            batch_size=args.batch_size,
            shuffle=False,
            augment=False,
            seed=args.seed,
        )

        stage1_ckpt = MODEL_DIR / f"checkpoint_{args.arch}_stage1.keras"
        stage2_ckpt = MODEL_DIR / f"checkpoint_{args.arch}_stage2.keras"

        if args.resume_stage2 and stage1_ckpt.exists():
            print(f"\nResuming from Stage 1 checkpoint: {stage1_ckpt}", flush=True)
            model = tf.keras.models.load_model(stage1_ckpt)
            base_model = next(
                layer for layer in model.layers
                if any(tok in layer.name.lower() for tok in ("mobilenetv2", "efficientnet"))
            )
            s1_eval = model.evaluate(val_ds, verbose=0)
            s1_val_loss, s1_val_acc, s1_val_top3 = float(s1_eval[0]), float(s1_eval[1]), float(s1_eval[2])
            stage1_metrics = {
                "resumed_from_checkpoint": True,
                "best_val_loss": round(s1_val_loss, 4),
                "best_val_accuracy": round(s1_val_acc, 4),
                "best_val_top3_accuracy": round(s1_val_top3, 4),
            }
        else:
            model, base_model = build_flag_model(num_classes=num_classes, arch=args.arch)
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr_stage1),
                loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                metrics=[
                    tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
                    tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
                ],
            )

            callbacks_s1 = [
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(stage1_ckpt),
                    monitor="val_loss",
                    save_best_only=True,
                    verbose=1,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
                ),
                tf.keras.callbacks.CSVLogger(str(REPORTS_DIR / f"training_history_{args.arch}_stage1.csv")),
            ]

            print(f"\n=== Stage 1: Training {args.arch} classification head ===", flush=True)
            hist1 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=args.epochs_stage1,
                callbacks=callbacks_s1,
                verbose=2,
            )
            best_s1_idx = int(np.argmin(hist1.history["val_loss"]))
            s1_eval = model.evaluate(val_ds, verbose=0)
            s1_val_loss, s1_val_acc, s1_val_top3 = float(s1_eval[0]), float(s1_eval[1]), float(s1_eval[2])
            stage1_metrics = {
                "epochs_run": len(hist1.history["loss"]),
                "best_epoch": best_s1_idx + 1,
                "best_val_loss": round(s1_val_loss, 4),
                "best_val_accuracy": round(s1_val_acc, 4),
                "best_val_top3_accuracy": round(s1_val_top3, 4),
            }
        print(
            f"Stage 1 Best Validation -> loss={s1_val_loss:.4f}, acc={s1_val_acc:.4f}, top3={s1_val_top3:.4f}",
            flush=True,
        )

        stage2_metrics: Dict[str, Any] = {"skipped": True}
        best_model_source = stage1_ckpt
        best_val_loss = s1_val_loss
        best_val_acc = s1_val_acc
        best_val_top3 = s1_val_top3

        if args.epochs_stage2 > 0:
            print(
                f"\n=== Stage 2: Selective fine-tuning (last {args.fine_tune_layers} layers, BatchNorm frozen) ===",
                flush=True,
            )
            base_model.trainable = True
            cutoff = max(0, len(base_model.layers) - args.fine_tune_layers)
            for i, layer in enumerate(base_model.layers):
                if i < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
                else:
                    layer.trainable = True

            trainable_count = sum(1 for l in base_model.layers if l.trainable)
            print(f"Unfrozen {trainable_count}/{len(base_model.layers)} backbone layers.", flush=True)

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr_stage2),
                loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
                metrics=[
                    tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
                    tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
                ],
            )

            callbacks_s2 = [
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(stage2_ckpt),
                    monitor="val_loss",
                    save_best_only=True,
                    verbose=1,
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
                ),
                tf.keras.callbacks.CSVLogger(str(REPORTS_DIR / f"training_history_{args.arch}_stage2.csv")),
            ]

            hist2 = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=args.epochs_stage2,
                callbacks=callbacks_s2,
                verbose=2,
            )
            best_s2_idx = int(np.argmin(hist2.history["val_loss"]))
            s2_eval = model.evaluate(val_ds, verbose=0)
            s2_val_loss, s2_val_acc, s2_val_top3 = float(s2_eval[0]), float(s2_eval[1]), float(s2_eval[2])
            print(
                f"Stage 2 Best Validation -> loss={s2_val_loss:.4f}, acc={s2_val_acc:.4f}, top3={s2_val_top3:.4f}",
                flush=True,
            )

            stage2_metrics = {
                "skipped": False,
                "epochs_run": len(hist2.history["loss"]),
                "best_epoch": best_s2_idx + 1,
                "best_val_loss": round(s2_val_loss, 4),
                "best_val_accuracy": round(s2_val_acc, 4),
                "best_val_top3_accuracy": round(s2_val_top3, 4),
            }

            if s2_val_acc > s1_val_acc or (
                math.isclose(s2_val_acc, s1_val_acc, abs_tol=1e-4) and s2_val_loss < s1_val_loss
            ):
                best_model_source = stage2_ckpt
                best_val_loss = s2_val_loss
                best_val_acc = s2_val_acc
                best_val_top3 = s2_val_top3
            else:
                print("Stage 1 checkpoint achieved equal/better validation accuracy; keeping Stage 1 weights.")

        out_path = Path(args.output_model)
        if best_model_source.exists():
            shutil.copy2(best_model_source, out_path)
        else:
            model.save(out_path)

        model_size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        if not args.skip_save_metadata:
            backup_path = MODEL_DIR / "flag_model_backup.keras"
            shutil.copy2(out_path, backup_path)
            metadata = {
                "model_name": f"GlobalFlagAI {args.arch}",
                "model_version": MODEL_VERSION,
                "class_mapping_version": CLASS_MAPPING_VERSION,
                "class_mapping_sha256": class_mapping_sha256,
                "dataset_version": DATASET_VERSION,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "framework": {
                    "tensorflow": tf.__version__,
                    "keras": tf.keras.__version__,
                    "numpy": np.__version__,
                },
                "architecture": args.arch,
                "num_classes": num_classes,
                "input_shape": list(INPUT_SHAPE),
                "preprocessing": {
                    "color_space": "RGB",
                    "aspect_ratio_preservation": "letterbox_pad",
                    "pad_color_rgb": list(PAD_COLOR_RGB),
                    "normalization": "mobilenet_v2_scale_minus1_to_1",
                },
                "training_config": {
                    "batch_size": args.batch_size,
                    "seed": args.seed,
                    "epochs_stage1_max": args.epochs_stage1,
                    "epochs_stage2_max": args.epochs_stage2,
                    "lr_stage1": args.lr_stage1,
                    "lr_stage2": args.lr_stage2,
                    "fine_tune_layers": args.fine_tune_layers,
                    "label_smoothing": 0.05,
                    "train_samples": len(train_paths),
                    "validation_samples": len(val_paths),
                },
                "validation_summary": {
                    "selected_stage": "stage2" if best_model_source == stage2_ckpt else "stage1",
                    "val_loss": round(best_val_loss, 4),
                    "val_accuracy": round(best_val_acc, 4),
                    "val_top3_accuracy": round(best_val_top3, 4),
                    "stage1": stage1_metrics,
                    "stage2": stage2_metrics,
                },
                "prediction_thresholds": {
                    "unidentifiable_confidence": UNIDENTIFIABLE_CONFIDENCE_THRESHOLD,
                    "uncertain_confidence": UNCERTAIN_CONFIDENCE_THRESHOLD,
                    "margin_uncertainty": MARGIN_UNCERTAINTY_THRESHOLD,
                },
                "flag_validation_thresholds": {
                    "flag_presence_threshold": 0.28,
                    "unclear_flag_threshold": 0.45,
                    "blur_sobel_threshold": 80.0,
                },
                "artifacts": {
                    "keras_model": str(out_path.name),
                    "keras_model_size_mb": model_size_mb,
                    "class_names": str(CLASS_NAMES_PATH.name),
                },
            }
            save_json(METADATA_PATH, metadata)

        del model, base_model, train_ds, val_ds, train_images, val_images
        gc.collect()
        print(f"\nSaved model to {out_path} ({model_size_mb} MB)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
