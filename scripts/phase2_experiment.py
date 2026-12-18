"""Phase C & D: Fast controlled 24-class resolution & architecture benchmark.

Stage A of each candidate caches frozen backbone spatial feature maps once and trains an
identical identity-preserving Spatial Head (GAP + GMP + 2x2 SpatialGrid + LayerNorm),
comparing 224x224 vs 320x320 vs 384x384 and MobileNetV2 vs EfficientNetB0 vs MobileNetV3Large
on Top-1, Top-3, Macro-F1, Similar-Flag accuracy, model size, RSS memory, and latency.

Stage B (`--fine-tune-winner` or explicit spec) tests low-LR (`4e-5`) upper-layer fine-tuning
with frozen BatchNorm layers to verify Stage-2 gains without Epoch-1 collapse.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BASE_DIR, CLASS_NAMES_PATH, MODEL_PATH, REPORTS_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR
from src.dataset_utils import load_json, save_json
from src.preprocessing import preprocess_image_for_inference

EXPERIMENT_FOLDERS: List[str] = [
    # Similar-flag pairs (15)
    "us_united_states", "lr_liberia",
    "au_australia", "nz_new_zealand",
    "id_indonesia", "mc_monaco",
    "td_chad", "ro_romania",
    "ie_ireland", "ci_cote_divoire",
    "nl_netherlands", "lu_luxembourg",
    "ru_russia", "sk_slovakia", "si_slovenia",
    # Major landmarks + low-shot weak classes (9)
    "in_india", "ca_canada", "jp_japan", "de_germany", "fr_france",
    "ao_angola", "cf_central_african_republic", "dj_djibouti", "gm_gambia",
]

SIMILAR_PAIRS: List[Tuple[str, str]] = [
    ("us_united_states", "lr_liberia"),
    ("au_australia", "nz_new_zealand"),
    ("id_indonesia", "mc_monaco"),
    ("td_chad", "ro_romania"),
    ("ie_ireland", "ci_cote_divoire"),
    ("nl_netherlands", "lu_luxembourg"),
    ("ru_russia", "sk_slovakia"),
    ("ru_russia", "si_slovenia"),
    ("sk_slovakia", "si_slovenia"),
]

EXP_DIR = BASE_DIR / "model" / "experiments"
EXP_REPORT_PATH = REPORTS_DIR / "phase2_experiment_report.json"


def _get_rss_mb() -> float:
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            fn = psapi.GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        if fn(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _load_split_subset(
    split_dir: Path,
    folders: List[str],
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    folder_to_idx = {f: i for i, f in enumerate(folders)}
    xs: List[np.ndarray] = []
    ys: List[int] = []
    paths: List[str] = []
    for f in folders:
        cdir = split_dir / f
        if not cdir.exists():
            continue
        for p in sorted(cdir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            batch = preprocess_image_for_inference(p, target_size=image_size)
            xs.append(batch[0].astype(np.float32))
            ys.append(folder_to_idx[f])
            paths.append(str(p))
    if not xs:
        return np.zeros((0, *image_size, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32), []
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int32), paths


def _create_backbone(arch: str, img_size: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Return (feature_extractor_model_from_[-1,1], inner_backbone)."""
    inp = tf.keras.Input(shape=(img_size, img_size, 3), name="flag_image")
    if arch == "spatial_mobilenetv2":
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
        )
        feat = backbone(inp)
    elif arch == "spatial_efficientnet_b0":
        x = tf.keras.layers.Rescaling(scale=127.5, offset=127.5, name="to_uint8_scale")(inp)
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
        )
        feat = backbone(x)
    elif arch == "spatial_mobilenetv3_large":
        x = tf.keras.layers.Rescaling(scale=127.5, offset=127.5, name="to_uint8_scale")(inp)
        backbone = tf.keras.applications.MobileNetV3Large(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
        )
        feat = backbone(x)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return tf.keras.Model(inputs=inp, outputs=feat), backbone


def _build_head_model(
    feat_shape: Tuple[int, int, int],
    num_classes: int,
    dropout: float = 0.45,
    l2_reg: float = 1e-3,
    proj_channels: int = 96,
) -> tf.keras.Model:
    """Regularized spatial head operating on extracted feature maps (prevents 432-sample memorization)."""
    reg = tf.keras.regularizers.l2(l2_reg) if l2_reg > 0 else None
    f_inp = tf.keras.Input(shape=feat_shape, name="backbone_features")
    x_in = tf.keras.layers.GaussianNoise(0.12)(f_inp)
    proj = tf.keras.layers.Conv2D(proj_channels, 1, padding="same", activation="relu", kernel_regularizer=reg)(x_in)
    proj = tf.keras.layers.LayerNormalization(epsilon=1e-5)(proj)

    gap = tf.keras.layers.GlobalAveragePooling2D()(proj)
    gmp = tf.keras.layers.GlobalMaxPooling2D()(proj)
    grid = tf.keras.layers.Resizing(2, 2, interpolation="bilinear", name="spatial_grid_2x2")(proj)
    grid_flat = tf.keras.layers.Flatten()(grid)

    merged = tf.keras.layers.Concatenate()([gap, gmp, grid_flat])
    merged = tf.keras.layers.Dropout(dropout)(merged)
    x = tf.keras.layers.Dense(128, activation="relu", kernel_regularizer=reg)(merged)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", kernel_regularizer=reg)(x)
    return tf.keras.Model(inputs=f_inp, outputs=out, name="regularized_spatial_flag_head")


def _evaluate_predictions(
    probs: np.ndarray,
    y_true: np.ndarray,
    folders: List[str],
) -> Dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    top1 = float(accuracy_score(y_true, y_pred))
    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    top3 = float(np.mean([yt in top3_idx[i] for i, yt in enumerate(y_true)]))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    per_class: Dict[str, Dict[str, Any]] = {}
    for i, f in enumerate(folders):
        mask = (y_true == i)
        if np.sum(mask) == 0:
            continue
        acc = float(np.mean(y_pred[mask] == i))
        per_class[f] = {"support": int(np.sum(mask)), "recall": round(acc, 4)}

    pair_metrics: Dict[str, Any] = {}
    sim_correct = 0
    sim_total = 0
    folder_to_idx = {f: i for i, f in enumerate(folders)}
    for a, b in SIMILAR_PAIRS:
        ia, ib = folder_to_idx[a], folder_to_idx[b]
        mask = (y_true == ia) | (y_true == ib)
        n = int(np.sum(mask))
        if n == 0:
            continue
        corr = int(np.sum(y_pred[mask] == y_true[mask]))
        within_corr = int(np.sum([
            (probs[k, y_true[k]] >= probs[k, ib if y_true[k] == ia else ia])
            for k in np.where(mask)[0]
        ]))
        confusions = int(np.sum([
            1 for k in np.where(mask)[0]
            if y_pred[k] == (ib if y_true[k] == ia else ia)
        ]))
        pair_metrics[f"{a.split('_')[0]}_vs_{b.split('_')[0]}"] = {
            "support": n,
            "strict_top1_acc": round(corr / n, 4),
            "within_pair_acc": round(within_corr / n, 4),
            "mutual_confusions": confusions,
        }
        sim_correct += corr
        sim_total += n

    return {
        "top1_accuracy": round(top1, 4),
        "top3_accuracy": round(top3, 4),
        "macro_f1": round(macro_f1, 4),
        "similar_pairs_overall_acc": round(sim_correct / max(sim_total, 1), 4),
        "similar_pairs": pair_metrics,
        "per_class": per_class,
    }


def eval_existing_baseline() -> Dict[str, Any]:
    class_names = load_json(CLASS_NAMES_PATH, default=[])
    code_to_195 = {item["code"]: item["index"] for item in class_names}
    exp_idx_to_195 = [code_to_195[f.split("_")[0]] for f in EXPERIMENT_FOLDERS]

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    x_val, y_val, _ = _load_split_subset(VAL_DIR, EXPERIMENT_FOLDERS, (224, 224))
    x_test, y_test, _ = _load_split_subset(TEST_DIR, EXPERIMENT_FOLDERS, (224, 224))
    y_comb = np.concatenate([y_val, y_test], axis=0)

    probs_test_195 = model.predict(x_test, batch_size=16, verbose=0)
    _ = model.predict(x_test[:1], verbose=0)
    latencies = []
    for k in range(min(8, len(x_test))):
        s = time.perf_counter()
        _ = model.predict(x_test[k:k+1], verbose=0)
        latencies.append((time.perf_counter() - s) * 1000.0)

    probs_val_195 = model.predict(x_val, batch_size=16, verbose=0)
    probs_comb_195 = np.concatenate([probs_val_195, probs_test_195], axis=0)

    y_test_195 = np.array([exp_idx_to_195[i] for i in y_test], dtype=np.int32)
    y_val_195 = np.array([exp_idx_to_195[i] for i in y_val], dtype=np.int32)
    y_comb_195 = np.concatenate([y_val_195, y_test_195], axis=0)

    strict_test_top1 = float(np.mean(np.argmax(probs_test_195, axis=1) == y_test_195))
    strict_comb_top1 = float(np.mean(np.argmax(probs_comb_195, axis=1) == y_comb_195))

    probs_test_24 = probs_test_195[:, exp_idx_to_195]
    probs_comb_24 = probs_comb_195[:, exp_idx_to_195]

    model_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)
    del model
    tf.keras.backend.clear_session()
    gc.collect()

    return {
        "name": "baseline_prod_flag_model_v2_224",
        "image_size": 224,
        "model_size_mb": model_mb,
        "mean_inference_ms": round(float(np.mean(latencies)), 2),
        "strict_195class_test_top1": round(strict_test_top1, 4),
        "strict_195class_val_plus_test_top1": round(strict_comb_top1, 4),
        "sliced_24class_test": _evaluate_predictions(probs_test_24, y_test, EXPERIMENT_FOLDERS),
        "sliced_24class_val_plus_test": _evaluate_predictions(probs_comb_24, y_comb, EXPERIMENT_FOLDERS),
    }


def _to_categorical_smooth(y: np.ndarray, num_classes: int, smoothing: float = 0.05) -> np.ndarray:
    oh = np.full((len(y), num_classes), smoothing / num_classes, dtype=np.float32)
    oh[np.arange(len(y)), y] += 1.0 - smoothing
    return oh


def run_feature_cached_experiment(
    arch: str,
    img_size: int,
    head_epochs: int = 28,
    fine_tune_epochs: int = 0,
    batch_size: int = 16,
) -> Dict[str, Any]:
    tf.keras.utils.set_random_seed(42)
    rss_before = _get_rss_mb()

    x_train, y_train, _ = _load_split_subset(TRAIN_DIR, EXPERIMENT_FOLDERS, (img_size, img_size))
    x_val, y_val, _ = _load_split_subset(VAL_DIR, EXPERIMENT_FOLDERS, (img_size, img_size))
    x_test, y_test, _ = _load_split_subset(TEST_DIR, EXPERIMENT_FOLDERS, (img_size, img_size))

    num_classes = len(EXPERIMENT_FOLDERS)
    cw_arr = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(cw_arr)}
    y_train_oh = _to_categorical_smooth(y_train, num_classes, smoothing=0.05)
    y_val_oh = _to_categorical_smooth(y_val, num_classes, smoothing=0.0)

    t0 = time.perf_counter()
    feat_extractor, backbone = _create_backbone(arch, img_size)
    backbone.trainable = False

    f_train = feat_extractor.predict(x_train, batch_size=batch_size, verbose=0)
    f_val = feat_extractor.predict(x_val, batch_size=batch_size, verbose=0)
    f_test = feat_extractor.predict(x_test, batch_size=batch_size, verbose=0)
    feat_sec = time.perf_counter() - t0

    head_model = _build_head_model(f_train.shape[1:], num_classes=num_classes)
    steps_per_epoch = max(1, len(f_train) // batch_size)
    lr_head = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=8e-4,
        decay_steps=max(10, head_epochs * steps_per_epoch),
        alpha=0.05,
    )
    head_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_head),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    best_head_path = EXP_DIR / f"_tmp_head_{arch}_{img_size}.weights.h5"
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    head_model.fit(
        f_train, y_train_oh,
        validation_data=(f_val, y_val_oh),
        epochs=head_epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(best_head_path),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                save_weights_only=True,
                verbose=0,
            ),
        ],
        verbose=0,
    )
    if best_head_path.exists():
        head_model.load_weights(best_head_path)
        best_head_path.unlink()
    head_sec = time.perf_counter() - t0 - feat_sec

    # Compose unified full end-to-end model (image [-1,1] -> probs)
    full_out = head_model(feat_extractor.output)
    full_model = tf.keras.Model(inputs=feat_extractor.input, outputs=full_out)

    ft_sec = 0.0
    if fine_tune_epochs > 0:
        t_ft = time.perf_counter()
        backbone.trainable = True
        n_layers = len(backbone.layers)
        freeze_until = int(n_layers * 0.55)
        for layer in backbone.layers[:freeze_until]:
            layer.trainable = False
        for layer in backbone.layers[freeze_until:]:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        # Very gentle LR so converged head + pretrained filters do NOT suffer Epoch-1 shock
        lr_ft = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=4e-5,
            decay_steps=max(10, fine_tune_epochs * steps_per_epoch),
            alpha=0.1,
        )
        full_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr_ft),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        best_ft_path = EXP_DIR / f"_tmp_ft_{arch}_{img_size}.weights.h5"
        full_model.fit(
            x_train, y_train_oh,
            validation_data=(x_val, y_val_oh),
            epochs=fine_tune_epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(
                    filepath=str(best_ft_path),
                    monitor="val_accuracy",
                    mode="max",
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=0,
                ),
            ],
            verbose=2,
        )
        if best_ft_path.exists():
            full_model.load_weights(best_ft_path)
            best_ft_path.unlink()
        ft_sec = time.perf_counter() - t_ft

    save_path = EXP_DIR / f"{arch}_{img_size}.keras"
    full_model.save(save_path)
    model_mb = round(save_path.stat().st_size / (1024 * 1024), 2)

    probs_val = full_model.predict(x_val, batch_size=batch_size, verbose=0)
    probs_test = full_model.predict(x_test, batch_size=batch_size, verbose=0)
    probs_comb = np.concatenate([probs_val, probs_test], axis=0)
    y_comb = np.concatenate([y_val, y_test], axis=0)

    _ = full_model.predict(x_test[:1], verbose=0)
    latencies = []
    for k in range(min(8, len(x_test))):
        s = time.perf_counter()
        _ = full_model.predict(x_test[k:k+1], verbose=0)
        latencies.append((time.perf_counter() - s) * 1000.0)

    rss_after = _get_rss_mb()

    del full_model, head_model, feat_extractor, backbone, f_train, f_val, f_test, x_train, x_val, x_test
    tf.keras.backend.clear_session()
    gc.collect()

    return {
        "name": f"{arch}_{img_size}" + ("_ft_reg" if fine_tune_epochs > 0 else "_reg_head"),
        "arch": arch,
        "image_size": img_size,
        "fine_tune_epochs": fine_tune_epochs,
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "feature_extract_seconds": round(feat_sec, 1),
        "head_train_seconds": round(head_sec, 1),
        "fine_tune_seconds": round(ft_sec, 1),
        "total_seconds": round(feat_sec + head_sec + ft_sec, 1),
        "model_size_mb": model_mb,
        "rss_mb": round(rss_after, 1),
        "rss_delta_mb": round(rss_after - rss_before, 1),
        "mean_inference_ms": round(float(np.mean(latencies)), 2),
        "val": _evaluate_predictions(probs_val, y_val, EXPERIMENT_FOLDERS),
        "test": _evaluate_predictions(probs_test, y_test, EXPERIMENT_FOLDERS),
        "val_plus_test": _evaluate_predictions(probs_comb, y_comb, EXPERIMENT_FOLDERS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Phase C/D 24-class controlled benchmark.")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "spatial_mobilenetv2:224",
            "spatial_mobilenetv2:320",
            "spatial_mobilenetv2:384",
            "spatial_efficientnet_b0:224",
            "spatial_mobilenetv3_large:224",
        ],
    )
    parser.add_argument("--head-epochs", type=int, default=28)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--append", action="store_true", help="Preserve existing baseline/candidates in report JSON.")
    args = parser.parse_args()

    existing = load_json(EXP_REPORT_PATH, default={}) if (args.append and EXP_REPORT_PATH.exists()) else {}
    if existing and existing.get("baseline"):
        results: Dict[str, Any] = existing
    else:
        results = {
            "experiment_classes": len(EXPERIMENT_FOLDERS),
            "folders": EXPERIMENT_FOLDERS,
            "baseline": eval_existing_baseline(),
            "candidates": [],
        }
    print(
        f"Baseline (24-class slice): test_top1={results['baseline']['sliced_24class_test']['top1_accuracy']}, "
        f"val+test_top1={results['baseline']['sliced_24class_val_plus_test']['top1_accuracy']}, "
        f"strict195_test={results['baseline']['strict_195class_test_top1']}, inf={results['baseline']['mean_inference_ms']}ms",
        flush=True,
    )

    for spec in args.runs:
        parts = spec.split(":")
        arch = parts[0]
        sz = int(parts[1])
        ft = int(parts[2]) if len(parts) > 2 else args.fine_tune_epochs
        print(f"\n=== Benchmarking {arch} @ {sz}x{sz} (ft={ft}) ===", flush=True)
        res = run_feature_cached_experiment(
            arch=arch,
            img_size=sz,
            head_epochs=args.head_epochs,
            fine_tune_epochs=ft,
            batch_size=12 if sz >= 320 else 16,
        )
        results["candidates"].append(res)
        save_json(EXP_REPORT_PATH, results)
        print(
            f"Done {spec}: val={res['val']['top1_accuracy']}, test={res['test']['top1_accuracy']}, "
            f"val+test={res['val_plus_test']['top1_accuracy']}, top3={res['val_plus_test']['top3_accuracy']}, "
            f"sim={res['val_plus_test']['similar_pairs_overall_acc']}, "
            f"time={res['total_seconds']}s (feat={res['feature_extract_seconds']}s, head={res['head_train_seconds']}s, ft={res['fine_tune_seconds']}s), "
            f"inf={res['mean_inference_ms']}ms, size={res['model_size_mb']}MB, rss={res['rss_mb']}MB",
            flush=True,
        )


if __name__ == "__main__":
    main()
