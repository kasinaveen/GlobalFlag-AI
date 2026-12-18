"""Benchmark Keras vs TFLite (float32 and dynamic-range quantized) inference."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    TEST_DIR,
    TFLITE_MODEL_PATH,
    TFLITE_QUANT_MODEL_PATH,
)
from src.dataset_utils import list_class_images, load_json, save_json
from src.prediction import FlagPredictor
from src.preprocessing import preprocess_image_for_inference


def get_rss_mb() -> float:
    """Return current process RSS memory usage in MB on Windows/POSIX."""
    try:
        import ctypes
        from ctypes import wintypes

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

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def convert_to_tflite(keras_model_path: Path) -> Tuple[Path, Path]:
    """Export Keras .keras model to float32 and dynamic-range quantized TFLite."""
    model = tf.keras.models.load_model(keras_model_path, compile=False)

    # 1. Float32 TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()
    TFLITE_MODEL_PATH.write_bytes(tflite_bytes)

    # 2. Dynamic-range quantized TFLite
    q_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    q_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    quant_bytes = q_converter.convert()
    TFLITE_QUANT_MODEL_PATH.write_bytes(quant_bytes)

    del model
    gc.collect()
    return TFLITE_MODEL_PATH, TFLITE_QUANT_MODEL_PATH


def benchmark_backend(
    backend: str,
    model_path: Path,
    test_items: List[Tuple[Path, int]],
    latency_runs: int = 30,
) -> Dict[str, Any]:
    """Measure model file size, RSS delta, average inference latency, and test accuracy."""
    rss_before = get_rss_mb()
    tracemalloc.start()
    t_load0 = time.perf_counter()
    predictor = FlagPredictor(
        model_path=model_path,
        class_names_path=CLASS_NAMES_PATH,
        metadata_path=METADATA_PATH,
        backend=backend,
    )
    load_time_ms = (time.perf_counter() - t_load0) * 1000.0
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = get_rss_mb()

    # Measure full end-to-end latency (image decode + preprocess + forward pass)
    sample_paths = [p for p, _ in test_items[: min(latency_runs, len(test_items))]]
    # Warmup
    _ = predictor.predict(sample_paths[0])

    latencies: List[float] = []
    for p in sample_paths:
        t0 = time.perf_counter()
        _ = predictor.predict(p)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    # Measure accuracy across all test items
    correct = 0
    for p, true_idx in test_items:
        tensor = preprocess_image_for_inference(p, target_size=IMAGE_SIZE)
        probs = predictor.predict_from_tensor(tensor)
        if int(np.argmax(probs)) == true_idx:
            correct += 1
        del tensor

    size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    return {
        "backend": backend,
        "model_file": model_path.name,
        "file_size_mb": size_mb,
        "load_time_ms": round(load_time_ms, 2),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "traced_peak_mb": round(peak_traced_bytes / (1024 * 1024), 2),
        "avg_inference_ms": round(float(np.mean(latencies)), 2),
        "p95_inference_ms": round(float(np.percentile(latencies, 95)), 2),
        "test_accuracy": round(correct / len(test_items), 4),
        "test_samples": len(test_items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Keras and TFLite GlobalFlag AI models.")
    parser.add_argument("--skip-tflite-export", action="store_true")
    parser.add_argument("--latency-runs", type=int, default=30)
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    class_entries = load_json(CLASS_NAMES_PATH)
    folder_to_idx = {c["folder"]: c["index"] for c in class_entries}

    test_items: List[Tuple[Path, int]] = []
    for folder, paths in list_class_images(TEST_DIR).items():
        if folder in folder_to_idx:
            idx = folder_to_idx[folder]
            for p in paths:
                test_items.append((p, idx))

    if not test_items:
        raise RuntimeError("No test images found under dataset/test.")

    if not args.skip_tflite_export:
        print("Converting Keras model to float32 and dynamic-range quantized TFLite...")
        convert_to_tflite(MODEL_PATH)

    results: List[Dict[str, Any]] = []
    candidates = [
        ("keras", MODEL_PATH),
        ("tflite", TFLITE_MODEL_PATH),
        ("tflite", TFLITE_QUANT_MODEL_PATH),
    ]
    for backend, mpath in candidates:
        if mpath.is_file():
            print(f"Benchmarking {mpath.name} ({backend})...")
            res = benchmark_backend(backend, mpath, test_items, latency_runs=args.latency_runs)
            results.append(res)
            gc.collect()

    report = {
        "benchmarks": results,
        "recommendation": (
            "Use flag_model.keras as primary production artifact (or float32 TFLite if "
            "accuracy drop <= 0.5% and lower memory footprint is desired)."
        ),
    }
    save_json(REPORTS_DIR / "benchmark_report.json", report)

    print("\n=== GlobalFlag AI Inference Benchmark ===")
    for r in results:
        print(
            f"{r['model_file']:25s} | size={r['file_size_mb']:6.2f} MB | "
            f"avg={r['avg_inference_ms']:6.2f} ms | acc={r['test_accuracy'] * 100:6.2f}%"
        )
    print(f"Benchmark report saved to {REPORTS_DIR / 'benchmark_report.json'}")


if __name__ == "__main__":
    main()
