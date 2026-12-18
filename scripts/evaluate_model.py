"""Comprehensive evaluation script for GlobalFlag AI on the untouched test split.

Computes:
- Overall & Top-3 accuracy
- Macro/weighted & per-country precision, recall, F1-score
- Confusion matrix & top confused country pairs
- Dedicated visually similar flag pair evaluation
- Confidence calibration (Expected Calibration Error & reliability bins)
- Stress tests on unseen test images (low resolution, rotation, partial occlusion,
  and out-of-distribution non-flag rejection checks)
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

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
)
from src.countries import SIMILAR_FLAG_PAIRS, get_country_by_code
from src.dataset_utils import list_class_images, load_json, save_json
from src.prediction import FlagPredictor
from src.preprocessing import PAD_COLOR_RGB, preprocess_image_for_inference, validate_and_load_image


def compute_ece(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10
) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability metrics."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    bins_report: List[Dict[str, Any]] = []

    for i in range(n_bins):
        low, high = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        count = int(np.sum(mask))
        if count == 0:
            bins_report.append(
                {
                    "bin": f"[{low:.1f}, {high:.1f}]",
                    "count": 0,
                    "avg_confidence": None,
                    "empirical_accuracy": None,
                    "gap": None,
                }
            )
            continue
        avg_conf = float(np.mean(confidences[mask]))
        emp_acc = float(np.mean(correct[mask]))
        gap = abs(avg_conf - emp_acc)
        ece += (count / max(1, n)) * gap
        bins_report.append(
            {
                "bin": f"[{low:.1f}, {high:.1f}]",
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(emp_acc, 4),
                "gap": round(gap, 4),
            }
        )
    return round(float(ece), 4), bins_report


def run_stress_checks(
    predictor: FlagPredictor,
    sample_items: List[Tuple[Path, int]],
    max_samples: int = 100,
) -> Dict[str, Any]:
    """Evaluate robustness under degraded conditions and OOD non-flag inputs."""
    subset = sample_items[:max_samples]
    if not subset:
        return {}

    low_res_correct = 0
    rotated_correct = 0
    occluded_correct = 0

    for img_path, true_idx in subset:
        img = validate_and_load_image(img_path)
        try:
            # 1. Low resolution (48x48 downscale)
            small = img.resize((48, 48), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            small.save(buf, format="PNG")
            tensor = preprocess_image_for_inference(buf.getvalue(), target_size=IMAGE_SIZE)
            probs = predictor.predict_from_tensor(tensor)
            if int(np.argmax(probs)) == true_idx:
                low_res_correct += 1
            small.close()

            # 2. Rotated (+15 degrees)
            rot = img.rotate(15, resample=Image.Resampling.BICUBIC, fillcolor=PAD_COLOR_RGB)
            buf2 = io.BytesIO()
            rot.save(buf2, format="PNG")
            tensor2 = preprocess_image_for_inference(buf2.getvalue(), target_size=IMAGE_SIZE)
            probs2 = predictor.predict_from_tensor(tensor2)
            if int(np.argmax(probs2)) == true_idx:
                rotated_correct += 1
            rot.close()

            # 3. Partial occlusion / fold simulation (25% corner shadowed/occluded)
            occ = img.copy()
            draw = ImageDraw.Draw(occ)
            w, h = occ.size
            draw.polygon([(0, h), (int(w * 0.45), h), (0, int(h * 0.45))], fill=(35, 35, 35))
            buf3 = io.BytesIO()
            occ.save(buf3, format="PNG")
            tensor3 = preprocess_image_for_inference(buf3.getvalue(), target_size=IMAGE_SIZE)
            probs3 = predictor.predict_from_tensor(tensor3)
            if int(np.argmax(probs3)) == true_idx:
                occluded_correct += 1
            occ.close()
        finally:
            img.close()

    # 4. Out-of-distribution non-flag images (random noise, solid color, gradient)
    rng = np.random.default_rng(42)
    ood_inputs = []
    # Random noise image
    ood_inputs.append(("random_noise", Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))))
    # Solid gray image
    ood_inputs.append(("solid_gray", Image.new("RGB", (224, 224), (120, 120, 120))))
    # Natural-like diagonal gradient
    grad = np.zeros((224, 224, 3), dtype=np.uint8)
    for y in range(224):
        grad[y, :, 1] = int(y * 255 / 224)
        grad[y, :, 2] = 100
    ood_inputs.append(("gradient", Image.fromarray(grad)))

    ood_results = []
    for label, ood_img in ood_inputs:
        buf = io.BytesIO()
        ood_img.save(buf, format="PNG")
        res = predictor.predict(buf.getvalue(), filename=f"{label}.png")
        ood_results.append(
            {
                "input": label,
                "status": res["status"],
                "identified": res["identified"],
                "top1_confidence_percent": res["confidence_percent"],
                "message": res["message"],
            }
        )
        ood_img.close()

    n = len(subset)
    return {
        "samples_tested": n,
        "low_resolution_48px_accuracy": round(low_res_correct / n, 4),
        "rotated_15deg_accuracy": round(rotated_correct / n, 4),
        "partially_occluded_accuracy": round(occluded_correct / n, 4),
        "ood_non_flag_checks": ood_results,
    }


def evaluate_model(
    model_path: Path = MODEL_PATH,
    test_dir: Path = TEST_DIR,
    backend: str = "keras",
) -> Dict[str, Any]:
    """Evaluate trained model on untouched test split and write reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    predictor = FlagPredictor(
        model_path=model_path,
        class_names_path=CLASS_NAMES_PATH,
        metadata_path=METADATA_PATH,
        backend=backend,
    )

    class_entries = predictor.class_entries
    folder_to_idx = {c["folder"]: c["index"] for c in class_entries}
    code_to_idx = {c["code"]: c["index"] for c in class_entries}

    test_files_by_folder = list_class_images(test_dir)
    test_items: List[Tuple[Path, int]] = []
    for folder, paths in test_files_by_folder.items():
        if folder not in folder_to_idx:
            continue
        idx = folder_to_idx[folder]
        for p in paths:
            test_items.append((p, idx))

    if not test_items:
        raise RuntimeError(f"No test images found under {test_dir}")

    y_true: List[int] = []
    y_pred: List[int] = []
    all_probs: List[np.ndarray] = []
    top3_hits = 0
    uncertain_count = 0
    unidentifiable_count = 0

    for img_path, true_idx in test_items:
        tensor = preprocess_image_for_inference(img_path, target_size=predictor.target_size)
        probs = predictor.predict_from_tensor(tensor)
        interp = predictor.interpret_probabilities(probs)
        del tensor

        pred_idx = int(np.argmax(probs))
        top3 = np.argsort(probs)[::-1][:3]
        if true_idx in top3:
            top3_hits += 1
        if interp["status"] == "uncertain":
            uncertain_count += 1
        elif interp["status"] == "unidentifiable":
            unidentifiable_count += 1

        y_true.append(true_idx)
        y_pred.append(pred_idx)
        all_probs.append(probs)

    y_true_arr = np.array(y_true, dtype=np.int64)
    y_pred_arr = np.array(y_pred, dtype=np.int64)
    probs_matrix = np.vstack(all_probs)
    top1_confs = np.max(probs_matrix, axis=1)
    correct_flags = (y_true_arr == y_pred_arr).astype(np.float64)

    overall_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    top3_acc = float(top3_hits / len(y_true_arr))

    labels_all = list(range(len(class_entries)))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_all, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_all, average="weighted", zero_division=0
    )
    p_per, r_per, f1_per, sup_per = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_all, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_all)

    # Save per-country metrics CSV & list
    per_country_metrics: List[Dict[str, Any]] = []
    csv_path = REPORTS_DIR / "per_country_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "code", "country", "support", "precision", "recall", "f1_score"])
        for idx, entry in enumerate(class_entries):
            row = {
                "index": idx,
                "code": entry["code"],
                "country": entry["name"],
                "support": int(sup_per[idx]),
                "precision": round(float(p_per[idx]), 4),
                "recall": round(float(r_per[idx]), 4),
                "f1_score": round(float(f1_per[idx]), 4),
            }
            per_country_metrics.append(row)
            writer.writerow(
                [row["index"], row["code"], row["country"], row["support"], row["precision"], row["recall"], row["f1_score"]]
            )

    # Most confused pairs (off-diagonal counts > 0)
    confused_pairs: List[Dict[str, Any]] = []
    for i in range(len(class_entries)):
        for j in range(len(class_entries)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_country": class_entries[i]["name"],
                        "true_code": class_entries[i]["code"],
                        "predicted_country": class_entries[j]["name"],
                        "predicted_code": class_entries[j]["code"],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    # Dedicated similar-flag pair evaluation
    code_map = get_country_by_code()
    similar_pair_results: List[Dict[str, Any]] = []
    similar_total = 0
    similar_correct = 0
    similar_mutual_confusions = 0

    for code_a, code_b in SIMILAR_FLAG_PAIRS:
        if code_a not in code_to_idx or code_b not in code_to_idx:
            similar_pair_results.append(
                {
                    "pair": f"{code_map[code_a].name} vs {code_map[code_b].name}",
                    "codes": [code_a, code_b],
                    "status": "incomplete_classes",
                }
            )
            continue
        idx_a = code_to_idx[code_a]
        idx_b = code_to_idx[code_b]
        mask_a = y_true_arr == idx_a
        mask_b = y_true_arr == idx_b
        sup_a = int(np.sum(mask_a))
        sup_b = int(np.sum(mask_b))
        corr_a = int(np.sum(y_pred_arr[mask_a] == idx_a)) if sup_a else 0
        corr_b = int(np.sum(y_pred_arr[mask_b] == idx_b)) if sup_b else 0
        a_as_b = int(cm[idx_a, idx_b])
        b_as_a = int(cm[idx_b, idx_a])

        pair_sup = sup_a + sup_b
        pair_corr = corr_a + corr_b
        similar_total += pair_sup
        similar_correct += pair_corr
        similar_mutual_confusions += a_as_b + b_as_a

        similar_pair_results.append(
            {
                "pair": f"{code_map[code_a].name} ({code_a}) vs {code_map[code_b].name} ({code_b})",
                "codes": [code_a, code_b],
                "support_a": sup_a,
                "correct_a": corr_a,
                "accuracy_a": round(corr_a / sup_a, 4) if sup_a else None,
                "support_b": sup_b,
                "correct_b": corr_b,
                "accuracy_b": round(corr_b / sup_b, 4) if sup_b else None,
                "pair_accuracy": round(pair_corr / pair_sup, 4) if pair_sup else None,
                "confused_a_as_b": a_as_b,
                "confused_b_as_a": b_as_a,
            }
        )

    similar_summary = {
        "evaluated_pairs": len(SIMILAR_FLAG_PAIRS),
        "total_similar_samples": similar_total,
        "overall_similar_accuracy": round(similar_correct / similar_total, 4)
        if similar_total
        else None,
        "mutual_confusions": similar_mutual_confusions,
        "pairs": similar_pair_results,
    }
    save_json(REPORTS_DIR / "similar_flags_report.json", similar_summary)

    # Confidence calibration
    ece, calibration_bins = compute_ece(top1_confs, correct_flags)

    # Stress & OOD checks on unseen test images
    stress_results = run_stress_checks(predictor, test_items, max_samples=min(80, len(test_items)))

    # Save compressed confusion matrix separately to keep main JSON readable
    np.save(REPORTS_DIR / "confusion_matrix.npy", cm)

    eval_report = {
        "backend": backend,
        "model_path": str(model_path),
        "num_classes": len(class_entries),
        "test_samples": len(y_true_arr),
        "metrics": {
            "overall_accuracy": round(overall_acc, 4),
            "top3_accuracy": round(top3_acc, 4),
            "macro_precision": round(float(p_macro), 4),
            "macro_recall": round(float(r_macro), 4),
            "macro_f1": round(float(f1_macro), 4),
            "weighted_precision": round(float(p_weighted), 4),
            "weighted_recall": round(float(r_weighted), 4),
            "weighted_f1": round(float(f1_weighted), 4),
        },
        "prediction_status_distribution": {
            "confident": len(y_true_arr) - uncertain_count - unidentifiable_count,
            "uncertain": uncertain_count,
            "unidentifiable": unidentifiable_count,
        },
        "calibration": {
            "expected_calibration_error_ece": ece,
            "mean_top1_confidence": round(float(np.mean(top1_confs)), 4),
            "bins": calibration_bins,
            "note": "Softmax probabilities are not guarantees of real-world correctness.",
        },
        "similar_flags_summary": {
            "overall_similar_accuracy": similar_summary["overall_similar_accuracy"],
            "mutual_confusions": similar_mutual_confusions,
            "report_file": "reports/similar_flags_report.json",
        },
        "top_confused_pairs": confused_pairs[:30],
        "stress_and_ood_tests": stress_results,
    }
    save_json(REPORTS_DIR / "evaluation_report.json", eval_report)
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GlobalFlag AI on the unseen test split.")
    parser.add_argument("--backend", choices=["keras", "tflite"], default="keras")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    report = evaluate_model(model_path=args.model_path, backend=args.backend)
    m = report["metrics"]
    print("=== GlobalFlag AI Test Evaluation Summary ===")
    print(f"Test samples       : {report['test_samples']} across {report['num_classes']} classes")
    print(f"Overall accuracy   : {m['overall_accuracy'] * 100:.2f}%")
    print(f"Top-3 accuracy     : {m['top3_accuracy'] * 100:.2f}%")
    print(f"Macro F1           : {m['macro_f1']:.4f}")
    print(f"Weighted F1        : {m['weighted_f1']:.4f}")
    print(f"Calibration ECE    : {report['calibration']['expected_calibration_error_ece']:.4f}")
    sim = report["similar_flags_summary"]
    if sim["overall_similar_accuracy"] is not None:
        print(
            f"Similar-flag acc   : {sim['overall_similar_accuracy'] * 100:.2f}% "
            f"(mutual confusions: {sim['mutual_confusions']})"
        )
    print(f"Full report saved  : {REPORTS_DIR / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
