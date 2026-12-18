"""Phase A: Comprehensive Dataset Audit & Weak-Class Classification Report.

Inspects dataset/train, dataset/validation, dataset/test, dataset/curated_manifest.json,
reports/per_country_metrics.csv, reports/confusion_matrix.npy, and static/flags/*.png
without modifying or deleting any existing data or starting model training.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import imagehash
import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CURATED_MANIFEST_PATH,
    PHASH_NEAR_DUPLICATE_THRESHOLD,
    REPORTS_DIR,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)
from src.countries import COUNTRIES, get_folder_name, get_folder_to_country
from src.dataset_utils import load_json, phash_distance, save_json
from src.prediction import FlagPredictor
from src.preprocessing import preprocess_image_for_inference

SUSPICIOUS_TITLE_PATTERNS = (
    r"\bclub\b",
    r"\bfc\b",
    r"\bdistrict\b",
    r"\bcounty\b",
    r"\bprovince\b",
    r"\boblast\b",
    r"\bmunicipality\b",
    r"\bregion\b",
    r"\bparish\b",
    r"\btown\b",
    r"\bfootball\b",
    r"\bsoccer\b",
    r"\byacht\b",
    r"\bcarrier\b",
    r"\bvessel\b",
    r"\bpanoramio\b",
    r"\bcarioca\b",
    r"\bfahne\b",
    r"\btattoo\b",
    r"\bjersey\b",
    r"\bshirt\b",
    r"\bcake\b",
    r"\bmap\b",
    r"\bstamp\b",
    r"\bairlines\b",
    r"\bteam\b",
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _classify_source(filename: str) -> str:
    if filename.startswith("aug_"):
        return "train_augmented"
    if "_official_flagcdn" in filename:
        return "official_flagcdn"
    ext = Path(filename).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "real_photo_jpg"
    return "illustration_png_webp"


def audit_splits() -> Dict[str, Any]:
    """Audit train, validation, and test splits for counts, corruption, duplicates, dimensions, sources, and leakage."""
    curated_manifest = load_json(CURATED_MANIFEST_PATH, default={}) or {}
    manifest_countries = curated_manifest.get("countries", {})
    folder_to_country = get_folder_to_country()

    title_lookup: Dict[Tuple[str, str], str] = {}
    phash_lookup: Dict[Tuple[str, str], str] = {}
    for folder, cinfo in manifest_countries.items():
        for rec in cinfo.get("records", []):
            if rec.get("title"):
                title_lookup[(folder, rec["filename"])] = rec["title"]
            if rec.get("phash"):
                phash_lookup[(folder, rec["filename"])] = rec["phash"]

    splits = {"train": TRAIN_DIR, "validation": VAL_DIR, "test": TEST_DIR}
    split_stats: Dict[str, Any] = {}
    sha_registry: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)  # sha -> [(split, folder, fn)]
    orig_phashes_by_folder: Dict[str, Dict[str, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    suspicious_labels: List[Dict[str, str]] = []
    corrupted: List[Dict[str, str]] = []

    all_country_names: Dict[str, List[str]] = {}
    for c in COUNTRIES:
        f = get_folder_name(c)
        all_country_names[f] = [c.name.lower()] + [a.lower() for a in c.aliases]

    for split_name, split_dir in splits.items():
        per_country_total: Dict[str, int] = {}
        per_country_orig: Dict[str, int] = {}
        per_country_aug: Dict[str, int] = {}
        source_dist: Counter = Counter()
        widths: List[int] = []
        heights: List[int] = []
        aspect_ratios: List[float] = []
        valid_count = 0

        for folder in sorted(folder_to_country.keys()):
            cdir = split_dir / folder
            files = sorted(p for p in cdir.iterdir() if p.is_file()) if cdir.is_dir() else []
            n_tot = 0
            n_orig = 0
            n_aug = 0
            for p in files:
                raw = p.read_bytes()
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.verify()
                    with Image.open(io.BytesIO(raw)) as im2:
                        w, h = im2.size
                        ph = phash_lookup.get((folder, p.name))
                        if ph is None and not p.name.startswith("aug_"):
                            ph = str(imagehash.phash(im2.convert("RGB")))
                except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
                    corrupted.append({"split": split_name, "folder": folder, "filename": p.name, "error": str(exc)})
                    continue

                valid_count += 1
                n_tot += 1
                widths.append(w)
                heights.append(h)
                aspect_ratios.append(round(w / max(1, h), 3))

                src_cat = _classify_source(p.name)
                source_dist[src_cat] += 1
                if src_cat == "train_augmented":
                    n_aug += 1
                else:
                    n_orig += 1
                    if ph:
                        orig_phashes_by_folder[folder][split_name].append((p.name, ph))

                sha = _sha256_bytes(raw)
                sha_registry[sha].append((split_name, folder, p.name))

                # Check title suspiciousness on non-augmented files
                title = title_lookup.get((folder, p.name), "")
                if title:
                    tlow = title.lower()
                    matched_pat = next((pat for pat in SUSPICIOUS_TITLE_PATTERNS if re.search(pat, tlow)), None)
                    own_names = all_country_names[folder]
                    has_own = any(n in tlow for n in own_names)
                    other_hit = None
                    if not has_own:
                        for of, onames in all_country_names.items():
                            if of != folder and any(re.search(r"\b" + re.escape(on) + r"\b", tlow) for on in onames if len(on) >= 4):
                                other_hit = of
                                break
                    # Check multi-flag "X and Y" titles
                    if " and " in tlow and not has_own:
                        matched_pat = matched_pat or "multi_country_and"
                    if matched_pat or other_hit:
                        suspicious_labels.append(
                            {
                                "split": split_name,
                                "folder": folder,
                                "filename": p.name,
                                "title": title,
                                "reason": other_hit or matched_pat or "suspicious",
                            }
                        )

            per_country_total[folder] = n_tot
            per_country_orig[folder] = n_orig
            per_country_aug[folder] = n_aug

        orig_vals = list(per_country_orig.values())
        tot_vals = list(per_country_total.values())
        split_stats[split_name] = {
            "total_valid_images": valid_count,
            "countries_present": sum(1 for v in tot_vals if v > 0),
            "per_country_total": {
                "min": min(tot_vals),
                "mean": round(float(np.mean(tot_vals)), 2),
                "max": max(tot_vals),
            },
            "per_country_original": {
                "min": min(orig_vals),
                "mean": round(float(np.mean(orig_vals)), 2),
                "max": max(orig_vals),
                "std": round(float(np.std(orig_vals)), 2),
                "le_3_count": sum(1 for v in orig_vals if v <= 3),
                "le_3_classes": [k for k, v in sorted(per_country_orig.items()) if v <= 3],
            },
            "source_distribution": dict(source_dist),
            "dimensions": {
                "width_min": min(widths) if widths else 0,
                "width_mean": round(float(np.mean(widths)), 1) if widths else 0,
                "width_max": max(widths) if widths else 0,
                "height_min": min(heights) if heights else 0,
                "height_mean": round(float(np.mean(heights)), 1) if heights else 0,
                "height_max": max(heights) if heights else 0,
                "aspect_ratio_min": min(aspect_ratios) if aspect_ratios else 0,
                "aspect_ratio_median": round(float(np.median(aspect_ratios)), 3) if aspect_ratios else 0,
                "aspect_ratio_max": max(aspect_ratios) if aspect_ratios else 0,
            },
            "per_country_orig_counts": per_country_orig,
        }

    # Exact SHA-256 duplicates within or across splits
    exact_within_split: List[Dict[str, Any]] = []
    exact_cross_split_leakage: List[Dict[str, Any]] = []
    for sha, occs in sha_registry.items():
        if len(occs) > 1:
            splits_set = {s for s, _, _ in occs}
            entry = {"sha256": sha, "occurrences": [{"split": s, "folder": f, "filename": fn} for s, f, fn in occs]}
            if len(splits_set) > 1:
                exact_cross_split_leakage.append(entry)
            else:
                exact_within_split.append(entry)

    # Near-duplicate leakage check across splits within each country (pHash <= threshold)
    near_dup_cross_split: List[Dict[str, Any]] = []
    for folder, by_split in orig_phashes_by_folder.items():
        pairs_to_check = [("train", "validation"), ("train", "test"), ("validation", "test")]
        for sp_a, sp_b in pairs_to_check:
            for fn_a, ph_a in by_split.get(sp_a, []):
                for fn_b, ph_b in by_split.get(sp_b, []):
                    d = phash_distance(ph_a, ph_b)
                    if d <= PHASH_NEAR_DUPLICATE_THRESHOLD:
                        near_dup_cross_split.append(
                            {
                                "folder": folder,
                                "split_a": sp_a,
                                "file_a": fn_a,
                                "split_b": sp_b,
                                "file_b": fn_b,
                                "phash_distance": d,
                            }
                        )

    # Training vs Test domain shift summary
    tr_src = split_stats["train"]["source_distribution"]
    te_src = split_stats["test"]["source_distribution"]
    tr_tot = max(1, split_stats["train"]["total_valid_images"])
    te_tot = max(1, split_stats["test"]["total_valid_images"])

    domain_shift = {
        "train_pct_real_jpg": round(tr_src.get("real_photo_jpg", 0) / tr_tot * 100, 1),
        "train_pct_illustrations_and_flagcdn": round(
            (tr_src.get("official_flagcdn", 0) + tr_src.get("illustration_png_webp", 0)) / tr_tot * 100, 1
        ),
        "train_pct_synthetic_augmented": round(tr_src.get("train_augmented", 0) / tr_tot * 100, 1),
        "test_pct_real_jpg": round(te_src.get("real_photo_jpg", 0) / te_tot * 100, 1),
        "test_pct_illustrations": round(te_src.get("illustration_png_webp", 0) / te_tot * 100, 1),
        "test_pct_official_flagcdn": round(te_src.get("official_flagcdn", 0) / te_tot * 100, 1),
    }

    report = {
        "corrupted_images_count": len(corrupted),
        "corrupted_images": corrupted,
        "exact_duplicates_within_split_count": len(exact_within_split),
        "exact_duplicates_cross_split_leakage_count": len(exact_cross_split_leakage),
        "exact_duplicates_cross_split_leakage": exact_cross_split_leakage,
        "near_duplicates_cross_split_leakage_count": len(near_dup_cross_split),
        "near_duplicates_cross_split_leakage": near_dup_cross_split,
        "suspicious_labels_count": len(suspicious_labels),
        "suspicious_labels": suspicious_labels,
        "domain_shift_train_vs_test": domain_shift,
        "splits": split_stats,
    }
    save_json(REPORTS_DIR / "phase2_data_audit_report.json", report)
    return report


def generate_weak_classes_report(data_audit: Dict[str, Any]) -> Dict[str, Any]:
    """Combine per_country_metrics.csv, confusion_matrix.npy, and official artwork accuracy."""
    metrics_rows: List[Dict[str, Any]] = []
    with (REPORTS_DIR / "per_country_metrics.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            metrics_rows.append(
                {
                    "index": int(row["index"]),
                    "code": row["code"],
                    "country": row["country"],
                    "support": int(row["support"]),
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1_score": float(row["f1_score"]),
                }
            )

    cm = np.load(REPORTS_DIR / "confusion_matrix.npy")
    pred = FlagPredictor(enable_flag_validation=False)
    train_orig_counts = data_audit["splits"]["train"]["per_country_orig_counts"]
    folder_by_code = {c["code"]: c["folder"] for c in pred.class_entries}

    # Evaluate clean official artwork (static/flags/*.png) per country
    artwork_scores: Dict[str, Dict[str, Any]] = {}
    for entry in pred.class_entries:
        code = entry["code"]
        p = PROJECT_ROOT / "static" / "flags" / f"{code}.png"
        t = preprocess_image_for_inference(p.read_bytes(), filename=p.name, target_size=pred.target_size)
        probs = pred.predict_from_tensor(t)
        top1_idx = int(np.argmax(probs))
        artwork_scores[code] = {
            "artwork_correct": top1_idx == entry["index"],
            "artwork_pred_code": pred.class_entries[top1_idx]["code"],
            "artwork_confidence": round(float(probs[top1_idx]), 4),
        }

    enriched: List[Dict[str, Any]] = []
    good_art_bad_real: List[Dict[str, Any]] = []
    for row in metrics_rows:
        code = row["code"]
        folder = folder_by_code[code]
        orig_tr = train_orig_counts.get(folder, 0)
        art = artwork_scores[code]
        item = {
            **row,
            "folder": folder,
            "train_original_images": orig_tr,
            "artwork_correct": art["artwork_correct"],
            "artwork_confidence": art["artwork_confidence"],
            "artwork_pred_code": art["artwork_pred_code"],
        }
        enriched.append(item)
        if art["artwork_correct"] and art["artwork_confidence"] >= 0.70 and row["recall"] == 0.0:
            good_art_bad_real.append(item)

    # Weakest classes ranked by: recall (asc), f1_score (asc), precision (asc), train_original_images (asc)
    weak_sorted = sorted(
        enriched,
        key=lambda x: (x["recall"], x["f1_score"], x["precision"], x["train_original_images"]),
    )

    # Top confused pairs from confusion matrix
    confused_pairs: List[Dict[str, Any]] = []
    n_cls = len(pred.class_entries)
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_code": pred.class_entries[i]["code"],
                        "true_country": pred.class_entries[i]["name"],
                        "pred_code": pred.class_entries[j]["code"],
                        "pred_country": pred.class_entries[j]["name"],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    zero_recall_count = sum(1 for x in enriched if x["recall"] == 0.0)
    zero_precision_count = sum(1 for x in enriched if x["precision"] == 0.0)

    report = {
        "total_classes": len(enriched),
        "artwork_top1_correct_count": sum(1 for v in artwork_scores.values() if v["artwork_correct"]),
        "zero_test_recall_classes_count": zero_recall_count,
        "zero_test_precision_classes_count": zero_precision_count,
        "good_on_artwork_zero_on_real_test_count": len(good_art_bad_real),
        "good_on_artwork_zero_on_real_test": good_art_bad_real[:40],
        "top_20_weakest_classes": weak_sorted[:20],
        "all_zero_recall_classes": [x["folder"] for x in enriched if x["recall"] == 0.0],
        "top_25_confused_pairs": confused_pairs[:25],
    }
    save_json(REPORTS_DIR / "phase2_weak_classes_report.json", report)
    return report


def main() -> None:
    print("=== Phase A: Auditing Dataset Splits ===")
    data_audit = audit_splits()
    print(f"Corrupted images     : {data_audit['corrupted_images_count']}")
    print(f"Exact cross-split    : {data_audit['exact_duplicates_cross_split_leakage_count']}")
    print(f"Near-dup cross-split : {data_audit['near_duplicates_cross_split_leakage_count']}")
    print(f"Suspicious labels    : {data_audit['suspicious_labels_count']}")
    print(f"Domain shift         : {data_audit['domain_shift_train_vs_test']}")
    for sp, st in data_audit["splits"].items():
        print(f"  {sp:10s}: total={st['total_valid_images']:4d} | orig_per_class={st['per_country_original']} | sources={st['source_distribution']}")

    print("\n=== Phase A: Weak-Class Analysis ===")
    weak_rep = generate_weak_classes_report(data_audit)
    print(f"Artwork (195) top-1 correct : {weak_rep['artwork_top1_correct_count']}/195")
    print(f"Zero test recall classes    : {weak_rep['zero_test_recall_classes_count']}/195")
    print(f"Good artwork / 0% real test : {weak_rep['good_on_artwork_zero_on_real_test_count']}")
    print("Top 20 weakest classes:")
    for w in weak_rep["top_20_weakest_classes"]:
        print(
            f"  {w['folder']:32s} | tr_orig={w['train_original_images']:2d} | "
            f"sup={w['support']} rec={w['recall']:.2f} prec={w['precision']:.2f} | "
            f"art_ok={w['artwork_correct']} ({w['artwork_confidence']:.2f})"
        )


if __name__ == "__main__":
    main()
