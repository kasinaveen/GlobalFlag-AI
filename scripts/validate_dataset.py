"""Dataset validation, deduplication audit, and summary report script."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_DIR,
    PHASH_NEAR_DUPLICATE_THRESHOLD,
    RAW_DATASET_DIR,
    VALIDATION_REPORT_PATH,
)
from src.countries import (
    COUNTRIES,
    SIMILAR_FLAG_PAIRS,
    get_country_by_code,
    get_folder_to_country,
)
from src.dataset_utils import (
    compute_image_hashes,
    list_class_images,
    phash_distance,
    save_json,
)
from src.preprocessing import ImageValidationError


def validate_raw_dataset(
    raw_dir: Path = RAW_DATASET_DIR,
    quarantine_invalid: bool = False,
    min_recommended: int = 8,
    min_splittable: int = 3,
) -> Dict[str, Any]:
    """Validate raw dataset folders, integrity, labels, and duplicates."""
    folder_to_country = get_folder_to_country()
    expected_folders = set(folder_to_country.keys())

    class_files = list_class_images(raw_dir)
    actual_folders = set(class_files.keys())

    unknown_folders = sorted(actual_folders - expected_folders)
    missing_folders = sorted(expected_folders - actual_folders)

    corrupted_files: List[Dict[str, str]] = []
    valid_records: List[Dict[str, Any]] = []
    per_class_valid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    quarantine_dir = DATASET_DIR / "quarantine"

    for folder, paths in class_files.items():
        if folder not in expected_folders:
            continue
        for img_path in paths:
            try:
                sha, phash, dims = compute_image_hashes(img_path)
                rec = {
                    "folder": folder,
                    "filename": img_path.name,
                    "path": str(img_path),
                    "sha256": sha,
                    "phash": phash,
                    "phash_int": int(phash, 16),
                    "width": dims[0],
                    "height": dims[1],
                }
                valid_records.append(rec)
                per_class_valid[folder].append(rec)
            except ImageValidationError as exc:
                corrupted_files.append(
                    {"folder": folder, "filename": img_path.name, "error": str(exc)}
                )
                if quarantine_invalid:
                    dest_dir = quarantine_dir / folder
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(img_path), str(dest_dir / img_path.name))

    # Exact duplicate detection (SHA-256)
    sha_index: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for rec in valid_records:
        sha_index[rec["sha256"]].append(
            {"folder": rec["folder"], "filename": rec["filename"]}
        )

    exact_duplicates_within: List[Dict[str, Any]] = []
    exact_duplicates_cross: List[Dict[str, Any]] = []
    for sha, occurrences in sha_index.items():
        if len(occurrences) > 1:
            folders = {o["folder"] for o in occurrences}
            entry = {"sha256": sha, "occurrences": occurrences}
            if len(folders) == 1:
                exact_duplicates_within.append(entry)
            else:
                exact_duplicates_cross.append(entry)

    # Near-duplicate detection (perceptual hash)
    near_duplicates_within: List[Dict[str, Any]] = []
    for folder, recs in per_class_valid.items():
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if recs[i]["sha256"] == recs[j]["sha256"]:
                    continue
                dist = phash_distance(recs[i]["phash"], recs[j]["phash"])
                if dist <= PHASH_NEAR_DUPLICATE_THRESHOLD:
                    near_duplicates_within.append(
                        {
                            "folder": folder,
                            "file_a": recs[i]["filename"],
                            "file_b": recs[j]["filename"],
                            "phash_distance": dist,
                        }
                    )

    # Cross-class perceptual near-duplicates (e.g. identical flags like Chad/Romania)
    near_duplicates_cross: List[Dict[str, Any]] = []
    if len(valid_records) <= 6000:
        for i in range(len(valid_records)):
            rec_a = valid_records[i]
            ph_a = rec_a["phash_int"]
            folder_a = rec_a["folder"]
            for j in range(i + 1, len(valid_records)):
                rec_b = valid_records[j]
                if folder_a == rec_b["folder"]:
                    continue
                dist = (ph_a ^ rec_b["phash_int"]).bit_count()
                if dist <= PHASH_NEAR_DUPLICATE_THRESHOLD:
                    near_duplicates_cross.append(
                        {
                            "folder_a": rec_a["folder"],
                            "file_a": rec_a["filename"],
                            "folder_b": rec_b["folder"],
                            "file_b": rec_b["filename"],
                            "phash_distance": dist,
                        }
                    )

    per_country_counts: Dict[str, int] = {}
    underrepresented: List[Dict[str, Any]] = []
    unsplittable: List[Dict[str, Any]] = []

    for folder in sorted(expected_folders):
        count = len(per_class_valid.get(folder, []))
        per_country_counts[folder] = count
        info = folder_to_country[folder]
        if count < min_splittable:
            unsplittable.append(
                {"code": info.code, "name": info.name, "folder": folder, "count": count}
            )
        if count < min_recommended:
            underrepresented.append(
                {"code": info.code, "name": info.name, "folder": folder, "count": count}
            )

    code_map = get_country_by_code()
    folder_by_code = {c.code: f for f, c in folder_to_country.items()}
    similar_pair_coverage = []
    for code_a, code_b in SIMILAR_FLAG_PAIRS:
        fa = folder_by_code[code_a]
        fb = folder_by_code[code_b]
        similar_pair_coverage.append(
            {
                "pair": f"{code_map[code_a].name} ({code_a}) vs {code_map[code_b].name} ({code_b})",
                "count_a": per_country_counts.get(fa, 0),
                "count_b": per_country_counts.get(fb, 0),
            }
        )

    counts_list = list(per_country_counts.values())
    summary = {
        "configured_countries": len(COUNTRIES),
        "countries_with_images": sum(1 for c in counts_list if c > 0),
        "missing_country_folders": missing_folders,
        "unknown_folders": unknown_folders,
        "total_valid_images": len(valid_records),
        "corrupted_images_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "exact_duplicates_within_count": len(exact_duplicates_within),
        "exact_duplicates_cross_count": len(exact_duplicates_cross),
        "near_duplicates_within_count": len(near_duplicates_within),
        "near_duplicates_cross_count": len(near_duplicates_cross),
        "min_images_per_country": min(counts_list) if counts_list else 0,
        "max_images_per_country": max(counts_list) if counts_list else 0,
        "mean_images_per_country": round(sum(counts_list) / len(counts_list), 2)
        if counts_list
        else 0.0,
        "underrepresented_threshold": min_recommended,
        "underrepresented_count": len(underrepresented),
        "underrepresented_classes": underrepresented,
        "unsplittable_threshold": min_splittable,
        "unsplittable_count": len(unsplittable),
        "unsplittable_classes": unsplittable,
        "similar_flag_pair_coverage": similar_pair_coverage,
        "exact_duplicates_within": exact_duplicates_within,
        "exact_duplicates_cross": exact_duplicates_cross,
        "near_duplicates_within": near_duplicates_within[:100],
        "near_duplicates_cross": near_duplicates_cross[:100],
        "per_country_counts": per_country_counts,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate GlobalFlag AI raw dataset.")
    parser.add_argument(
        "--quarantine-invalid",
        action="store_true",
        help="Move corrupted/unreadable files out of raw dataset into dataset/quarantine.",
    )
    parser.add_argument(
        "--min-recommended",
        type=int,
        default=8,
        help="Minimum recommended images per country (default: 8).",
    )
    args = parser.parse_args()

    report = validate_raw_dataset(
        quarantine_invalid=args.quarantine_invalid,
        min_recommended=args.min_recommended,
    )
    save_json(VALIDATION_REPORT_PATH, report)

    print("=== GlobalFlag AI Dataset Validation Summary ===")
    print(f"Configured countries : {report['configured_countries']}")
    print(f"Countries with data  : {report['countries_with_images']}")
    print(f"Total valid images   : {report['total_valid_images']}")
    print(f"Corrupted images     : {report['corrupted_images_count']}")
    print(
        f"Min / Mean / Max     : {report['min_images_per_country']} / "
        f"{report['mean_images_per_country']} / {report['max_images_per_country']}"
    )
    print(f"Exact dupes (within) : {report['exact_duplicates_within_count']}")
    print(f"Near dupes (within)  : {report['near_duplicates_within_count']}")
    print(f"Near dupes (cross)   : {report['near_duplicates_cross_count']}")
    print(
        f"Underrepresented (<{args.min_recommended}): {report['underrepresented_count']} countries"
    )
    print(f"Report written to    : {VALIDATION_REPORT_PATH}")


if __name__ == "__main__":
    main()
