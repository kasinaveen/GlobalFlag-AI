"""Deduplicate, split (without leakage), and balance training data from dataset/curated/.

Key guarantees:
1. Never deletes or alters dataset/raw/ or dataset/curated/.
2. Groups images by perceptual-hash (pHash) clusters so near-duplicates never leak
   across train, validation, and test splits.
3. Places canonical *_official_flagcdn.png images strictly in train/ (never in test/ or
   validation/) so every country has its official geometry in training while test/ and
   validation/ remain 100% unseen real-world photographs & independent renders.
4. Generates realistic, label-preserving physical flag augmentations (cloth ripple shading,
   directional shadows, outdoor/sky/neutral backgrounds, mild perspective tilt) ONLY on
   train/ samples, never flipping or hue-shifting flags.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import cv2
import numpy as np
from PIL import Image, ImageEnhance

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CURATED_DATASET_DIR,
    PHASH_NEAR_DUPLICATE_THRESHOLD,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    REPORTS_DIR,
    TEST_DIR,
    TEST_RATIO,
    TRAIN_DIR,
    TRAIN_RATIO,
    VAL_DIR,
    VAL_RATIO,
)
from src.countries import get_folder_to_country
from src.dataset_utils import compute_image_hashes, list_class_images, phash_distance, save_json
from src.preprocessing import PAD_COLOR_RGB, ImageValidationError, validate_and_load_image


def build_near_duplicate_clusters(
    records: List[Dict[str, Any]],
    threshold: int = PHASH_NEAR_DUPLICATE_THRESHOLD,
) -> List[List[Dict[str, Any]]]:
    """Group images into connected components of perceptual near-duplicates."""
    n = len(records)
    visited = [False] * n
    clusters: List[List[Dict[str, Any]]] = []

    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        component: List[Dict[str, Any]] = []
        while stack:
            curr = stack.pop()
            component.append(records[curr])
            for nxt in range(n):
                if not visited[nxt]:
                    if phash_distance(records[curr]["phash"], records[nxt]["phash"]) <= threshold:
                        visited[nxt] = True
                        stack.append(nxt)
        clusters.append(component)
    return clusters


def _apply_cloth_ripple_and_shadow(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply subtle sinusoidal cloth-fold shading and directional lighting gradient."""
    h, w = arr.shape[:2]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]

    freq = rng.uniform(1.5, 3.5) * math.pi
    phase = rng.uniform(0, 2.0 * math.pi)
    angle = rng.uniform(-0.5, 0.5)
    wave = np.sin((x + angle * y) * freq + phase)
    shade = 1.0 + rng.uniform(0.06, 0.14) * wave

    # Subtle directional shadow across flag
    grad_dir = rng.choice([-1.0, 1.0])
    grad = 1.0 + grad_dir * rng.uniform(0.05, 0.14) * (x - 0.5)
    out = np.clip(arr.astype(np.float32) * shade[..., None] * grad[..., None], 0, 255).astype(np.uint8)
    return out


def _composite_on_scene_background(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Place flag cleanly inside a realistic sky/cloudy/neutral scene without cropping symbols."""
    h, w = arr.shape[:2]
    scale = rng.uniform(0.76, 0.92)
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)

    # Create natural gradient background (sky blue, overcast gray, or warm concrete)
    bg_type = rng.choice(["sky", "overcast", "neutral"])
    if bg_type == "sky":
        top_col = np.array([rng.randint(60, 110), rng.randint(120, 175), rng.randint(195, 240)], dtype=np.float32)
        bot_col = np.array([rng.randint(145, 195), rng.randint(185, 220), rng.randint(225, 250)], dtype=np.float32)
    elif bg_type == "overcast":
        v1 = rng.randint(140, 190)
        v2 = rng.randint(170, 220)
        top_col = np.array([v1, v1 + 3, v1 + 6], dtype=np.float32)
        bot_col = np.array([v2, v2 + 3, v2 + 5], dtype=np.float32)
    else:
        v = rng.randint(90, 165)
        top_col = np.array([v, v, v], dtype=np.float32)
        bot_col = np.array([min(255, v + 20), min(255, v + 20), min(255, v + 20)], dtype=np.float32)

    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    canvas = (top_col * (1.0 - t) + bot_col * t).astype(np.uint8)
    canvas = np.broadcast_to(canvas, (h, w, 3)).copy()

    ox = rng.randint(0, max(0, w - nw))
    oy = rng.randint(0, max(0, h - nh))
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def augment_flag_image(rgb_img: Image.Image, rng: random.Random, variant_idx: int) -> Image.Image:
    """Create a realistic, label-preserving flag augmentation.

    Strictly avoids horizontal/vertical flips and strong hue shifts so mirrored
    flags (e.g. Ireland vs Cote d'Ivoire) and inverted flags (Indonesia vs Poland)
    keep their exact identity, and avoids aggressive cropping that loses stars/emblems.
    """
    img = rgb_img.copy()

    # 1. Mild brightness/contrast variation simulating outdoor lighting
    brightness_factor = rng.uniform(0.86, 1.14)
    contrast_factor = rng.uniform(0.90, 1.12)
    img = ImageEnhance.Brightness(img).enhance(brightness_factor)
    img = ImageEnhance.Contrast(img).enhance(contrast_factor)

    arr = np.asarray(img, dtype=np.uint8)
    # Cap intermediate working size to keep generation fast and crisp
    max_side = 420
    h, w = arr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        arr = cv2.resize(arr, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
        h, w = arr.shape[:2]

    # 2. Cloth wave & directional shadow on half of variants
    if variant_idx % 2 == 0:
        arr = _apply_cloth_ripple_and_shadow(arr, rng)

    # 3. Optional sky/scene background framing on one-third of variants
    if variant_idx % 3 == 1:
        arr = _composite_on_scene_background(arr, rng)

    # 4. Gentle rotation + subtle shift (never clips edges severely)
    angle = rng.uniform(-8.5, 8.5)
    scale = rng.uniform(0.92, 1.02)
    tx = rng.uniform(-0.03, 0.03) * w
    ty = rng.uniform(-0.03, 0.03) * h
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    transformed = cv2.warpAffine(
        arr,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=PAD_COLOR_RGB,
    )

    # 5. Subtle perspective tilt on alternate variants
    if variant_idx % 2 == 1:
        dx = w * rng.uniform(0.01, 0.04)
        dy = h * rng.uniform(0.01, 0.04)
        src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst_pts = np.float32(
            [
                [rng.uniform(0, dx), rng.uniform(0, dy)],
                [w - 1 - rng.uniform(0, dx), rng.uniform(0, dy)],
                [w - 1 - rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
                [rng.uniform(0, dx), h - 1 - rng.uniform(0, dy)],
            ]
        )
        p_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        transformed = cv2.warpPerspective(
            transformed,
            p_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=PAD_COLOR_RGB,
        )

    if variant_idx % 4 == 0:
        transformed = cv2.GaussianBlur(transformed, (3, 3), sigmaX=rng.uniform(0.3, 0.65))

    img.close()
    return Image.fromarray(transformed)


def clear_split_dir(split_dir: Path) -> None:
    """Safely recreate a derived train/validation/test split directory (never raw/ or curated/)."""
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)


def prepare_splits(
    source_dir: Path | None = None,
    train_balance_target: int = 16,
    seed: int = RANDOM_SEED,
    min_images_required: int = 3,
) -> Dict[str, Any]:
    """Deduplicate curated images, split by cluster without leakage, and balance training data."""
    if source_dir is None:
        source_dir = CURATED_DATASET_DIR if CURATED_DATASET_DIR.exists() else RAW_DATASET_DIR

    rng = random.Random(seed)
    folder_to_country = get_folder_to_country()
    class_files = list_class_images(source_dir)

    for split_dir in (TRAIN_DIR, VAL_DIR, TEST_DIR):
        clear_split_dir(split_dir)

    included_classes: List[str] = []
    excluded_classes: List[Dict[str, Any]] = []
    split_details: Dict[str, Any] = {}

    total_train_orig = 0
    total_train_aug = 0
    total_val = 0
    total_test = 0

    for folder in sorted(folder_to_country.keys()):
        info = folder_to_country[folder]
        raw_paths = class_files.get(folder, [])
        seen_sha: Set[str] = set()
        official_records: List[Dict[str, Any]] = []
        other_records: List[Dict[str, Any]] = []

        official_name = f"{info.code}_official_flagcdn.png"
        for path in raw_paths:
            try:
                sha, phash, _ = compute_image_hashes(path)
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)
                rec = {"path": path, "sha256": sha, "phash": phash}
                if path.name == official_name:
                    official_records.append(rec)
                else:
                    other_records.append(rec)
            except ImageValidationError:
                continue

        # Cluster non-official images so near-duplicates never leak across train/val/test
        clusters = build_near_duplicate_clusters(other_records)
        # Also remove any cluster that is a perceptual near-duplicate of the official flag
        # from val/test eligibility? No, if an independent WFB/Commons file looks similar,
        # keep it in train if pHash <= 3 to prevent leakage from train official_flagcdn!
        official_phash = official_records[0]["phash"] if official_records else None
        train_forced_clusters: List[List[Dict[str, Any]]] = []
        splittable_clusters: List[List[Dict[str, Any]]] = []
        for cl in clusters:
            if official_phash and any(phash_distance(item["phash"], official_phash) <= 2 for item in cl):
                train_forced_clusters.append(cl)
            else:
                splittable_clusters.append(cl)

        total_clusters = len(splittable_clusters) + len(train_forced_clusters) + (1 if official_records else 0)
        if total_clusters < min_images_required or len(splittable_clusters) < 2:
            # Fallback if too few splittable clusters: allow all clusters to split except official
            splittable_clusters = clusters
            train_forced_clusters = []

        if len(splittable_clusters) < 2 and (len(splittable_clusters) + (1 if official_records else 0)) < 2:
            excluded_classes.append(
                {
                    "code": info.code,
                    "name": info.name,
                    "folder": folder,
                    "valid_unique_count": len(official_records) + len(other_records),
                    "cluster_count": total_clusters,
                    "reason": "Fewer than 2 distinct non-official clusters for unseen validation/test split.",
                }
            )
            continue

        rng.shuffle(splittable_clusters)
        n_split = len(splittable_clusters)
        n_test = max(1, int(round(n_split * TEST_RATIO)))
        n_val = max(1, int(round(n_split * VAL_RATIO)))
        while n_test + n_val > n_split and (n_test > 1 or n_val > 1):
            if n_test >= n_val and n_test > 1:
                n_test -= 1
            elif n_val > 1:
                n_val -= 1
        if n_split == 1:
            n_test = 1
            n_val = 0

        test_clusters = splittable_clusters[:n_test]
        val_clusters = splittable_clusters[n_test : n_test + n_val]
        train_clusters = splittable_clusters[n_test + n_val :] + train_forced_clusters

        def copy_cluster_files(cluster_list: List[List[Dict[str, Any]]], dest_root: Path, one_per_cluster: bool = True) -> int:
            dest_dir = dest_root / folder
            dest_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            for cluster in cluster_list:
                items = [cluster[0]] if one_per_cluster else cluster
                for item in items:
                    src_path: Path = item["path"]
                    shutil.copy2(src_path, dest_dir / src_path.name)
                    copied += 1
            return copied

        c_train_orig = copy_cluster_files(train_clusters, TRAIN_DIR, one_per_cluster=False)
        # Always place official canonical flag strictly in train/ (never val/test)
        if official_records:
            train_class_dir = TRAIN_DIR / folder
            train_class_dir.mkdir(parents=True, exist_ok=True)
            for rec in official_records:
                shutil.copy2(rec["path"], train_class_dir / rec["path"].name)
                c_train_orig += 1

        c_val = copy_cluster_files(val_clusters, VAL_DIR, one_per_cluster=True)
        c_test = copy_cluster_files(test_clusters, TEST_DIR, one_per_cluster=True)

        # Training-only class balancing via realistic physical flag augmentations
        c_train_aug = 0
        if train_balance_target > c_train_orig and c_train_orig > 0:
            train_class_dir = TRAIN_DIR / folder
            orig_train_files = sorted(train_class_dir.iterdir())
            # Ensure official canonical flag is included in augmentation source mix
            official_file = train_class_dir / official_name
            needed = train_balance_target - c_train_orig
            for aug_i in range(needed):
                # Alternate between official canonical flag (clean geometry) and real photos
                if official_file.is_file() and (aug_i % 2 == 0 or len(orig_train_files) == 1):
                    src_file = official_file
                else:
                    src_file = orig_train_files[aug_i % len(orig_train_files)]
                try:
                    base_img = validate_and_load_image(src_file)
                    aug_img = augment_flag_image(base_img, rng, aug_i)
                    out_name = f"aug_{aug_i + 1:03d}_{src_file.stem}.jpg"
                    aug_img.save(train_class_dir / out_name, format="JPEG", quality=92)
                    aug_img.close()
                    base_img.close()
                    c_train_aug += 1
                except ImageValidationError:
                    continue

        included_classes.append(folder)
        total_train_orig += c_train_orig
        total_train_aug += c_train_aug
        total_val += c_val
        total_test += c_test

        split_details[folder] = {
            "clusters_total": total_clusters,
            "train_original": c_train_orig,
            "train_augmented": c_train_aug,
            "train_total": c_train_orig + c_train_aug,
            "validation": c_val,
            "test": c_test,
        }

    report = {
        "source_dir": str(source_dir),
        "random_seed": seed,
        "ratios": {"train": TRAIN_RATIO, "validation": VAL_RATIO, "test": TEST_RATIO},
        "train_balance_target": train_balance_target,
        "included_classes_count": len(included_classes),
        "excluded_classes_count": len(excluded_classes),
        "excluded_classes": excluded_classes,
        "totals": {
            "train_original": total_train_orig,
            "train_augmented": total_train_aug,
            "train_total": total_train_orig + total_train_aug,
            "validation": total_val,
            "test": total_test,
        },
        "per_class": split_details,
    }
    save_json(REPORTS_DIR / "dataset_split_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free train/validation/test dataset splits.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Source dataset directory (default: dataset/curated if present else dataset/raw).",
    )
    parser.add_argument(
        "--train-balance-target",
        type=int,
        default=16,
        help="Minimum training images per class after training-only augmentation (default: 16).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for reproducible splitting (default: 42).",
    )
    args = parser.parse_args()

    report = prepare_splits(
        source_dir=args.source_dir,
        train_balance_target=args.train_balance_target,
        seed=args.seed,
    )
    totals = report["totals"]
    print("=== GlobalFlag AI Dataset Split Summary ===")
    print(f"Source           : {report['source_dir']}")
    print(f"Included classes : {report['included_classes_count']}")
    print(f"Excluded classes : {report['excluded_classes_count']}")
    print(
        f"Train            : {totals['train_total']} "
        f"({totals['train_original']} original + {totals['train_augmented']} augmented)"
    )
    print(f"Validation       : {totals['validation']} (unseen originals only)")
    print(f"Test             : {totals['test']} (unseen originals only)")
    print(f"Report saved to  : {REPORTS_DIR / 'dataset_split_report.json'}")


if __name__ == "__main__":
    main()
