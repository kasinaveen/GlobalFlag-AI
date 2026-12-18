"""Dedicated regression test suite for GlobalFlag AI (Requirement 14).

Verifies on strictly unseen test images (never shared with training):
1. All 15+ required countries including visually similar flag pairs:
   US, Liberia, Australia, New Zealand, India, Canada, Japan, Germany, France,
   Indonesia, Monaco, Chad, Romania, Ireland, Cote d'Ivoire (+ Netherlands,
   Luxembourg, Russia, Slovakia, Slovenia).
2. Non-flag real photographs, random noise, blank images, corrupted bytes.
3. Very small images, blurry flags, partially occluded flags, rotated flags, and
   flags on varied backgrounds.
4. Official flag asset mapping completeness across all 195 countries.

Writes structured JSON report to reports/regression_report.json.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NON_FLAG_DATASET_DIR, REPORTS_DIR, TEST_DIR, TRAIN_DIR
from src.countries import COUNTRIES, get_country_by_code, get_folder_name
from src.dataset_utils import list_class_images, save_json
from src.prediction import FlagPredictor
from src.preprocessing import ImageValidationError, PAD_COLOR_RGB, validate_and_load_image

TARGET_CODES: List[str] = [
    "us", "lr", "au", "nz", "in", "ca", "jp", "de", "fr",
    "id", "mc", "td", "ro", "ie", "ci", "nl", "lu", "ru", "sk", "si",
]


def _img_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_regression() -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    predictor = FlagPredictor()
    code_map = get_country_by_code()

    # Verify zero train/test overlap by SHA-256
    train_shas: Set[str] = set()
    for paths in list_class_images(TRAIN_DIR).values():
        for p in paths:
            train_shas.add(_sha256_bytes(p.read_bytes()))

    # 1. Target country unseen test evaluation
    country_results: List[Dict[str, Any]] = []
    correct_top1 = 0
    confident_correct = 0
    total_country_samples = 0
    leakage_detected = 0

    for code in TARGET_CODES:
        info = code_map[code]
        folder = get_folder_name(info)
        test_files = sorted((TEST_DIR / folder).glob("*")) if (TEST_DIR / folder).is_dir() else []
        for tf_path in test_files:
            raw = tf_path.read_bytes()
            if _sha256_bytes(raw) in train_shas:
                leakage_detected += 1
            res = predictor.predict(raw, filename=tf_path.name, debug=True)
            top1 = res["top_predictions"][0] if res.get("top_predictions") else None
            top1_code = top1["code"] if top1 else None
            is_top1_right = top1_code == code
            is_confident_right = bool(res.get("identified") and res.get("country_code") == code)
            if is_top1_right:
                correct_top1 += 1
            if is_confident_right:
                confident_correct += 1
            total_country_samples += 1
            diag = res.get("diagnostics") or {}
            country_results.append(
                {
                    "expected_code": code,
                    "expected_country": info.name,
                    "test_file": tf_path.name,
                    "status": res["status"],
                    "identified": res["identified"],
                    "predicted_country": res["predicted_country"],
                    "predicted_code": res["country_code"],
                    "top1_code": top1_code,
                    "top1_confidence_percent": top1["confidence_percent"] if top1 else 0.0,
                    "top1_correct": is_top1_right,
                    "accepted_correct": is_confident_right,
                    "rejection_code": res.get("rejection_code"),
                    "original_dimensions": diag.get("original_dimensions"),
                    "processed_dimensions": diag.get("processed_dimensions"),
                    "flag_validation_result": diag.get("flag_validation_result"),
                    "inference_time_ms": res.get("inference_time_ms"),
                    "message": res["message"],
                }
            )

    # 2. Rotated & varied-background stress tests on unseen test images (US, India, Canada, Australia, Japan)
    transform_results: List[Dict[str, Any]] = []
    for code in ("us", "in", "ca", "au", "jp"):
        folder = get_folder_name(code_map[code])
        t_files = sorted((TEST_DIR / folder).glob("*"))
        if not t_files:
            continue
        base_img = validate_and_load_image(t_files[0])
        try:
            # Rotated +12 degrees
            rot = base_img.rotate(12, resample=Image.Resampling.BICUBIC, fillcolor=PAD_COLOR_RGB)
            r_rot = predictor.predict(_img_bytes(rot), filename=f"{code}_rot12.png")
            rot_top1 = r_rot["top_predictions"][0]["code"] if r_rot.get("top_predictions") else None
            transform_results.append(
                {
                    "case": f"{code}_rotated_12deg",
                    "expected_code": code,
                    "status": r_rot["status"],
                    "top1_code": rot_top1,
                    "top1_correct": rot_top1 == code,
                }
            )
            rot.close()

            # Varied sky-blue background framing
            w, h = base_img.size
            bg = Image.new("RGB", (w, h), (110, 165, 225))
            fg = base_img.resize((int(w * 0.8), int(h * 0.8)), Image.Resampling.BICUBIC)
            bg.paste(fg, (int(w * 0.1), int(h * 0.1)))
            r_bg = predictor.predict(_img_bytes(bg), filename=f"{code}_sky_bg.png")
            bg_top1 = r_bg["top_predictions"][0]["code"] if r_bg.get("top_predictions") else None
            transform_results.append(
                {
                    "case": f"{code}_sky_background",
                    "expected_code": code,
                    "status": r_bg["status"],
                    "top1_code": bg_top1,
                    "top1_correct": bg_top1 == code,
                }
            )
            fg.close()
            bg.close()
        finally:
            base_img.close()

    # 3. Non-flag rejection tests (real Commons photos from held-out slice + noise + blank)
    non_flag_checks: List[Dict[str, Any]] = []
    real_nf = sorted((NON_FLAG_DATASET_DIR / "real").glob("*"))[:15]
    for nf_path in real_nf:
        res = predictor.predict(nf_path.read_bytes(), filename=nf_path.name)
        non_flag_checks.append(
            {
                "case": nf_path.name,
                "status": res["status"],
                "identified": res["identified"],
                "rejected": not res["identified"],
                "message": res["message"],
            }
        )

    rng = np.random.default_rng(123)
    noise_img = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
    r_noise = predictor.predict(_img_bytes(noise_img), filename="random_noise.png")
    non_flag_checks.append(
        {"case": "random_noise", "status": r_noise["status"], "identified": r_noise["identified"], "rejected": not r_noise["identified"], "message": r_noise["message"]}
    )
    noise_img.close()

    blank_img = Image.new("RGB", (224, 224), (245, 245, 245))
    r_blank = predictor.predict(_img_bytes(blank_img), filename="blank_white.png")
    non_flag_checks.append(
        {"case": "blank_white", "status": r_blank["status"], "identified": r_blank["identified"], "rejected": not r_blank["identified"], "message": r_blank["message"]}
    )
    blank_img.close()

    # 4. Unclear / degraded / corrupted image tests
    unclear_checks: List[Dict[str, Any]] = []
    # Corrupted bytes
    try:
        predictor.predict(b"corrupted-not-an-image", filename="corrupted.png")
        corrupt_rejected = False
    except ImageValidationError:
        corrupt_rejected = True
    unclear_checks.append({"case": "corrupted_bytes", "rejected": corrupt_rejected})

    # Very small image (24x16)
    tiny = Image.new("RGB", (24, 16), (0, 85, 164))
    for x in range(8, 16):
        for y in range(16):
            tiny.putpixel((x, y), (255, 255, 255))
    for x in range(16, 24):
        for y in range(16):
            tiny.putpixel((x, y), (239, 65, 53))
    r_tiny = predictor.predict(_img_bytes(tiny), filename="tiny_24x16.png")
    unclear_checks.append(
        {"case": "very_small_24x16", "status": r_tiny["status"], "rejected": not r_tiny["identified"], "message": r_tiny["message"]}
    )
    tiny.close()

    # Blurry flag (heavy Gaussian blur on unseen US/India test flag)
    sample_test = sorted((TEST_DIR / "in_india").glob("*"))[0]
    src_img = validate_and_load_image(sample_test)
    try:
        blur = src_img.filter(ImageFilter.GaussianBlur(radius=14))
        r_blur = predictor.predict(_img_bytes(blur), filename="blurry_flag.png")
        unclear_checks.append(
            {"case": "blurry_flag", "status": r_blur["status"], "rejected": not r_blur["identified"], "message": r_blur["message"]}
        )
        blur.close()

        # Partially occluded flag (70% obscured)
        occ = src_img.copy()
        draw = ImageDraw.Draw(occ)
        w, h = occ.size
        draw.rectangle([0, 0, int(w * 0.72), h], fill=(18, 18, 18))
        r_occ = predictor.predict(_img_bytes(occ), filename="partially_visible.png")
        unclear_checks.append(
            {"case": "partially_visible_72pct_occluded", "status": r_occ["status"], "rejected_or_uncertain": not r_occ["identified"], "message": r_occ["message"]}
        )
        occ.close()
    finally:
        src_img.close()

    # 5. Flag asset mapping check across all 195 countries
    flags_dir = PROJECT_ROOT / "static" / "flags"
    missing_assets = [c.code for c in COUNTRIES if not (flags_dir / f"{c.code}.png").is_file()]

    report = {
        "train_test_sha_leakage": leakage_detected,
        "target_countries_tested": len(TARGET_CODES),
        "target_samples_tested": total_country_samples,
        "target_top1_correct": correct_top1,
        "target_top1_accuracy": round(correct_top1 / max(1, total_country_samples), 4),
        "target_accepted_correct": confident_correct,
        "target_country_results": country_results,
        "transform_stress_results": transform_results,
        "non_flag_rejection_total": len(non_flag_checks),
        "non_flag_rejected_count": sum(1 for x in non_flag_checks if x["rejected"]),
        "non_flag_checks": non_flag_checks,
        "unclear_and_corrupted_checks": unclear_checks,
        "missing_official_flag_assets": missing_assets,
    }
    save_json(REPORTS_DIR / "regression_report.json", report)
    return report


def main() -> None:
    report = run_regression()
    print("=== GlobalFlag AI Regression Report ===")
    print(f"Train/Test SHA leakage   : {report['train_test_sha_leakage']}")
    print(
        f"Target country top-1 acc : {report['target_top1_correct']}/{report['target_samples_tested']} "
        f"({report['target_top1_accuracy'] * 100:.1f}%)"
    )
    print(
        f"Non-flag rejection       : {report['non_flag_rejected_count']}/{report['non_flag_rejection_total']}"
    )
    print(f"Missing flag assets      : {len(report['missing_official_flag_assets'])}")
    print(f"Report saved to          : {REPORTS_DIR / 'regression_report.json'}")


if __name__ == "__main__":
    main()
