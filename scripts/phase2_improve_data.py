"""Phase B: Targeted data cleaning and incremental real-world flag expansion.

Preserves dataset/raw/ completely untouched and keeps clean frozen validation/test
images out of training (moving verified mislabels safely to backups/).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.curate_dataset import PRIORITY_CODES, is_clean_national_title
from scripts.download_dataset import (
    COMMONS_API_URL,
    create_session,
    is_permissive_license,
    request_with_retries,
)
from src.config import (
    BASE_DIR,
    CURATED_DATASET_DIR,
    CURATED_MANIFEST_PATH,
    PHASH_NEAR_DUPLICATE_THRESHOLD,
    REPORTS_DIR,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)
from src.countries import COUNTRIES, CountryInfo, get_folder_name
from src.dataset_utils import compute_image_hashes, list_class_images, load_json, save_json
from src.preprocessing import ImageValidationError, validate_and_load_image

PHASE2_BACKUP_DIR = BASE_DIR / "backups" / "phase2_removed_files"
SPLIT_SNAPSHOT_PATH = BASE_DIR / "backups" / "phase2_split_snapshot.json"
PHASE2_CLEANUP_REPORT = REPORTS_DIR / "phase2_cleanup_and_expansion_report.json"

# Confirmed mislabeled, subnational, sports-club, historical/military, multi-flag,
# text-diagram, or tiny-speck files verified visually / by title audit in Phase A/B.
CONFIRMED_BAD_FILES: Dict[str, Set[str]] = {
    "ad_andorra": {"ad_commons_006.png"},  # cropped crown fragment from old flag
    "al_albania": {"al_commons_009.png"},  # erroneous rendition textbook diagram
    "au_australia": {"au_commons_003.jpg", "au_curated_101.jpg"},  # 5px bridge speck; green bicentennial flag
    "az_azerbaijan": {"az_curated_103.jpg"},  # soldier holding rolled tiny vertical flag
    "bj_benin": {"bj_commons_004.png", "bj_commons_005.png"},  # Benin Armed Forces
    "bn_brunei": {"bn_commons_006.png"},  # Old Flag of Brunei
    "by_belarus": {"by_commons_002.jpg"},  # building facade with tiny distant roof speck
    "ca_canada": {"ca_commons_008.jpg", "ca_curated_101.jpg"},  # Juno beach tiny speck; Canada+US dual flags
    "cz_czechia": {"cz_commons_002.jpg"},  # Ukrainian flag in Prague
    "er_eritrea": {"er_commons_009.png", "er_commons_010.png"},  # 1993-1995 historical
    "ee_estonia": {"ee_commons_009.jpg"},  # museum glass artifact "first flag"
    "et_ethiopia": {
        "et_commons_005.png", "et_commons_006.png", "et_commons_007.png",
        "et_commons_008.png", "et_commons_009.png",
    },  # historical pre-2009 flags
    "fr_france": {"fr_curated_104.jpg", "fr_curated_107.jpg"},  # roadside speck; Flor Carioca logo
    "gd_grenada": {"gd_curated_101.png"},  # Carriacou and Petite Martinique flag
    "gw_guinea_bissau": {"gw_curated_103.png", "gw_curated_104.png"},  # Military flag
    "hu_hungary": {"hu_commons_006.jpg"},  # American flag labeled Hungary
    "ie_ireland": {"ie_curated_101.jpg", "ie_curated_102.jpg"},  # County Kildare; Irish+Indian side-by-side
    "in_india": {"in_curated_102.jpg"},  # person close-up with scarf strips
    "iq_iraq": {"iq_commons_005.png"},  # 1991-2004 old flag
    "kg_kyrgyzstan": {"kg_commons_002.jpg", "kg_commons_009.png", "kg_commons_010.png"},  # wrong colors / 1991-92
    "km_comoros": {"km_commons_006.png", "km_commons_007.png", "km_commons_008.png"},  # 1992-2001 old flags
    "kz_kazakhstan": {"kz_commons_004.jpg", "kz_commons_010.png"},  # 1991-1996 old flags
    "la_laos": {"la_commons_002.jpg"},  # Chinese flag on barge
    "lk_sri_lanka": {"lk_commons_009.jpg"},  # King Street multi-flags geograph
    "ls_lesotho": {"ls_commons_004.png", "ls_commons_007.webp"},  # 1996-97 old flag; Berea District
    "md_moldova": {"md_commons_008.png", "md_commons_009.png"},  # 1990-2010 old/reverse
    "mh_marshall_islands": {"mh_commons_006.png"},  # SSC-Khatumo airport parking lot
    "mk_north_macedonia": {"mk_commons_007.png"},  # 1992-1995 Vergina Sun
    "mv_maldives": {"mv_commons_006.jpg"},  # wide city square with tiny roof speck
    "ne_niger": {"ne_commons_003.jpg"},  # Niger armed forces flag
    "nl_netherlands": {"nl_commons_013.jpg"},  # RMG RP 18 20 artifact
    "nz_new_zealand": {"nz_commons_008.jpg", "nz_commons_009.jpg"},  # RMG 1910 relic banners
    "pa_panama": {"pa_commons_004.jpg", "pa_commons_005.jpg"},  # Panama City Beach Florida; ocean wide speck
    "ps_palestine": {"ps_commons_006.jpg"},  # distant hillside tiny speck
    "ro_romania": {"ro_commons_006.png", "ro_curated_101.png", "ro_curated_102.png"},  # law annex diagram; clubs
    "rs_serbia": {"rs_commons_007.jpg"},  # distant skydiver speck
    "ru_russia": {"ru_curated_102.jpg"},  # Bauntovsky District flag
    "so_somalia": {"so_commons_003.jpg"},  # taekwondo team blocking small wall flag
    "st_sao_tome_and_principe": {"st_curated_101.png"},  # Principe Autonomous Region
    "tj_tajikistan": {"tj_commons_007.png"},  # 1991-1992 old flag
    "tn_tunisia": {"tn_commons_010.png"},  # French protectorate historical
    "to_tonga": {"to_commons_005.png", "to_commons_006.png", "to_commons_007.png"},  # Defence Services
    "tv_tuvalu": {"tv_commons_005.png", "tv_commons_006.png"},  # 1995-1997 historical
    "va_holy_see": {"va_commons_005.jpg"},  # church Ave Maria banner
    "vn_vietnam": {"vn_commons_006.jpg"},  # T-shirt on table
    "ye_yemen": {"ye_commons_006.png", "ye_commons_007.png"},  # Armed Forces
    "zw_zimbabwe": {"zw_commons_002.jpg"},  # Flag Hall museum interior
}

EXTRA_BAD_TITLE_RE = re.compile(
    r"\b(armed\s+forces|defence\s+services|defence\s+force|military\s+flag|"
    r"law\s+annex|construction\s+sheet|erroneous|bicentennial|t-?shirt|jersey|"
    r"club|fc\b|sc\b|district|county|municipality|autonomous\s+region|province|"
    r"protectorate|old\s+flag|first\s+flag|19\d\d|flor\s+carioca|fahne\s+by|"
    r"panoramio|dpla|rmg\s+rp|rmg\s+d0)\b",
    re.I,
)


def _backup_move(src: Path, bucket: str, folder: str) -> None:
    dest_dir = PHASE2_BACKUP_DIR / bucket / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.exists():
        src.unlink()
    else:
        shutil.move(str(src), str(dest))


def snapshot_splits_if_needed() -> None:
    """Save an immutable snapshot of existing validation and test filenames/hashes."""
    if SPLIT_SNAPSHOT_PATH.exists():
        return
    SPLIT_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snap: Dict[str, Any] = {}
    for sp, d in [("validation", VAL_DIR), ("test", TEST_DIR)]:
        snap[sp] = {}
        for folder, paths in list_class_images(d).items():
            snap[sp][folder] = [p.name for p in paths]
    save_json(SPLIT_SNAPSHOT_PATH, snap)


def clean_confirmed_mislabels() -> Dict[str, Any]:
    """Safely move confirmed mislabeled files out of curated/, train/, val/, test/."""
    snapshot_splits_if_needed()
    moved: List[Dict[str, str]] = []
    splits = [("curated", CURATED_DATASET_DIR), ("train", TRAIN_DIR), ("validation", VAL_DIR), ("test", TEST_DIR)]

    for folder, bad_names in sorted(CONFIRMED_BAD_FILES.items()):
        for sp_name, sp_dir in splits:
            cdir = sp_dir / folder
            if not cdir.exists():
                continue
            for p in list(cdir.iterdir()):
                if not p.is_file():
                    continue
                is_bad = p.name in bad_names
                if sp_name == "train" and p.name.startswith("aug_"):
                    # Also remove synthetic derivatives of bad source images (match stem prefix)
                    for b in bad_names:
                        stem = Path(b).stem
                        if f"_{stem}" in p.stem or p.stem.endswith(stem):
                            is_bad = True
                            break
                if is_bad:
                    _backup_move(p, sp_name, folder)
                    moved.append({"split": sp_name, "folder": folder, "filename": p.name})

    # Clean curated_manifest.json entries without wiping other valid records
    cm = load_json(CURATED_MANIFEST_PATH, default={}) or {}
    countries_map = cm.get("countries", {})
    for folder, bad_names in CONFIRMED_BAD_FILES.items():
        if folder in countries_map and isinstance(countries_map[folder], dict):
            recs = countries_map[folder].get("records", [])
            countries_map[folder]["records"] = [r for r in recs if r.get("filename") not in bad_names]
            countries_map[folder]["count"] = len(countries_map[folder]["records"])
    if cm:
        save_json(CURATED_MANIFEST_PATH, cm)

    return {"moved_count": len(moved), "moved": moved}


def _collect_existing_hashes() -> Tuple[Set[str], Dict[str, List[imagehash.ImageHash]], Set[str]]:
    """Index SHA-256 across all curated + split images, and pHashes per folder."""
    all_shas: Set[str] = set()
    folder_phashes: Dict[str, List[imagehash.ImageHash]] = defaultdict(list)
    heldout_shas: Set[str] = set()
    heldout_phashes: Dict[str, List[imagehash.ImageHash]] = defaultdict(list)

    for sp_name, d in [("curated", CURATED_DATASET_DIR), ("train", TRAIN_DIR), ("validation", VAL_DIR), ("test", TEST_DIR)]:
        for folder, paths in list_class_images(d).items():
            for p in paths:
                if p.name.startswith("aug_"):
                    continue
                try:
                    sha, ph_str, _ = compute_image_hashes(p)
                    all_shas.add(sha)
                    ph_obj = imagehash.hex_to_hash(ph_str)
                    folder_phashes[folder].append(ph_obj)
                    if sp_name in ("validation", "test"):
                        heldout_shas.add(sha)
                        heldout_phashes[folder].append(ph_obj)
                except ImageValidationError:
                    continue
    return all_shas, folder_phashes, heldout_shas


def _fetch_real_flag_photos(
    session,
    country: CountryInfo,
    all_country_names: Dict[str, List[str]],
    limit_candidates: int = 25,
) -> List[Dict[str, Any]]:
    """Search Wikimedia Commons specifically for genuine real-world national flag photos."""
    candidates: List[Dict[str, Any]] = []
    seen_titles: Set[str] = set()
    names = [country.name] + list(country.aliases[:1])

    def _harvest(pages: Dict[str, Any], require_flag_word: bool) -> None:
        for page in pages.values():
            title = page.get("title", "")
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            if EXTRA_BAD_TITLE_RE.search(title):
                continue
            if is_clean_national_title(title, country, all_country_names, require_flag_word=require_flag_word):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = (info.get("mime") or "").lower()
            if mime != "image/jpeg":  # real photographs only
                continue
            w = info.get("width") or 0
            h = info.get("height") or 0
            if w < 200 or h < 140:
                continue
            extmeta = info.get("extmetadata") or {}
            lic = ((extmeta.get("LicenseShortName") or {}).get("value") or "").strip()
            if not is_permissive_license(lic):
                continue
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            candidates.append({
                "title": title,
                "url": url,
                "source_page": info.get("descriptionurl") or url,
                "mime": mime,
                "license": lic,
            })

    # Fast high-yield categories for real photographs of national flags
    for cname in names:
        if len(candidates) >= limit_candidates:
            break
        for variant in (cname, f"the {cname}"):
            slug = variant.replace(" ", "_")
            for cat in (
                f"Category:Photographs_of_the_national_flag_of_{slug}",
                f"Category:Waving_flags_of_{slug}",
                f"Category:National_flag_of_{slug}",
                f"Category:Flags_of_{slug}",
            ):
                if len(candidates) >= limit_candidates:
                    break
                resp = request_with_retries(
                    session,
                    COMMONS_API_URL,
                    params={
                        "action": "query",
                        "format": "json",
                        "generator": "categorymembers",
                        "gcmtitle": cat,
                        "gcmtype": "file",
                        "gcmlimit": 25,
                        "prop": "imageinfo",
                        "iiprop": "url|mime|size|extmetadata",
                        "iiurlwidth": 640,
                    },
                    pace_commons=True,
                )
                if resp is not None:
                    try:
                        _harvest(resp.json().get("query", {}).get("pages", {}), require_flag_word=False)
                    except ValueError:
                        pass

    # Targeted waving/flagpole bitmap search if categories yielded too few
    if len(candidates) < 10:
        for cname in names:
            for q in (
                f'intitle:"Flag of {cname}" waving OR flagpole filetype:bitmap',
                f'intitle:"National flag of {cname}" filetype:bitmap',
                f'intitle:"Flag of {cname}" filetype:bitmap',
                f'"{cname}" "flag" filetype:bitmap',
            ):
                if len(candidates) >= limit_candidates:
                    break
                resp = request_with_retries(
                    session,
                    COMMONS_API_URL,
                    params={
                        "action": "query",
                        "format": "json",
                        "generator": "search",
                        "gsrnamespace": 6,
                        "gsrsearch": q,
                        "gsrlimit": 20,
                        "prop": "imageinfo",
                        "iiprop": "url|mime|size|extmetadata",
                        "iiurlwidth": 640,
                    },
                    pace_commons=True,
                )
                if resp is not None:
                    try:
                        _harvest(resp.json().get("query", {}).get("pages", {}), require_flag_word=True)
                    except ValueError:
                        pass

    return candidates[:limit_candidates]


def determine_target_weak_classes() -> Dict[str, int]:
    """Choose target real-JPG counts in train/ based on Phase A audit + similar pairs."""
    weak_report = load_json(REPORTS_DIR / "phase2_weak_classes_report.json", default={}) or {}
    zero_recall_folders = set(weak_report.get("all_zero_recall_classes", []))

    similar_codes = {"us", "lr", "au", "nz", "id", "mc", "td", "ro", "ie", "ci", "nl", "lu", "ru", "sk", "si", "in", "ca", "jp", "de", "fr"}
    targets: Dict[str, int] = {}

    for c in COUNTRIES:
        folder = get_folder_name(c)
        tr_dir = TRAIN_DIR / folder
        val_dir = VAL_DIR / folder
        te_dir = TEST_DIR / folder

        tr_jpg = sum(1 for p in (tr_dir.iterdir() if tr_dir.exists() else []) if p.is_file() and not p.name.startswith("aug_") and p.suffix.lower() in {".jpg", ".jpeg"})
        val_n = sum(1 for p in (val_dir.iterdir() if val_dir.exists() else []) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        te_n = sum(1 for p in (te_dir.iterdir() if te_dir.exists() else []) if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})

        if c.code in similar_codes:
            desired = 10
        elif tr_jpg <= 2 or val_n == 0 or te_n == 0:
            desired = 8
        elif folder in zero_recall_folders and tr_jpg < 6:
            desired = 7
        else:
            continue

        if tr_jpg < desired or val_n == 0 or te_n == 0:
            targets[folder] = desired
    return targets


def expand_weak_classes(
    max_classes: Optional[int] = None,
    only_folders: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Download clean real flag photos incrementally for weak classes and empty val/test slots."""
    all_country_names = {
        get_folder_name(c): [c.name.lower()] + [a.lower() for a in c.aliases]
        for c in COUNTRIES
    }
    country_by_folder = {get_folder_name(c): c for c in COUNTRIES}

    targets = determine_target_weak_classes()
    # Sort most needy classes first (similar-flag + missing test/val + lowest jpg count)
    similar_codes = {"us", "lr", "au", "nz", "id", "mc", "td", "ro", "ie", "ci", "nl", "lu", "ru", "sk", "si"}

    def _priority_key(folder: str) -> Tuple[int, int, str]:
        c = country_by_folder[folder]
        tr_dir = TRAIN_DIR / folder
        val_dir = VAL_DIR / folder
        te_dir = TEST_DIR / folder
        val_n = sum(1 for p in (val_dir.iterdir() if val_dir.exists() else []) if p.is_file())
        te_n = sum(1 for p in (te_dir.iterdir() if te_dir.exists() else []) if p.is_file())
        tr_jpg = sum(1 for p in (tr_dir.iterdir() if tr_dir.exists() else []) if p.is_file() and not p.name.startswith("aug_") and p.suffix.lower() in {".jpg", ".jpeg"})
        tier = 0 if (val_n == 0 or te_n == 0) else (1 if c.code in similar_codes else 2)
        return (tier, tr_jpg, folder)

    ordered_folders = sorted(targets.keys(), key=_priority_key)
    if only_folders:
        allowed = set(only_folders)
        ordered_folders = [f for f in ordered_folders if f in allowed]
    if max_classes is not None:
        ordered_folders = ordered_folders[:max_classes]

    all_shas, folder_phashes, _ = _collect_existing_hashes()
    cm = load_json(CURATED_MANIFEST_PATH, default={}) or {}
    cm_countries = cm.setdefault("countries", {})

    session = create_session()
    added_summary: Dict[str, Dict[str, int]] = {}
    total_downloaded = 0

    for idx, folder in enumerate(ordered_folders, 1):
        c = country_by_folder[folder]
        desired_tr_jpg = targets[folder]
        tr_dir = TRAIN_DIR / folder
        val_dir = VAL_DIR / folder
        te_dir = TEST_DIR / folder
        cur_dir = CURATED_DATASET_DIR / folder
        for d in (tr_dir, val_dir, te_dir, cur_dir):
            d.mkdir(parents=True, exist_ok=True)

        tr_jpg = sum(1 for p in tr_dir.iterdir() if p.is_file() and not p.name.startswith("aug_") and p.suffix.lower() in {".jpg", ".jpeg"})
        val_n = sum(1 for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        te_n = sum(1 for p in te_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        needed_total = max(0, desired_tr_jpg - tr_jpg) + (1 if val_n == 0 else 0) + (1 if te_n == 0 else 0)
        if needed_total <= 0:
            continue

        candidates = _fetch_real_flag_photos(session, c, all_country_names, limit_candidates=max(20, needed_total * 3))
        next_idx = 200
        existing_nums = [
            int(m.group(1))
            for p in cur_dir.iterdir()
            if (m := re.search(r"_p2_(\d+)", p.stem))
        ]
        if existing_nums:
            next_idx = max(existing_nums) + 1

        added_here = {"train": 0, "validation": 0, "test": 0}
        cur_recs = cm_countries.setdefault(folder, {}).setdefault("records", [])

        for cand in candidates:
            if added_here["train"] + added_here["validation"] + added_here["test"] >= needed_total:
                break
            resp = request_with_retries(session, cand["url"], pace_commons=True)
            if resp is None or not resp.content:
                continue
            data = resp.content
            sha = hashlib.sha256(data).hexdigest()
            if sha in all_shas:
                continue
            try:
                pil_img = validate_and_load_image(data)
            except ImageValidationError:
                continue
            w, h = pil_img.size
            if w < 180 or h < 120:
                continue
            ph_obj = imagehash.phash(pil_img)
            if any((ph_obj - old_ph) <= PHASH_NEAR_DUPLICATE_THRESHOLD for old_ph in folder_phashes[folder]):
                continue

            fname = f"{c.code}_p2_{next_idx:03d}.jpg"
            next_idx += 1

            # Route strictly: backfill empty test/val slots first, all others exclusively to train
            if te_n == 0 and added_here["test"] == 0:
                dest_split = te_dir
                added_here["test"] += 1
                te_n += 1
            elif val_n == 0 and added_here["validation"] == 0:
                dest_split = val_dir
                added_here["validation"] += 1
                val_n += 1
            else:
                dest_split = tr_dir
                added_here["train"] += 1

            cur_path = cur_dir / fname
            cur_path.write_bytes(data)
            shutil.copy2(cur_path, dest_split / fname)

            all_shas.add(sha)
            folder_phashes[folder].append(ph_obj)
            cur_recs.append({
                "filename": fname,
                "title": cand["title"],
                "provider": "wikimedia_commons_phase2",
                "source_page": cand["source_page"],
                "license": cand["license"],
                "sha256": sha,
                "phash": str(ph_obj),
                "width": w,
                "height": h,
            })
            total_downloaded += 1

        if any(added_here.values()):
            cm_countries[folder]["count"] = len(cur_recs)
            added_summary[folder] = added_here
            print(f"[{idx}/{len(ordered_folders)}] {folder}: +{added_here}", flush=True)
        else:
            print(f"[{idx}/{len(ordered_folders)}] {folder}: +0 (candidates={len(candidates)})", flush=True)

    if total_downloaded > 0:
        save_json(CURATED_MANIFEST_PATH, cm)

    return {
        "targeted_classes": len(ordered_folders),
        "classes_expanded": len(added_summary),
        "total_downloaded": total_downloaded,
        "added_by_class": added_summary,
    }


def _make_outdoor_background(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    """Create natural sky, overcast, foliage, sunset, or stone backdrop (no flat gray boxes)."""
    mode = int(rng.integers(0, 4))
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    if mode == 0:  # clear/partly cloudy blue sky
        top = np.array([rng.uniform(45, 95), rng.uniform(110, 165), rng.uniform(195, 240)], dtype=np.float32)
        bot = np.array([rng.uniform(140, 195), rng.uniform(185, 225), rng.uniform(225, 250)], dtype=np.float32)
        bg = top * (1.0 - y[..., None]) + bot * y[..., None]
        clouds = np.sin(x * rng.uniform(4, 10) + rng.uniform(0, 6)) * np.cos(y * rng.uniform(3, 8))
        bg = bg + np.clip(clouds[..., None], 0, 1) * rng.uniform(18, 45)
    elif mode == 1:  # overcast / soft bright sky
        base = rng.uniform(155, 215)
        bg = np.full((h, w, 3), base, dtype=np.float32)
        bg += (np.sin(x * 5.0 + y * 3.0)[..., None]) * rng.uniform(10, 25)
    elif mode == 2:  # warm outdoor wall / sunlit concrete
        c1 = np.array([rng.uniform(135, 195), rng.uniform(125, 180), rng.uniform(110, 165)], dtype=np.float32)
        bg = np.broadcast_to(c1, (h, w, 3)).copy()
        bg *= (0.9 + 0.2 * y[..., None])
    else:  # outdoor trees + sky mix
        sky = np.array([135.0, 185.0, 225.0], dtype=np.float32)
        fol = np.array([rng.uniform(45, 85), rng.uniform(75, 125), rng.uniform(35, 70)], dtype=np.float32)
        mask = np.clip((y - 0.45) * 3.0 + 0.15 * np.sin(x * 12.0), 0.0, 1.0)[..., None]
        bg = sky * (1.0 - mask) + fol * mask

    noise = rng.normal(0.0, 4.0, (h, w, 3)).astype(np.float32)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def _synthesize_realistic_flag_photo(src_img: Image.Image, rng: np.random.Generator, out_size: int = 384) -> Image.Image:
    """Transform a clean/real flag image into a realistic sunlit/waving outdoor photo preserving all symbols."""
    arr = np.asarray(src_img.convert("RGB"), dtype=np.float32)
    sh, sw = arr.shape[:2]
    scale = min(out_size * 0.88 / max(sw, 1), out_size * 0.72 / max(sh, 1))
    fw = max(96, int(sw * scale * rng.uniform(0.82, 1.05)))
    fh = max(64, int(sh * scale * rng.uniform(0.82, 1.05)))
    flag = cv2.resize(arr, (fw, fh), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Apply sinusoidal wind ripple + fold shading
    xx, yy = np.meshgrid(np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32))
    amp_y = rng.uniform(2.5, 9.5)
    freq = rng.uniform(2.0, 4.5) * math.pi / max(fw, 1)
    phase = rng.uniform(0, 2 * math.pi)
    wave = np.sin(xx * freq + yy * (freq * 0.35) + phase)

    map_x = (xx + 0.25 * amp_y * np.cos(yy * freq + phase)).astype(np.float32)
    map_y = (yy + amp_y * wave * (0.25 + 0.75 * xx / max(fw, 1))).astype(np.float32)
    warped = cv2.remap(flag, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Realistic fold lighting (highlights + fabric creases)
    shade = 1.0 + rng.uniform(0.12, 0.26) * np.cos(xx * freq + yy * (freq * 0.35) + phase)
    warped = np.clip(warped * shade[..., None], 0, 255)

    # Composite onto outdoor backdrop with optional flagpole and mild perspective
    cw, ch = out_size, int(out_size * rng.uniform(0.75, 1.0))
    bg = _make_outdoor_background(cw, ch, rng)

    # Optional vertical flagpole on left edge
    if rng.random() < 0.6:
        pole_x = max(8, (cw - fw) // 2 - int(rng.uniform(0, 6)))
        cv2.rectangle(bg, (pole_x - 3, max(4, (ch - fh) // 2 - 12)), (pole_x + 2, ch - 1), (185, 190, 195), -1)

    mask = np.full((fh, fw), 255, dtype=np.uint8)
    # Place flag centered or slightly offset cleanly so 100% of flag stays inside frame
    src_pts = np.float32([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]])
    pad_x = max(8, (cw - fw) // 2)
    pad_y = max(8, (ch - fh) // 2)
    jx = lambda: float(rng.uniform(-0.07, 0.07) * fw)
    jy = lambda: float(rng.uniform(-0.07, 0.07) * fh)
    dst_pts = np.float32([
        [np.clip(pad_x + jx(), 4, cw - 4), np.clip(pad_y + jy(), 4, ch - 4)],
        [np.clip(pad_x + fw + jx(), 4, cw - 4), np.clip(pad_y + jy(), 4, ch - 4)],
        [np.clip(pad_x + fw + jx(), 4, cw - 4), np.clip(pad_y + fh + jy(), 4, ch - 4)],
        [np.clip(pad_x + jx(), 4, cw - 4), np.clip(pad_y + fh + jy(), 4, ch - 4)],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_on_canvas = cv2.warpPerspective(warped.astype(np.uint8), M, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
    mask_on_canvas = cv2.warpPerspective(mask, M, (cw, ch), borderValue=0)

    alpha = cv2.GaussianBlur(mask_on_canvas.astype(np.float32) / 255.0, (3, 3), 0)[..., None]
    out = np.clip(warped_on_canvas.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    pil_out = Image.fromarray(out)

    # Subtle camera variations (brightness, slight blur) without distorting flag colors
    if rng.random() < 0.6:
        pil_out = ImageEnhance.Brightness(pil_out).enhance(float(rng.uniform(0.82, 1.15)))
    if rng.random() < 0.3:
        pil_out = pil_out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.9))))
    return pil_out


def rebuild_realistic_train_augmentations(target_per_class: int = 18, seed: int = 42) -> Dict[str, Any]:
    """Replace gray-box synthetic train aug_* files with realistic outdoor wave augmentations."""
    rng = np.random.default_rng(seed)
    removed_old_aug = 0
    created_new_aug = 0
    min_count = 999
    max_count = 0

    for c in COUNTRIES:
        folder = get_folder_name(c)
        tr_dir = TRAIN_DIR / folder
        if not tr_dir.exists():
            continue
        originals: List[Path] = []
        for p in sorted(tr_dir.iterdir()):
            if not p.is_file():
                continue
            if p.name.startswith("aug_"):
                p.unlink()
                removed_old_aug += 1
            elif p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                originals.append(p)

        # Prefer real photos + official flagcdn for generating realistic waving variants
        real_photos = [p for p in originals if p.suffix.lower() in {".jpg", ".jpeg"}]
        artwork = [p for p in originals if p not in real_photos]
        needed = max(0, target_per_class - len(originals))
        for i in range(needed):
            # Weight artwork heavily toward realistic outdoor waving scenes so clean flags generalize to outdoors
            pool = artwork if (artwork and (i % 3 != 2 or not real_photos)) else real_photos
            src_p = pool[int(rng.integers(0, len(pool)))]
            try:
                with Image.open(src_p) as im:
                    aug_im = _synthesize_realistic_flag_photo(im, rng, out_size=384)
                out_name = f"aug_{i+1:03d}_{src_p.stem[:20]}.jpg"
                aug_im.save(tr_dir / out_name, format="JPEG", quality=92)
                created_new_aug += 1
            except Exception:
                continue

        final_cnt = len([p for p in tr_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
        min_count = min(min_count, final_cnt)
        max_count = max(max_count, final_cnt)

    return {
        "target_per_class": target_per_class,
        "removed_old_aug": removed_old_aug,
        "created_new_aug": created_new_aug,
        "final_train_per_class_min": min_count,
        "final_train_per_class_max": max_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase B targeted dataset cleanup and weak-class expansion.")
    parser.add_argument("--clean-only", action="store_true", help="Only remove confirmed mislabels safely.")
    parser.add_argument("--skip-download", action="store_true", help="Skip Wikimedia Commons weak-class download.")
    parser.add_argument("--skip-regen-aug", action="store_true", help="Skip regenerating outdoor train augmentations.")
    parser.add_argument("--max-classes", type=int, default=None, help="Cap number of weak classes to download.")
    parser.add_argument("--only-folders", nargs="+", default=None, help="Specific class folders to download.")
    parser.add_argument("--target-train", type=int, default=18, help="Target train images per class after aug.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    clean_res = clean_confirmed_mislabels()
    print(f"Step 1 Cleanup: moved {clean_res['moved_count']} confirmed mislabeled files to backups.", flush=True)

    expand_res: Dict[str, Any] = {"skipped": True}
    aug_res: Dict[str, Any] = {"skipped": True}

    if not args.clean_only:
        if not args.skip_download:
            expand_res = expand_weak_classes(max_classes=args.max_classes, only_folders=args.only_folders)
            print(
                f"Step 2 Weak-class expansion: expanded {expand_res['classes_expanded']}/{expand_res['targeted_classes']} "
                f"classes (+{expand_res['total_downloaded']} real photos).",
                flush=True,
            )
        if not args.skip_regen_aug:
            aug_res = rebuild_realistic_train_augmentations(target_per_class=args.target_train)
            print(
                f"Step 3 Realistic outdoor augs: removed {aug_res['removed_old_aug']} gray-box augs, "
                f"created {aug_res['created_new_aug']} realistic waving augs.",
                flush=True,
            )

    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "cleanup": clean_res,
        "expansion": expand_res,
        "augmentation_rebuild": aug_res,
    }
    save_json(PHASE2_CLEANUP_REPORT, report)
    print(f"Saved Phase B report to {PHASE2_CLEANUP_REPORT}", flush=True)


if __name__ == "__main__":
    main()
