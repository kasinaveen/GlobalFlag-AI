"""Curate, clean, and expand the GlobalFlag AI dataset into dataset/curated/ and dataset/non_flag/.

Preserves dataset/raw/ completely untouched while:
1. Removing cross-class duplicates, non-national flags, historical variants, and mislabeled images.
2. Downloading clean additional real-world and official flag images for weak and visually similar classes.
3. Collecting diverse real-world + synthetic non-flag images for the Flag-vs-Non-Flag validator.
4. Writing a comprehensive dataset quality report to reports/dataset_quality_report.json.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import imagehash
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_dataset import (
    COMMONS_API_URL,
    ALLOWED_DOWNLOAD_MIMES,
    create_session,
    ext_for_mime,
    is_permissive_license,
    request_with_retries,
    validate_bytes_and_hashes,
)
from src.config import (
    CURATED_DATASET_DIR,
    CURATED_MANIFEST_PATH,
    DATASET_MANIFEST_PATH,
    NON_FLAG_DATASET_DIR,
    PHASH_NEAR_DUPLICATE_THRESHOLD,
    QUALITY_REPORT_PATH,
    RAW_DATASET_DIR,
    REPORTS_DIR,
)
from src.countries import (
    COUNTRIES,
    SIMILAR_FLAG_PAIRS,
    CountryInfo,
    get_folder_name,
    get_folder_to_country,
)
from src.dataset_utils import compute_image_hashes, list_class_images, load_json, save_json
from src.preprocessing import ImageValidationError, validate_and_load_image

PRIORITY_CODES: Set[str] = {
    "us", "lr", "au", "nz", "in", "ca", "jp", "de", "fr",
    "id", "mc", "pl", "td", "ro", "ie", "ci", "nl", "lu",
    "ru", "sk", "si", "my", "no", "is", "co", "ec", "ve",
}

STRICT_EXCLUDE_SUBSTRINGS = (
    "coat of arms",
    "coat_of_arms",
    "emblem",
    "seal of",
    "locator",
    "map of",
    "roundel",
    "cockade",
    "naval ensign",
    "war ensign",
    "civil ensign",
    "ensign",
    "air force",
    "army",
    "navy",
    "naval",
    "police",
    "customs",
    "coast guard",
    "gendarmerie",
    "marines",
    "presidential standard",
    "royal standard",
    "governor",
    "municipality",
    "province",
    "prefecture",
    "oblast",
    "construction",
    "battle flag",
    "war flag",
    "captured",
    "soldiers",
    "diagram",
    "proposed flag",
    "proposal",
    "fictional",
    "unoff",
    "defaced",
    "merged",
    "hybrid",
    "former flag",
    "historical",
    "soviet",
    "kingdom of",
    "protectorate",
    "colony",
    "colouring page",
    "coloring page",
    "monochrome",
    "monocrome",
    "blank",
    "outline",
    "emoji",
    "twemoji",
    "noto emoji",
    "nuvola",
    "flags of the",
    "flags of ",
    "multiple national flags",
    "stamp of",
    "regent street",
    "greenwich market",
    "aula magna",
    "ethnic flag",
    "bakongo",
    "azande",
    "yoruba",
    "federation flag",
    "stripeflags",
    "23px",
    "japanese variant",
    "protest",
    "heart-shaped",
    "drones display",
    "buses with",
    "sister cities",
    "aufmarsch",
    "faschisten",
    "xiv-xviii",
    "ww2",
    "century",
    "500 bc",
    "white-blue-white",
    "moor's head",
    "rugby",
    "abéché",
    "antilles",
    "goshen",
    "36 star",
    "chart",
    "comparison",
    "timeline",
    "evolution",
    "plaque",
    "cemetery",
    "grave",
    "postcard",
    "committee",
    "logo",
)

# Capital/famous city names containing the word "city" that should NOT trigger city-flag exclusion
SAFE_CITY_NAMES = (
    "mexico city",
    "guatemala city",
    "kuwait city",
    "panama city",
    "vatican city",
    "ho chi minh city",
    "new york city",
    "quebec city",
    "belize city",  # handled carefully below
)


def is_clean_national_title(
    title: str,
    country: CountryInfo,
    all_country_names: Dict[str, List[str]],
    require_flag_word: bool = False,
) -> Optional[str]:
    """Return None if title looks clean for this country, else rejection reason."""
    if not title:
        return None
    tlow = title.lower()

    # City-flag checks (while allowing national flags photographed in Mexico City, etc.)
    if re.search(r"flag of [a-z\s]+ city\b", tlow) or "(city)" in tlow or "city flag" in tlow:
        if not any(safe in tlow for safe in ("mexico city", "kuwait city", "guatemala city", "panama city", "vatican city")):
            return "city_or_subnational_flag"
    if "flag of belize city" in tlow or "flag of luxembourg (city)" in tlow:
        return "city_or_subnational_flag"

    for kw in STRICT_EXCLUDE_SUBSTRINGS:
        if kw in tlow:
            return f"excluded_keyword:{kw}"

    # Historical years 1000-1989
    if re.search(r"(?:1[0-8]\d{2}|19[0-8]\d)", tlow):
        return "historical_year"

    # Multi-country mashups
    compound_ok = (
        "antigua and barbuda",
        "bosnia and herzegovina",
        "trinidad and tobago",
        "saint kitts and nevis",
        "saint vincent and the grenadines",
        "são tomé and príncipe",
        "sao tome and principe",
    )
    if " and " in tlow and not any(cn in tlow for cn in compound_ok):
        # Allow "flag of X and ..." only if it's clearly not two countries
        for other_f, other_names in all_country_names.items():
            if other_f == get_folder_name(country):
                continue
            if any(re.search(r"\b" + re.escape(on) + r"\b", tlow) for on in other_names if len(on) >= 4):
                return f"multi_or_wrong_country:{other_f}"

    # Check if title mentions a DIFFERENT country without mentioning this country
    folder = get_folder_name(country)
    own_names = all_country_names[folder]
    has_own = any(n in tlow for n in own_names)
    if not has_own:
        for other_f, other_names in all_country_names.items():
            if other_f == folder:
                continue
            if any(re.search(r"\b" + re.escape(on) + r"\b", tlow) for on in other_names if len(on) >= 4):
                return f"wrong_country:{other_f}"

    if require_flag_word:
        if not any(w in tlow for w in ("flag", "bandera", "drapeau", "fahne", "bandiera", "vlag", "flaga")):
            return "missing_flag_keyword"

    return None


def fetch_strict_commons_candidates(
    session,
    country: CountryInfo,
    all_country_names: Dict[str, List[str]],
    limit: int = 35,
) -> List[Dict[str, Any]]:
    """Fetch high-precision national flag candidates from Wikimedia Commons."""
    candidates: List[Dict[str, Any]] = []
    seen_titles: Set[str] = set()
    names_to_try = [country.name] + list(country.aliases[:1])

    def _collect_pages(pages: Dict[str, Any], require_flag_word: bool) -> None:
        for page in pages.values():
            title = page.get("title", "")
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            if is_clean_national_title(title, country, all_country_names, require_flag_word=require_flag_word):
                continue
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = (info.get("mime") or "").lower()
            if mime not in ALLOWED_DOWNLOAD_MIMES:
                continue
            width = info.get("width") or 0
            height = info.get("height") or 0
            if width < 80 or height < 56:
                continue
            extmeta = info.get("extmetadata") or {}
            license_short = ((extmeta.get("LicenseShortName") or {}).get("value") or "").strip()
            license_url = ((extmeta.get("LicenseUrl") or {}).get("value") or "").strip()
            if not is_permissive_license(license_short):
                continue
            download_url = info.get("thumburl") or (info.get("url") if mime != "image/svg+xml" else None)
            if not download_url:
                continue
            candidates.append(
                {
                    "title": title,
                    "url": download_url,
                    "source_page": info.get("descriptionurl") or download_url,
                    "mime": "image/png" if mime == "image/svg+xml" else mime,
                    "license": license_short,
                    "license_url": license_url,
                    "provider": "wikimedia_commons",
                    "is_photo": mime == "image/jpeg",
                }
            )

    # 1. Exact national flag categories first
    for cname in names_to_try:
        if len(candidates) >= limit:
            break
        for variant in (cname, f"the {cname}"):
            slug = variant.replace(" ", "_")
            for cat in (
                f"Category:Photographs_of_the_national_flag_of_{slug}",
                f"Category:National_flag_of_{slug}",
                f"Category:Waving_flags_of_{slug}",
                f"Category:Flags_of_{slug}",
            ):
                if len(candidates) >= limit:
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
                        "gcmlimit": 30,
                        "prop": "imageinfo",
                        "iiprop": "url|mime|size|extmetadata",
                        "iiurlwidth": 640,
                    },
                    pace_commons=True,
                )
                if resp is not None:
                    try:
                        pages = resp.json().get("query", {}).get("pages", {})
                        _collect_pages(pages, require_flag_word=True)
                    except ValueError:
                        pass

    # 2. High-precision search queries
    queries = []
    for cname in names_to_try:
        queries.extend([
            f'intitle:"National flag of {cname}" filetype:bitmap',
            f'intitle:"Flag of {cname}" filetype:bitmap',
            f'intitle:"Flag of the {cname}" filetype:bitmap',
            f'intitle:"Flag of {cname}"',
            f'"{cname}" "national flag" waving OR flagpole filetype:bitmap',
        ])

    for q in queries:
        if len(candidates) >= limit:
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
                "gsrlimit": 25,
                "prop": "imageinfo",
                "iiprop": "url|mime|size|extmetadata",
                "iiurlwidth": 640,
            },
            pace_commons=True,
        )
        if resp is not None:
            try:
                pages = resp.json().get("query", {}).get("pages", {})
                _collect_pages(pages, require_flag_word=True)
            except ValueError:
                pass

    # Prefer real-world photos first, then clean PNG/SVG renders
    candidates.sort(key=lambda c: (not c["is_photo"], c["title"]))
    return candidates[:limit]


def curate_flag_dataset(
    target_standard: int = 8,
    target_priority: int = 12,
    download_missing: bool = True,
    workers: int = 3,
) -> Dict[str, Any]:
    """Build clean dataset/curated/ from dataset/raw/ without modifying dataset/raw/."""
    CURATED_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_manifest = load_json(DATASET_MANIFEST_PATH, default={}) or {}
    raw_countries = raw_manifest.get("countries", {})

    all_country_names: Dict[str, List[str]] = {}
    for c in COUNTRIES:
        f = get_folder_name(c)
        all_country_names[f] = [c.name.lower()] + [a.lower() for a in c.aliases]

    # Pre-pass: index SHA-256 across all raw files to catch ALL cross-class exact duplicates
    raw_files_by_folder = list_class_images(RAW_DATASET_DIR)
    sha_to_locations: Dict[str, List[Tuple[str, Path]]] = defaultdict(list)
    file_hashes: Dict[Tuple[str, str], Tuple[str, str, Tuple[int, int]]] = {}
    corrupted_raw: List[Dict[str, str]] = []

    for folder, paths in raw_files_by_folder.items():
        manifest_recs = {
            r["filename"]: r
            for r in raw_countries.get(folder, {}).get("records", [])
        }
        for p in paths:
            rec = manifest_recs.get(p.name)
            if rec and rec.get("sha256") and rec.get("phash") and rec.get("width") and rec.get("height"):
                sha = rec["sha256"]
                phash = rec["phash"]
                dims = (int(rec["width"]), int(rec["height"]))
                sha_to_locations[sha].append((folder, p))
                file_hashes[(folder, p.name)] = (sha, phash, dims)
                continue
            try:
                sha, phash, dims = compute_image_hashes(p)
                sha_to_locations[sha].append((folder, p))
                file_hashes[(folder, p.name)] = (sha, phash, dims)
            except ImageValidationError as exc:
                corrupted_raw.append({"folder": folder, "filename": p.name, "error": str(exc)})

    cross_shas: Set[str] = {
        sha
        for sha, locs in sha_to_locations.items()
        if len({f for f, _ in locs}) > 1
    }

    removed_log: List[Dict[str, str]] = []
    curated_manifest: Dict[str, Any] = {}
    global_seen_shas: Set[str] = set()

    # Step 1: Copy clean files from dataset/raw -> dataset/curated
    for c in COUNTRIES:
        folder = get_folder_name(c)
        dest_dir = CURATED_DATASET_DIR / folder
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        raw_recs_by_name = {
            r["filename"]: r
            for r in raw_countries.get(folder, {}).get("records", [])
        }
        kept_records: List[Dict[str, Any]] = []
        seen_within_shas: Set[str] = set()
        seen_within_phashes: List[imagehash.ImageHash] = []

        for src_path in raw_files_by_folder.get(folder, []):
            key = (folder, src_path.name)
            if key not in file_hashes:
                continue
            sha, phash_str, dims = file_hashes[key]
            rec_meta = raw_recs_by_name.get(src_path.name, {})
            title = rec_meta.get("title") or ""

            if sha in cross_shas:
                removed_log.append({"folder": folder, "filename": src_path.name, "reason": "cross_class_exact_duplicate", "title": title})
                continue

            if src_path.name != f"{c.code}_official_flagcdn.png":
                bad_reason = is_clean_national_title(title, c, all_country_names, require_flag_word=False)
                if bad_reason:
                    removed_log.append({"folder": folder, "filename": src_path.name, "reason": bad_reason, "title": title})
                    continue

            if sha in seen_within_shas:
                removed_log.append({"folder": folder, "filename": src_path.name, "reason": "within_class_exact_duplicate", "title": title})
                continue

            ph_obj = imagehash.hex_to_hash(phash_str)
            if any((ph_obj - old_ph) <= PHASH_NEAR_DUPLICATE_THRESHOLD for old_ph in seen_within_phashes):
                removed_log.append({"folder": folder, "filename": src_path.name, "reason": "within_class_near_duplicate", "title": title})
                continue

            # Passed all quality checks -> copy into dataset/curated
            shutil.copy2(src_path, dest_dir / src_path.name)
            seen_within_shas.add(sha)
            global_seen_shas.add(sha)
            seen_within_phashes.append(ph_obj)
            kept_records.append(
                {
                    "filename": src_path.name,
                    "provider": rec_meta.get("provider", "flagcdn" if "flagcdn" in src_path.name else "wikimedia_commons"),
                    "title": title or None,
                    "source_url": rec_meta.get("source_url"),
                    "license": rec_meta.get("license", "preserved"),
                    "sha256": sha,
                    "phash": phash_str,
                    "width": dims[0],
                    "height": dims[1],
                }
            )

        # Guarantee official flagcdn PNG exists
        official_name = f"{c.code}_official_flagcdn.png"
        if not (dest_dir / official_name).is_file():
            static_flag = PROJECT_ROOT / "static" / "flags" / f"{c.code}.png"
            if static_flag.is_file():
                shutil.copy2(static_flag, dest_dir / official_name)
                sha, phash_str, dims = compute_image_hashes(dest_dir / official_name)
                global_seen_shas.add(sha)
                kept_records.insert(
                    0,
                    {
                        "filename": official_name,
                        "provider": "flagcdn",
                        "title": None,
                        "source_url": f"https://flagcdn.com/w640/{c.code}.png",
                        "license": "Public Domain (Official National Flag)",
                        "sha256": sha,
                        "phash": phash_str,
                        "width": dims[0],
                        "height": dims[1],
                    },
                )

        curated_manifest[folder] = {
            "code": c.code,
            "name": c.name,
            "folder": folder,
            "count": len(kept_records),
            "records": kept_records,
        }

    # Step 2: Top up weak or priority classes from Wikimedia Commons
    added_count = 0
    if download_missing:
        to_top_up: List[Tuple[CountryInfo, int]] = []
        for c in COUNTRIES:
            folder = get_folder_name(c)
            target = target_priority if c.code in PRIORITY_CODES else target_standard
            curr_count = curated_manifest[folder]["count"]
            if curr_count < target:
                to_top_up.append((c, target))

        print(f"Topping up {len(to_top_up)} weak/priority countries from Wikimedia Commons...", flush=True)

        def _top_up_one(item: Tuple[CountryInfo, int]) -> Tuple[str, List[Dict[str, Any]]]:
            country, target = item
            folder = get_folder_name(country)
            dest_dir = CURATED_DATASET_DIR / folder
            existing = curated_manifest[folder]["records"]
            local_shas = {r["sha256"] for r in existing}
            local_phashes = [imagehash.hex_to_hash(r["phash"]) for r in existing]
            sess = create_session()
            cands = fetch_strict_commons_candidates(sess, country, all_country_names, limit=30)
            new_recs: List[Dict[str, Any]] = []
            idx = 100
            for cand in cands:
                if len(existing) + len(new_recs) >= target:
                    break
                resp = request_with_retries(sess, cand["url"], pace_commons=False)
                if resp is None:
                    continue
                parsed = validate_bytes_and_hashes(resp.content)
                if parsed is None:
                    continue
                sha, phash_str, dims = parsed
                if dims[0] < 64 or dims[1] < 48:
                    continue
                if sha in local_shas or sha in global_seen_shas:
                    continue
                ph_obj = imagehash.hex_to_hash(phash_str)
                if any((ph_obj - old_ph) <= PHASH_NEAR_DUPLICATE_THRESHOLD for old_ph in local_phashes):
                    continue

                idx += 1
                ext = ext_for_mime(cand["mime"])
                fname = f"{country.code}_curated_{idx:03d}{ext}"
                while (dest_dir / fname).exists():
                    idx += 1
                    fname = f"{country.code}_curated_{idx:03d}{ext}"
                (dest_dir / fname).write_bytes(resp.content)
                local_shas.add(sha)
                global_seen_shas.add(sha)
                local_phashes.append(ph_obj)
                new_recs.append(
                    {
                        "filename": fname,
                        "provider": cand["provider"],
                        "title": cand["title"],
                        "source_url": cand["source_page"],
                        "license": cand["license"],
                        "sha256": sha,
                        "phash": phash_str,
                        "width": dims[0],
                        "height": dims[1],
                    }
                )
            return folder, new_recs

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_top_up_one, item) for item in to_top_up]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    folder, new_recs = fut.result()
                    if new_recs:
                        curated_manifest[folder]["records"].extend(new_recs)
                        curated_manifest[folder]["count"] = len(curated_manifest[folder]["records"])
                        added_count += len(new_recs)
                    if i % 10 == 0 or i == len(to_top_up):
                        print(f"  Top-up progress: {i}/{len(to_top_up)} (added {added_count} clean images)", flush=True)
                except Exception as exc:
                    print(f"  Top-up warning: {exc}", flush=True)

    counts = [v["count"] for v in curated_manifest.values()]
    weak_after = [
        {"code": v["code"], "name": v["name"], "folder": v["folder"], "count": v["count"]}
        for v in curated_manifest.values()
        if v["count"] < 5
    ]

    save_json(CURATED_MANIFEST_PATH, {"countries": curated_manifest})

    report = {
        "raw_total_images": sum(len(v) for v in raw_files_by_folder.values()),
        "raw_corrupted_images": len(corrupted_raw),
        "removed_polluted_or_duplicate_count": len(removed_log),
        "newly_downloaded_clean_count": added_count,
        "curated_total_images": sum(counts),
        "curated_countries": len(curated_manifest),
        "min_images_per_country": min(counts) if counts else 0,
        "mean_images_per_country": round(sum(counts) / len(counts), 2) if counts else 0.0,
        "max_images_per_country": max(counts) if counts else 0,
        "weak_classes_under_5_count": len(weak_after),
        "weak_classes_under_5": weak_after,
        "removed_breakdown": {
            "cross_class_exact_duplicate": sum(1 for r in removed_log if r["reason"] == "cross_class_exact_duplicate"),
            "within_class_duplicate": sum(1 for r in removed_log if "within_class" in r["reason"]),
            "wrong_country_or_multi": sum(1 for r in removed_log if "wrong_country" in r["reason"] or "multi_or_wrong" in r["reason"]),
            "non_national_or_excluded": sum(1 for r in removed_log if "excluded_keyword" in r["reason"] or "city_" in r["reason"] or "historical" in r["reason"]),
        },
        "removed_samples": removed_log[:120],
        "per_country_counts": {k: v["count"] for k, v in sorted(curated_manifest.items())},
    }
    save_json(QUALITY_REPORT_PATH, report)
    return report


def collect_non_flag_dataset(target_real: int = 240, target_synthetic: int = 90) -> Dict[str, Any]:
    """Collect real-world non-flag images from Wikimedia Commons + synthetic non-flags."""
    real_dir = NON_FLAG_DATASET_DIR / "real"
    synth_dir = NON_FLAG_DATASET_DIR / "synthetic"
    real_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real-world non-flag photos from diverse Commons categories
    existing_real = list(real_dir.glob("*"))
    seen_shas: Set[str] = set()
    for p in existing_real:
        try:
            sha, _, _ = compute_image_hashes(p)
            seen_shas.add(sha)
        except ImageValidationError:
            p.unlink(missing_ok=True)

    non_flag_categories = [
        "Category:Quality_images_of_cats",
        "Category:Quality_images_of_dogs",
        "Category:Quality_images_of_landscapes",
        "Category:Quality_images_of_automobiles",
        "Category:Quality_images_of_food",
        "Category:Quality_images_of_flowers",
        "Category:Quality_images_of_architecture",
        "Category:Quality_images_of_birds",
        "Category:Quality_images_of_bridges",
        "Category:Quality_images_of_mountains",
        "Category:Quality_images_of_trees",
        "Category:Quality_images_of_portraits",
    ]
    exclude_flag_words = ("flag", "banner", "ensign", "drapeau", "bandera", "fahne", "vlag", "flaga", "embassy")

    if len(list(real_dir.glob("*"))) < target_real:
        sess = create_session()
        idx = len(list(real_dir.glob("*")))
        for cat in non_flag_categories:
            if idx >= target_real:
                break
            resp = request_with_retries(
                sess,
                COMMONS_API_URL,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "categorymembers",
                    "gcmtitle": cat,
                    "gcmtype": "file",
                    "gcmlimit": 30,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size|extmetadata",
                    "iiurlwidth": 480,
                },
                pace_commons=True,
            )
            if resp is None:
                continue
            try:
                pages = resp.json().get("query", {}).get("pages", {})
            except ValueError:
                continue
            for page in pages.values():
                if idx >= target_real:
                    break
                title = page.get("title", "")
                if any(w in title.lower() for w in exclude_flag_words):
                    continue
                infos = page.get("imageinfo") or []
                if not infos:
                    continue
                info = infos[0]
                mime = (info.get("mime") or "").lower()
                if mime not in ("image/jpeg", "image/png"):
                    continue
                extmeta = info.get("extmetadata") or {}
                lic = ((extmeta.get("LicenseShortName") or {}).get("value") or "").strip()
                if not is_permissive_license(lic):
                    continue
                dl_url = info.get("thumburl") or info.get("url")
                if not dl_url:
                    continue
                img_resp = request_with_retries(sess, dl_url, pace_commons=False)
                if img_resp is None:
                    continue
                parsed = validate_bytes_and_hashes(img_resp.content)
                if parsed is None:
                    continue
                sha, _, dims = parsed
                if dims[0] < 64 or dims[1] < 64 or sha in seen_shas:
                    continue
                idx += 1
                ext = ".png" if mime == "image/png" else ".jpg"
                (real_dir / f"nonflag_{idx:04d}{ext}").write_bytes(img_resp.content)
                seen_shas.add(sha)

    # 2. Synthetic non-flag images (noise, solid colors, gradients, random shapes, documents/charts)
    rng = np.random.default_rng(42)
    existing_synth = len(list(synth_dir.glob("*.png")))
    for i in range(existing_synth, target_synthetic):
        mode = i % 5
        if mode == 0:
            # Random noise
            arr = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
        elif mode == 1:
            # Solid color
            col = tuple(int(x) for x in rng.integers(0, 256, 3))
            img = Image.new("RGB", (224, 224), col)
        elif mode == 2:
            # Smooth gradient
            c1 = rng.integers(0, 256, 3).astype(np.float32)
            c2 = rng.integers(0, 256, 3).astype(np.float32)
            t = np.linspace(0, 1, 224, dtype=np.float32)[:, None, None]
            arr = (c1 * (1 - t) + c2 * t).astype(np.uint8)
            arr = np.broadcast_to(arr, (224, 224, 3)).copy()
            img = Image.fromarray(arr)
        elif mode == 3:
            # Checkerboard / UI-like blocks
            img = Image.new("RGB", (224, 224), (245, 245, 245))
            draw = ImageDraw.Draw(img)
            for _ in range(15):
                x0, y0 = int(rng.integers(0, 180)), int(rng.integers(0, 180))
                x1, y1 = x0 + int(rng.integers(15, 60)), y0 + int(rng.integers(10, 40))
                col = tuple(int(x) for x in rng.integers(30, 220, 3))
                draw.rectangle([x0, y0, x1, y1], fill=col)
        else:
            # Random diagonal lines & ellipses (abstract non-flag art)
            bg = tuple(int(x) for x in rng.integers(180, 255, 3))
            img = Image.new("RGB", (224, 224), bg)
            draw = ImageDraw.Draw(img)
            for _ in range(8):
                pts = [int(rng.integers(0, 224)) for _ in range(4)]
                col = tuple(int(x) for x in rng.integers(0, 200, 3))
                draw.line(pts, fill=col, width=int(rng.integers(2, 8)))
                draw.ellipse([min(pts[0], pts[2]), min(pts[1], pts[3]), max(pts[0], pts[2]) + 10, max(pts[1], pts[3]) + 10], outline=col, width=2)
        img.save(synth_dir / f"synth_nonflag_{i:04d}.png", format="PNG")
        img.close()

    real_count = len(list(real_dir.glob("*")))
    synth_count = len(list(synth_dir.glob("*")))
    return {"real_non_flag": real_count, "synthetic_non_flag": synth_count, "total_non_flag": real_count + synth_count}


def main() -> None:
    parser = argparse.ArgumentParser(description="Curate clean GlobalFlag AI dataset and non-flag samples.")
    parser.add_argument("--target-standard", type=int, default=8)
    parser.add_argument("--target-priority", type=int, default=12)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--non-flag-real", type=int, default=220)
    parser.add_argument("--non-flag-synth", type=int, default=90)
    args = parser.parse_args()

    print("=== Curating Flag Dataset (preserving dataset/raw/) ===")
    report = curate_flag_dataset(
        target_standard=args.target_standard,
        target_priority=args.target_priority,
        download_missing=not args.skip_download,
    )
    print(
        f"Raw: {report['raw_total_images']} -> Removed: {report['removed_polluted_or_duplicate_count']} "
        f"-> Downloaded clean: {report['newly_downloaded_clean_count']} "
        f"-> Curated total: {report['curated_total_images']} across {report['curated_countries']} countries"
    )
    print(
        f"Min/Mean/Max per country: {report['min_images_per_country']} / "
        f"{report['mean_images_per_country']} / {report['max_images_per_country']}"
    )
    print(f"Weak classes (<5): {report['weak_classes_under_5_count']}")

    print("\n=== Collecting Non-Flag Dataset ===")
    nf = collect_non_flag_dataset(
        target_real=args.non_flag_real,
        target_synthetic=args.non_flag_synth,
    )
    print(f"Non-flag dataset: {nf}")


if __name__ == "__main__":
    main()
