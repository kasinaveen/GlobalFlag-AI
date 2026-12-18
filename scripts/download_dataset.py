"""Automated dataset collection script for GlobalFlag AI.

Collects diverse national flag images (official flag illustrations plus real-world
photographs and distinct flag renditions) for all 195 UN-recognized sovereign
countries from legitimate, publicly accessible sources with documented licensing:
  1. Flagpedia / FlagCDN (https://flagcdn.com) - Public Domain standard flag PNGs.
  2. Wikimedia Commons API (https://commons.wikimedia.org/w/api.php) - Real-world
     photographs and flag variations under CC-BY / CC-BY-SA / CC0 / Public Domain.

Usage:
    python scripts/download_dataset.py --target-per-country 10 --similar-target 14
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import imagehash
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_MANIFEST_PATH,
    PHASH_NEAR_DUPLICATE_THRESHOLD,
    RAW_DATASET_DIR,
)
from src.countries import (
    COUNTRIES,
    SIMILAR_FLAG_PAIRS,
    CountryInfo,
    get_folder_name,
)
from src.dataset_utils import compute_sha256, load_json, save_json
from src.preprocessing import ImageValidationError, validate_and_load_image

USER_AGENT = "GlobalFlagAI/1.0 (https://github.com/globalflag-ai; educational-ml-research)"
COMMONS_API_URL = "https://commons.wikimedia.org/w/api.php"
FLAGCDN_URL_TEMPLATE = "https://flagcdn.com/w640/{code}.png"

EXCLUDED_TITLE_KEYWORDS = (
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
    "air force",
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
    "fortune",
    "captured",
    "soldiers",
    "diagram",
    "proposed flag",
    "former flag",
    "historical flag",
    "soviet socialist",
    "kingdom of",
    "protectorate",
    "colony",
    "colouring page",
    "coloring page",
    "monocrome",
    "monochrome",
    "blank",
    "outline",
    "cropped",
    "meets with",
    "ambassador",
    "minister",
    "president",
    "foundation stone",
    "flagstaff stand",
    "olympic",
    "committee",
    "logo",
    "plaque",
    "cemetery",
    "grave",
    "postcard",
    "emoji",
    "twemoji",
    "noto emoji",
    "nuvola",
    "vertical",
    "flags of the world",
    "flags of africa",
    "flags of asia",
    "flags of europe",
    "chart",
    "comparison",
    "timeline",
    "evolution",
    "inscribed",
    "jsdf",
)

ALLOWED_DOWNLOAD_MIMES = {"image/jpeg", "image/png", "image/webp", "image/svg+xml"}
ALLOWED_LICENSE_SUBSTRINGS = (
    "cc",
    "public domain",
    "pd",
    "gfdl",
    "attribution",
    "copyrighted free use",
    "free",
)

SIMILAR_COUNTRY_CODES: Set[str] = {c for pair in SIMILAR_FLAG_PAIRS for c in pair}

_RATE_LOCK = threading.Lock()
_LAST_COMMONS_CALL = 0.0
MIN_COMMONS_INTERVAL_SEC = 0.16


def _pace_commons_request() -> None:
    """Enforce polite global pacing across worker threads for Wikimedia Commons."""
    global _LAST_COMMONS_CALL
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_COMMONS_CALL
        if elapsed < MIN_COMMONS_INTERVAL_SEC:
            time.sleep(MIN_COMMONS_INTERVAL_SEC - elapsed)
        _LAST_COMMONS_CALL = time.monotonic()


def create_session() -> requests.Session:
    """Create an HTTP session with polite headers."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def request_with_retries(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = 20,
    max_retries: int = 4,
    pace_commons: bool = False,
) -> Optional[requests.Response]:
    """Perform GET request with rate pacing and exponential backoff."""
    for attempt in range(max_retries):
        if pace_commons:
            _pace_commons_request()
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else 2.0 * (2 ** attempt)
                )
                time.sleep(min(wait, 20.0))
                continue
            return None
        except requests.RequestException:
            if attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
    return None


def is_relevant_commons_title(title: str, require_flag_word: bool = True) -> bool:
    """Filter out non-flag photographs, diagrams, coats of arms, and historical flags."""
    lower = title.lower()
    if any(kw in lower for kw in EXCLUDED_TITLE_KEYWORDS):
        return False
    # Avoid obvious historical years like 1867-1948 or 1952
    if re.search(r"(?:1[0-8]\d{2}|19[0-8]\d)", lower):
        return False
    # Avoid multi-country mashups like "Flag of X and Y"
    if " and " in lower and "antigua and barbuda" not in lower and "bosnia and herzegovina" not in lower and "trinidad and tobago" not in lower and "saint kitts and nevis" not in lower and "saint vincent and the grenadines" not in lower and "são tomé and príncipe" not in lower and "sao tome and principe" not in lower:
        return False
    if require_flag_word:
        if not any(w in lower for w in ("flag", "bandera", "drapeau", "fahne", "bandiera", "vlag", "flaga")):
            return False
    return True


def is_permissive_license(license_name: str) -> bool:
    """Ensure image license permits download and ML research usage."""
    if not license_name:
        return False
    lower = license_name.lower()
    if "fair use" in lower or "non-free" in lower or "all rights reserved" in lower:
        return False
    return any(tok in lower for tok in ALLOWED_LICENSE_SUBSTRINGS)


def _extract_candidates_from_pages(
    pages: Dict[str, Any],
    seen_titles: Set[str],
    require_flag_word: bool = True,
) -> List[Dict[str, Any]]:
    """Extract validated Commons candidate records from MediaWiki API pages payload."""
    out: List[Dict[str, Any]] = []
    for page in pages.values():
        title = page.get("title", "")
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)
        if not is_relevant_commons_title(title, require_flag_word=require_flag_word):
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
        if width < 64 or height < 48:
            continue

        extmeta = info.get("extmetadata") or {}
        license_short = (
            (extmeta.get("LicenseShortName") or {}).get("value") or ""
        ).strip()
        license_url = (
            (extmeta.get("LicenseUrl") or {}).get("value") or ""
        ).strip()
        if not is_permissive_license(license_short):
            continue

        # For SVGs or large bitmaps, use the 640px PNG/JPEG thumburl rendered by Wikimedia
        download_url = info.get("thumburl") or (
            info.get("url") if mime != "image/svg+xml" else None
        )
        if not download_url:
            continue

        out.append(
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
    return out


def fetch_commons_candidates(
    session: requests.Session,
    country: CountryInfo,
    limit: int = 35,
) -> List[Dict[str, Any]]:
    """Query Wikimedia Commons categories and intitle flag searches for diverse flags."""
    candidates: List[Dict[str, Any]] = []
    seen_titles: Set[str] = set()

    names_to_try = [country.name] + list(country.aliases[:1])

    # 1. Curated Wikimedia categories (photos of national flag + national flag variations)
    for cname in names_to_try:
        if len(candidates) >= limit:
            break
        for variant_name in (cname, f"the {cname}"):
            cat_slug = variant_name.replace(" ", "_")
            for cat_title in (
                f"Category:Photographs_of_the_national_flag_of_{cat_slug}",
                f"Category:National_flag_of_{cat_slug}",
                f"Category:Flags_of_{cat_slug}",
            ):
                if len(candidates) >= limit:
                    break
                params = {
                    "action": "query",
                    "format": "json",
                    "generator": "categorymembers",
                    "gcmtitle": cat_title,
                    "gcmtype": "file",
                    "gcmlimit": 25,
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size|extmetadata",
                    "iiurlwidth": 640,
                }
                resp = request_with_retries(
                    session, COMMONS_API_URL, params=params, pace_commons=True
                )
                if resp is None:
                    continue
                try:
                    pages = resp.json().get("query", {}).get("pages", {})
                except ValueError:
                    continue
                candidates.extend(
                    _extract_candidates_from_pages(
                        pages, seen_titles, require_flag_word=True
                    )
                )

    # 2. Targeted intitle searches for waving/photographed/variant flag files
    search_queries: List[str] = []
    for cname in names_to_try:
        search_queries.append(f'intitle:"Flag of {cname}" filetype:bitmap')
        search_queries.append(f'intitle:"Flag of the {cname}" filetype:bitmap')
        search_queries.append(f'intitle:"Flag of {cname}"')
        search_queries.append(f'intitle:"Flag of the {cname}"')
        search_queries.append(f'"{cname}" "national flag" filetype:bitmap')

    for query in search_queries:
        if len(candidates) >= limit:
            break
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": query,
            "gsrlimit": 20,
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": 640,
        }
        resp = request_with_retries(
            session, COMMONS_API_URL, params=params, pace_commons=True
        )
        if resp is None:
            continue
        try:
            pages = resp.json().get("query", {}).get("pages", {})
        except ValueError:
            continue
        candidates.extend(
            _extract_candidates_from_pages(pages, seen_titles, require_flag_word=True)
        )

    # Fallback: broader search if still very few candidates
    if len(candidates) < 6:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": 6,
            "gsrsearch": f'"{country.name}" flag waving OR embassy OR flagpole filetype:bitmap',
            "gsrlimit": 15,
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": 640,
        }
        resp = request_with_retries(
            session, COMMONS_API_URL, params=params, pace_commons=True
        )
        if resp is not None:
            try:
                pages = resp.json().get("query", {}).get("pages", {})
                candidates.extend(
                    _extract_candidates_from_pages(pages, seen_titles, require_flag_word=False)
                )
            except ValueError:
                pass

    # Prefer real-world JPEG photographs first, then PNG/WEBP variations
    candidates.sort(key=lambda c: (not c["is_photo"], c["title"]))
    return candidates[:limit]


def ext_for_mime(mime: str) -> str:
    """Return clean file extension for an image MIME type."""
    if mime == "image/png":
        return ".png"
    if mime == "image/webp":
        return ".webp"
    return ".jpg"


def validate_bytes_and_hashes(
    raw_bytes: bytes,
) -> Optional[Tuple[str, str, Tuple[int, int]]]:
    """Validate downloaded image bytes in memory and compute SHA256 + pHash."""
    try:
        img = validate_and_load_image(raw_bytes)
    except ImageValidationError:
        return None
    try:
        sha = hashlib.sha256(raw_bytes).hexdigest()
        phash = str(imagehash.phash(img))
        dims = img.size
        return sha, phash, dims
    finally:
        img.close()


def collect_country_images(
    country: CountryInfo,
    target_count: int,
    force: bool = False,
) -> Dict[str, Any]:
    """Download and validate flag images for a single country."""
    folder_name = get_folder_name(country)
    country_dir = RAW_DATASET_DIR / folder_name
    country_dir.mkdir(parents=True, exist_ok=True)

    session = create_session()
    existing_files = sorted(
        p
        for p in country_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )

    records: List[Dict[str, Any]] = []
    seen_sha: Set[str] = set()
    seen_phashes: List[imagehash.ImageHash] = []

    if not force:
        for path in existing_files:
            try:
                img = validate_and_load_image(path)
                sha = compute_sha256(path)
                ph = imagehash.phash(img)
                dims = img.size
                img.close()
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)
                seen_phashes.append(ph)
                records.append(
                    {
                        "filename": path.name,
                        "provider": "existing_validated",
                        "source_url": None,
                        "license": "preserved",
                        "sha256": sha,
                        "phash": str(ph),
                        "width": dims[0],
                        "height": dims[1],
                    }
                )
            except ImageValidationError:
                path.unlink(missing_ok=True)

    if len(records) >= target_count:
        return {
            "code": country.code,
            "name": country.name,
            "folder": folder_name,
            "count": len(records),
            "target": target_count,
            "shortage": False,
            "records": records,
        }

    def is_duplicate(sha: str, phash_str: str) -> bool:
        if sha in seen_sha:
            return True
        ph = imagehash.hex_to_hash(phash_str)
        for existing_ph in seen_phashes:
            if (ph - existing_ph) <= PHASH_NEAR_DUPLICATE_THRESHOLD:
                return True
        return False

    # 1. Official standard flag illustration from FlagCDN (Public Domain)
    official_path = country_dir / f"{country.code}_official_flagcdn.png"
    if not official_path.exists() or force:
        flagcdn_url = FLAGCDN_URL_TEMPLATE.format(code=country.code)
        resp = request_with_retries(session, flagcdn_url, pace_commons=False)
        if resp is not None:
            parsed = validate_bytes_and_hashes(resp.content)
            if parsed is not None:
                sha, phash_str, dims = parsed
                if not is_duplicate(sha, phash_str):
                    official_path.write_bytes(resp.content)
                    seen_sha.add(sha)
                    seen_phashes.append(imagehash.hex_to_hash(phash_str))
                    records.append(
                        {
                            "filename": official_path.name,
                            "provider": "flagcdn",
                            "source_url": flagcdn_url,
                            "license": "Public Domain (Official National Flag)",
                            "sha256": sha,
                            "phash": phash_str,
                            "width": dims[0],
                            "height": dims[1],
                        }
                    )

    # 2. Diverse real-world & alternative flag images from Wikimedia Commons
    if len(records) < target_count:
        candidates = fetch_commons_candidates(
            session, country, limit=max(24, target_count * 2)
        )
        idx = len(records)
        for cand in candidates:
            if len(records) >= target_count:
                break
            resp = request_with_retries(session, cand["url"], pace_commons=False)
            if resp is None:
                continue
            parsed = validate_bytes_and_hashes(resp.content)
            if parsed is None:
                continue
            sha, phash_str, dims = parsed
            if is_duplicate(sha, phash_str):
                continue

            idx += 1
            ext = ext_for_mime(cand["mime"])
            fname = f"{country.code}_commons_{idx:03d}{ext}"
            out_path = country_dir / fname
            while out_path.exists():
                idx += 1
                fname = f"{country.code}_commons_{idx:03d}{ext}"
                out_path = country_dir / fname

            out_path.write_bytes(resp.content)
            seen_sha.add(sha)
            seen_phashes.append(imagehash.hex_to_hash(phash_str))
            records.append(
                {
                    "filename": fname,
                    "provider": cand["provider"],
                    "title": cand["title"],
                    "source_url": cand["source_page"],
                    "download_url": cand["url"],
                    "license": cand["license"],
                    "license_url": cand["license_url"],
                    "sha256": sha,
                    "phash": phash_str,
                    "width": dims[0],
                    "height": dims[1],
                }
            )

    return {
        "code": country.code,
        "name": country.name,
        "folder": folder_name,
        "count": len(records),
        "target": target_count,
        "shortage": len(records) < target_count,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GlobalFlag AI dataset.")
    parser.add_argument(
        "--target-per-country",
        type=int,
        default=10,
        help="Target number of diverse images per standard country (default: 10).",
    )
    parser.add_argument(
        "--similar-target",
        type=int,
        default=14,
        help="Target images for visually similar flag countries (default: 14).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Concurrent download workers (default: 3 with global API pacing).",
    )
    parser.add_argument(
        "--countries",
        nargs="*",
        default=None,
        help="Optional list of ISO-2 codes to download (default: all 195 countries).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if validated images already exist.",
    )
    args = parser.parse_args()

    RAW_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    selected = COUNTRIES
    if args.countries:
        wanted = {c.lower() for c in args.countries}
        selected = [c for c in COUNTRIES if c.code in wanted]

    existing_manifest = load_json(DATASET_MANIFEST_PATH, default={})
    countries_manifest: Dict[str, Any] = existing_manifest.get("countries", {})

    print(
        f"Starting dataset collection for {len(selected)} countries "
        f"(standard target={args.target_per_country}, similar-flag target={args.similar_target})..."
    )

    completed = 0
    shortages: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {}
        for country in selected:
            target = (
                args.similar_target
                if country.code in SIMILAR_COUNTRY_CODES
                else args.target_per_country
            )
            fut = executor.submit(collect_country_images, country, target, args.force)
            future_map[fut] = country

        for fut in as_completed(future_map):
            country = future_map[fut]
            completed += 1
            try:
                res = fut.result()
                prev_records = {
                    r["filename"]: r
                    for r in countries_manifest.get(res["folder"], {}).get("records", [])
                }
                merged_records = []
                for rec in res["records"]:
                    if rec["provider"] == "existing_validated" and rec["filename"] in prev_records:
                        merged_records.append(prev_records[rec["filename"]])
                    else:
                        merged_records.append(rec)
                res["records"] = merged_records
                countries_manifest[res["folder"]] = res

                if res["shortage"]:
                    shortages.append(
                        {"code": res["code"], "name": res["name"], "count": res["count"], "target": res["target"]}
                    )
                if completed % 10 == 0 or completed == len(selected):
                    print(
                        f"[{completed}/{len(selected)}] Latest: {res['name']} ({res['code']}) -> "
                        f"{res['count']}/{res['target']} images",
                        flush=True,
                    )
                if completed % 25 == 0:
                    total_images = sum(v.get("count", 0) for v in countries_manifest.values())
                    save_json(
                        DATASET_MANIFEST_PATH,
                        {
                            "total_countries_configured": len(COUNTRIES),
                            "countries_collected": len(countries_manifest),
                            "total_images": total_images,
                            "shortages_count": len(shortages),
                            "shortages": sorted(shortages, key=lambda x: x["count"]),
                            "countries": countries_manifest,
                        },
                    )
            except Exception as exc:
                print(f"[ERROR] {country.name} ({country.code}): {exc}")
                shortages.append(
                    {"code": country.code, "name": country.name, "count": 0, "target": args.target_per_country, "error": str(exc)}
                )

    total_images = sum(v.get("count", 0) for v in countries_manifest.values())
    manifest_payload = {
        "total_countries_configured": len(COUNTRIES),
        "countries_collected": len(countries_manifest),
        "total_images": total_images,
        "shortages_count": len(shortages),
        "shortages": sorted(shortages, key=lambda x: x["count"]),
        "sources": [
            {
                "name": "FlagCDN / Flagpedia",
                "url": "https://flagcdn.com",
                "license": "Public Domain (National Flag Artwork)",
            },
            {
                "name": "Wikimedia Commons API",
                "url": "https://commons.wikimedia.org/w/api.php",
                "license": "Per-file CC-BY / CC-BY-SA / CC0 / Public Domain (recorded per image)",
            },
        ],
        "countries": countries_manifest,
    }
    save_json(DATASET_MANIFEST_PATH, manifest_payload)
    print(
        f"Collection finished: {total_images} total images across {len(countries_manifest)} countries. "
        f"Shortages (< target): {len(shortages)} countries. Manifest saved to {DATASET_MANIFEST_PATH}."
    )


if __name__ == "__main__":
    main()
