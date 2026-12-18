"""Shared dataset inspection, hashing, and JSON manifest utilities."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imagehash
from PIL import Image

from src.preprocessing import validate_and_load_image


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_image_hashes(file_path: Path) -> Tuple[str, str, Tuple[int, int]]:
    """Validate an image and return (sha256, perceptual_hash_hex, (width, height))."""
    sha = compute_sha256(file_path)
    img = validate_and_load_image(file_path)
    try:
        dims = img.size
        phash = str(imagehash.phash(img))
        return sha, phash, dims
    finally:
        img.close()


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Compute Hamming distance between two hex perceptual hashes."""
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON file if it exists, otherwise return default."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Any) -> None:
    """Write JSON atomically with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def list_class_images(root_dir: Path) -> Dict[str, List[Path]]:
    """Return sorted mapping of class_folder -> sorted list of image paths."""
    result: Dict[str, List[Path]] = {}
    if not root_dir.exists():
        return result
    valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for class_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in valid_exts
        )
        result[class_dir.name] = files
    return result
