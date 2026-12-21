"""Unit tests covering visual feature disambiguation across all 20 similar-flag groups."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.config import BASE_DIR
from src.countries import SIMILAR_FLAG_GROUPS, is_similar_pair
from src.visual_disambiguator import (
    analyze_group_visual_evidence,
    analyze_similar_pair_visual_evidence,
)

STATIC_FLAGS = BASE_DIR / "static" / "flags"


def _load_official(code: str) -> Image.Image:
    with Image.open(STATIC_FLAGS / f"{code}.png") as im:
        return im.convert("RGB")


def test_all_20_groups_registered_in_countries() -> None:
    assert len(SIMILAR_FLAG_GROUPS) == 20
    for grp in SIMILAR_FLAG_GROUPS:
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                assert is_similar_pair(grp[i], grp[j])


@pytest.mark.parametrize(
    ("code", "candidates"),
    [
        ("td", ["td", "ro"]),
        ("ro", ["td", "ro"]),
        ("id", ["id", "mc"]),
        ("mc", ["id", "mc"]),
        ("nl", ["nl", "lu"]),
        ("lu", ["nl", "lu"]),
        ("ad", ["td", "ro", "ad", "md"]),
        ("md", ["td", "ro", "ad", "md"]),
        ("ml", ["ml", "sn"]),
        ("sn", ["ml", "sn"]),
        ("it", ["it", "mx"]),
        ("mx", ["it", "mx"]),
        ("au", ["au", "nz"]),
        ("nz", ["au", "nz"]),
        ("bo", ["bo", "gh"]),
        ("gh", ["bo", "gh"]),
        ("in", ["in", "ne"]),
        ("ne", ["in", "ne"]),
        ("bh", ["bh", "qa"]),
        ("qa", ["bh", "qa"]),
        ("ru", ["ru", "si", "sk"]),
        ("si", ["ru", "si", "sk"]),
        ("sk", ["ru", "si", "sk"]),
        ("co", ["co", "ec", "ve"]),
        ("ec", ["co", "ec", "ve"]),
        ("ve", ["co", "ec", "ve"]),
        ("sv", ["sv", "hn", "ni"]),
        ("hn", ["sv", "hn", "ni"]),
        ("ni", ["sv", "hn", "ni"]),
        ("eg", ["eg", "iq", "ye"]),
        ("iq", ["eg", "iq", "ye"]),
        ("ye", ["eg", "iq", "ye"]),
        ("jo", ["jo", "ps"]),
        ("ps", ["jo", "ps"]),
        ("us", ["us", "lr"]),
        ("lr", ["us", "lr"]),
        ("hu", ["hu", "tj"]),
        ("tj", ["hu", "tj"]),
        ("ht", ["ht", "li"]),
        ("li", ["ht", "li"]),
        ("hr", ["hr", "py"]),
        ("py", ["hr", "py"]),
        ("cr", ["cr", "th"]),
        ("th", ["cr", "th"]),
        ("ie", ["ie", "ci"]),
        ("ci", ["ie", "ci"]),
    ],
)
def test_official_flag_distinguished_within_group(code: str, candidates: list[str]) -> None:
    img = _load_official(code)
    try:
        res = analyze_group_visual_evidence(img, candidates)
        assert res["evaluated"] is True
        assert res["conflict"] is False
        assert res["sufficient_detail"] is True
        assert res["supported_code"] == code
    finally:
        img.close()


@pytest.mark.parametrize(
    ("code", "candidates"),
    [
        ("mc", ["id", "mc"]),
        ("id", ["id", "mc"]),
        ("nl", ["nl", "lu"]),
        ("lu", ["nl", "lu"]),
        ("it", ["it", "mx"]),
        ("ro", ["td", "ro"]),
        ("hu", ["hu", "tj"]),
        ("cr", ["cr", "th"]),
    ],
)
def test_rotated_padded_flag_deskewed_and_distinguished(code: str, candidates: list[str]) -> None:
    img = _load_official(code)
    rot = img.rotate(12.0, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(128, 128, 128))
    try:
        res = analyze_group_visual_evidence(rot, candidates)
        assert res["evaluated"] is True
        assert res["sufficient_detail"] is True
        assert res["supported_code"] == code
    finally:
        img.close()
        rot.close()


def test_bahrain_qatar_conflict_flags_ambiguity() -> None:
    # Synthetic flag combining Bahrain bright red with 9 Qatar serrations -> conflict=True
    img = Image.new("RGB", (300, 180), (206, 17, 38))
    draw = ImageDraw.Draw(img)
    pts = [(0, 0), (80, 0)]
    step = 180 / 9.0
    for i in range(9):
        y_mid = (i + 0.5) * step
        y_end = (i + 1.0) * step
        pts.append((115, int(round(y_mid))))
        pts.append((80, int(round(y_end))))
    pts.append((0, 180))
    draw.polygon(pts, fill=(255, 255, 255))
    res = analyze_similar_pair_visual_evidence(img, "bh", "qa")
    img.close()
    assert res["evaluated"] is True
    assert res["conflict"] is True
    assert res["sufficient_detail"] is False


def test_civil_haiti_absence_does_not_force_liechtenstein() -> None:
    # Plain blue-top / red-bottom civil Haiti without crest must stay undecided
    img = Image.new("RGB", (300, 200), (0, 32, 159))
    arr = np.asarray(img, dtype=np.uint8).copy()
    arr[100:, :, :] = (210, 16, 52)
    civil = Image.fromarray(arr, mode="RGB")
    res = analyze_similar_pair_visual_evidence(civil, "ht", "li")
    civil.close()
    assert res["evaluated"] is True
    assert res["sufficient_detail"] is False
    assert res["supported_code"] is None


def test_paraguay_reverse_crest_still_distinguished_from_croatia() -> None:
    # Red-white-blue tricolor with plain top red and compact black/gold/blue reverse crest in white band
    arr = np.zeros((180, 300, 3), dtype=np.uint8)
    arr[:60, :, :] = (213, 43, 30)
    arr[60:120, :, :] = (255, 255, 255)
    arr[120:, :, :] = (0, 56, 168)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.ellipse([132, 72, 168, 108], outline=(20, 20, 20), width=3, fill=(212, 175, 55))
    res = analyze_similar_pair_visual_evidence(img, "hr", "py")
    img.close()
    assert res["evaluated"] is True
    assert res["sufficient_detail"] is True
    assert res["supported_code"] == "py"


def test_russia_not_misidentified_as_thailand() -> None:
    img = _load_official("ru")
    try:
        res = analyze_group_visual_evidence(img, ["th", "ru", "cr"])
        assert res["supported_code"] != "th"
        assert res["supported_code"] == "ru"
    finally:
        img.close()


def test_warm_and_faded_lighting_resilience_no_false_flip() -> None:
    # Warm-tinted Hungary must not falsely match Tajikistan gold crown
    hu = _load_official("hu")
    hu_arr = np.asarray(hu, dtype=np.float32)
    hu_arr[:, :, 0] *= 1.15
    hu_arr[:, :, 2] *= 0.80
    hu_warm = Image.fromarray(np.clip(hu_arr, 0, 255).astype(np.uint8))
    res_hu = analyze_similar_pair_visual_evidence(hu_warm, "hu", "tj")
    hu.close()
    hu_warm.close()
    assert res_hu["supported_code"] == "hu"

    # Faded Bahrain must stay bright_red (not maroon Qatar)
    bh = _load_official("bh")
    from PIL import ImageEnhance
    bh_faded = ImageEnhance.Color(bh).enhance(0.50)
    res_bh = analyze_similar_pair_visual_evidence(bh_faded, "bh", "qa")
    bh.close()
    bh_faded.close()
    assert res_bh["conflict"] is False
    assert res_bh["supported_code"] == "bh"

    # Warm-tinted Romania must not be overwritten as Chad
    ro = _load_official("ro")
    ro_arr = np.asarray(ro, dtype=np.float32)
    ro_arr[:, :, 0] *= 1.15
    ro_arr[:, :, 2] *= 0.80
    ro_warm = Image.fromarray(np.clip(ro_arr, 0, 255).astype(np.uint8))
    res_ro = analyze_similar_pair_visual_evidence(ro_warm, "td", "ro")
    ro.close()
    ro_warm.close()
    assert res_ro["supported_code"] != "td"

    # 1:1 square center-crop of red/white bicolor must stay undecided between Indonesia and Monaco
    id_img = _load_official("id")
    id_sq = id_img.crop((106, 0, 533, 427))
    res_sq = analyze_similar_pair_visual_evidence(id_sq, "id", "mc")
    id_img.close()
    id_sq.close()
    assert res_sq["sufficient_detail"] is False


@pytest.mark.parametrize(
    ("code", "candidates"),
    [
        ("lv", ["lv", "at"]),
        ("at", ["lv", "at"]),
        ("pr", ["pr", "cu"]),
        ("cu", ["pr", "cu"]),
        ("nf", ["nf", "ng"]),
        ("ng", ["nf", "ng"]),
        ("gb-eng", ["gb-eng", "gg", "ge"]),
        ("gg", ["gb-eng", "gg", "ge"]),
        ("ge", ["gb-eng", "gg", "ge"]),
        ("hk", ["hk", "mo"]),
        ("mo", ["hk", "mo"]),
        ("fo", ["fo", "ax", "no", "is"]),
        ("ax", ["fo", "ax", "no", "is"]),
        ("no", ["fo", "ax", "no", "is"]),
        ("is", ["fo", "ax", "no", "is"]),
        ("eh", ["eh", "jo", "ps"]),
    ],
)
def test_extended_territory_similar_flags_distinguished(code: str, candidates: list[str]) -> None:
    img = _load_official(code)
    try:
        res = analyze_group_visual_evidence(img, candidates)
        assert res["evaluated"] is True
        assert res["conflict"] is False
        assert res["sufficient_detail"] is True
        assert res["supported_code"] == code
    finally:
        img.close()
