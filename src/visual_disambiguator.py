"""Lightweight multi-feature visual verifier for the 20 visually similar flag groups.

Inspects layout orientation, stripe proportions, relative Lab/HSV color differences,
canton star arrangements, central emblems/coats of arms, hoist serrations, and native
aspect ratio on the uploaded RGB image (with optional neutral-margin deskewing for tilted
flag captures). Never assumes absent/obscured emblems prove another country, and flags
conflicting or insufficient visual evidence safely.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from PIL import Image

from src.countries import SIMILAR_FLAG_GROUPS


# ---------------------------------------------------------------------------
# Color, ROI & Rotation-Resilient Preprocessing Helpers
# ---------------------------------------------------------------------------

def _extract_roi(arr: np.ndarray, y0: float, y1: float, x0: float, x1: float) -> np.ndarray:
    h, w = arr.shape[:2]
    iy0 = max(0, min(h - 1, int(round(h * y0))))
    iy1 = max(iy0 + 1, min(h, int(round(h * y1))))
    ix0 = max(0, min(w - 1, int(round(w * x0))))
    ix1 = max(ix0 + 1, min(w, int(round(w * x1))))
    return arr[iy0:iy1, ix0:ix1]


def _looks_like_clean_flat_flag(arr: np.ndarray) -> bool:
    """Return True when inset edge bands match flat/clean flag geometry."""
    h, w = arr.shape[:2]
    if h < 48 or w < 48:
        return False
    y1, y2 = max(2, int(h * 0.06)), max(4, int(h * 0.14))
    yb1, yb2 = min(h - 4, int(h * 0.86)), min(h - 2, int(h * 0.94))
    x1, x2 = max(2, int(w * 0.06)), max(4, int(w * 0.14))
    xr1, xr2 = min(w - 4, int(w * 0.86)), min(w - 2, int(w * 0.94))
    mid_x1, mid_x2 = int(w * 0.14), int(w * 0.86)
    mid_y1, mid_y2 = int(h * 0.14), int(h * 0.86)

    top_std = float(np.max(np.std(arr[y1:y2, mid_x1:mid_x2, :], axis=(0, 1))))
    bot_std = float(np.max(np.std(arr[yb1:yb2, mid_x1:mid_x2, :], axis=(0, 1))))
    left_std = float(np.max(np.std(arr[mid_y1:mid_y2, x1:x2, :], axis=(0, 1))))
    right_std = float(np.max(np.std(arr[mid_y1:mid_y2, xr1:xr2, :], axis=(0, 1))))
    return (top_std < 20.0 and bot_std < 20.0) or (left_std < 20.0 and right_std < 20.0)


def _try_deskew_padded_flag(arr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """If corners share a uniform neutral border (e.g. rotated capture), crop & deskew gently."""
    h, w = arr.shape[:2]
    if min(h, w) < 64:
        return arr, False
    p = max(4, int(min(h, w) * 0.05))
    corners = np.concatenate(
        [
            arr[:p, :p].reshape(-1, 3),
            arr[:p, -p:].reshape(-1, 3),
            arr[-p:, :p].reshape(-1, 3),
            arr[-p:, -p:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    corner_std = float(np.max(np.std(corners, axis=0)))
    corner_chroma = float(np.max(corners) - np.min(corners))
    # Only treat corners as neutral padding (never colored stripes like Honduras/Thailand)
    if corner_std > 10.0 or corner_chroma > 20.0:
        return arr, False

    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(arr.astype(np.float32) - bg[None, None, :], axis=2)
    fg_mask = (dist > 16.0).astype(np.uint8)
    # Require clean neutral margins on ALL 4 outer 2px strips (never crop white-field flags whose stripes/crosses reach edges)
    outer_fg = max(
        float(np.mean(fg_mask[:2, :])),
        float(np.mean(fg_mask[-2:, :])),
        float(np.mean(fg_mask[:, :2])),
        float(np.mean(fg_mask[:, -2:])),
    )
    if outer_fg > 0.06:
        return arr, False
    edge_bg = float(np.mean(fg_mask[:p, :]) + np.mean(fg_mask[-p:, :]) + np.mean(fg_mask[:, :p]) + np.mean(fg_mask[:, -p:])) / 4.0
    if edge_bg > 0.35:
        return arr, False
    fg_frac = float(np.mean(fg_mask))
    if fg_frac < 0.25 or fg_frac > 0.96:
        return arr, False

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return arr, False
    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    (cx, cy), (rw, rh), angle = rect
    area = float(rw * rh)
    if area < 0.22 * h * w:
        return arr, False

    # Normalize angle to [-45, 45] while matching rect width/height orientation
    if rw < rh:
        rw, rh = rh, rw
        angle += 90.0
    if angle > 45.0:
        while angle > 45.0:
            angle -= 90.0
    elif angle < -45.0:
        while angle < -45.0:
            angle += 90.0

    if abs(angle) < 1.5 or abs(angle) > 30.0:
        x, y, bw, bh = cv2.boundingRect(largest)
        if bw >= 48 and bh >= 36 and (bw * bh) < 0.94 * (w * h):
            return arr[y : y + bh, x : x + bw], True
        return arr, False

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    box_w = max(48, int(round(rw)))
    box_h = max(36, int(round(rh)))
    x0 = max(0, int(round(cx - box_w / 2.0)))
    y0 = max(0, int(round(cy - box_h / 2.0)))
    x1 = min(w, x0 + box_w)
    y1 = min(h, y0 + box_h)
    if (x1 - x0) >= 48 and (y1 - y0) >= 36:
        return rot[y0:y1, x0:x1], True
    return arr, False


def _prepare_work(rgb_image: Image.Image) -> Dict[str, Any]:
    raw_arr = np.asarray(rgb_image, dtype=np.uint8)
    work_src, was_deskewed = _try_deskew_padded_flag(raw_arr)
    src_h, src_w = work_src.shape[:2]
    aspect = float(src_w) / max(1.0, float(src_h))
    is_flat = _looks_like_clean_flat_flag(work_src)

    scale = 240.0 / max(src_w, src_h)
    work_w = max(48, int(round(src_w * scale)))
    work_h = max(36, int(round(src_h * scale)))
    work = cv2.resize(work_src, (work_w, work_h), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
    rgb_f = work.astype(np.float32)
    return {
        "work": work,
        "rgb_f": rgb_f,
        "hsv": hsv,
        "lab": lab,
        "w": work_w,
        "h": work_h,
        "aspect": aspect,
        "is_flat": is_flat,
        "was_deskewed": was_deskewed,
    }


def _color_fractions(rgb_roi: np.ndarray, hsv_roi: np.ndarray) -> Dict[str, float]:
    r = rgb_roi[:, :, 0].astype(np.float32)
    g = rgb_roi[:, :, 1].astype(np.float32)
    b = rgb_roi[:, :, 2].astype(np.float32)
    s = hsv_roi[:, :, 1].astype(np.float32)
    v = hsv_roi[:, :, 2].astype(np.float32)
    min_c = np.minimum(np.minimum(r, g), b)

    white = (min_c >= 165.0) & (s <= 55.0)
    black = (v <= 72.0) & (s <= 135.0)
    red = (r > 125.0) & ((r - g) > 40.0) & ((r - b) > 40.0)
    blue = (b >= 68.0) & ((b - r) >= 22.0) & ((b - g) >= 10.0)
    green = (g > 75.0) & ((g - r) > 18.0) & ((g - b) > 12.0)
    yellow = (r > 155.0) & (g > 135.0) & (b < 105.0) & ((r - b) > 60.0)
    gold = (r > 135.0) & (g > 95.0) & (b < 95.0) & ((r - b) > 45.0)
    orange = (r > 150.0) & ((r - g) > 25.0) & ((g - b) > 25.0) & (b < 110.0)

    return {
        "white": float(np.mean(white)),
        "black": float(np.mean(black)),
        "red": float(np.mean(red)),
        "blue": float(np.mean(blue)),
        "green": float(np.mean(green)),
        "yellow": float(np.mean(yellow)),
        "gold": float(np.mean(gold)),
        "orange": float(np.mean(orange)),
        "mean_r": float(np.mean(r)),
        "mean_g": float(np.mean(g)),
        "mean_b": float(np.mean(b)),
        "mean_v": float(np.mean(v)),
        "mean_h": float(np.mean(hsv_roi[:, :, 0])),
    }


def _center_vs_flank_symbol(
    ctx: Dict[str, Any],
    core_box: Tuple[float, float, float, float],
    flank_boxes: Sequence[Tuple[float, float, float, float]],
) -> Dict[str, float]:
    """Measure emblem chromatic/edge contrast at `core_box` relative to `flank_boxes`."""
    lab = ctx["lab"]
    rgb_f = ctx["rgb_f"]
    core_lab = _extract_roi(lab, *core_box)
    flank_labs = [_extract_roi(lab, *fb) for fb in flank_boxes]
    flank_ref = np.median(
        np.concatenate([fl.reshape(-1, 3) for fl in flank_labs], axis=0),
        axis=0,
    )
    delta_e = np.linalg.norm(core_lab - flank_ref[None, None, :], axis=2)
    diff_frac = float(np.mean(delta_e > 22.0))
    mean_de = float(np.mean(delta_e))

    core_gray = cv2.cvtColor(_extract_roi(ctx["work"], *core_box), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(core_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(core_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mean = float(np.mean(np.sqrt(gx * gx + gy * gy)))

    flank_ref_rgb = np.median(
        np.concatenate([_extract_roi(rgb_f, *fb).reshape(-1, 3) for fb in flank_boxes], axis=0),
        axis=0,
    )
    rgb_diff = float(np.mean(np.linalg.norm(_extract_roi(rgb_f, *core_box) - flank_ref_rgb[None, None, :], axis=2) > 35.0))
    return {
        "delta_e_frac": round(diff_frac, 4),
        "rgb_diff_frac": round(rgb_diff, 4),
        "mean_delta_e": round(mean_de, 2),
        "core_edge_mean": round(edge_mean, 2),
    }


def _count_blobs(mask: np.ndarray, min_area: int = 2, max_frac: float = 0.35) -> List[int]:
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    total = max(1, mask.shape[0] * mask.shape[1])
    return [
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, n_labels)
        if min_area <= int(stats[i, cv2.CC_STAT_AREA]) <= total * max_frac
    ]


# ---------------------------------------------------------------------------
# Group Evaluators (All 20 Similar-Flag Groups + IE/CI)
# ---------------------------------------------------------------------------

def _eval_td_ro_ad_md(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Groups 1 & 4: Chad (td), Romania (ro), Andorra (ad), Moldova (md)."""
    w_roi = ctx["work"]
    hsv = ctx["hsv"]
    lab = ctx["lab"]
    left_c = _color_fractions(_extract_roi(w_roi, 0.14, 0.86, 0.06, 0.28), _extract_roi(hsv, 0.14, 0.86, 0.06, 0.28))
    mid_c = _color_fractions(_extract_roi(w_roi, 0.12, 0.88, 0.38, 0.62), _extract_roi(hsv, 0.12, 0.88, 0.38, 0.62))
    right_c = _color_fractions(_extract_roi(w_roi, 0.14, 0.86, 0.72, 0.94), _extract_roi(hsv, 0.14, 0.86, 0.72, 0.94))

    tricolor_clear = left_c["blue"] >= 0.45 and right_c["red"] >= 0.45 and (mid_c["yellow"] >= 0.35 or mid_c["gold"] >= 0.35)
    sym = _center_vs_flank_symbol(ctx, (0.28, 0.72, 0.37, 0.63), [(0.08, 0.20, 0.40, 0.60), (0.80, 0.92, 0.40, 0.60)])
    has_emblem = sym["delta_e_frac"] >= 0.075 and sym["core_edge_mean"] >= 22.0 and sym["rgb_diff_frac"] >= 0.055
    no_emblem = sym["delta_e_frac"] <= 0.025 and sym["core_edge_mean"] <= 14.0

    # Relative blue lightness normalized by the middle yellow stripe's L* (handles exposure shifts)
    blue_lab = _extract_roi(lab, 0.16, 0.84, 0.08, 0.26)
    mid_lab = _extract_roi(lab, 0.08, 0.22, 0.40, 0.60)
    blue_L = float(np.mean(blue_lab[:, :, 0])) * (100.0 / 255.0)
    yellow_L = max(20.0, float(np.mean(mid_lab[:, :, 0])) * (100.0 / 255.0))
    rel_blue_L = blue_L / yellow_L

    feat = {
        "is_flat": ctx["is_flat"],
        "tricolor_clear": tricolor_clear,
        "has_central_emblem": has_emblem,
        "no_central_emblem": no_emblem,
        "emblem_metrics": sym,
        "blue_L": round(blue_L, 2),
        "rel_blue_yellow_L": round(rel_blue_L, 3),
        "left_rgb": [round(left_c["mean_r"], 1), round(left_c["mean_g"], 1), round(left_c["mean_b"], 1)],
        "aspect_ratio": round(ctx["aspect"], 3),
    }

    if not tricolor_clear:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    # Case A: Central coat of arms detected -> cannot be Chad or Romania
    if has_emblem and ({"ad", "md"} & cand_set):
        contradicts = [c for c in ("td", "ro") if c in cand_set]
        if {"ad", "md"} <= cand_set or ctx["is_flat"]:
            # Moldova is wider (~2:1 -> aspect >= 1.65) with dark eagle wings; Andorra is ~10:7 (~1.43)
            if ctx["aspect"] >= 1.68 and "md" in cand_set:
                return {"evaluated": True, "sufficient_detail": True, "supported_code": "md", "plausible_codes": ["md"], "contradicts_candidates": contradicts + (["ad"] if "ad" in cand_set else []), "conflict": False, "evidence_strength": 0.84, "features_observed": feat}
            if ctx["aspect"] <= 1.56 and "ad" in cand_set and "md" not in cand_set:
                return {"evaluated": True, "sufficient_detail": True, "supported_code": "ad", "plausible_codes": ["ad"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.84, "features_observed": feat}
            if "ad" in cand_set and "md" in cand_set:
                # Inspect eagle-brown dark silhouette vs Andorra yellow-halo shield when both plausible
                core_c = _color_fractions(_extract_roi(w_roi, 0.30, 0.70, 0.38, 0.62), _extract_roi(hsv, 0.30, 0.70, 0.38, 0.62))
                if ctx["aspect"] <= 1.56 and core_c["red"] >= 0.06:
                    return {"evaluated": True, "sufficient_detail": True, "supported_code": "ad", "plausible_codes": ["ad"], "contradicts_candidates": contradicts + ["md"], "conflict": False, "evidence_strength": 0.80, "features_observed": feat}
                if core_c["black"] >= 0.06 and ctx["aspect"] >= 1.60:
                    return {"evaluated": True, "sufficient_detail": True, "supported_code": "md", "plausible_codes": ["md"], "contradicts_candidates": contradicts + ["ad"], "conflict": False, "evidence_strength": 0.78, "features_observed": feat}
                return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["ad", "md"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.65, "features_observed": feat}
        # Only one of ad/md in group
        sup = "ad" if "ad" in cand_set else "md"
        return {"evaluated": True, "sufficient_detail": True, "supported_code": sup, "plausible_codes": [sup], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.82, "features_observed": feat}

    # Case B: Clear plain blue-yellow-red tricolor (no emblem)
    if no_emblem:
        contradicts = [c for c in ("md",) if c in cand_set]  # Moldova national flag always bears coat of arms
        blue_g_over_b = left_c["mean_g"] / max(1.0, left_c["mean_b"])
        blue_stripe_std = float(np.max(np.std(blue_lab, axis=(0, 1))))
        yellow_stripe_std = float(np.max(np.std(mid_lab, axis=(0, 1))))
        uniform_lighting = (
            blue_stripe_std <= 7.0
            and yellow_stripe_std <= 7.0
            and yellow_L >= 78.0
            and sym["mean_delta_e"] <= 2.5
        )
        # Clean studio pure blue without warm/shadow shift separates Chad (#002664, L~16.9, G/B=0.38) vs Romania (#002B7F, L~21.2)
        if (ctx["is_flat"] or ctx["was_deskewed"]) and uniform_lighting and left_c["mean_r"] < 20.0:
            if blue_L < 19.0 and left_c["mean_b"] < 115.0 and blue_g_over_b <= 0.405 and "td" in cand_set:
                if "ro" in cand_set:
                    contradicts.append("ro")
                return {"evaluated": True, "sufficient_detail": True, "supported_code": "td", "plausible_codes": ["td"], "contradicts_candidates": contradicts, "conflict": False, "absence_only": True, "evidence_strength": 0.80, "features_observed": feat}
            if blue_L >= 19.5 and left_c["mean_b"] >= 118.0 and "ro" in cand_set:
                if "td" in cand_set:
                    contradicts.append("td")
                return {"evaluated": True, "sufficient_detail": True, "supported_code": "ro", "plausible_codes": ["ro"], "contradicts_candidates": contradicts, "conflict": False, "absence_only": True, "evidence_strength": 0.80, "features_observed": feat}
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [c for c in ("td", "ro") if c in cand_set], "contradicts_candidates": contradicts, "conflict": False, "absence_only": True, "evidence_strength": 0.0, "features_observed": feat}

    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_id_mc(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 2: Indonesia (3:2=1.50) vs Monaco (4:5=1.25)."""
    top_half = _extract_roi(ctx["work"], 0.08, 0.45, 0.12, 0.88)
    bot_half = _extract_roi(ctx["work"], 0.55, 0.92, 0.12, 0.88)
    top_red = float(np.mean(top_half[:, :, 0].astype(np.float32) - 0.5 * (top_half[:, :, 1] + top_half[:, :, 2])))
    bot_white = float(np.mean(np.min(bot_half, axis=2)))
    bicolor_clear = top_red > 55.0 and bot_white > 165.0
    feat = {"is_flat": ctx["is_flat"], "was_deskewed": ctx["was_deskewed"], "aspect_ratio": round(ctx["aspect"], 3), "bicolor_clear": bicolor_clear}
    if (ctx["is_flat"] or ctx["was_deskewed"]) and bicolor_clear:
        if 1.14 <= ctx["aspect"] <= 1.32:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "mc", "plausible_codes": ["mc"], "contradicts_candidates": ["id"], "conflict": False, "evidence_strength": 0.86, "features_observed": feat}
        if 1.40 <= ctx["aspect"] <= 1.80:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "id", "plausible_codes": ["id"], "contradicts_candidates": ["mc"], "conflict": False, "evidence_strength": 0.86, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_nl_lu(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 3: Netherlands (cobalt blue) vs Luxembourg (sky/cyan blue)."""
    top_c = _color_fractions(_extract_roi(ctx["work"], 0.06, 0.24, 0.14, 0.86), _extract_roi(ctx["hsv"], 0.06, 0.24, 0.14, 0.86))
    mid_c = _color_fractions(_extract_roi(ctx["work"], 0.38, 0.62, 0.14, 0.86), _extract_roi(hsv := ctx["hsv"], 0.38, 0.62, 0.14, 0.86))
    bot_c = _color_fractions(_extract_roi(ctx["work"], 0.74, 0.94, 0.14, 0.86), _extract_roi(hsv, 0.74, 0.94, 0.14, 0.86))
    tricolor = top_c["red"] >= 0.45 and mid_c["white"] >= 0.45 and bot_c["blue"] >= 0.45

    g_over_b = bot_c["mean_g"] / max(1.0, bot_c["mean_b"])
    white_L = max(30.0, float(np.mean(_extract_roi(ctx["lab"], 0.38, 0.62, 0.14, 0.86)[:, :, 0])))
    bot_L = float(np.mean(_extract_roi(ctx["lab"], 0.74, 0.94, 0.14, 0.86)[:, :, 0]))
    rel_L = bot_L / white_L

    feat = {
        "is_flat": ctx["is_flat"],
        "tricolor_clear": tricolor,
        "bottom_rgb": [round(bot_c["mean_r"], 1), round(bot_c["mean_g"], 1), round(bot_c["mean_b"], 1)],
        "bottom_h": round(bot_c["mean_h"], 1),
        "g_over_b": round(g_over_b, 3),
        "rel_blue_white_L": round(rel_L, 3),
    }
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    # Confidently reject non-blue bottom errors (e.g., Hungary green / Yemen black) if clean horizontal R-W-B
    contradicts = [c for c in cand_set if c not in ("nl", "lu")]
    if ctx["is_flat"] or ctx["was_deskewed"]:
        if (bot_c["mean_g"] >= 125.0 and bot_c["mean_b"] >= 175.0) or (g_over_b >= 0.66 and rel_L >= 0.62):
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "lu", "plausible_codes": ["lu"], "contradicts_candidates": contradicts + ["nl"], "conflict": False, "evidence_strength": 0.86, "features_observed": feat}
        if (bot_c["mean_g"] <= 95.0 and bot_c["mean_b"] <= 165.0) and g_over_b <= 0.56 and rel_L <= 0.56:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "nl", "plausible_codes": ["nl"], "contradicts_candidates": contradicts + ["lu"], "conflict": False, "evidence_strength": 0.84, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["nl", "lu"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_ml_sn(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 5: Mali (plain yellow center) vs Senegal (green star in yellow center)."""
    left_c = _color_fractions(_extract_roi(ctx["work"], 0.14, 0.86, 0.06, 0.28), _extract_roi(ctx["hsv"], 0.14, 0.86, 0.06, 0.28))
    right_c = _color_fractions(_extract_roi(ctx["work"], 0.14, 0.86, 0.72, 0.94), _extract_roi(ctx["hsv"], 0.14, 0.86, 0.72, 0.94))
    core_c = _color_fractions(_extract_roi(ctx["work"], 0.34, 0.66, 0.40, 0.60), _extract_roi(ctx["hsv"], 0.34, 0.66, 0.40, 0.60))
    flank_c = _color_fractions(_extract_roi(ctx["work"], 0.08, 0.22, 0.40, 0.60), _extract_roi(ctx["hsv"], 0.08, 0.22, 0.40, 0.60))
    tricolor = left_c["green"] >= 0.45 and right_c["red"] >= 0.45 and (flank_c["yellow"] >= 0.40 or flank_c["gold"] >= 0.40)
    feat = {"tricolor": tricolor, "center_green_frac": round(core_c["green"], 4), "center_yellow_frac": round(core_c["yellow"], 4), "is_flat": ctx["is_flat"]}
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    contradicts = [c for c in cand_set if c not in ("ml", "sn")]
    if core_c["green"] >= 0.045:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "sn", "plausible_codes": ["sn"], "contradicts_candidates": contradicts + ["ml"], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
    if (ctx["is_flat"] or ctx["was_deskewed"]) and core_c["green"] < 0.008 and core_c["yellow"] >= 0.75:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ml", "plausible_codes": ["ml"], "contradicts_candidates": contradicts + ["sn"], "conflict": False, "absence_only": True, "evidence_strength": 0.84, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["ml", "sn"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_it_mx(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 6: Italy (plain green-white-red) vs Mexico (green-white-red with central emblem)."""
    left_c = _color_fractions(_extract_roi(ctx["work"], 0.14, 0.86, 0.06, 0.28), _extract_roi(ctx["hsv"], 0.14, 0.86, 0.06, 0.28))
    right_c = _color_fractions(_extract_roi(ctx["work"], 0.14, 0.86, 0.72, 0.94), _extract_roi(ctx["hsv"], 0.14, 0.86, 0.72, 0.94))
    flank_c = _color_fractions(_extract_roi(ctx["work"], 0.08, 0.22, 0.40, 0.60), _extract_roi(ctx["hsv"], 0.08, 0.22, 0.40, 0.60))
    sym = _center_vs_flank_symbol(ctx, (0.28, 0.72, 0.37, 0.63), [(0.08, 0.20, 0.40, 0.60), (0.80, 0.92, 0.40, 0.60)])
    tricolor = left_c["green"] >= 0.45 and right_c["red"] >= 0.45 and flank_c["white"] >= 0.45
    feat = {"tricolor": tricolor, "left_green": round(left_c["green"], 3), "emblem_metrics": sym}
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    contradicts = [c for c in cand_set if c not in ("it", "mx")]  # Rules out France if left is green!
    if sym["delta_e_frac"] >= 0.10 and sym["core_edge_mean"] >= 20.0:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "mx", "plausible_codes": ["mx"], "contradicts_candidates": contradicts + ["it"], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
    if (ctx["is_flat"] or ctx["was_deskewed"]) and sym["delta_e_frac"] <= 0.03 and sym["core_edge_mean"] <= 14.0:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "it", "plausible_codes": ["it"], "contradicts_candidates": contradicts + ["mx"], "conflict": False, "absence_only": True, "evidence_strength": 0.86, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["it", "mx"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_au_nz(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 7: Australia (Commonwealth Star + 5 white stars) vs New Zealand (no CW star + 4 red-centered stars)."""
    work = ctx["work"]
    ll = _extract_roi(work, 0.52, 0.92, 0.10, 0.44)
    fly = _extract_roi(work, 0.10, 0.90, 0.52, 0.95)
    ll_white_frac = float(np.mean((np.min(ll, axis=2) > 170) & (np.max(ll, axis=2) > 195)))
    fly_blue_frac = float(np.mean(fly[:, :, 2].astype(np.float32) > fly[:, :, 0].astype(np.float32) + 25.0))
    fly_red_frac = float(np.mean((fly[:, :, 0].astype(np.float32) > fly[:, :, 2].astype(np.float32) + 42.0) & (fly[:, :, 0] > 135)))
    feat = {"lower_left_white_star_frac": round(ll_white_frac, 4), "fly_blue_frac": round(fly_blue_frac, 4), "fly_red_star_frac": round(fly_red_frac, 4)}
    if fly_blue_frac >= 0.35:
        if ll_white_frac >= 0.025 and fly_red_frac < 0.008:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "au", "plausible_codes": ["au"], "contradicts_candidates": ["nz"], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
        if ll_white_frac < 0.008 and fly_red_frac >= 0.004:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "nz", "plausible_codes": ["nz"], "contradicts_candidates": ["au"], "conflict": False, "evidence_strength": 0.85, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_bo_gh(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 8: Bolivia (plain/state crest yellow center) vs Ghana (black 5-pointed star in yellow center)."""
    top_c = _color_fractions(_extract_roi(ctx["work"], 0.06, 0.24, 0.14, 0.86), _extract_roi(ctx["hsv"], 0.06, 0.24, 0.14, 0.86))
    bot_c = _color_fractions(_extract_roi(ctx["work"], 0.76, 0.94, 0.14, 0.86), _extract_roi(ctx["hsv"], 0.76, 0.94, 0.14, 0.86))
    flank_c = _color_fractions(_extract_roi(ctx["work"], 0.38, 0.62, 0.10, 0.24), _extract_roi(ctx["hsv"], 0.38, 0.62, 0.10, 0.24))
    core_c = _color_fractions(_extract_roi(ctx["work"], 0.35, 0.65, 0.40, 0.60), _extract_roi(ctx["hsv"], 0.35, 0.65, 0.40, 0.60))
    tricolor = top_c["red"] >= 0.45 and bot_c["green"] >= 0.45 and (flank_c["yellow"] >= 0.38 or flank_c["gold"] >= 0.38)
    feat = {"tricolor": tricolor, "center_black_frac": round(core_c["black"], 4), "center_yellow_frac": round(core_c["yellow"], 4)}
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if core_c["black"] >= 0.14 and (core_c["blue"] + core_c["green"]) < 0.03:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "gh", "plausible_codes": ["gh"], "contradicts_candidates": ["bo"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if (ctx["is_flat"] or ctx["was_deskewed"]) and (
        (core_c["black"] < 0.012 and core_c["yellow"] >= 0.75)
        or (core_c["black"] < 0.08 and (core_c["blue"] + core_c["green"]) >= 0.06)
    ):
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "bo", "plausible_codes": ["bo"], "contradicts_candidates": ["gh"], "conflict": False, "absence_only": core_c["yellow"] >= 0.75, "evidence_strength": 0.85, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["bo", "gh"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_in_ne(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 9: India (navy-blue Ashoka Chakra) vs Niger (solid orange central disc)."""
    top_c = _color_fractions(_extract_roi(ctx["work"], 0.06, 0.24, 0.14, 0.86), _extract_roi(ctx["hsv"], 0.06, 0.24, 0.14, 0.86))
    bot_c = _color_fractions(_extract_roi(ctx["work"], 0.76, 0.94, 0.14, 0.86), _extract_roi(ctx["hsv"], 0.76, 0.94, 0.14, 0.86))
    flank_c = _color_fractions(_extract_roi(ctx["work"], 0.38, 0.62, 0.10, 0.24), _extract_roi(ctx["hsv"], 0.38, 0.62, 0.10, 0.24))
    core_c = _color_fractions(_extract_roi(ctx["work"], 0.34, 0.66, 0.40, 0.60), _extract_roi(ctx["hsv"], 0.34, 0.66, 0.40, 0.60))
    tricolor = (top_c["orange"] >= 0.40 or top_c["red"] >= 0.35) and bot_c["green"] >= 0.45 and flank_c["white"] >= 0.45
    feat = {"tricolor": tricolor, "center_blue_frac": round(core_c["blue"], 4), "center_orange_frac": round(core_c["orange"] + core_c["red"], 4)}
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if core_c["blue"] >= 0.035 and (core_c["orange"] + core_c["red"]) < 0.02:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "in", "plausible_codes": ["in"], "contradicts_candidates": ["ne"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if (core_c["orange"] + core_c["red"]) >= 0.08 and core_c["blue"] < 0.015:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ne", "plausible_codes": ["ne"], "contradicts_candidates": ["in"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["in", "ne"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_bh_qa(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 10: Bahrain (bright red + 5 serrations) vs Qatar (maroon + 9 serrations)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    lab = ctx["lab"]
    hoist_c = _color_fractions(_extract_roi(work, 0.10, 0.90, 0.04, 0.18), _extract_roi(hsv, 0.10, 0.90, 0.04, 0.18))
    fly_rgb = _extract_roi(work, 0.10, 0.90, 0.55, 0.94)
    fly_lab = _extract_roi(lab, 0.10, 0.90, 0.55, 0.94)
    fly_r = float(np.mean(fly_rgb[:, :, 0]))
    fly_g = float(np.mean(fly_rgb[:, :, 1]))
    fly_b = float(np.mean(fly_rgb[:, :, 2]))
    fly_L = float(np.mean(fly_lab[:, :, 0])) * (100.0 / 255.0)
    fly_a = float(np.mean(fly_lab[:, :, 1])) - 128.0

    # Locate white -> red/maroon boundary column x(y) along the hoist-fly seam (inset past any 1px outer frame)
    h, w = work.shape[:2]
    x_min = max(2, int(w * 0.04))
    is_white_px = np.min(work, axis=2) >= 165
    serration_peaks = 0
    edge_xs: List[float] = []
    for y in range(int(h * 0.04), int(h * 0.96)):
        row_w = is_white_px[y, x_min : int(w * 0.68)]
        non_w = np.where(~row_w)[0]
        if len(non_w) > 0:
            edge_xs.append(float(non_w[0] + x_min))
    if len(edge_xs) >= 30:
        arr_x = np.array(edge_xs, dtype=np.float32)
        arr_x = np.convolve(arr_x, np.ones(3) / 3.0, mode="valid")
        amp = float(np.percentile(arr_x, 95) - np.percentile(arr_x, 5))
        if amp >= 4.0:
            mid_x = float(np.median(arr_x))
            above = arr_x > (mid_x + 0.15 * amp)
            transitions = np.where(np.diff(above.astype(np.int32)) == 1)[0]
            serration_peaks = int(len(transitions)) + (1 if above[0] else 0)

    blue_red_ratio = fly_b / max(1.0, fly_r)
    is_maroon = (fly_b >= fly_g + 25.0 and blue_red_ratio >= 0.30) or (
        fly_L <= 37.0 and fly_r <= 155.0 and fly_b >= fly_g + 12.0
    )
    is_bright_red = (fly_r - fly_g >= 75.0 and not is_maroon and fly_L >= 36.0)

    feat = {
        "hoist_white": round(hoist_c["white"], 3),
        "fly_rgb": [round(fly_r, 1), round(fly_g, 1), round(fly_b, 1)],
        "fly_L": round(fly_L, 2),
        "serration_peaks": serration_peaks,
        "is_bright_red": is_bright_red,
        "is_maroon": is_maroon,
    }
    if hoist_c["white"] < 0.55:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    # Explicit conflict detection (e.g. historical pre-2002 Bahrain bright red + 8/9 serrations)
    if (is_bright_red and serration_peaks >= 7) or (is_maroon and 3 <= serration_peaks <= 6):
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["bh", "qa"], "contradicts_candidates": [], "conflict": True, "evidence_strength": 0.0, "features_observed": feat}

    if is_bright_red and (4 <= serration_peaks <= 6 or (serration_peaks == 0 and ctx["is_flat"])):
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "bh", "plausible_codes": ["bh"], "contradicts_candidates": ["qa"], "conflict": False, "evidence_strength": 0.88 if 4 <= serration_peaks <= 6 else 0.76, "features_observed": feat}
    if is_maroon and (7 <= serration_peaks <= 11 or (serration_peaks == 0 and ctx["is_flat"])):
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "qa", "plausible_codes": ["qa"], "contradicts_candidates": ["bh"], "conflict": False, "evidence_strength": 0.88 if serration_peaks >= 7 else 0.76, "features_observed": feat}

    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["bh", "qa"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_ru_si_sk(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 11: Russia (plain), Slovenia (upper-hoist shield), Slovakia (larger red double-cross shield)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_c = _color_fractions(_extract_roi(work, 0.06, 0.24, 0.50, 0.90), _extract_roi(hsv, 0.06, 0.24, 0.50, 0.90))
    bot_c = _color_fractions(_extract_roi(work, 0.76, 0.94, 0.50, 0.90), _extract_roi(hsv, 0.76, 0.94, 0.50, 0.90))
    mid_right_c = _color_fractions(_extract_roi(work, 0.36, 0.64, 0.58, 0.90), _extract_roi(hsv, 0.36, 0.64, 0.58, 0.90))
    tricolor = top_c["white"] >= 0.45 and bot_c["red"] >= 0.45 and mid_right_c["blue"] >= 0.45

    left_mid = _extract_roi(work, 0.34, 0.66, 0.12, 0.44)
    right_mid = _extract_roi(work, 0.34, 0.66, 0.56, 0.88)
    left_red_frac = float(np.mean(left_mid[:, :, 0].astype(np.float32) > left_mid[:, :, 2].astype(np.float32) + 35.0))
    right_red_frac = float(np.mean(right_mid[:, :, 0].astype(np.float32) > right_mid[:, :, 2].astype(np.float32) + 35.0))

    ul_emblem = _extract_roi(work, 0.15, 0.52, 0.10, 0.40).astype(np.float32)
    ur_ref = _extract_roi(work, 0.15, 0.52, 0.58, 0.88).astype(np.float32)
    emblem_diff = float(np.mean(np.abs(ul_emblem - ur_ref)))

    feat = {
        "is_flat": ctx["is_flat"],
        "tricolor": tricolor,
        "left_mid_red_frac": round(left_red_frac, 4),
        "right_mid_red_frac": round(right_red_frac, 4),
        "upper_hoist_asymmetry": round(emblem_diff, 2),
    }
    if not ((ctx["is_flat"] or ctx["was_deskewed"]) and tricolor):
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    if emblem_diff < 12.0 and left_red_frac < 0.05 and "ru" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ru", "plausible_codes": ["ru"], "contradicts_candidates": [c for c in ("si", "sk") if c in cand_set], "conflict": False, "evidence_strength": 0.82, "features_observed": feat}
    if left_red_frac >= 0.08 and right_red_frac < 0.04 and "sk" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "sk", "plausible_codes": ["sk"], "contradicts_candidates": [c for c in ("ru", "si") if c in cand_set], "conflict": False, "evidence_strength": 0.84, "features_observed": feat}
    if emblem_diff >= 20.0 and left_red_frac < 0.06 and "si" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "si", "plausible_codes": ["si"], "contradicts_candidates": [c for c in ("ru", "sk") if c in cand_set], "conflict": False, "evidence_strength": 0.80, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_co_ec_ve(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 12: Colombia (50/25/25 plain), Ecuador (50/25/25 + central coat of arms), Venezuela (33/33/33 + white stars)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_c = _color_fractions(_extract_roi(work, 0.06, 0.24, 0.14, 0.86), _extract_roi(hsv, 0.06, 0.24, 0.14, 0.86))
    band_40_c = _color_fractions(_extract_roi(work, 0.36, 0.46, 0.14, 0.34), _extract_roi(hsv, 0.36, 0.46, 0.14, 0.34))
    bot_c = _color_fractions(_extract_roi(work, 0.78, 0.94, 0.14, 0.86), _extract_roi(hsv, 0.78, 0.94, 0.14, 0.86))
    mid_blue_flank = _color_fractions(_extract_roi(work, 0.52, 0.64, 0.10, 0.24), _extract_roi(hsv, 0.52, 0.64, 0.10, 0.24))

    tricolor = (top_c["yellow"] >= 0.40 or top_c["gold"] >= 0.40) and bot_c["red"] >= 0.45 and mid_blue_flank["blue"] >= 0.35
    is_half_yellow = (band_40_c["yellow"] >= 0.45 or band_40_c["gold"] >= 0.45) and band_40_c["blue"] < 0.20
    is_third_blue_at_40 = band_40_c["blue"] >= 0.45

    sym = _center_vs_flank_symbol(ctx, (0.28, 0.72, 0.36, 0.64), [(0.08, 0.20, 0.12, 0.32), (0.78, 0.92, 0.12, 0.32)])
    # White stars inside Venezuela's middle blue band (y 0.36..0.64, x 0.28..0.72)
    blue_band_roi = _extract_roi(work, 0.36, 0.64, 0.28, 0.72)
    white_star_mask = (np.min(blue_band_roi, axis=2) >= 165)
    star_blobs = [a for a in _count_blobs(white_star_mask, min_area=2, max_frac=0.06)]
    blue_band_core_c = _color_fractions(blue_band_roi, _extract_roi(hsv, 0.36, 0.64, 0.28, 0.72))

    feat = {
        "is_half_yellow": is_half_yellow,
        "is_third_blue_at_40": is_third_blue_at_40,
        "star_blobs_in_blue": len(star_blobs),
        "emblem_metrics": sym,
        "center_white_frac": round(blue_band_core_c["white"], 4),
    }
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    # Venezuela: equal thirds (blue already dominates at y=40%) + white stars in center blue band, low coat-of-arms yellow/red/white block
    if is_third_blue_at_40 and len(star_blobs) >= 4 and "ve" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ve", "plausible_codes": ["ve"], "contradicts_candidates": [c for c in ("co", "ec") if c in cand_set], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}

    # Colombia vs Ecuador: both have yellow extending through y=40%
    if is_half_yellow:
        core_ec = _center_vs_flank_symbol(ctx, (0.28, 0.70, 0.38, 0.62), [(0.08, 0.22, 0.10, 0.26)])
        core_center_c = _color_fractions(_extract_roi(work, 0.26, 0.66, 0.40, 0.60), _extract_roi(hsv, 0.26, 0.66, 0.40, 0.60))
        has_ec_crest = core_ec["core_edge_mean"] >= 35.0 and (core_center_c["white"] + core_center_c["red"]) >= 0.04
        if has_ec_crest and "ec" in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "ec", "plausible_codes": ["ec"], "contradicts_candidates": [c for c in ("co", "ve") if c in cand_set], "conflict": False, "evidence_strength": 0.86, "features_observed": feat}
        if (ctx["is_flat"] or ctx["was_deskewed"]) and core_ec["core_edge_mean"] <= 26.0 and core_center_c["white"] < 0.02 and "co" in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "co", "plausible_codes": ["co"], "contradicts_candidates": [c for c in ("ec", "ve") if c in cand_set], "conflict": False, "absence_only": True, "evidence_strength": 0.85, "features_observed": feat}

    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_sv_hn_ni(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 13: Honduras (5 blue stars) vs El Salvador / Nicaragua (central coat of arms)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_c = _color_fractions(_extract_roi(work, 0.06, 0.24, 0.14, 0.86), _extract_roi(hsv, 0.06, 0.24, 0.14, 0.86))
    bot_c = _color_fractions(_extract_roi(work, 0.76, 0.94, 0.14, 0.86), _extract_roi(hsv, 0.76, 0.94, 0.14, 0.86))
    flank_c = _color_fractions(_extract_roi(work, 0.40, 0.60, 0.08, 0.24), _extract_roi(hsv, 0.40, 0.60, 0.08, 0.24))
    tricolor = top_c["blue"] >= 0.45 and bot_c["blue"] >= 0.45 and flank_c["white"] >= 0.45

    core_w = _extract_roi(work, 0.36, 0.64, 0.32, 0.68)
    core_hsv = _extract_roi(hsv, 0.36, 0.64, 0.32, 0.68)
    core_c = _color_fractions(core_w, core_hsv)
    # Count pure blue/cyan star blobs inside white center band
    b_ch = core_w[:, :, 2].astype(np.float32)
    r_ch = core_w[:, :, 0].astype(np.float32)
    g_ch = core_w[:, :, 1].astype(np.float32)
    blue_mask = ((b_ch > r_ch + 24.0) & (b_ch > 90.0)).astype(np.uint8)
    blue_blobs = _count_blobs(blue_mask, min_area=2, max_frac=0.06)
    warm_crest_frac = core_c["gold"] + core_c["yellow"] + core_c["red"] + core_c["green"]

    feat = {
        "tricolor": tricolor,
        "blue_blobs_in_white": len(blue_blobs),
        "warm_crest_frac": round(warm_crest_frac, 4),
        "core_gold": round(core_c["gold"], 4),
        "core_blue": round(core_c["blue"], 4),
    }
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    # Honduras: multiple blue/cyan stars in central white band with zero gold/red/green coat of arms
    if 3 <= len(blue_blobs) <= 7 and core_c["blue"] >= 0.02 and warm_crest_frac < 0.015 and "hn" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "hn", "plausible_codes": ["hn"], "contradicts_candidates": [c for c in ("sv", "ni") if c in cand_set], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}

    # Emblem present (rules out Honduras)
    if warm_crest_frac >= 0.025 and ({"sv", "ni"} & cand_set):
        contradicts = ["hn"] if "hn" in cand_set else []
        if "sv" in cand_set and "ni" not in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "sv", "plausible_codes": ["sv"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.82, "features_observed": feat}
        if "ni" in cand_set and "sv" not in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "ni", "plausible_codes": ["ni"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.82, "features_observed": feat}
        # El Salvador has prominent green laurel wreaths flanking crest; Nicaragua has golden outer text ring
        tight_c = _color_fractions(_extract_roi(work, 0.36, 0.64, 0.40, 0.60), _extract_roi(hsv, 0.36, 0.64, 0.40, 0.60))
        if ctx["is_flat"]:
            if tight_c["green"] >= 0.11 and tight_c["green"] > (tight_c["gold"] * 2.0):
                return {"evaluated": True, "sufficient_detail": True, "supported_code": "sv", "plausible_codes": ["sv"], "contradicts_candidates": contradicts + ["ni"], "conflict": False, "evidence_strength": 0.78, "features_observed": feat}
            if core_c["gold"] >= 0.025 and tight_c["green"] < 0.11:
                return {"evaluated": True, "sufficient_detail": True, "supported_code": "ni", "plausible_codes": ["ni"], "contradicts_candidates": contradicts + ["sv"], "conflict": False, "evidence_strength": 0.78, "features_observed": feat}
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["sv", "ni"], "contradicts_candidates": contradicts, "conflict": False, "evidence_strength": 0.50, "features_observed": feat}

    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_eg_iq_ye(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 14: Egypt (gold eagle), Iraq (green Takbir text), Yemen (plain white center)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_c = _color_fractions(_extract_roi(work, 0.06, 0.24, 0.14, 0.86), _extract_roi(hsv, 0.06, 0.24, 0.14, 0.86))
    bot_c = _color_fractions(_extract_roi(work, 0.76, 0.94, 0.14, 0.86), _extract_roi(hsv, 0.76, 0.94, 0.14, 0.86))
    flank_c = _color_fractions(_extract_roi(work, 0.38, 0.62, 0.06, 0.18), _extract_roi(hsv, 0.38, 0.62, 0.06, 0.18))
    tricolor = top_c["red"] >= 0.45 and bot_c["black"] >= 0.45 and flank_c["white"] >= 0.45

    wide_mid_c = _color_fractions(_extract_roi(work, 0.36, 0.64, 0.22, 0.78), _extract_roi(hsv, 0.36, 0.64, 0.22, 0.78))
    core_c = _color_fractions(_extract_roi(work, 0.34, 0.66, 0.40, 0.60), _extract_roi(hsv, 0.34, 0.66, 0.40, 0.60))

    feat = {
        "tricolor": tricolor,
        "center_gold_frac": round(core_c["gold"], 4),
        "wide_green_frac": round(wide_mid_c["green"], 4),
        "center_white_frac": round(core_c["white"], 4),
    }
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    if wide_mid_c["green"] >= 0.025 and core_c["gold"] < 0.02 and "iq" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "iq", "plausible_codes": ["iq"], "contradicts_candidates": [c for c in ("eg", "ye") if c in cand_set], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if core_c["gold"] >= 0.045 and wide_mid_c["green"] < 0.015 and "eg" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "eg", "plausible_codes": ["eg"], "contradicts_candidates": [c for c in ("iq", "ye") if c in cand_set], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
    if (ctx["is_flat"] or ctx["was_deskewed"]) and core_c["white"] >= 0.85 and core_c["gold"] < 0.008 and wide_mid_c["green"] < 0.008 and "ye" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ye", "plausible_codes": ["ye"], "contradicts_candidates": [c for c in ("eg", "iq") if c in cand_set], "conflict": False, "absence_only": True, "evidence_strength": 0.85, "features_observed": feat}

    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_jo_ps(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Groups 15 & Extended: Jordan (white star in red triangle), Western Sahara (red crescent+star in white band), Palestine (plain)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_r_c = _color_fractions(_extract_roi(work, 0.08, 0.24, 0.55, 0.92), _extract_roi(hsv, 0.08, 0.24, 0.55, 0.92))
    bot_r_c = _color_fractions(_extract_roi(work, 0.76, 0.92, 0.55, 0.92), _extract_roi(hsv, 0.76, 0.92, 0.55, 0.92))
    mid_c = _color_fractions(_extract_roi(work, 0.38, 0.62, 0.52, 0.76), _extract_roi(hsv, 0.38, 0.62, 0.52, 0.76))
    tri_core_rgb = _extract_roi(work, 0.36, 0.64, 0.06, 0.22)
    tri_core_c = _color_fractions(tri_core_rgb, _extract_roi(hsv, 0.36, 0.64, 0.06, 0.22))

    # Locate white pixels bounded cleanly inside red pixels inside hoist triangle
    r = tri_core_rgb[:, :, 0].astype(np.float32)
    g = tri_core_rgb[:, :, 1].astype(np.float32)
    b = tri_core_rgb[:, :, 2].astype(np.float32)
    red_mask = ((r > 115.0) & ((r - g) > 35.0) & ((r - b) > 35.0)).astype(np.uint8)
    red_hull = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    white_in_red = ((np.min(tri_core_rgb, axis=2) >= 165) & (red_hull > 0)).astype(np.uint8)
    white_blobs = _count_blobs(white_in_red, min_area=3, max_frac=0.35)
    white_star_frac = float(np.mean(white_in_red))

    pan_arab_ok = (top_r_c["black"] >= 0.35 and bot_r_c["green"] >= 0.35 and float(np.mean(red_hull)) >= 0.60)
    feat = {
        "pan_arab_clear": pan_arab_ok,
        "red_triangle_coverage": round(float(np.mean(red_hull)), 3),
        "white_star_in_red_frac": round(white_star_frac, 4),
        "white_star_blobs": len(white_blobs),
        "mid_white_band_red": round(mid_c["red"], 4),
    }
    if not pan_arab_ok:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}

    # Western Sahara: prominent red crescent & star in the middle white band (beyond Jordan's hoist triangle tip)
    if mid_c["red"] >= 0.018 and white_star_frac <= 0.01 and "eh" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "eh", "plausible_codes": ["eh"], "contradicts_candidates": [c for c in ("ps", "jo") if c in cand_set], "conflict": False, "evidence_strength": 0.91, "features_observed": feat}
    if len(white_blobs) >= 1 and 0.015 <= white_star_frac <= 0.30 and mid_c["red"] <= 0.01 and "jo" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "jo", "plausible_codes": ["jo"], "contradicts_candidates": [c for c in ("ps", "eh") if c in cand_set], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if white_star_frac <= 0.006 and len(white_blobs) == 0 and mid_c["red"] <= 0.01 and tri_core_c["red"] >= 0.72 and "ps" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ps", "plausible_codes": ["ps"], "contradicts_candidates": [c for c in ("jo", "eh") if c in cand_set], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}

    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_us_lr(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 16: United States (50 white canton stars + 13 stripes) vs Liberia (1 white star + 11 stripes)."""
    work = ctx["work"]
    work_h, work_w = ctx["h"], ctx["w"]
    canton = _extract_roi(work, 0.04, 0.48, 0.04, 0.35)
    c_r, c_g, c_b = canton[:, :, 0].astype(np.float32), canton[:, :, 1].astype(np.float32), canton[:, :, 2].astype(np.float32)
    blue_mask = ((c_b > c_r + 18.0) & (c_b > c_g + 10.0) & (c_b > 70.0)).astype(np.uint8)
    blue_bg = float(np.mean(blue_mask))
    blue_closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    gray_c = cv2.cvtColor(canton, cv2.COLOR_RGB2GRAY)
    thr = max(165, int(np.percentile(gray_c, 82)))
    white_mask = ((gray_c >= thr) & (np.min(canton, axis=2) >= 135) & (blue_closed > 0)).astype(np.uint8)
    star_blobs = _count_blobs(white_mask, min_area=2, max_frac=0.30)
    canton_area = max(1, canton.shape[0] * canton.shape[1])
    max_blob_frac = (max(star_blobs) / canton_area) if star_blobs else 0.0

    right_half = work[:, int(work_w * 0.50) : int(work_w * 0.94), :]
    row_uniformity = float(np.mean(np.std(right_half, axis=1)))
    clean_stripes = row_uniformity < 24.0

    # Estimate horizontal red-white stripe count on clean fly side
    col_profile = np.mean(right_half[:, :, 0].astype(np.float32) - right_half[:, :, 2].astype(np.float32), axis=1)
    red_rows = col_profile > 35.0
    stripe_transitions = int(np.sum(np.abs(np.diff(red_rows.astype(np.int32)))))

    feat = {
        "clean_stripes": clean_stripes,
        "canton_blue_fraction": round(blue_bg, 3),
        "star_blob_count": len(star_blobs),
        "largest_star_area_frac": round(max_blob_frac, 4),
        "stripe_transitions": stripe_transitions,
    }
    if clean_stripes and blue_bg >= 0.45 and len(star_blobs) >= 1:
        if len(star_blobs) >= 12 and max_blob_frac < 0.03 and "us" in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "us", "plausible_codes": ["us"], "contradicts_candidates": [c for c in ("lr",) if c in cand_set], "conflict": False, "evidence_strength": round(min(1.0, len(star_blobs) / 25.0), 3), "features_observed": feat}
        if len(star_blobs) <= 2 and max_blob_frac >= 0.05 and "lr" in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "lr", "plausible_codes": ["lr"], "contradicts_candidates": [c for c in ("us",) if c in cand_set], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_hu_tj(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 17: Hungary (plain white center) vs Tajikistan (gold/cream crown & 7 stars arc)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_c = _color_fractions(_extract_roi(work, 0.06, 0.22, 0.14, 0.86), _extract_roi(hsv, 0.06, 0.22, 0.14, 0.86))
    bot_c = _color_fractions(_extract_roi(work, 0.78, 0.94, 0.14, 0.86), _extract_roi(hsv, 0.78, 0.94, 0.14, 0.86))
    flank_c = _color_fractions(_extract_roi(work, 0.38, 0.62, 0.08, 0.22), _extract_roi(hsv, 0.38, 0.62, 0.08, 0.22))
    core_roi = _extract_roi(work, 0.36, 0.64, 0.34, 0.66)
    core_c = _color_fractions(core_roi, _extract_roi(hsv, 0.36, 0.64, 0.34, 0.66))
    # Catch pale lemon/cream gold crowns where blue channel can reach ~135
    cr, cg, cb = core_roi[:, :, 0].astype(np.float32), core_roi[:, :, 1].astype(np.float32), core_roi[:, :, 2].astype(np.float32)
    pale_gold_frac = float(np.mean((cr > 135.0) & (cg > 95.0) & ((cr - cb) > 35.0)))
    sym = _center_vs_flank_symbol(ctx, (0.36, 0.64, 0.34, 0.66), [(0.38, 0.60, 0.08, 0.20), (0.38, 0.60, 0.80, 0.92)])
    tricolor = top_c["red"] >= 0.45 and bot_c["green"] >= 0.45 and flank_c["white"] >= 0.45
    feat = {
        "tricolor": tricolor,
        "center_gold_frac": round(max(core_c["gold"], pale_gold_frac), 4),
        "center_white_frac": round(core_c["white"], 4),
        "emblem_metrics": sym,
    }
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if (
        (max(core_c["gold"], pale_gold_frac) >= 0.02 and sym["delta_e_frac"] >= 0.025 and sym["core_edge_mean"] >= 8.0)
        or (sym["delta_e_frac"] >= 0.05 and sym["core_edge_mean"] >= 12.0)
    ):
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "tj", "plausible_codes": ["tj"], "contradicts_candidates": ["hu"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if (ctx["is_flat"] or ctx["was_deskewed"]) and sym["delta_e_frac"] <= 0.025 and sym["core_edge_mean"] <= 8.0:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "hu", "plausible_codes": ["hu"], "contradicts_candidates": ["tj"], "conflict": False, "absence_only": True, "evidence_strength": 0.86, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["hu", "tj"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_ht_li(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 18: Haiti (white center coat-of-arms panel, or civil plain) vs Liechtenstein (gold upper-hoist crown)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_right_c = _color_fractions(_extract_roi(work, 0.08, 0.40, 0.55, 0.92), _extract_roi(hsv, 0.08, 0.40, 0.55, 0.92))
    bot_right_c = _color_fractions(_extract_roi(work, 0.62, 0.92, 0.55, 0.92), _extract_roi(hsv, 0.62, 0.92, 0.55, 0.92))
    ul_c = _color_fractions(_extract_roi(work, 0.08, 0.40, 0.06, 0.34), _extract_roi(hsv, 0.08, 0.40, 0.06, 0.34))
    center_c = _color_fractions(_extract_roi(work, 0.32, 0.68, 0.38, 0.62), _extract_roi(hsv, 0.32, 0.68, 0.38, 0.62))
    bicolor = top_right_c["blue"] >= 0.45 and bot_right_c["red"] >= 0.45
    feat = {"bicolor": bicolor, "upper_left_gold_frac": round(ul_c["gold"], 4), "center_white_frac": round(center_c["white"], 4)}
    if not bicolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if ul_c["gold"] >= 0.04 and center_c["white"] < 0.05:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "li", "plausible_codes": ["li"], "contradicts_candidates": ["ht"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if center_c["white"] >= 0.12 and ul_c["gold"] < 0.015:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ht", "plausible_codes": ["ht"], "contradicts_candidates": ["li"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    # Important: civil Haiti has no central panel -> absent panel alone must NOT force Liechtenstein
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["ht", "li"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_hr_py(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 19: Croatia (upper-red crown + checkerboard shield) vs Paraguay (white-band emblem on obverse or reverse)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    top_flank_c = _color_fractions(_extract_roi(work, 0.08, 0.24, 0.08, 0.26), _extract_roi(hsv, 0.08, 0.24, 0.08, 0.26))
    mid_flank_c = _color_fractions(_extract_roi(work, 0.40, 0.60, 0.08, 0.26), _extract_roi(hsv, 0.40, 0.60, 0.08, 0.26))
    bot_flank_c = _color_fractions(_extract_roi(work, 0.76, 0.92, 0.08, 0.26), _extract_roi(hsv, 0.76, 0.92, 0.08, 0.26))
    tricolor = top_flank_c["red"] >= 0.45 and mid_flank_c["white"] >= 0.45 and bot_flank_c["blue"] >= 0.45

    upper_red_center = _color_fractions(_extract_roi(work, 0.14, 0.30, 0.42, 0.58), _extract_roi(hsv, 0.14, 0.30, 0.42, 0.58))
    sym_upper = _center_vs_flank_symbol(ctx, (0.14, 0.30, 0.42, 0.58), [(0.12, 0.26, 0.08, 0.24), (0.12, 0.26, 0.76, 0.92)])
    center_white_c = _color_fractions(_extract_roi(work, 0.36, 0.64, 0.42, 0.58), _extract_roi(hsv, 0.36, 0.64, 0.42, 0.58))
    feat = {
        "tricolor": tricolor,
        "upper_red_center_blue": round(upper_red_center["blue"], 4),
        "upper_red_center_red": round(upper_red_center["red"], 4),
        "upper_emblem_delta_e": sym_upper["delta_e_frac"],
        "center_red": round(center_white_c["red"], 4),
    }
    if not tricolor:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    # Croatia crown reaches deep into upper red stripe (non-red crown shields + high delta-E) and checkerboard adds strong red in white band
    if sym_upper["delta_e_frac"] >= 0.18 and (upper_red_center["blue"] >= 0.06 or upper_red_center["white"] >= 0.06) and center_white_c["red"] >= 0.14:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "hr", "plausible_codes": ["hr"], "contradicts_candidates": ["py"], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
    # Paraguay keeps top red stripe largely clean above y=0.28 regardless of obverse vs reverse crest inside white stripe
    if sym_upper["delta_e_frac"] <= 0.06 and upper_red_center["red"] >= 0.80 and center_white_c["red"] < 0.12:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "py", "plausible_codes": ["py"], "contradicts_candidates": ["hr"], "conflict": False, "evidence_strength": 0.86, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["hr", "py"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_cr_th(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Group 20: Costa Rica (blue-white-RED-white-blue) vs Thailand (red-white-BLUE-white-red)."""
    work = ctx["work"]
    hsv = ctx["hsv"]
    outer_top = _color_fractions(_extract_roi(work, 0.04, 0.14, 0.25, 0.85), _extract_roi(hsv, 0.04, 0.14, 0.25, 0.85))
    outer_bot = _color_fractions(_extract_roi(work, 0.86, 0.96, 0.25, 0.85), _extract_roi(hsv, 0.86, 0.96, 0.25, 0.85))
    inner_w_top = _color_fractions(_extract_roi(work, 0.20, 0.30, 0.25, 0.85), _extract_roi(hsv, 0.20, 0.30, 0.25, 0.85))
    # Sample center fly side (x 0.55..0.88) so Costa Rica hoist state crest never obscures center stripe color
    center_fly = _color_fractions(_extract_roi(work, 0.38, 0.62, 0.55, 0.88), _extract_roi(hsv, 0.38, 0.62, 0.55, 0.88))

    five_band_white = inner_w_top["white"] >= 0.45
    feat = {
        "outer_blue": round(0.5 * (outer_top["blue"] + outer_bot["blue"]), 3),
        "outer_red": round(0.5 * (outer_top["red"] + outer_bot["red"]), 3),
        "center_red": round(center_fly["red"], 3),
        "center_blue": round(center_fly["blue"], 3),
        "inner_white": round(inner_w_top["white"], 3),
    }
    if not five_band_white:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if outer_top["blue"] >= 0.45 and outer_bot["blue"] >= 0.45 and feat["center_red"] >= 0.45:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "cr", "plausible_codes": ["cr"], "contradicts_candidates": ["th"], "conflict": False, "evidence_strength": 0.92, "features_observed": feat}
    if outer_top["red"] >= 0.45 and outer_bot["red"] >= 0.45 and feat["center_blue"] >= 0.45:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "th", "plausible_codes": ["th"], "contradicts_candidates": ["cr"], "conflict": False, "evidence_strength": 0.92, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_ie_ci(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Bonus mirrored tricolor: Ireland (Green-White-Orange) vs Côte d'Ivoire (Orange-White-Green)."""
    work = ctx["work"]
    left = _extract_roi(work, 0.15, 0.85, 0.06, 0.28)
    right = _extract_roi(work, 0.15, 0.85, 0.72, 0.94)
    l_r, l_g, l_b = [float(np.mean(left[:, :, i])) for i in range(3)]
    r_r, r_g, r_b = [float(np.mean(right[:, :, i])) for i in range(3)]
    l_green = (l_g - l_r) + 0.5 * (l_g - l_b)
    l_orange = (l_r - l_g) + 0.5 * (l_g - l_b)
    r_green = (r_g - r_r) + 0.5 * (r_g - r_b)
    r_orange = (r_r - r_g) + 0.5 * (r_g - r_b)
    feat = {"left_rgb": [round(l_r, 1), round(l_g, 1), round(l_b, 1)], "right_rgb": [round(r_r, 1), round(r_g, 1), round(r_b, 1)]}
    if l_green > 22.0 and r_orange > 25.0:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ie", "plausible_codes": ["ie"], "contradicts_candidates": ["ci"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if l_orange > 25.0 and r_green > 22.0:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ci", "plausible_codes": ["ci"], "contradicts_candidates": ["ie"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_lv_at(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Latvia (2:1:2 maroon-white-maroon) vs Austria (1:1:1 red-white-red)."""
    work, hsv = ctx["work"], ctx["hsv"]
    outer_top = _color_fractions(_extract_roi(work, 0.06, 0.22, 0.14, 0.86), _extract_roi(hsv, 0.06, 0.22, 0.14, 0.86))
    mid = _color_fractions(_extract_roi(work, 0.43, 0.57, 0.14, 0.86), _extract_roi(hsv, 0.43, 0.57, 0.14, 0.86))
    band_36 = _color_fractions(_extract_roi(work, 0.35, 0.39, 0.14, 0.86), _extract_roi(hsv, 0.35, 0.39, 0.14, 0.86))
    band_63 = _color_fractions(_extract_roi(work, 0.61, 0.65, 0.14, 0.86), _extract_roi(hsv, 0.61, 0.65, 0.14, 0.86))
    feat = {"outer_red": round(outer_top["red"], 3), "mid_white": round(mid["white"], 3), "b36_white": round(band_36["white"], 3), "b63_white": round(band_63["white"], 3)}
    if mid["white"] < 0.45 or outer_top["red"] < 0.35:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if band_36["white"] < 0.25 and band_63["white"] < 0.25 and (band_36["red"] >= 0.40 or band_63["red"] >= 0.40):
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "lv", "plausible_codes": ["lv"], "contradicts_candidates": ["at"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if band_36["white"] >= 0.45 and band_63["white"] >= 0.45:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "at", "plausible_codes": ["at"], "contradicts_candidates": ["lv"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["lv", "at"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_pr_cu(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Puerto Rico (blue triangle + red stripes) vs Cuba (red triangle + blue stripes)."""
    work, hsv = ctx["work"], ctx["hsv"]
    tri = _color_fractions(_extract_roi(work, 0.34, 0.66, 0.04, 0.20), _extract_roi(hsv, 0.34, 0.66, 0.04, 0.20))
    fly_top = _color_fractions(_extract_roi(work, 0.05, 0.16, 0.50, 0.90), _extract_roi(hsv, 0.05, 0.16, 0.50, 0.90))
    fly_bot = _color_fractions(_extract_roi(work, 0.84, 0.95, 0.50, 0.90), _extract_roi(hsv, 0.84, 0.95, 0.50, 0.90))
    feat = {"tri_blue": round(tri["blue"], 3), "tri_red": round(tri["red"], 3), "fly_red": round(0.5 * (fly_top["red"] + fly_bot["red"]), 3), "fly_blue": round(0.5 * (fly_top["blue"] + fly_bot["blue"]), 3)}
    if tri["blue"] >= 0.35 and fly_top["red"] >= 0.40 and fly_bot["red"] >= 0.40:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "pr", "plausible_codes": ["pr"], "contradicts_candidates": ["cu"], "conflict": False, "evidence_strength": 0.94, "features_observed": feat}
    if tri["red"] >= 0.35 and fly_top["blue"] >= 0.40 and fly_bot["blue"] >= 0.40:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "cu", "plausible_codes": ["cu"], "contradicts_candidates": ["pr"], "conflict": False, "evidence_strength": 0.94, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["pr", "cu"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_nf_ng(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Norfolk Island (green-white-green + central pine tree) vs Nigeria (plain green-white-green)."""
    work, hsv = ctx["work"], ctx["hsv"]
    left = _color_fractions(_extract_roi(work, 0.14, 0.86, 0.06, 0.26), _extract_roi(hsv, 0.14, 0.86, 0.06, 0.26))
    right = _color_fractions(_extract_roi(work, 0.14, 0.86, 0.74, 0.94), _extract_roi(hsv, 0.14, 0.86, 0.74, 0.94))
    center = _color_fractions(_extract_roi(work, 0.22, 0.78, 0.38, 0.62), _extract_roi(hsv, 0.22, 0.78, 0.38, 0.62))
    sym = _center_vs_flank_symbol(ctx, (0.24, 0.76, 0.40, 0.60), [(0.06, 0.16, 0.42, 0.58), (0.84, 0.94, 0.42, 0.58)])
    feat = {"left_green": round(left["green"], 3), "right_green": round(right["green"], 3), "center_green": round(center["green"], 3), "center_white": round(center["white"], 3), "delta_e": sym["delta_e_frac"]}
    if left["green"] < 0.40 or right["green"] < 0.40:
        return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}
    if center["green"] >= 0.08 and sym["delta_e_frac"] >= 0.08:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "nf", "plausible_codes": ["nf"], "contradicts_candidates": ["ng"], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if ctx["is_flat"] and center["white"] >= 0.85 and center["green"] <= 0.02:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ng", "plausible_codes": ["ng"], "contradicts_candidates": ["nf"], "conflict": False, "absence_only": True, "evidence_strength": 0.86, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["nf", "ng"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_gb_eng_gg_ge(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """England (plain St George cross) vs Guernsey (gold cross inside red) vs Georgia (4 corner crosses)."""
    work, hsv = ctx["work"], ctx["hsv"]
    cross_c = _color_fractions(_extract_roi(work, 0.44, 0.56, 0.44, 0.56), _extract_roi(hsv, 0.44, 0.56, 0.44, 0.56))
    q1 = _color_fractions(_extract_roi(work, 0.10, 0.34, 0.10, 0.36), _extract_roi(hsv, 0.10, 0.34, 0.10, 0.36))
    q2 = _color_fractions(_extract_roi(work, 0.10, 0.34, 0.64, 0.90), _extract_roi(hsv, 0.10, 0.34, 0.64, 0.90))
    corner_red = 0.5 * (q1["red"] + q2["red"])
    feat = {"center_gold": round(cross_c["gold"] + cross_c["yellow"], 3), "center_red": round(cross_c["red"], 3), "corner_red": round(corner_red, 3)}
    if (cross_c["gold"] + cross_c["yellow"]) >= 0.18 and "gg" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "gg", "plausible_codes": ["gg"], "contradicts_candidates": [c for c in ("gb-eng", "ge") if c in cand_set], "conflict": False, "evidence_strength": 0.92, "features_observed": feat}
    if corner_red >= 0.04 and "ge" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "ge", "plausible_codes": ["ge"], "contradicts_candidates": [c for c in ("gb-eng", "gg") if c in cand_set], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    if cross_c["red"] >= 0.45 and corner_red <= 0.015 and (cross_c["gold"] + cross_c["yellow"]) <= 0.03 and "gb-eng" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "gb-eng", "plausible_codes": ["gb-eng"], "contradicts_candidates": [c for c in ("gg", "ge") if c in cand_set], "conflict": False, "evidence_strength": 0.88, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_hk_mo(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Hong Kong (red field + white bauhinia) vs Macao (green field + white lotus)."""
    work, hsv = ctx["work"], ctx["hsv"]
    bg = _color_fractions(_extract_roi(work, 0.10, 0.30, 0.10, 0.30), _extract_roi(hsv, 0.10, 0.30, 0.10, 0.30))
    feat = {"bg_red": round(bg["red"], 3), "bg_green": round(bg["green"], 3)}
    if bg["red"] >= 0.50 and bg["green"] < 0.15:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "hk", "plausible_codes": ["hk"], "contradicts_candidates": ["mo"], "conflict": False, "evidence_strength": 0.95, "features_observed": feat}
    if bg["green"] >= 0.45 and bg["red"] < 0.15:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "mo", "plausible_codes": ["mo"], "contradicts_candidates": ["hk"], "conflict": False, "evidence_strength": 0.95, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": ["hk", "mo"], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


def _eval_fo_ax_no_is(ctx: Dict[str, Any], cand_set: Set[str]) -> Dict[str, Any]:
    """Nordic crosses: Faroe (white field), Aland (blue+yellow), Norway (red), Iceland (blue+white)."""
    work, hsv = ctx["work"], ctx["hsv"]
    corner = _color_fractions(_extract_roi(work, 0.08, 0.32, 0.58, 0.88), _extract_roi(hsv, 0.08, 0.32, 0.58, 0.88))
    cross_arm = _color_fractions(_extract_roi(work, 0.38, 0.62, 0.58, 0.88), _extract_roi(hsv, 0.38, 0.62, 0.58, 0.88))
    feat = {"corner_white": round(corner["white"], 3), "corner_red": round(corner["red"], 3), "corner_blue": round(corner["blue"], 3), "cross_yellow": round(cross_arm["yellow"] + cross_arm["gold"], 3), "cross_white": round(cross_arm["white"], 3)}
    if corner["white"] >= 0.45 and cross_arm["red"] >= 0.25 and "fo" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "fo", "plausible_codes": ["fo"], "contradicts_candidates": [c for c in ("ax", "no", "is") if c in cand_set], "conflict": False, "evidence_strength": 0.92, "features_observed": feat}
    if corner["red"] >= 0.45 and cross_arm["blue"] >= 0.20 and "no" in cand_set:
        return {"evaluated": True, "sufficient_detail": True, "supported_code": "no", "plausible_codes": ["no"], "contradicts_candidates": [c for c in ("fo", "ax", "is") if c in cand_set], "conflict": False, "evidence_strength": 0.92, "features_observed": feat}
    if corner["blue"] >= 0.45:
        if (cross_arm["yellow"] + cross_arm["gold"]) >= 0.15 and "ax" in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "ax", "plausible_codes": ["ax"], "contradicts_candidates": [c for c in ("fo", "no", "is") if c in cand_set], "conflict": False, "evidence_strength": 0.92, "features_observed": feat}
        if cross_arm["white"] >= 0.15 and "is" in cand_set:
            return {"evaluated": True, "sufficient_detail": True, "supported_code": "is", "plausible_codes": ["is"], "contradicts_candidates": [c for c in ("fo", "no", "ax") if c in cand_set], "conflict": False, "evidence_strength": 0.90, "features_observed": feat}
    return {"evaluated": True, "sufficient_detail": False, "supported_code": None, "plausible_codes": [], "contradicts_candidates": [], "conflict": False, "evidence_strength": 0.0, "features_observed": feat}


# Dispatch table keyed by sorted canonical frozenset of group members
_GROUP_DISPATCH = [
    ({"td", "ro", "ad", "md"}, _eval_td_ro_ad_md),
    ({"id", "mc"}, _eval_id_mc),
    ({"nl", "lu"}, _eval_nl_lu),
    ({"ml", "sn"}, _eval_ml_sn),
    ({"it", "mx"}, _eval_it_mx),
    ({"au", "nz"}, _eval_au_nz),
    ({"bo", "gh"}, _eval_bo_gh),
    ({"in", "ne"}, _eval_in_ne),
    ({"bh", "qa"}, _eval_bh_qa),
    ({"ru", "si", "sk"}, _eval_ru_si_sk),
    ({"co", "ec", "ve"}, _eval_co_ec_ve),
    ({"sv", "hn", "ni"}, _eval_sv_hn_ni),
    ({"eg", "iq", "ye"}, _eval_eg_iq_ye),
    ({"jo", "ps"}, _eval_jo_ps),
    ({"eh", "jo", "ps"}, _eval_jo_ps),
    ({"us", "lr"}, _eval_us_lr),
    ({"hu", "tj"}, _eval_hu_tj),
    ({"ht", "li"}, _eval_ht_li),
    ({"hr", "py"}, _eval_hr_py),
    ({"cr", "th"}, _eval_cr_th),
    ({"ie", "ci"}, _eval_ie_ci),
    ({"lv", "at"}, _eval_lv_at),
    ({"pr", "cu"}, _eval_pr_cu),
    ({"nf", "ng"}, _eval_nf_ng),
    ({"gb-eng", "gg", "ge"}, _eval_gb_eng_gg_ge),
    ({"hk", "mo"}, _eval_hk_mo),
    ({"fo", "ax", "no", "is"}, _eval_fo_ax_no_is),
]


def _pick_group_handlers(candidate_codes: Iterable[str]) -> List[Tuple[Set[str], Any]]:
    cand_set = {(c or "").lower() for c in candidate_codes if c}
    matched = [(gset, fn) for gset, fn in _GROUP_DISPATCH if bool(gset & cand_set)]
    # Prioritize groups with >=2 candidates present, then smaller/focused groups
    matched.sort(key=lambda item: (-len(item[0] & cand_set), len(item[0])))
    return matched


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------

def analyze_group_visual_evidence(
    rgb_image: Image.Image,
    candidate_codes: Sequence[str],
) -> Dict[str, Any]:
    """Evaluate distinguishing visual evidence for likely similar-country candidates."""
    orig_w, orig_h = rgb_image.size
    clean_cands = [(c or "").lower() for c in candidate_codes if c]
    default_res: Dict[str, Any] = {
        "pair": "_vs_".join(sorted(set(clean_cands[:2]))) if clean_cands else "",
        "group": "_".join(sorted(set(clean_cands))),
        "evaluated": False,
        "sufficient_detail": False,
        "supported_code": None,
        "plausible_codes": [],
        "contradicts_candidates": [],
        "conflict": False,
        "evidence_strength": 0.0,
        "features_observed": {},
    }
    if min(orig_w, orig_h) < 48 or not clean_cands:
        return default_res

    handlers = _pick_group_handlers(clean_cands)
    if not handlers:
        return default_res

    ctx = _prepare_work(rgb_image)
    cand_set = set(clean_cands)

    best_out: Optional[Dict[str, Any]] = None
    for gset, fn in handlers:
        out = fn(ctx, gset | cand_set)
        if out.get("conflict"):
            best_out = out
            best_out["group"] = "_".join(sorted(gset))
            break
        if out.get("sufficient_detail") and (
            best_out is None or out.get("evidence_strength", 0.0) > best_out.get("evidence_strength", 0.0)
        ):
            best_out = out
            best_out["group"] = "_".join(sorted(gset))
        elif best_out is None and out.get("evaluated"):
            best_out = out
            best_out["group"] = "_".join(sorted(gset))

    if best_out is None:
        return default_res

    merged = dict(default_res)
    merged.update(best_out)
    return merged


def analyze_similar_pair_visual_evidence(
    rgb_image: Image.Image,
    code_a: str,
    code_b: str,
) -> Dict[str, Any]:
    """Backward-compatible pairwise visual verification entry point."""
    res = analyze_group_visual_evidence(rgb_image, [code_a, code_b])
    res["pair"] = "_vs_".join(sorted({(code_a or "").lower(), (code_b or "").lower()}))
    return res
