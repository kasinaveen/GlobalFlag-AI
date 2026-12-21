"""Optimized model loading, verification, validation, and prediction service for GlobalFlag AI."""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

try:
    cv2.setNumThreads(1)
except Exception:
    pass

try:
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
except RuntimeError:
    pass

from src.config import (
    CLASS_NAMES_PATH,
    FLAG_DETECTOR_PATH,
    IMAGE_SIZE,
    MARGIN_UNCERTAINTY_THRESHOLD,
    MAX_UPLOAD_BYTES,
    METADATA_PATH,
    MODEL_PATH,
    SIMILAR_PAIR_MARGIN_THRESHOLD,
    TFLITE_MODEL_PATH,
    TOP_K_PREDICTIONS,
    UNCERTAIN_CONFIDENCE_THRESHOLD,
    UNIDENTIFIABLE_CONFIDENCE_THRESHOLD,
)
from src.countries import (
    get_country_by_code,
    get_parent_territory_notes,
    get_similar_group_members,
    is_similar_pair,
)
from src.dataset_utils import load_json
from src.flag_validator import FlagValidator
from src.preprocessing import preprocess_with_diagnostics, resize_with_aspect_ratio
from src.visual_disambiguator import (
    analyze_group_visual_evidence,
    analyze_similar_pair_visual_evidence,
)

logger = logging.getLogger("globalflag_ai")

CLASSIFIER_REJECTIONS: Dict[str, Dict[str, str]] = {
    "LOW_CLASSIFICATION_CONFIDENCE": {
        "user_message": "The flag was detected, but the country could not be identified reliably.",
        "technical_reason": "The country classifier produced an uncertain result.",
    },
    "SIMILAR_FLAG_AMBIGUITY": {
        "user_message": "The flag resembles multiple national flags.",
        "technical_reason": "The available image details are insufficient to distinguish the similar flags reliably.",
    },
}

MSG_UNCERTAIN = CLASSIFIER_REJECTIONS["LOW_CLASSIFICATION_CONFIDENCE"]["user_message"]


def _pil_to_mobilenet_tensor(pil_img: Image.Image, target_size: Tuple[int, int]) -> np.ndarray:
    """Resize with aspect ratio padding and scale RGB pixels to MobileNetV2 [-1, 1] range."""
    resized = resize_with_aspect_ratio(pil_img, target_size=target_size)
    try:
        arr = (np.asarray(resized, dtype=np.float32) / 127.5) - 1.0
        return np.expand_dims(arr, axis=0)
    finally:
        if resized is not pil_img:
            resized.close()


def _detect_neutral_border_box(
    rgb: Image.Image,
    tol: float = 16.0,
    min_margin_frac: float = 0.04,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect neutral screenshot/thumbnail borders without clipping white-field flags or internal white stripes."""
    arr = np.asarray(rgb, dtype=np.float32)
    h, w = arr.shape[:2]
    if h < 48 or w < 48:
        return None

    top = arr[:2, :, :].reshape(-1, 3)
    bot = arr[-2:, :, :].reshape(-1, 3)
    left = arr[:, :2, :].reshape(-1, 3)
    right = arr[:, -2:, :].reshape(-1, 3)
    bg = np.median(np.concatenate([top, bot, left, right], axis=0), axis=0)

    # Neutral frame check: saturated outer colors belong to flags themselves.
    if float(np.max(bg) - np.min(bg)) > 24.0:
        return None

    edge_match_fracs = [
        float(np.mean(np.max(np.abs(strip - bg), axis=1) <= tol))
        for strip in (top, bot, left, right)
    ]
    if min(edge_match_fracs) < 0.90:
        return None

    diff = np.max(np.abs(arr - bg[None, None, :]), axis=2) > tol
    ys = np.where(np.mean(diff, axis=1) > 0.03)[0]
    xs = np.where(np.mean(diff, axis=0) > 0.03)[0]
    if len(ys) < 16 or len(xs) < 16:
        return None

    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    y0, y1 = int(ys[0]), int(ys[-1]) + 1

    fracs = [x0 / w, (w - x1) / w, y0 / h, (h - y1) / h]
    positive_fracs = sorted([f for f in fracs if f >= min_margin_frac])
    if len(positive_fracs) < 2:
        return None

    ref_frac = positive_fracs[1] if len(positive_fracs) >= 3 else positive_fracs[0]
    cap_x = max(2, int(round(w * (ref_frac + 0.03))))
    cap_y = max(2, int(round(h * (ref_frac + 0.03))))
    if x0 > cap_x and (w - x1) <= cap_x:
        x0 = min(x0, int(round(w * ref_frac)))
    if (w - x1) > cap_x and x0 <= cap_x:
        x1 = max(x1, w - int(round(w * ref_frac)))
    if y0 > cap_y and (h - y1) <= cap_y:
        y0 = min(y0, int(round(h * ref_frac)))
    if (h - y1) > cap_y and y0 <= cap_y:
        y1 = max(y1, h - int(round(h * ref_frac)))

    bw, bh = x1 - x0, y1 - y0
    if bw < int(w * 0.25) or bh < int(h * 0.25):
        return None

    # Guard against cropping isolated centered emblems on clean white flags (e.g., Japan, Cyprus).
    if float(np.mean(diff[y0:y1, x0:x1])) < 0.45:
        return None
    pad_c = max(2, min(bw, bh) // 16)
    corners_fg = (
        bool(np.any(diff[y0 : y0 + pad_c, x0 : x0 + pad_c])),
        bool(np.any(diff[y0 : y0 + pad_c, x1 - pad_c : x1])),
        bool(np.any(diff[y1 - pad_c : y1, x0 : x0 + pad_c])),
        bool(np.any(diff[y1 - pad_c : y1, x1 - pad_c : x1])),
    )
    if sum(corners_fg) == 0:
        return None

    return (x0, y0, x1, y1)


def _extract_salient_flag_crop(rgb: Image.Image) -> Optional[Image.Image]:
    """Extract a tight salient foreground crop when a flag is embedded inside a wider scene."""
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    if min(h, w) < 96:
        return None

    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx * gx + gy * gy)
    score = (sat / 255.0) * 0.7 + np.clip(edge / 120.0, 0.0, 1.0) * 0.3

    k = max(15, (min(h, w) // 8) | 1)
    blurred = cv2.GaussianBlur(score, (k, k), 0)
    thr = float(np.percentile(blurred, 65))
    mask = (blurred >= max(thr, 0.22)).astype(np.uint8)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return None

    best_idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x0, y0, bw, bh, area = (int(v) for v in stats[best_idx])
    if not (0.08 * w * h <= area <= 0.85 * w * h and bw >= 64 and bh >= 48):
        return None

    pad_x = int(bw * 0.08)
    pad_y = int(bh * 0.08)
    return rgb.crop(
        (max(0, x0 - pad_x), max(0, y0 - pad_y), min(w, x0 + bw + pad_x), min(h, y0 + bh + pad_y))
    )


class ModelNotReadyError(RuntimeError):
    """Raised when the trained model, metadata, or class mapping is missing or mismatched."""


class FlagPredictor:
    """Loads the trained model once, verifies mapping integrity, and serves in-memory predictions."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        class_names_path: Path = CLASS_NAMES_PATH,
        metadata_path: Path = METADATA_PATH,
        flag_detector_path: Optional[Path] = FLAG_DETECTOR_PATH,
        backend: str = "keras",
        enable_flag_validation: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.metadata_path = Path(metadata_path)
        self.backend = backend
        self.enable_flag_validation = enable_flag_validation

        if not self.class_names_path.is_file():
            raise ModelNotReadyError(
                f"Class mapping file not found: {self.class_names_path.name}"
            )
        class_entries = load_json(self.class_names_path)
        if not isinstance(class_entries, list) or not class_entries:
            raise ModelNotReadyError("Class mapping file is empty or invalid.")
        self._validate_class_entries(class_entries)
        self.class_entries: List[Dict[str, Any]] = class_entries

        self.metadata: Dict[str, Any] = load_json(self.metadata_path, default={}) or {}
        self._verify_metadata_integrity()

        thresholds = self.metadata.get("prediction_thresholds", {})
        self.unidentifiable_threshold = float(
            thresholds.get(
                "unidentifiable_confidence", UNIDENTIFIABLE_CONFIDENCE_THRESHOLD
            )
        )
        self.uncertain_threshold = float(
            thresholds.get("uncertain_confidence", UNCERTAIN_CONFIDENCE_THRESHOLD)
        )
        self.margin_threshold = float(
            thresholds.get("margin_uncertainty", MARGIN_UNCERTAINTY_THRESHOLD)
        )
        self.max_entropy_threshold = float(thresholds.get("max_normalized_entropy", 0.72))
        self.similar_pair_margin_threshold = float(
            thresholds.get("similar_pair_margin", SIMILAR_PAIR_MARGIN_THRESHOLD)
        )
        self.dominance_min_confidence = float(
            thresholds.get("dominance_min_confidence", UNIDENTIFIABLE_CONFIDENCE_THRESHOLD)
        )
        self.dominance_min_ratio = float(thresholds.get("dominance_min_ratio", 2.3))
        self.dominance_min_margin = float(thresholds.get("dominance_min_margin", 0.15))

        input_shape = self.metadata.get("input_shape", [IMAGE_SIZE[0], IMAGE_SIZE[1], 3])
        self.target_size: Tuple[int, int] = (int(input_shape[0]), int(input_shape[1]))

        self.model: Optional[tf.keras.Model] = None
        self.tflite_interpreter: Optional[Any] = None
        self._tflite_input_index: Optional[int] = None
        self._tflite_output_index: Optional[int] = None
        self._keras_infer_fn = None
        self._infer_lock = threading.Lock()
        self._loaded_pid: Optional[int] = None

        self._load_model()

        self.validator: Optional[FlagValidator] = None
        if self.enable_flag_validation:
            val_cfg = self.metadata.get("flag_validation_thresholds", {})
            det_path = Path(flag_detector_path) if flag_detector_path else FLAG_DETECTOR_PATH
            self.validator = FlagValidator(
                detector_path=det_path,
                flag_threshold=float(val_cfg.get("flag_presence_threshold", 0.28)),
                unclear_flag_threshold=float(val_cfg.get("unclear_flag_threshold", 0.45)),
                blur_sobel_threshold=float(val_cfg.get("blur_sobel_threshold", 80.0)),
            )

    def _validate_class_entries(self, class_entries: List[Dict[str, Any]]) -> None:
        """Ensure class_names.json indices are contiguous and all codes are valid."""
        known_codes = get_country_by_code()
        for expected_idx, entry in enumerate(class_entries):
            if not isinstance(entry, dict):
                raise ModelNotReadyError("Invalid class mapping entry format.")
            if entry.get("index") != expected_idx:
                raise ModelNotReadyError(
                    f"Class mapping index mismatch at position {expected_idx}: got {entry.get('index')}."
                )
            code = (entry.get("code") or "").lower()
            if code not in known_codes or not entry.get("name") or not entry.get("folder"):
                raise ModelNotReadyError(
                    f"Invalid country entry at index {expected_idx}: {entry}"
                )


    def _verify_metadata_integrity(self) -> None:
        """Verify model metadata matches class_names.json and preprocessing contract."""
        if not self.metadata:
            return

        meta_classes = self.metadata.get("num_classes")
        if meta_classes is not None and int(meta_classes) != len(self.class_entries):
            raise ModelNotReadyError(
                f"Metadata num_classes ({meta_classes}) does not match class mapping ({len(self.class_entries)})."
            )

        expected_sha = self.metadata.get("class_mapping_sha256")
        if expected_sha:
            class_mapping_bytes = self.class_names_path.read_bytes().replace(
                b"\r\n", b"\n"
            )
            actual_sha = hashlib.sha256(class_mapping_bytes).hexdigest()

            if actual_sha != expected_sha:
                raise ModelNotReadyError(
                    "Class mapping SHA-256 checksum does not match trained model metadata."
                )

        prep = self.metadata.get("preprocessing", {})
        if prep and prep.get("color_space") and prep.get("color_space") != "RGB":
            raise ModelNotReadyError(
                f"Unsupported model preprocessing color space: {prep.get('color_space')}."
            )


    def _load_model(self) -> None:
        expected_classes = len(self.class_entries)
        if self.backend == "tflite":
            target = self.model_path if self.model_path.suffix == ".tflite" else TFLITE_MODEL_PATH
            if not target.is_file():
                raise ModelNotReadyError(f"TFLite model not found: {target.name}")
            interpreter = tf.lite.Interpreter(model_path=str(target))
            interpreter.allocate_tensors()
            out_shape = interpreter.get_output_details()[0]["shape"]
            if int(out_shape[-1]) != expected_classes:
                raise ModelNotReadyError(
                    f"TFLite model output classes ({out_shape[-1]}) != class mapping ({expected_classes})."
                )
            self.tflite_interpreter = interpreter
            self._tflite_input_index = interpreter.get_input_details()[0]["index"]
            self._tflite_output_index = interpreter.get_output_details()[0]["index"]
            self._loaded_pid = os.getpid()
            return

        if not self.model_path.is_file():
            raise ModelNotReadyError(
                f"Trained Keras model not found: {self.model_path.name}"
            )
        try:
            self.model = tf.keras.models.load_model(self.model_path, compile=False)
        except Exception as exc:
            raise ModelNotReadyError("Failed to load trained Keras model.") from exc

        out_shape = self.model.output_shape
        if not out_shape or int(out_shape[-1]) != expected_classes:
            raise ModelNotReadyError(
                f"Model output size ({out_shape[-1] if out_shape else 'unknown'}) "
                f"does not match class mapping ({expected_classes})."
            )

        @tf.function(
            input_signature=[
                tf.TensorSpec(
                    shape=(1, self.target_size[0], self.target_size[1], 3),
                    dtype=tf.float32,
                )
            ]
        )
        def _infer(x: tf.Tensor) -> tf.Tensor:
            return self.model(x, training=False)

        self._keras_infer_fn = _infer
        dummy = np.zeros((1, self.target_size[0], self.target_size[1], 3), dtype=np.float32)
        _ = self._keras_infer_fn(dummy)
        self._loaded_pid = os.getpid()

    def _ensure_worker_model(self) -> None:
        """Ensure model/TF graph belongs to the active worker PID after any process fork."""
        if getattr(self, "backend", "keras") in ("stub",):
            return
        if getattr(self, "_loaded_pid", None) == os.getpid() and (
            self._keras_infer_fn is not None or self.tflite_interpreter is not None
        ):
            return
        logger.warning(
            "Reloading classifier model inside worker PID=%d (previous=%s).",
            os.getpid(),
            getattr(self, "_loaded_pid", None),
        )
        self._load_model()

    def predict_from_tensor(self, tensor: np.ndarray) -> np.ndarray:
        """Run model forward pass on a preprocessed (1, H, W, 3) float32 tensor."""
        lock_ctx = getattr(self, "_infer_lock", None) or nullcontext()
        with lock_ctx:
            if self.backend == "tflite":
                self._ensure_worker_model()
                if self.tflite_interpreter is None:
                    raise ModelNotReadyError("TFLite interpreter is not initialized.")
                self.tflite_interpreter.set_tensor(self._tflite_input_index, tensor)
                self.tflite_interpreter.invoke()
                probs = self.tflite_interpreter.get_tensor(self._tflite_output_index)[0]
                return np.asarray(probs, dtype=np.float32)

            self._ensure_worker_model()
            if self._keras_infer_fn is None:
                raise ModelNotReadyError("Keras model is not initialized.")
            probs = self._keras_infer_fn(tensor).numpy()[0]
            return np.asarray(probs, dtype=np.float32)

    def interpret_probabilities(
        self,
        probs: np.ndarray,
        top_k: int = TOP_K_PREDICTIONS,
        rgb_image: Optional[Image.Image] = None,
        threshold_relax: float = 1.0,
    ) -> Dict[str, Any]:
        """Convert probability vector into structured prediction with calibrated visual & confidence checks."""
        num_classes = len(self.class_entries)
        if probs.shape[0] != num_classes:
            raise ValueError(
                f"Model output size ({probs.shape[0]}) does not match class count ({num_classes})."
            )

        k = min(top_k, num_classes)
        top_indices = np.argsort(probs)[::-1][:k]

        top_predictions: List[Dict[str, Any]] = []
        for idx in top_indices:
            entry = self.class_entries[int(idx)]
            prob = float(probs[int(idx)])
            top_predictions.append(
                {
                    "index": int(idx),
                    "country": entry["name"],
                    "code": entry["code"],
                    "folder": entry["folder"],
                    "confidence": round(prob, 6),
                    "confidence_percent": round(prob * 100.0, 2),
                }
            )

        top1 = top_predictions[0]
        top1_prob = top1["confidence"]
        top2 = top_predictions[1] if len(top_predictions) > 1 else None
        top2_prob = top2["confidence"] if top2 else 0.0
        margin = round(top1_prob - top2_prob, 6)
        ratio = round(top1_prob / max(top2_prob, 1e-6), 4)

        safe_probs = np.clip(probs.astype(np.float64), 1e-12, 1.0)
        entropy = -float(np.sum(safe_probs * np.log(safe_probs)))
        max_entropy = math.log(max(2, num_classes))
        norm_entropy = entropy / max_entropy

        similar_pair_flag = bool(
            top2 is not None and is_similar_pair(top1["code"], top2["code"])
        )

        dom_min_conf = getattr(self, "dominance_min_confidence", 0.34)
        dom_min_ratio = getattr(self, "dominance_min_ratio", 2.3)
        dom_min_margin = getattr(self, "dominance_min_margin", 0.15)
        sim_margin_thr = getattr(self, "similar_pair_margin_threshold", SIMILAR_PAIR_MARGIN_THRESHOLD)
        max_ent_thr = getattr(self, "max_entropy_threshold", 0.72)

        # Second-stage similarity verification using layout, stripe, color, emblem, and aspect cues
        vis_evidence: Optional[Dict[str, Any]] = None
        visual_confirmed = False
        visual_promoted = False
        visual_conflict = False
        visual_contradicts_top1 = False
        chosen = top1

        if rgb_image is not None and top1_prob >= 0.25:
            top1_peers = get_similar_group_members(top1["code"])
            top2_peers = get_similar_group_members(top2["code"]) if top2 else []
            cand_codes: List[str] = [top1["code"]]
            if top2 is not None:
                cand_codes.append(top2["code"])
            for p in top_predictions[2:]:
                if p["confidence"] >= 0.12 or p["code"] in top1_peers or p["code"] in top2_peers:
                    if p["code"] not in cand_codes:
                        cand_codes.append(p["code"])
            for peer in top1_peers:
                if peer not in cand_codes:
                    cand_codes.append(peer)
            if top2 is not None and top2_prob >= 0.15:
                for peer in top2_peers:
                    if peer not in cand_codes:
                        cand_codes.append(peer)

            should_verify = similar_pair_flag or bool(top1_peers) or (
                top2 is not None and top2_prob >= 0.15 and bool(top2_peers)
            )
            if should_verify:
                if len(cand_codes) == 2 and similar_pair_flag:
                    vis_evidence = analyze_similar_pair_visual_evidence(
                        rgb_image, cand_codes[0], cand_codes[1]
                    )
                else:
                    vis_evidence = analyze_group_visual_evidence(rgb_image, cand_codes)

                visual_conflict = bool(vis_evidence.get("conflict"))
                contradicted = {c.lower() for c in (vis_evidence.get("contradicts_candidates") or [])}
                is_absence_only = bool(vis_evidence.get("absence_only"))
                # Do not treat an absent/small emblem alone as vetoing a high-confidence emblem country
                visual_contradicts_top1 = (
                    top1["code"].lower() in contradicted
                    and not (is_absence_only and top1_prob >= 0.65)
                )

                if vis_evidence.get("sufficient_detail") and not visual_conflict:
                    sup = (vis_evidence.get("supported_code") or "").lower()
                    strength = float(vis_evidence.get("evidence_strength", 0.0))
                    if sup == top1["code"].lower():
                        if not similar_pair_flag or (top1_prob + top2_prob) >= 0.45:
                            visual_confirmed = True
                    elif sup and strength >= 0.72:
                        sup_entry = next(
                            (p for p in top_predictions if p["code"].lower() == sup),
                            None,
                        )
                        if sup_entry is None:
                            for idx, entry in enumerate(self.class_entries):
                                if entry["code"].lower() == sup:
                                    p_val = float(probs[idx])
                                    sup_entry = {
                                        "index": int(idx),
                                        "country": entry["name"],
                                        "code": entry["code"],
                                        "folder": entry["folder"],
                                        "confidence": round(p_val, 6),
                                        "confidence_percent": round(p_val * 100.0, 2),
                                    }
                                    break
                        if sup_entry is not None:
                            sup_prob = float(sup_entry["confidence"])
                            if sup_prob >= 0.15 and (top1_prob + sup_prob) >= 0.42:
                                visual_promoted = True
                                chosen = sup_entry

        visual_resolved_similar = (visual_confirmed or visual_promoted) and norm_entropy <= max_ent_thr

        # Calibrated acceptance: standard confidence OR clear dominance OR visual feature resolution
        eff_uncertain = self.uncertain_threshold * threshold_relax
        eff_dom_conf = dom_min_conf * (max(threshold_relax, 0.88) if threshold_relax < 1.0 else 1.0)
        eff_dom_ratio = dom_min_ratio * (0.91 if threshold_relax < 1.0 else 1.0)
        eff_dom_margin = dom_min_margin * threshold_relax

        standard_confident = (
            top1_prob >= eff_uncertain
            and margin >= self.margin_threshold
            and norm_entropy <= max_ent_thr
        )
        dominant_confident = (
            top1_prob >= eff_dom_conf
            and margin >= eff_dom_margin
            and ratio >= eff_dom_ratio
            and norm_entropy <= max_ent_thr
        )
        similar_blocked = (
            (
                visual_conflict
                or (visual_contradicts_top1 and not visual_promoted)
                or (
                    similar_pair_flag
                    and not visual_resolved_similar
                    and top2 is not None
                    and top1_prob >= 0.30
                    and top2_prob >= 0.18
                    and margin < sim_margin_thr
                    and ratio < 1.8
                )
            )
        )

        decision_diag: Dict[str, Any] = {
            "top1_country": top1["country"],
            "top1_code": top1["code"],
            "top1_probability": top1_prob,
            "top2_country": top2["country"] if top2 else None,
            "top2_code": top2["code"] if top2 else None,
            "top2_probability": top2_prob,
            "probability_margin": margin,
            "top1_top2_ratio": ratio,
            "normalized_entropy": round(norm_entropy, 4),
            "is_similar_flag_pair": similar_pair_flag,
            "visual_disambiguation": vis_evidence,
            "exact_rejection_condition": None,
        }

        if similar_blocked or not (standard_confident or dominant_confident or visual_resolved_similar):
            is_concentrated_non_similar_tie = (
                top2 is not None
                and not similar_pair_flag
                and top1_prob >= 0.35
                and top2_prob >= 0.28
                and ratio < 1.35
                and norm_entropy <= 0.45
            )
            if similar_blocked or is_concentrated_non_similar_tie:
                rej_code = "SIMILAR_FLAG_AMBIGUITY"
                if similar_blocked:
                    cond = (
                        f"similar_pair_tight_margin(margin={margin:.4f} < {sim_margin_thr:.4f}, "
                        f"ratio={ratio:.3f} < 1.80, top1={top1_prob:.4f}, top2={top2_prob:.4f})"
                    )
                    warn_msg = (
                        f"{top1['country']} and {top2['country']} have visually similar national flags "
                        f"(margin {margin * 100:.1f}%)."
                    )
                else:
                    cond = (
                        f"concentrated_two_way_tie(top1={top1_prob:.4f} >= 0.35, "
                        f"top2={top2_prob:.4f} >= 0.28, ratio={ratio:.3f} < 1.35, ent={norm_entropy:.4f} <= 0.45)"
                    )
                    warn_msg = CLASSIFIER_REJECTIONS["SIMILAR_FLAG_AMBIGUITY"]["technical_reason"]
            else:
                rej_code = "LOW_CLASSIFICATION_CONFIDENCE"
                cond = (
                    f"below_acceptance_thresholds(top1={top1_prob:.4f} vs {self.uncertain_threshold:.2f}, "
                    f"margin={margin:.4f} vs {self.margin_threshold:.2f}, ratio={ratio:.3f} vs {dom_min_ratio:.2f}, "
                    f"ent={norm_entropy:.4f} vs {max_ent_thr:.2f})"
                )
                warn_msg = CLASSIFIER_REJECTIONS["LOW_CLASSIFICATION_CONFIDENCE"]["technical_reason"]

            decision_diag["exact_rejection_condition"] = cond
            logger.info("GLOBALFLAG_REJECTION %s: %s", rej_code, decision_diag)
            meta = CLASSIFIER_REJECTIONS[rej_code]
            status_str = "uncertain" if top1_prob >= self.unidentifiable_threshold else "unidentifiable"
            return {
                "success": False,
                "status": status_str,
                "identified": False,
                "predicted_country": None,
                "country_code": None,
                "confidence": top1["confidence"],
                "confidence_percent": top1["confidence_percent"],
                "rejection_code": rej_code,
                "user_message": meta["user_message"],
                "message": meta["user_message"],
                "technical_reason": meta["technical_reason"],
                "uncertainty_warning": warn_msg,
                "similar_flag_caution": similar_pair_flag or is_concentrated_non_similar_tie,
                "top_predictions": top_predictions,
                "normalized_entropy": round(norm_entropy, 4),
                "_decision_diag": decision_diag,
            }

        chosen_info = get_country_by_code().get(chosen["code"].lower())
        return {
            "success": True,
            "status": "confident",
            "identified": True,
            "predicted_country": chosen["country"],
            "country_code": chosen["code"],
            "region_status": chosen_info.status if chosen_info else "Region",
            "flag_status": chosen_info.flag_status if chosen_info else "Official Flag",
            "territories_sharing_flag": get_parent_territory_notes(chosen["code"]),
            "confidence": chosen["confidence"],
            "confidence_percent": chosen["confidence_percent"],
            "rejection_code": None,
            "user_message": f"Predicted {chosen['country']}",
            "message": f"Predicted {chosen['country']}",
            "technical_reason": None,
            "uncertainty_warning": None,
            "similar_flag_caution": similar_pair_flag,
            "top_predictions": top_predictions,
            "normalized_entropy": round(norm_entropy, 4),
            "_decision_diag": decision_diag,
        }

    def _try_neutral_border_recovery(
        self,
        rgb_img: Image.Image,
        *,
        skip_flag_validation: bool,
    ) -> Optional[Tuple[np.ndarray, Dict[str, Any], Optional[Dict[str, Any]]]]:
        """Try classifying an inner flag region when uniform neutral margins frame the upload."""
        border_box = _detect_neutral_border_box(rgb_img)
        if border_box is None:
            return None
        trimmed_img = rgb_img.crop(border_box)
        try:
            trimmed_tensor = _pil_to_mobilenet_tensor(trimmed_img, self.target_size)
            try:
                val_trim: Optional[Dict[str, Any]] = None
                if (
                    self.enable_flag_validation
                    and self.validator is not None
                    and not skip_flag_validation
                ):
                    val_trim = self.validator.validate(trimmed_img, trimmed_tensor)
                if val_trim is not None and not val_trim["is_valid"]:
                    return None
                trim_probs = self.predict_from_tensor(trimmed_tensor)
                trim_res = self.interpret_probabilities(trim_probs, rgb_image=trimmed_img)
                if not trim_res["identified"]:
                    return None
                trim_diag = trim_res.get("_decision_diag") or {}
                trim_diag["recovery_stage"] = "neutral_border_trim"
                trim_diag["border_trimmed_box"] = list(border_box)
                trim_res["_decision_diag"] = trim_diag
                return trim_probs, trim_res, val_trim
            finally:
                del trimmed_tensor
        finally:
            trimmed_img.close()

    def _try_multiview_recovery(
        self,
        rgb_img: Image.Image,
        probs: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Fuse full-frame, center-72%, and salient-foreground views when full-frame pass is uncertain."""
        w_img, h_img = rgb_img.size
        pr_c72: Optional[np.ndarray] = None
        pr_fg: Optional[np.ndarray] = None

        if min(w_img, h_img) >= 80:
            c72_img = rgb_img.crop(
                (int(w_img * 0.14), int(h_img * 0.14), int(w_img * 0.86), int(h_img * 0.86))
            )
            try:
                t72 = _pil_to_mobilenet_tensor(c72_img, self.target_size)
                try:
                    pr_c72 = self.predict_from_tensor(t72)
                finally:
                    del t72
            finally:
                c72_img.close()

        fg_img = _extract_salient_flag_crop(rgb_img)
        if fg_img is not None:
            try:
                tfg = _pil_to_mobilenet_tensor(fg_img, self.target_size)
                try:
                    pr_fg = self.predict_from_tensor(tfg)
                finally:
                    del tfg
            finally:
                fg_img.close()

        blend_probs: Optional[np.ndarray] = None
        if pr_c72 is not None and pr_fg is not None:
            blend_probs = 0.60 * probs + 0.25 * pr_c72 + 0.15 * pr_fg
        elif pr_c72 is not None:
            blend_probs = 0.62 * probs + 0.38 * pr_c72
        elif pr_fg is not None:
            blend_probs = 0.68 * probs + 0.32 * pr_fg

        if blend_probs is None:
            return None

        blend_probs = blend_probs.astype(np.float32)
        fb_res = self.interpret_probabilities(
            blend_probs,
            rgb_image=rgb_img,
            threshold_relax=0.87,
        )
        if not fb_res["identified"]:
            return None

        fb_diag = fb_res.get("_decision_diag") or {}
        fb_diag["recovery_stage"] = "multiview_blend"
        fb_res["_decision_diag"] = fb_diag
        return blend_probs, fb_res

    def predict(
        self,
        source: Union[bytes, bytearray, io.BytesIO, str, Path],
        filename: Optional[str] = None,
        max_bytes: int = MAX_UPLOAD_BYTES,
        skip_flag_validation: bool = False,
        debug: bool = False,
    ) -> Dict[str, Any]:
        """Validate, check flag presence/clarity, infer, and release temporary buffers."""
        t0 = time.perf_counter()
        rgb_img, tensor, prep_diag = preprocess_with_diagnostics(
            source,
            filename=filename,
            target_size=self.target_size,
            max_bytes=max_bytes,
        )
        try:
            border_recovery = self._try_neutral_border_recovery(
                rgb_img, skip_flag_validation=skip_flag_validation
            )
            if border_recovery is not None:
                probs, result, val_result = border_recovery
            else:
                val_result = None
                if (
                    self.enable_flag_validation
                    and self.validator is not None
                    and not skip_flag_validation
                ):
                    val_result = self.validator.validate(rgb_img, tensor)

                if val_result is not None and not val_result["is_valid"]:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    diag = self._build_diagnostics(
                        filename=filename,
                        prep_diag=prep_diag,
                        val_result=val_result,
                        output_dim=len(self.class_entries),
                        pred_idx=None,
                        country_name=None,
                        confidence=0.0,
                        rejection_code=val_result.get("rejection_code"),
                        elapsed_ms=elapsed_ms,
                        debug=debug,
                        decision_diag=None,
                    )
                    return {
                        "success": False,
                        "status": val_result["status"],
                        "identified": False,
                        "predicted_country": None,
                        "country_code": None,
                        "confidence": 0.0,
                        "confidence_percent": 0.0,
                        "rejection_code": val_result.get("rejection_code"),
                        "user_message": val_result["user_message"],
                        "message": val_result["user_message"],
                        "technical_reason": val_result["technical_reason"],
                        "uncertainty_warning": val_result["technical_reason"],
                        "similar_flag_caution": False,
                        "flag_validation": val_result,
                        "top_predictions": [],
                        "normalized_entropy": 1.0,
                        "inference_time_ms": elapsed_ms,
                        "model_version": self.metadata.get("model_version", "unknown"),
                        "diagnostics": diag,
                    }

                probs = self.predict_from_tensor(tensor)
                result = self.interpret_probabilities(probs, rgb_image=rgb_img)

                if not result["identified"]:
                    mv_recovery = self._try_multiview_recovery(rgb_img, probs)
                    if mv_recovery is not None:
                        probs, result = mv_recovery

            decision_diag = result.pop("_decision_diag", None)
            if val_result is not None:
                result["flag_validation"] = val_result
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result["inference_time_ms"] = elapsed_ms
            result["model_version"] = self.metadata.get("model_version", "unknown")

            top1 = result["top_predictions"][0] if result.get("top_predictions") else {}
            chosen_entry = next(
                (p for p in result.get("top_predictions", []) if p.get("code") == result.get("country_code")),
                top1,
            )
            result["diagnostics"] = self._build_diagnostics(
                filename=filename,
                prep_diag=prep_diag,
                val_result=val_result,
                output_dim=int(probs.shape[0]),
                pred_idx=chosen_entry.get("index"),
                country_name=result.get("predicted_country") or chosen_entry.get("country"),
                confidence=result.get("confidence", 0.0),
                rejection_code=result.get("rejection_code"),
                elapsed_ms=elapsed_ms,
                debug=debug,
                decision_diag=decision_diag,
            )
            return result
        finally:
            rgb_img.close()
            del tensor

    @staticmethod
    def _build_diagnostics(
        filename: Optional[str],
        prep_diag: Dict[str, Any],
        val_result: Optional[Dict[str, Any]],
        output_dim: int,
        pred_idx: Optional[int],
        country_name: Optional[str],
        confidence: float,
        rejection_code: Optional[str],
        elapsed_ms: float,
        debug: bool,
        decision_diag: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base = {
            "original_dimensions": prep_diag["original_dimensions"],
            "processed_dimensions": prep_diag["processed_dimensions"],
            "model_input_shape": prep_diag["model_input_shape"],
            "inference_time_ms": elapsed_ms,
        }
        if not debug:
            return base

        full = {
            **base,
            "uploaded_filename": filename,
            "image_format": prep_diag["image_format"],
            "original_mode": prep_diag["original_mode"],
            "channel_order": prep_diag["channel_order"],
            "normalization": prep_diag["normalization"],
            "aspect_ratio_preserved": prep_diag["aspect_ratio_preserved"],
            "preprocessing_completed": prep_diag["preprocessing_completed"],
            "flag_validation_result": (
                {
                    "is_valid": val_result.get("is_valid"),
                    "status": val_result.get("status"),
                    "flag_probability": val_result.get("flag_probability"),
                    "rejection_code": val_result.get("rejection_code"),
                }
                if val_result
                else None
            ),
            "image_quality_result": val_result.get("quality") if val_result else None,
            "classifier_output_dimension": output_dim,
            "predicted_class_index": pred_idx,
            "mapped_country_name": country_name,
            "confidence": confidence,
            "rejection_condition": rejection_code,
            "rejection_code": rejection_code,
            "total_inference_time_ms": elapsed_ms,
        }
        if decision_diag:
            full.update(decision_diag)
        logger.info("GLOBALFLAG_DEBUG_DIAGNOSTICS: %s", full)
        return full
