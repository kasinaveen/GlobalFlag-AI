"""Flag presence and image clarity validation pipeline for GlobalFlag AI.

Distinguishes valid national flag images from:
- NON_FLAG_IMAGE: unrelated images, blank images, pure noise, or smooth gradients
- LOW_RESOLUTION: images whose dimensions are too small for symbol recognition
- BLURRY_IMAGE: images lacking sufficient edge sharpness
- PARTIAL_FLAG: flags with large occluded/missing regions
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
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

from src.config import FLAG_DETECTOR_PATH, IMAGE_SIZE, MIN_FLAG_CLARITY_DIMENSION

REJECTION_CATALOG: Dict[str, Dict[str, str]] = {
    "NON_FLAG_IMAGE": {
        "user_message": "This image does not appear to contain a recognizable national flag.",
        "technical_reason": "No sufficiently reliable flag pattern was detected.",
    },
    "BLURRY_IMAGE": {
        "user_message": "The image is too blurry to identify the flag.",
        "technical_reason": "Important visual details are not sufficiently clear.",
    },
    "LOW_RESOLUTION": {
        "user_message": "The image resolution is too low.",
        "technical_reason": "The image does not contain enough detail to distinguish the flag accurately.",
    },
    "PARTIAL_FLAG": {
        "user_message": "The flag is only partially visible.",
        "technical_reason": "Important sections of the flag may be missing.",
    },
}

MSG_NOT_A_FLAG = REJECTION_CATALOG["NON_FLAG_IMAGE"]["user_message"]
MSG_TOO_UNCLEAR = REJECTION_CATALOG["BLURRY_IMAGE"]["user_message"]


def assess_image_quality(
    rgb_image: Image.Image,
    min_clarity_dim: int = MIN_FLAG_CLARITY_DIMENSION,
    blur_sobel_threshold: float = 80.0,
) -> Dict[str, Any]:
    """Assess image quality, resolution, blankness, noise, occlusion, and edge sharpness.

    Operates on the actual uploaded image (proportionally scaled to max 256px without
    letterbox padding) so padding borders never artificially inflate sharpness scores.
    """
    orig_w, orig_h = rgb_image.size
    arr = np.asarray(rgb_image, dtype=np.uint8)

    max_side = max(orig_w, orig_h)
    if max_side > 256:
        scale = 256.0 / max_side
        work_w = max(16, int(round(orig_w * scale)))
        work_h = max(16, int(round(orig_h * scale)))
        work_arr = cv2.resize(arr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_arr = arr

    std_rgb = float(np.std(work_arr))
    gray = cv2.cvtColor(work_arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    std_gray = float(np.std(gray))

    # Spatial lag-1 autocorrelation detects pure random noise (~0) vs structured images (>0.45)
    if gray.shape[0] > 2 and gray.shape[1] > 2 and std_gray > 1e-3:
        gx0 = gray[:, :-1].ravel()
        gx1 = gray[:, 1:].ravel()
        gy0 = gray[:-1, :].ravel()
        gy1 = gray[1:, :].ravel()
        corr_x = float(np.corrcoef(gx0, gx1)[0, 1]) if np.std(gx0) > 1e-3 and np.std(gx1) > 1e-3 else 1.0
        corr_y = float(np.corrcoef(gy0, gy1)[0, 1]) if np.std(gy0) > 1e-3 and np.std(gy1) > 1e-3 else 1.0
        if np.isnan(corr_x):
            corr_x = 1.0
        if np.isnan(corr_y):
            corr_y = 1.0
        lag1_autocorr = 0.5 * (corr_x + corr_y)
    else:
        lag1_autocorr = 0.0

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)
    p995_sobel = float(np.percentile(grad_mag, 99.5))
    mean_grad = float(np.mean(grad_mag))

    # Color edge sharpness across RGB channels (catches isoluminant color borders)
    rgb_f = work_arr.astype(np.float32)
    max_channel_p995 = p995_sobel
    for ch in range(3):
        sx = cv2.Sobel(rgb_f[:, :, ch], cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(rgb_f[:, :, ch], cv2.CV_32F, 0, 1, ksize=3)
        g_ch = np.sqrt(sx * sx + sy * sy)
        max_channel_p995 = max(max_channel_p995, float(np.percentile(g_ch, 99.5)))

    near_black_void_fraction = float(np.mean(np.all(work_arr < 28, axis=2)))

    is_blank = std_rgb < 6.0
    is_random_noise = (not is_blank) and (lag1_autocorr < 0.28)
    is_smooth_gradient = (not is_blank) and (not is_random_noise) and (max_channel_p995 < 16.0) and (mean_grad < 4.5)
    is_too_small = min(orig_w, orig_h) < min_clarity_dim or max(orig_w, orig_h) < 64
    is_too_blurry = (not is_blank) and (not is_random_noise) and (max_channel_p995 < blur_sobel_threshold)
    is_partial_void = (not is_blank) and (near_black_void_fraction >= 0.62)

    return {
        "orig_width": orig_w,
        "orig_height": orig_h,
        "std_rgb": round(std_rgb, 3),
        "lag1_autocorr": round(lag1_autocorr, 4),
        "edge_sharpness_p995": round(max_channel_p995, 2),
        "mean_gradient": round(mean_grad, 2),
        "near_black_void_fraction": round(near_black_void_fraction, 3),
        "is_blank": is_blank,
        "is_random_noise": is_random_noise,
        "is_smooth_gradient": is_smooth_gradient,
        "is_too_small": is_too_small,
        "is_too_blurry": is_too_blurry,
        "is_partial_void": is_partial_void,
    }


def _rejection(
    code: str,
    status: str,
    flag_prob: Optional[float],
    quality: Dict[str, Any],
) -> Dict[str, Any]:
    meta = REJECTION_CATALOG[code]
    return {
        "is_valid": False,
        "status": status,
        "rejection_code": code,
        "message": meta["user_message"],
        "user_message": meta["user_message"],
        "technical_reason": meta["technical_reason"],
        "flag_probability": round(flag_prob, 4) if flag_prob is not None else None,
        "quality": quality,
    }


class FlagValidator:
    """Lightweight pre-identification validator combining quality checks and a trained Flag-vs-Non-Flag detector."""

    def __init__(
        self,
        detector_path: Path = FLAG_DETECTOR_PATH,
        flag_threshold: float = 0.28,
        unclear_flag_threshold: float = 0.45,
        blur_sobel_threshold: float = 80.0,
        min_clarity_dim: int = MIN_FLAG_CLARITY_DIMENSION,
    ) -> None:
        self.detector_path = Path(detector_path)
        self.flag_threshold = float(flag_threshold)
        self.unclear_flag_threshold = float(unclear_flag_threshold)
        self.blur_sobel_threshold = float(blur_sobel_threshold)
        self.min_clarity_dim = int(min_clarity_dim)
        self.model: Optional[tf.keras.Model] = None
        self._infer_fn = None
        self._infer_lock = threading.Lock()
        self._loaded_pid: Optional[int] = None

        if self.detector_path.is_file():
            self._load_detector()

    def _load_detector(self) -> None:
        self.model = tf.keras.models.load_model(self.detector_path, compile=False)

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=tf.float32)
            ]
        )
        def _infer(x: tf.Tensor) -> tf.Tensor:
            return self.model(x, training=False)

        self._infer_fn = _infer
        dummy = np.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
        _ = self._infer_fn(dummy)
        self._loaded_pid = os.getpid()

    @property
    def is_detector_loaded(self) -> bool:
        return self._infer_fn is not None

    def predict_flag_probability(self, tensor: np.ndarray) -> Optional[float]:
        """Return probability [0, 1] that the preprocessed (1, 224, 224, 3) image contains a flag."""
        if not self.detector_path.is_file():
            return None
        with self._infer_lock:
            if self._infer_fn is None or self._loaded_pid != os.getpid():
                self._load_detector()
            if self._infer_fn is None:
                return None
            out = self._infer_fn(tensor).numpy()
            return float(np.ravel(out)[0])

    def validate(
        self,
        rgb_image: Image.Image,
        preprocessed_tensor: np.ndarray,
    ) -> Dict[str, Any]:
        """Run structural, non-flag, partial-flag, and clarity checks before country identification."""
        quality = assess_image_quality(
            rgb_image,
            min_clarity_dim=self.min_clarity_dim,
            blur_sobel_threshold=self.blur_sobel_threshold,
        )

        # 1. Blank, pure noise, or smooth gradient -> NON_FLAG_IMAGE
        if quality["is_blank"] or quality["is_random_noise"] or quality["is_smooth_gradient"]:
            return _rejection("NON_FLAG_IMAGE", "non_flag", 0.0, quality)

        # 2. Resolution too low for symbol discrimination -> LOW_RESOLUTION
        if quality["is_too_small"]:
            return _rejection("LOW_RESOLUTION", "unclear", None, quality)

        # 3. Heavy occlusion / missing region -> PARTIAL_FLAG
        if quality["is_partial_void"]:
            return _rejection("PARTIAL_FLAG", "unclear", None, quality)

        # 4. Run trained Flag-vs-Non-Flag detector
        flag_prob = self.predict_flag_probability(preprocessed_tensor)

        # 5. Blurry flag (whose detector probability drops due to blur) -> BLURRY_IMAGE
        if quality["is_too_blurry"] and (flag_prob is None or flag_prob >= 0.08):
            return _rejection("BLURRY_IMAGE", "unclear", flag_prob, quality)

        # 6. Non-flag scene -> NON_FLAG_IMAGE
        if flag_prob is not None and flag_prob < self.flag_threshold:
            return _rejection("NON_FLAG_IMAGE", "non_flag", flag_prob, quality)

        # 7. Borderline flag score + low sharpness -> BLURRY_IMAGE
        if (
            flag_prob is not None
            and flag_prob < self.unclear_flag_threshold
            and quality["edge_sharpness_p995"] < (self.blur_sobel_threshold * 1.5)
        ):
            return _rejection("BLURRY_IMAGE", "unclear", flag_prob, quality)

        return {
            "is_valid": True,
            "status": "valid",
            "rejection_code": None,
            "message": None,
            "user_message": None,
            "technical_reason": None,
            "flag_probability": round(flag_prob, 4) if flag_prob is not None else None,
            "quality": quality,
        }
