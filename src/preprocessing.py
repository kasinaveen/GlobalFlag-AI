"""Image validation and MobileNetV2-compatible preprocessing pipeline."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

from src.config import (
    ALLOWED_EXTENSIONS,
    IMAGE_SIZE,
    MAX_UPLOAD_BYTES,
    MIN_IMAGE_DIMENSION,
)

# Reject truncated images instead of silently decoding partial pixels
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Neutral mid-gray maps to 0.0 under MobileNetV2 [-1, 1] scaling
PAD_COLOR_RGB: Tuple[int, int, int] = (128, 128, 128)

PIL_FORMAT_TO_EXT = {
    "PNG": "png",
    "JPEG": "jpg",
    "WEBP": "webp",
    "BMP": "bmp",
}


class ImageValidationError(ValueError):
    """Raised when an uploaded or dataset image fails validation."""


def validate_filename_extension(filename: Optional[str]) -> str:
    """Validate that a filename has an allowed image extension."""
    if not filename or "." not in filename:
        raise ImageValidationError("Missing or invalid image file extension.")
    ext = filename.rsplit(".", 1)[-1].lower().strip()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ImageValidationError(
            f"Unsupported image format '.{ext}'. Allowed formats: {allowed}."
        )
    return ext


def validate_and_load_image(
    source: Union[bytes, bytearray, io.BytesIO, str, Path],
    filename: Optional[str] = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Image.Image:
    """Validate image bytes or path in memory and return an RGB Pillow Image.

    Preserves EXIF orientation and composites alpha transparency onto a neutral
    mid-gray background without writing anything to disk.
    """
    if filename is not None:
        validate_filename_extension(filename)

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImageValidationError(f"Image file not found: {path.name}")
        size = path.stat().st_size
        if size == 0:
            raise ImageValidationError("Image file is empty.")
        if size > max_bytes:
            raise ImageValidationError(
                f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        raw_bytes = path.read_bytes()
    elif isinstance(source, io.BytesIO):
        raw_bytes = source.getvalue()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raise ImageValidationError("Unsupported image input type.")

    if not raw_bytes:
        raise ImageValidationError("Uploaded image file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"Uploaded image exceeds maximum size of {max_bytes // (1024 * 1024)} MB."
        )

    # Pass 1: verify file headers and stream integrity
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_verify:
            detected_format = (img_verify.format or "").upper()
            if detected_format not in PIL_FORMAT_TO_EXT:
                raise ImageValidationError(
                    f"Unsupported image content format '{detected_format or 'unknown'}'."
                )
            img_verify.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError("Corrupted or unreadable image file.") from exc

    # Pass 2: full pixel decode + EXIF transpose + RGB conversion
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            detected_fmt = (img.format or "").upper()
            orig_mode = img.mode
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are too small; "
                    f"minimum is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px."
                )
            rgb_image = _to_rgb(img)
            rgb_image.load()
            rgb_image.info["detected_format"] = detected_fmt
            rgb_image.info["original_mode"] = orig_mode
            return rgb_image
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError("Failed to decode image pixel data.") from exc


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert any Pillow image mode into 3-channel RGB safely."""
    if image.mode == "RGB":
        return image.copy()

    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*PAD_COLOR_RGB, 255))
        composited = Image.alpha_composite(background, rgba)
        rgb = composited.convert("RGB")
        rgba.close()
        background.close()
        composited.close()
        return rgb

    return image.convert("RGB")


def resize_with_aspect_ratio(
    image: Image.Image,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    pad_color: Tuple[int, int, int] = PAD_COLOR_RGB,
) -> Image.Image:
    """Resize image to fit within target_size while preserving aspect ratio via padding."""
    target_w, target_h = target_size
    src_w, src_h = image.size
    if src_w == target_w and src_h == target_h:
        return image

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resampling = getattr(Image, "Resampling", Image).BICUBIC
    resized = image.resize((new_w, new_h), resample=resampling)

    if new_w == target_w and new_h == target_h:
        return resized

    canvas = Image.new("RGB", (target_w, target_h), pad_color)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    resized.close()
    return canvas


def normalize_for_mobilenetv2(rgb_array: np.ndarray) -> np.ndarray:
    """Scale uint8 RGB image array [0, 255] to MobileNetV2 [-1.0, 1.0] float32."""
    arr = rgb_array.astype(np.float32, copy=False)
    arr = arr / 127.5
    arr -= 1.0
    return arr


def preprocess_with_diagnostics(
    source: Union[bytes, bytearray, io.BytesIO, str, Path],
    filename: Optional[str] = None,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[Image.Image, np.ndarray, Dict[str, Any]]:
    """Decode once in memory and return (rgb_image, tensor, preprocessing_diagnostics)."""
    rgb_img = validate_and_load_image(source, filename=filename, max_bytes=max_bytes)
    orig_w, orig_h = rgb_img.size
    resized_img = resize_with_aspect_ratio(rgb_img, target_size=target_size)
    try:
        arr = np.asarray(resized_img, dtype=np.float32)
        arr = arr / 127.5 - 1.0
        tensor = np.expand_dims(arr, axis=0)
        if tensor.shape != (1, target_size[0], target_size[1], 3):
            raise ImageValidationError(
                f"Invalid preprocessed tensor shape: {tensor.shape}."
            )
        if not np.isfinite(tensor).all():
            raise ImageValidationError(
                "Preprocessed image tensor contains NaN or infinite values."
            )
        diag: Dict[str, Any] = {
            "original_dimensions": [int(orig_w), int(orig_h)],
            "processed_dimensions": [int(target_size[0]), int(target_size[1])],
            "model_input_shape": list(tensor.shape),
            "image_format": rgb_img.info.get("detected_format") or "UNKNOWN",
            "original_mode": rgb_img.info.get("original_mode") or "RGB",
            "channel_order": "RGB",
            "normalization": "mobilenet_v2_scale_minus1_to_1",
            "aspect_ratio_preserved": True,
            "preprocessing_completed": True,
        }
        return rgb_img, tensor, diag
    finally:
        if resized_img is not rgb_img:
            resized_img.close()


def preprocess_for_validation_and_inference(
    source: Union[bytes, bytearray, io.BytesIO, str, Path],
    filename: Optional[str] = None,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Tuple[Image.Image, np.ndarray]:
    """Decode once in memory and return (rgb_image, preprocessed_tensor).

    Caller is responsible for closing rgb_image after quality validation.
    """
    rgb_img, tensor, _ = preprocess_with_diagnostics(
        source,
        filename=filename,
        target_size=target_size,
        max_bytes=max_bytes,
    )
    return rgb_img, tensor


def preprocess_image_for_inference(
    source: Union[bytes, bytearray, io.BytesIO, str, Path],
    filename: Optional[str] = None,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> np.ndarray:
    """Validate, resize (once), normalize (once), and return batch tensor (1, H, W, 3)."""
    rgb_img, tensor = preprocess_for_validation_and_inference(
        source,
        filename=filename,
        target_size=target_size,
        max_bytes=max_bytes,
    )
    rgb_img.close()
    return tensor
