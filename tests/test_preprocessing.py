"""Unit tests for image validation and MobileNetV2 preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import IMAGE_SIZE
from src.preprocessing import (
    ImageValidationError,
    PAD_COLOR_RGB,
    preprocess_image_for_inference,
    resize_with_aspect_ratio,
    validate_and_load_image,
    validate_filename_extension,
)


def _image_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_valid_rgb_preprocessing_shape_and_range():
    img = Image.new("RGB", (300, 150), (255, 0, 0))
    raw = _image_bytes(img, "PNG")
    tensor = preprocess_image_for_inference(raw, filename="flag.png")

    assert tensor.shape == (1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= -1.0001
    assert float(tensor.max()) <= 1.0001
    # Top padding strip should map neutral gray (128) -> ~0.0039
    assert abs(float(tensor[0, 0, 112, 0])) < 0.02
    # Center red pixel (255, 0, 0) -> (1.0, -1.0, -1.0)
    assert np.allclose(tensor[0, 112, 112], [1.0, -1.0, -1.0], atol=0.05)


def test_rgba_alpha_compositing_and_aspect_ratio():
    rgba = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    for x in range(100, 200):
        for y in range(100):
            rgba.putpixel((x, y), (0, 51, 160, 255))

    loaded = validate_and_load_image(_image_bytes(rgba, "PNG"), filename="test.png")
    assert loaded.mode == "RGB"
    # Transparent left side composited onto neutral gray
    assert loaded.getpixel((10, 10)) == PAD_COLOR_RGB

    resized = resize_with_aspect_ratio(loaded, target_size=(224, 224))
    assert resized.size == (224, 224)
    # 200x100 scaled to 224x112 leaves 56px pad top and bottom
    assert resized.getpixel((112, 10)) == PAD_COLOR_RGB


def test_reject_unsupported_extension():
    with pytest.raises(ImageValidationError):
        validate_filename_extension("flag.svg")
    with pytest.raises(ImageValidationError):
        validate_filename_extension("no_extension")


def test_reject_corrupted_and_empty_bytes():
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"", filename="empty.png")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"not_an_image_payload", filename="broken.jpg")


def test_reject_mismatched_content_format():
    # Valid PNG bytes disguised with .txt or unsupported TIFF bytes
    img = Image.new("RGB", (64, 64), (10, 20, 30))
    tiff_bytes = _image_bytes(img, "TIFF")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(tiff_bytes)


def test_reject_too_small_image():
    tiny = Image.new("RGB", (8, 8), (255, 255, 255))
    with pytest.raises(ImageValidationError):
        validate_and_load_image(_image_bytes(tiny, "PNG"), filename="tiny.png")


def test_reject_oversized_upload():
    img = Image.new("RGB", (100, 100), (20, 40, 60))
    raw = _image_bytes(img, "PNG")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(raw, filename="big.png", max_bytes=len(raw) - 1)


def test_quality_checks_detect_blank_noise_tiny_blurry_and_partial():
    from PIL import ImageDraw, ImageFilter
    from src.flag_validator import FlagValidator, assess_image_quality

    # Blank solid image -> NON_FLAG_IMAGE
    blank = Image.new("RGB", (200, 120), (240, 240, 240))
    q_blank = assess_image_quality(blank)
    assert q_blank["is_blank"] is True

    # Pure random noise -> NON_FLAG_IMAGE
    rng = np.random.default_rng(7)
    noise = Image.fromarray(rng.integers(0, 256, (200, 200, 3), dtype=np.uint8))
    q_noise = assess_image_quality(noise)
    assert q_noise["is_random_noise"] is True

    # Tiny flag-like image (30x20) -> LOW_RESOLUTION
    tiny_flag = Image.new("RGB", (30, 20), (255, 255, 255))
    for x in range(15):
        for y in range(20):
            tiny_flag.putpixel((x, y), (0, 85, 164))
    q_tiny = assess_image_quality(tiny_flag)
    assert q_tiny["is_too_small"] is True

    # Sharp tricolor flag-like image -> passes quality
    sharp_flag = Image.new("RGB", (240, 160), (255, 255, 255))
    for x in range(80):
        for y in range(160):
            sharp_flag.putpixel((x, y), (0, 85, 164))
    for x in range(160, 240):
        for y in range(160):
            sharp_flag.putpixel((x, y), (239, 65, 53))
    q_sharp = assess_image_quality(sharp_flag)
    assert not q_sharp["is_blank"] and not q_sharp["is_random_noise"]
    assert not q_sharp["is_too_small"] and not q_sharp["is_too_blurry"] and not q_sharp["is_partial_void"]

    # Heavily blurred version -> BLURRY_IMAGE
    blurry_flag = sharp_flag.filter(ImageFilter.GaussianBlur(radius=14))
    q_blur = assess_image_quality(blurry_flag)
    assert q_blur["is_too_blurry"] is True

    # Heavily occluded partial flag (75% covered) -> PARTIAL_FLAG
    partial = sharp_flag.copy()
    ImageDraw.Draw(partial).rectangle([0, 0, 180, 160], fill=(10, 10, 10))
    q_partial = assess_image_quality(partial)
    assert q_partial["is_partial_void"] is True

    val = FlagValidator(detector_path=Path("nonexistent_detector.keras"))
    dummy_t = np.zeros((1, 224, 224, 3), dtype=np.float32)
    assert val.validate(blank, dummy_t)["rejection_code"] == "NON_FLAG_IMAGE"
    assert val.validate(noise, dummy_t)["rejection_code"] == "NON_FLAG_IMAGE"
    assert val.validate(tiny_flag, dummy_t)["rejection_code"] == "LOW_RESOLUTION"
    assert val.validate(partial, dummy_t)["rejection_code"] == "PARTIAL_FLAG"
    assert val.validate(blurry_flag, dummy_t)["rejection_code"] == "BLURRY_IMAGE"
    assert val.validate(sharp_flag, dummy_t)["is_valid"] is True
