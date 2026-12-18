"""Flask web application for GlobalFlag AI."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from src.config import (
    ALLOWED_EXTENSIONS,
    CLASS_NAMES_PATH,
    DB_PATH,
    MAX_UPLOAD_BYTES,
    METADATA_PATH,
    MODEL_PATH,
)
from src.database import PredictionHistoryDB
from src.prediction import FlagPredictor, ModelNotReadyError
from src.preprocessing import ImageValidationError

logger = logging.getLogger("globalflag_ai")

DEVICE_COOKIE_NAME = "gf_device_token"
DEVICE_HEADER_NAME = "X-Device-Token"
_DEVICE_ID_RE = re.compile(r"^dev_[A-Za-z0-9_-]{16,48}$")


class _InvalidDeviceTokenError(ValueError):
    """Raised when an explicitly provided device token header is forged or malformed."""


def create_signed_device_token(
    secret: str, device_id: Optional[str] = None
) -> Tuple[str, str]:
    """Mint a cryptographically signed random device identifier."""
    clean_id = device_id or f"dev_{secrets.token_urlsafe(18)}"
    sig = hmac.new(
        secret.encode("utf-8"), clean_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()[:32]
    return clean_id, f"{clean_id}.{sig}"


def verify_signed_device_token(token: Optional[str], secret: str) -> Optional[str]:
    """Verify HMAC signature on a device token and return device_id if valid."""
    if not token or not isinstance(token, str):
        return None
    device_id, sep, sig = token.strip().partition(".")
    if sep != "." or not _DEVICE_ID_RE.match(device_id) or not sig:
        return None
    expected_sig = hmac.new(
        secret.encode("utf-8"), device_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()[:32]
    if not hmac.compare_digest(sig, expected_sig):
        return None
    return device_id


def _resolve_device_scope(db: PredictionHistoryDB) -> Tuple[str, str]:
    """Resolve verified per-device scope from signed header/cookie, minting if absent."""
    cached = getattr(g, "_resolved_device", None)
    if cached is not None:
        return cached

    secret = db.get_or_create_device_secret()
    header_token = request.headers.get(DEVICE_HEADER_NAME)
    if header_token is not None and header_token.strip():
        verified_id = verify_signed_device_token(header_token, secret)
        if verified_id is None:
            raise _InvalidDeviceTokenError("Invalid or tampered device token.")
        clean_token = header_token.strip()
        if request.cookies.get(DEVICE_COOKIE_NAME) != clean_token:
            g._set_device_token = clean_token
        g._resolved_device = (verified_id, clean_token)
        return g._resolved_device

    cookie_token = request.cookies.get(DEVICE_COOKIE_NAME)
    verified_cookie_id = verify_signed_device_token(cookie_token, secret)
    if verified_cookie_id is not None and cookie_token:
        clean_token = cookie_token.strip()
        g._resolved_device = (verified_cookie_id, clean_token)
        return g._resolved_device

    device_id, new_token = create_signed_device_token(secret)
    g._set_device_token = new_token
    g._resolved_device = (device_id, new_token)
    return g._resolved_device


def _get_current_user_id(db: Optional[PredictionHistoryDB] = None) -> Optional[str]:
    """Return cryptographically verified device identifier for scoped history."""
    if db is None:
        return None
    device_id, _ = _resolve_device_scope(db)
    return device_id


def create_app(
    predictor: Optional[FlagPredictor] = None,
    load_model_on_startup: bool = True,
    db_path: Optional[Path | str] = None,
    history_db: Optional[PredictionHistoryDB] = None,
) -> Flask:
    """Create and configure the GlobalFlag AI Flask application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    startup_error: Optional[str] = None
    if predictor is None and load_model_on_startup:
        try:
            predictor = FlagPredictor(
                model_path=MODEL_PATH,
                class_names_path=CLASS_NAMES_PATH,
                metadata_path=METADATA_PATH,
            )
        except ModelNotReadyError as exc:
            startup_error = "Prediction model is not currently available."
            logger.error("Model initialization failed: %s", exc)

    app.extensions["predictor"] = predictor
    app.extensions["startup_error"] = startup_error
    app.extensions["history_db"] = history_db or PredictionHistoryDB(
        db_path=db_path or DB_PATH
    )

    @app.errorhandler(_InvalidDeviceTokenError)
    def handle_invalid_device_token(err: _InvalidDeviceTokenError):
        return jsonify({"error": str(err)}), 403

    @app.after_request
    def attach_device_cookie(response):
        new_token = getattr(g, "_set_device_token", None)
        if new_token:
            response.set_cookie(
                DEVICE_COOKIE_NAME,
                new_token,
                max_age=365 * 24 * 3600,
                httponly=True,
                samesite="Lax",
                path="/",
            )
        return response

    @app.get("/device/session")
    def device_session():
        db: PredictionHistoryDB = app.extensions["history_db"]
        device_id, token = _resolve_device_scope(db)
        resp = jsonify({"device_id": device_id, "device_token": token})
        resp.headers["Cache-Control"] = "no-store"
        return resp, 200

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        return (
            jsonify(
                {
                    "error": f"Uploaded file exceeds the maximum allowed size of {max_mb} MB."
                }
            ),
            413,
        )

    @app.get("/")
    def index():
        db: PredictionHistoryDB = app.extensions["history_db"]
        _device_id, device_token = _resolve_device_scope(db)
        active_predictor: Optional[FlagPredictor] = app.extensions.get("predictor")
        num_classes = len(active_predictor.class_entries) if active_predictor else 0
        model_version = (
            active_predictor.metadata.get("model_version", "1.0.0")
            if active_predictor
            else "unavailable"
        )
        return render_template(
            "index.html",
            num_classes=num_classes,
            model_version=model_version,
            max_upload_mb=MAX_UPLOAD_BYTES // (1024 * 1024),
            allowed_extensions=sorted(ALLOWED_EXTENSIONS),
            model_ready=active_predictor is not None,
            device_token=device_token,
        )

    @app.get("/health")
    def health():
        active_predictor: Optional[FlagPredictor] = app.extensions.get("predictor")
        if active_predictor is None:
            return (
                jsonify(
                    {
                        "status": "degraded",
                        "model_loaded": False,
                        "error": app.extensions.get("startup_error")
                        or "Model not loaded.",
                    }
                ),
                503,
            )
        return (
            jsonify(
                {
                    "status": "ok",
                    "model_loaded": True,
                    "num_classes": len(active_predictor.class_entries),
                    "model_version": active_predictor.metadata.get(
                        "model_version", "1.0.0"
                    ),
                }
            ),
            200,
        )

    @app.post("/predict")
    def predict():
        active_predictor: Optional[FlagPredictor] = app.extensions.get("predictor")
        if active_predictor is None:
            return (
                jsonify(
                    {
                        "error": "Model service is unavailable. Please ensure the trained model is present."
                    }
                ),
                503,
            )

        db: PredictionHistoryDB = app.extensions["history_db"]
        user_id = _get_current_user_id(db)

        uploaded = request.files.get("file") or request.files.get("image")
        if uploaded is None or not uploaded.filename:
            return (
                jsonify({"error": "No image file was provided in the request."}),
                400,
            )

        debug_mode = (
            os.environ.get("GLOBALFLAG_DEBUG") == "1"
            or bool(app.config.get("DEBUG_DIAGNOSTICS"))
            or request.args.get("debug") == "1"
            or request.form.get("debug") == "1"
        )

        try:
            raw_bytes = uploaded.read()
            if not raw_bytes:
                return jsonify({"error": "Uploaded image file is empty."}), 400

            result: Dict[str, Any] = active_predictor.predict(
                raw_bytes,
                filename=uploaded.filename,
                max_bytes=MAX_UPLOAD_BYTES,
                debug=debug_mode,
            )
            del raw_bytes

            if (
                result.get("identified")
                and result.get("status") == "confident"
                and result.get("predicted_country")
            ):
                saved = db.add_prediction(
                    country_name=result["predicted_country"],
                    confidence=result["confidence_percent"],
                    image_filename=uploaded.filename,
                    user_id=user_id,
                )
                result["history_saved"] = True
                result["history_record"] = saved
            else:
                result["history_saved"] = False

            return jsonify(result), 200
        except ImageValidationError as exc:
            msg = str(exc)
            status_code = 415 if "Unsupported image" in msg else 400
            return jsonify({"error": msg}), status_code
        except Exception:
            logger.exception("Unhandled error during flag prediction.")
            return (
                jsonify(
                    {
                        "success": False,
                        "status": "error",
                        "identified": False,
                        "predicted_country": None,
                        "country_code": None,
                        "confidence": 0.0,
                        "rejection_code": "MODEL_OR_PROCESSING_ERROR",
                        "user_message": "An internal prediction error occurred. Please try again.",
                        "technical_reason": "An image-processing or model-inference operation failed.",
                        "error": "An internal prediction error occurred. Please try again.",
                    }
                ),
                500,
            )

    @app.get("/history")
    def get_history():
        db: PredictionHistoryDB = app.extensions["history_db"]
        user_id = _get_current_user_id(db)

        query = request.args.get("q")
        country = request.args.get("country")
        date_from = request.args.get("date_from")
        date_to = request.args.get("date_to")

        try:
            min_conf_raw = request.args.get("min_confidence")
            min_confidence = (
                float(min_conf_raw) if min_conf_raw not in (None, "") else None
            )
            max_conf_raw = request.args.get("max_confidence")
            max_confidence = (
                float(max_conf_raw) if max_conf_raw not in (None, "") else None
            )
            limit = int(request.args.get("limit", 100))
            offset = int(request.args.get("offset", 0))
        except ValueError:
            return jsonify({"error": "Invalid numeric filter parameter."}), 400

        try:
            listing = db.list_predictions(
                query=query,
                min_confidence=min_confidence,
                max_confidence=max_confidence,
                country=country,
                date_from=date_from,
                date_to=date_to,
                limit=limit,
                offset=offset,
                user_id=user_id,
            )
            summary = db.get_summary(top_n=5, user_id=user_id)
            return jsonify({**listing, "summary": summary}), 200
        except Exception:
            logger.exception("Unhandled error while fetching prediction history.")
            return (
                jsonify({"error": "Failed to retrieve prediction history."}),
                500,
            )

    @app.delete("/history/<int:record_id>")
    def delete_history_item(record_id: int):
        db: PredictionHistoryDB = app.extensions["history_db"]
        user_id = _get_current_user_id(db)
        try:
            deleted = db.delete_prediction(record_id, user_id=user_id)
            if not deleted:
                return (
                    jsonify({"error": "Prediction history record not found."}),
                    404,
                )
            return jsonify({"deleted": True, "id": record_id}), 200
        except Exception:
            logger.exception("Unhandled error while deleting history record.")
            return (
                jsonify({"error": "Failed to delete prediction history record."}),
                500,
            )

    @app.delete("/history")
    def clear_history():
        db: PredictionHistoryDB = app.extensions["history_db"]
        user_id = _get_current_user_id(db)
        try:
            deleted_count = db.clear_history(user_id=user_id)
            return jsonify({"cleared": True, "deleted_count": deleted_count}), 200
        except Exception:
            logger.exception("Unhandled error while clearing prediction history.")
            return (
                jsonify({"error": "Failed to clear prediction history."}),
                500,
            )

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    flask_app = create_app()
    flask_app.run(host="127.0.0.1", port=5000, debug=False)
