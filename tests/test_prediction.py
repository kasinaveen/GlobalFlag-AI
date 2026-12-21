"""Tests for FlagPredictor, uncertainty logic, model loading, and Flask API."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from PIL import Image

from app import create_app
from src.config import CLASS_NAMES_PATH, METADATA_PATH, MODEL_PATH
from src.database import PredictionHistoryDB
from src.prediction import (
    FlagPredictor,
    ModelNotReadyError,
    _detect_neutral_border_box,
)


def _png_bytes(color=(0, 85, 164), size=(120, 80)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _StubPredictor(FlagPredictor):
    """Lightweight deterministic predictor stub for unit-testing Flask & interpretation."""

    def __init__(self, probs: np.ndarray):
        self.model_path = Path("stub.keras")
        self.class_names_path = Path("stub_classes.json")
        self.metadata_path = Path("stub_meta.json")
        self.backend = "stub"
        self.enable_flag_validation = False
        self.validator = None
        self.target_size = (224, 224)
        self.unidentifiable_threshold = 0.35
        self.uncertain_threshold = 0.60
        self.margin_threshold = 0.15
        self.max_entropy_threshold = 0.72
        self.similar_pair_margin_threshold = 0.20
        self.dominance_min_confidence = 0.34
        self.dominance_min_ratio = 2.5
        self.dominance_min_margin = 0.18
        self.metadata = {"model_version": "2.0.0-test"}
        self.class_entries = [
            {"index": 0, "folder": "fr_france", "code": "fr", "name": "France"},
            {"index": 1, "folder": "td_chad", "code": "td", "name": "Chad"},
            {"index": 2, "folder": "ro_romania", "code": "ro", "name": "Romania"},
            {"index": 3, "folder": "jp_japan", "code": "jp", "name": "Japan"},
        ]
        self._stub_probs = probs.astype(np.float32)

    def predict_from_tensor(self, tensor: np.ndarray) -> np.ndarray:
        assert tensor.shape == (1, 224, 224, 3)
        return self._stub_probs


def test_confident_prediction_output_and_top3():
    predictor = _StubPredictor(np.array([0.92, 0.04, 0.03, 0.01]))
    res = predictor.predict(_png_bytes(), filename="france.png")

    assert res["status"] == "confident"
    assert res["identified"] is True
    assert res["predicted_country"] == "France"
    assert res["country_code"] == "fr"
    assert res["confidence_percent"] == pytest.approx(92.0, abs=0.01)
    assert res["uncertainty_warning"] is None
    assert len(res["top_predictions"]) == 3
    assert res["top_predictions"][0]["country"] == "France"


def test_similar_flag_uncertainty_warning():
    predictor = _StubPredictor(np.array([0.04, 0.52, 0.42, 0.02]))
    res = predictor.predict(_png_bytes(), filename="chad_or_romania.png")

    assert res["success"] is False
    assert res["status"] == "uncertain"
    assert res["identified"] is False
    assert res["predicted_country"] is None
    assert res["country_code"] is None
    assert res["rejection_code"] == "SIMILAR_FLAG_AMBIGUITY"
    assert res["user_message"] == "The flag resembles multiple national flags."
    assert res["similar_flag_caution"] is True
    assert res["uncertainty_warning"] is not None
    assert "Chad" in res["uncertainty_warning"] and "Romania" in res["uncertainty_warning"]
    assert res["top_predictions"][0]["country"] == "Chad"


def test_unidentifiable_prediction_message():
    predictor = _StubPredictor(np.array([0.20, 0.28, 0.26, 0.26]))
    res = predictor.predict(_png_bytes(), filename="noise.png")

    assert res["success"] is False
    assert res["status"] == "unidentifiable"
    assert res["identified"] is False
    assert res["predicted_country"] is None
    assert res["rejection_code"] == "LOW_CLASSIFICATION_CONFIDENCE"
    assert res["user_message"] == "The flag was detected, but the country could not be identified reliably."


def test_dominant_prediction_above_034_with_25x_ratio_is_accepted():
    predictor = _StubPredictor(np.array([0.42, 0.10, 0.08, 0.40]))
    # 0.42 vs 0.40 -> rejected
    r_close = predictor.predict(_png_bytes(), filename="close.png")
    assert r_close["identified"] is False

    # Realistic 195-class distribution: top1=0.42 (<0.48), top2=0.12 (3.5x ratio, 0.30 margin) -> accepted
    predictor.class_entries = predictor.class_entries + [
        {"index": i, "folder": f"c{i}_country{i}", "code": f"c{i}", "name": f"Country {i}"}
        for i in range(4, 195)
    ]
    probs = np.array([0.42, 0.12] + [0.46 / 193.0] * 193, dtype=np.float32)
    predictor._stub_probs = probs
    r_dom = predictor.predict(_png_bytes(), filename="dominant.png")
    assert r_dom["success"] is True
    assert r_dom["identified"] is True
    assert r_dom["predicted_country"] == "France"


def test_debug_mode_returns_full_diagnostics_and_handles_internal_error(tmp_path: Path):
    predictor = _StubPredictor(np.array([0.91, 0.05, 0.02, 0.02]))
    app = create_app(
        predictor=predictor,
        load_model_on_startup=False,
        db_path=tmp_path / "test_debug.db",
    )
    client = app.test_client()

    r_dbg = client.post(
        "/predict?debug=1",
        data={"file": (io.BytesIO(_png_bytes()), "france_dbg.png")},
        content_type="multipart/form-data",
    )
    assert r_dbg.status_code == 200
    d_dbg = r_dbg.get_json()
    assert d_dbg["diagnostics"]["uploaded_filename"] == "france_dbg.png"
    assert d_dbg["diagnostics"]["original_dimensions"] == [120, 80]
    assert d_dbg["diagnostics"]["processed_dimensions"] == [224, 224]
    assert d_dbg["diagnostics"]["preprocessing_completed"] is True
    assert d_dbg["diagnostics"]["mapped_country_name"] == "France"

    # Simulate internal model/processing error -> structured MODEL_OR_PROCESSING_ERROR
    def _boom(_t):
        raise RuntimeError("Simulated inference crash")

    predictor.predict_from_tensor = _boom  # type: ignore[method-assign]
    r_err = client.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes()), "boom.png")},
        content_type="multipart/form-data",
    )
    assert r_err.status_code == 500
    err_json = r_err.get_json()
    assert err_json["success"] is False
    assert err_json["rejection_code"] == "MODEL_OR_PROCESSING_ERROR"


def test_uncertain_prediction_not_saved_to_history(tmp_path: Path):
    predictor = _StubPredictor(np.array([0.04, 0.52, 0.42, 0.02]))
    app = create_app(
        predictor=predictor,
        load_model_on_startup=False,
        db_path=tmp_path / "test_uncertain_history.db",
    )
    client = app.test_client()
    r = client.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes()), "ambiguous.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    data = r.get_json()
    assert data["identified"] is False
    assert data["history_saved"] is False
    assert client.get("/history").get_json()["total_count"] == 0


def test_metadata_class_mapping_mismatch_raises(tmp_path: Path):
    import json

    class_file = tmp_path / "class_names.json"
    class_file.write_text(
        json.dumps([{"index": 0, "folder": "fr_france", "code": "fr", "name": "France"}]),
        encoding="utf-8",
    )
    meta_file = tmp_path / "model_metadata.json"
    meta_file.write_text(
        json.dumps({"num_classes": 195, "class_mapping_sha256": "deadbeef"}),
        encoding="utf-8",
    )
    with pytest.raises(ModelNotReadyError):
        FlagPredictor(
            model_path=tmp_path / "unused.keras",
            class_names_path=class_file,
            metadata_path=meta_file,
        )


def test_missing_model_raises_model_not_ready(tmp_path: Path):
    with pytest.raises(ModelNotReadyError):
        FlagPredictor(
            model_path=tmp_path / "missing.keras",
            class_names_path=tmp_path / "missing.json",
            metadata_path=tmp_path / "missing_meta.json",
        )


def test_flask_endpoints_and_error_handling(tmp_path: Path):
    predictor = _StubPredictor(np.array([0.91, 0.05, 0.02, 0.02]))
    app = create_app(
        predictor=predictor,
        load_model_on_startup=False,
        db_path=tmp_path / "test_globalflag.db",
    )
    client = app.test_client()

    # GET /
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"GlobalFlag AI" in r_home.data
    assert b"liquid-tabs" in r_home.data
    assert b"mercury-toggle" in r_home.data
    assert b"whatsapp-send-btn" in r_home.data
    assert b"stage-scanning" in r_home.data
    assert b"copy-country-btn" in r_home.data
    assert b"unidentifiable-message" in r_home.data
    assert b"top3-list" not in r_home.data

    # Static flag asset
    r_flag = client.get("/static/flags/fr.png")
    assert r_flag.status_code == 200
    assert len(r_flag.data) > 100

    # GET /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["model_loaded"] is True

    # POST /predict valid image
    r_ok = client.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes()), "flag.png")},
        content_type="multipart/form-data",
    )
    assert r_ok.status_code == 200
    payload: Dict[str, Any] = r_ok.get_json()
    assert payload["predicted_country"] == "France"
    assert payload["history_saved"] is True
    assert payload["history_record"]["country_name"] == "France"
    assert len(payload["top_predictions"]) == 3

    # History endpoints: list, filter, delete one, clear all
    r_hist = client.get("/history?q=France")
    assert r_hist.status_code == 200
    hist_data = r_hist.get_json()
    assert hist_data["total_count"] == 1
    assert hist_data["summary"]["total_predictions"] == 1
    assert hist_data["summary"]["top_countries"][0]["country_name"] == "France"
    rec_id = hist_data["records"][0]["id"]

    r_del = client.delete(f"/history/{rec_id}")
    assert r_del.status_code == 200
    assert r_del.get_json()["deleted"] is True

    r_del_missing = client.delete(f"/history/{rec_id}")
    assert r_del_missing.status_code == 404

    # Add two more predictions, then clear history
    client.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes()), "fr1.png")},
        content_type="multipart/form-data",
    )
    client.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes()), "fr2.png")},
        content_type="multipart/form-data",
    )
    r_clear = client.delete("/history")
    assert r_clear.status_code == 200
    assert r_clear.get_json()["deleted_count"] == 2

    # POST /predict missing file -> 400
    r_missing = client.post("/predict", data={}, content_type="multipart/form-data")
    assert r_missing.status_code == 400
    assert "error" in r_missing.get_json()

    # POST /predict unsupported extension -> 415
    r_ext = client.post(
        "/predict",
        data={"file": (io.BytesIO(b"<svg></svg>"), "flag.svg")},
        content_type="multipart/form-data",
    )
    assert r_ext.status_code == 415
    assert "error" in r_ext.get_json()

    # POST /predict corrupted image -> 400
    r_corrupt = client.post(
        "/predict",
        data={"file": (io.BytesIO(b"corrupted-bytes"), "broken.png")},
        content_type="multipart/form-data",
    )
    assert r_corrupt.status_code == 400
    assert "error" in r_corrupt.get_json()

    # POST /predict oversized payload -> 413
    oversized = b"\x89PNG\r\n\x1a\n" + (b"0" * (9 * 1024 * 1024))
    r_big = client.post(
        "/predict",
        data={"file": (io.BytesIO(oversized), "huge.png")},
        content_type="multipart/form-data",
    )
    assert r_big.status_code == 413
    assert "error" in r_big.get_json()


@pytest.mark.skipif(
    not (MODEL_PATH.is_file() and CLASS_NAMES_PATH.is_file()),
    reason="Trained model artifacts not yet generated.",
)
def test_trained_model_loads_and_predicts_via_flask(tmp_path: Path):
    app = create_app(
        load_model_on_startup=True,
        db_path=tmp_path / "test_trained_globalflag.db",
    )
    client = app.test_client()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_data = r_health.get_json()
    assert health_data["model_loaded"] is True
    assert health_data["num_classes"] >= 1

    r_pred = client.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes((255, 255, 255), (160, 100))), "sample.png")},
        content_type="multipart/form-data",
    )
    assert r_pred.status_code == 200
    data = r_pred.get_json()
    assert "status" in data
    assert "top_predictions" in data
    assert len(data["top_predictions"]) <= 3


def test_non_similar_low_confidence_not_mislabeled_similar_flag():
    predictor = _StubPredictor(np.array([0.33, 0.26, 0.21, 0.20]))
    # France vs Chad is NOT a similar-flag pair and is not concentrated enough -> LOW_CLASSIFICATION_CONFIDENCE
    res = predictor.predict(_png_bytes(), filename="fr_low.png", debug=True)
    assert res["success"] is False
    assert res["rejection_code"] == "LOW_CLASSIFICATION_CONFIDENCE"
    diag = res["diagnostics"]
    assert diag["top1_country"] == "France"
    assert diag["top2_country"] == "Chad"
    assert diag["is_similar_flag_pair"] is False
    assert "below_acceptance_thresholds" in diag["exact_rejection_condition"]


def test_similar_pair_above_calibrated_margin_012_is_accepted():
    predictor = _StubPredictor(np.array([0.03, 0.56, 0.39, 0.02]))
    predictor.uncertain_threshold = 0.46
    predictor.margin_threshold = 0.11
    predictor.similar_pair_margin_threshold = 0.12
    res = predictor.predict(_png_bytes(), filename="td_vs_ro_clear.png")
    assert res["success"] is True
    assert res["identified"] is True
    assert res["predicted_country"] == "Chad"
    assert res["rejection_code"] is None


def test_visual_disambiguator_resolves_clean_monaco_vs_indonesia():
    # Synthetic 4:5 (160x200 -> wait 4:5 flag is width:height 5:4 = 1.25; e.g. 200x160) red-top/white-bottom flag
    img = Image.new("RGB", (200, 160), (255, 255, 255))
    for y in range(80):
        for x in range(200):
            img.putpixel((x, y), (206, 17, 38))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    predictor = _StubPredictor(np.array([0.52, 0.44, 0.02, 0.02]))
    predictor.class_entries = [
        {"index": 0, "folder": "id_indonesia", "code": "id", "name": "Indonesia"},
        {"index": 1, "folder": "mc_monaco", "code": "mc", "name": "Monaco"},
        {"index": 2, "folder": "fr_france", "code": "fr", "name": "France"},
        {"index": 3, "folder": "jp_japan", "code": "jp", "name": "Japan"},
    ]
    res = predictor.predict(buf.getvalue(), filename="monaco_clean.png", debug=True)
    assert res["success"] is True
    assert res["predicted_country"] == "Monaco"
    assert res["country_code"] == "mc"
    assert res["diagnostics"]["visual_disambiguation"]["supported_code"] == "mc"


def test_neutral_border_detector_trims_screenshot_padding_but_protects_clean_flags():
    # Clean Japan-like white flag with centered red circle must NOT be cropped to just the circle
    jp = Image.new("RGB", (300, 200), (255, 255, 255))
    for y in range(60, 140):
        for x in range(110, 190):
            if (x - 150) ** 2 + (y - 100) ** 2 <= 40**2:
                jp.putpixel((x, y), (188, 0, 45))
    assert _detect_neutral_border_box(jp) is None

    # Solid white screenshot border around a colored flag (e.g. Armenia-style tricolor) IS detected accurately
    outer = Image.new("RGB", (300, 200), (255, 255, 255))
    for y in range(40, 160):
        color = (217, 0, 18) if y < 80 else ((0, 51, 160) if y < 120 else (242, 168, 0))
        for x in range(60, 240):
            outer.putpixel((x, y), color)
    box = _detect_neutral_border_box(outer)
    assert box == (60, 40, 240, 160)

    # White border around Poland-style white-over-red flag preserves top white stripe instead of eating it
    pl_padded = Image.new("RGB", (300, 200), (255, 255, 255))
    for y in range(100, 160):
        for x in range(60, 240):
            pl_padded.putpixel((x, y), (220, 20, 60))
    pl_box = _detect_neutral_border_box(pl_padded)
    assert pl_box is not None
    assert pl_box[0] == 60 and pl_box[2] == 240 and pl_box[3] == 160
    assert pl_box[1] <= 69  # keeps white top stripe intact rather than cropping at y=100


def test_multiview_recovery_lifts_borderline_scene_prediction():
    class _SceneStubPredictor(_StubPredictor):
        def __init__(self):
            super().__init__(np.array([0.33, 0.25] + [0.42 / 193.0] * 193, dtype=np.float32))
            self.class_entries = self.class_entries + [
                {"index": i, "folder": f"c{i}_country{i}", "code": f"c{i}", "name": f"Country {i}"}
                for i in range(4, 195)
            ]
            self.uncertain_threshold = 0.46
            self.margin_threshold = 0.11
            self.dominance_min_confidence = 0.34
            self.dominance_min_ratio = 2.3
            self.dominance_min_margin = 0.15
            self.calls = 0

        def predict_from_tensor(self, tensor: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls == 1:
                return np.array([0.33, 0.25] + [0.42 / 193.0] * 193, dtype=np.float32)
            return np.array([0.64, 0.14] + [0.22 / 193.0] * 193, dtype=np.float32)

    predictor = _SceneStubPredictor()
    res = predictor.predict(_png_bytes(size=(240, 160)), filename="scene.png", debug=True)
    assert res["success"] is True
    assert res["identified"] is True
    assert res["predicted_country"] == "France"
    assert res["diagnostics"]["recovery_stage"] == "multiview_blend"


def test_disclaimer_and_about_content_rendered(tmp_path: Path):
    predictor = _StubPredictor(np.array([0.91, 0.05, 0.02, 0.02]))
    app = create_app(
        predictor=predictor,
        load_model_on_startup=False,
        db_path=tmp_path / "test_ui.db",
    )
    client = app.test_client()
    r = client.get("/")
    assert r.status_code == 200
    html = r.data.decode("utf-8")
    assert "Welcome to GlobalFlag AI" in html
    assert "id=\"disclaimer-agree-btn\"" in html
    assert "id=\"disclaimer-close-btn\"" in html
    assert "98.46%" in html
    assert "41.55%" in html
    assert "3,000" in html
    assert "OpenCV" in html
    assert "Transfer Learning" in html
    assert "About GlobalFlag AI" in html
    assert "composer-dock" in html
    assert "top3-list" not in html


def test_device_history_isolation_and_tamper_protection(tmp_path: Path):
    db_path = tmp_path / "isolated_history.db"
    db = PredictionHistoryDB(db_path=db_path)
    legacy = db.add_prediction("Japan", 95.0, "legacy.png", user_id=None)

    pred_a = _StubPredictor(np.array([0.91, 0.05, 0.02, 0.02]))
    app = create_app(
        predictor=pred_a,
        load_model_on_startup=False,
        db_path=db_path,
    )
    client_a = app.test_client()
    client_b = app.test_client()

    # Device A session & prediction
    sess_a = client_a.get("/device/session").get_json()
    token_a = sess_a["device_token"]
    assert sess_a["device_id"].startswith("dev_")
    r_a = client_a.post(
        "/predict",
        data={"file": (io.BytesIO(_png_bytes()), "a_flag.png")},
        content_type="multipart/form-data",
    )
    assert r_a.status_code == 200 and r_a.get_json()["history_saved"] is True
    rec_a_id = r_a.get_json()["history_record"]["id"]

    # Device B sees empty history (no France from Device A, no legacy Japan)
    sess_b = client_b.get("/device/session").get_json()
    assert sess_b["device_id"] != sess_a["device_id"]
    assert client_b.get("/history").get_json()["total_count"] == 0

    # Device B cannot spoof via query param or forged X-Device-Token or delete Device A's record
    assert (
        client_b.get(
            f"/history?user_id={sess_a['device_id']}&device_id={sess_a['device_id']}"
        ).get_json()["total_count"]
        == 0
    )
    r_forged = client_b.get(
        "/history",
        headers={"X-Device-Token": f"{sess_a['device_id']}.0000000000000000deadbeef"},
    )
    assert r_forged.status_code == 403
    assert client_b.delete(f"/history/{rec_a_id}").status_code == 404

    # Fresh Device A browser request using locally stored signed token retains its history
    client_a_reload = app.test_client()
    hist_a_reload = client_a_reload.get(
        "/history", headers={"X-Device-Token": token_a}
    ).get_json()
    assert hist_a_reload["total_count"] == 1
    assert hist_a_reload["records"][0]["country_name"] == "France"

    # Legacy records remain preserved untouched
    assert db.list_predictions(user_id=None)["total_count"] == 1
    assert db.list_predictions(user_id=None)["records"][0]["id"] == legacy["id"]


def test_stale_device_token_gracefully_recovers_on_session_and_predict(tmp_path: Path):
    predictor = _StubPredictor(np.array([0.91, 0.05, 0.02, 0.02]))
    app = create_app(
        predictor=predictor,
        load_model_on_startup=False,
        db_path=tmp_path / "stale_recovery.db",
    )
    client = app.test_client()
    stale = "dev_old_container_token_123456.deadbeef12345678"

    # /device/session refreshes rotated/stale tokens with 200 instead of failing with 403
    r_sess = client.get("/device/session", headers={"X-Device-Token": stale})
    assert r_sess.status_code == 200
    fresh_data = r_sess.get_json()
    assert fresh_data["device_id"].startswith("dev_")
    assert fresh_data["device_token"] != stale

    # POST /predict also recovers cleanly from a stale client token instead of blocking predictions
    r_pred = client.post(
        "/predict",
        headers={"X-Device-Token": stale},
        data={"file": (io.BytesIO(_png_bytes()), "france.png")},
        content_type="multipart/form-data",
    )
    assert r_pred.status_code == 200
    assert r_pred.get_json()["predicted_country"] == "France"


def test_deferred_startup_health_responds_while_loading(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("GLOBALFLAG_DEFER_LOAD", "1")
    app = create_app(
        predictor=None,
        load_model_on_startup=True,
        db_path=tmp_path / "deferred.db",
    )
    client = app.test_client()
    r_health = client.get("/health")
    assert r_health.status_code == 200
    payload = r_health.get_json()
    assert payload["status"] == "loading"
    assert payload["model_loaded"] is False


def test_frontend_timeout_and_send_button_controls_present(tmp_path: Path):
    predictor = _StubPredictor(np.array([0.91, 0.05, 0.02, 0.02]))
    app = create_app(
        predictor=predictor,
        load_model_on_startup=False,
        db_path=tmp_path / "ui_checks.db",
    )
    client = app.test_client()
    r_home = client.get("/")
    assert r_home.status_code == 200
    html = r_home.data.decode("utf-8")
    assert "data-device-fresh=" in html
    assert "script.js?v=" in html

    js_text = (Path(__file__).resolve().parent.parent / "static" / "js" / "script.js").read_text(
        encoding="utf-8"
    )
    assert "PREDICT_TIMEOUT_MS" in js_text
    assert "submitFlagForPrediction" in js_text


def test_240_classes_static_assets_and_parent_flag_metadata():
    import json
    from src.config import BASE_DIR
    from src.countries import COUNTRIES, TERRITORIES_SHARING_PARENT_FLAG, get_parent_territory_notes

    assert len(COUNTRIES) == 240
    class_entries = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    assert len(class_entries) == 240
    flags_dir = BASE_DIR / "static" / "flags"
    for entry in class_entries:
        assert (flags_dir / f"{entry['code'].lower()}.png").is_file()

    assert {t["code"] for t in TERRITORIES_SHARING_PARENT_FLAG} == {"bv", "hm", "sj"}
    assert {t["name"] for t in get_parent_territory_notes("no")} == {"Bouvet Island", "Svalbard and Jan Mayen"}
    assert [t["name"] for t in get_parent_territory_notes("au")] == ["Heard Island and McDonald Islands"]


