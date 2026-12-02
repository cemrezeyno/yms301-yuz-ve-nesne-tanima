"""src/core/analysis.py (ortak analiz akışı) için testler.

Yüz ve nesne modelleri sahte fonksiyonlarla değiştirilir; böylece testler
model dosyası olmadan hızlıca çalışır. Veritabanı geçici bir dosyadır.
"""

import numpy as np
import pytest

from src.core import (
    analysis,
    face_matching,
    face_recognition,
    object_detection,
)
from src.core.face_recognition import FaceResult
from src.data import database

FAKE_OBJECTS = [
    {"label": "bus", "confidence": 0.88, "box": [10.0, 20.0, 120.0, 90.0]},
    {"label": "person", "confidence": 0.66, "box": [5.0, 5.0, 40.0, 70.0]},
]
FAKE_FACES = [
    FaceResult(box=(200, 50, 40, 50), name="Bilinmeyen kişi",
               confidence=0.93),
]


@pytest.fixture
def image():
    """640x480 gri BGR görsel."""
    return np.full((480, 640, 3), 127, dtype=np.uint8)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def calls(monkeypatch):
    """Modelleri sahte fonksiyonlarla değiştirir, çağrıları sayar."""
    counter = {"faces": 0, "objects": 0}

    def fake_faces(img, known=None):
        counter["faces"] += 1
        return list(FAKE_FACES)

    def fake_objects(img, min_confidence=0.25):
        counter["objects"] += 1
        return [dict(item) for item in FAKE_OBJECTS]

    monkeypatch.setattr(face_matching, "identify_faces", fake_faces)
    monkeypatch.setattr(object_detection, "detect_objects", fake_objects)
    return counter


def test_object_analysis_runs_only_object_module(image, db_path, calls):
    output = analysis.run_analysis(image, "a.jpg", "object", db_path=db_path)

    assert calls == {"faces": 0, "objects": 1}
    assert len(output.objects) == 2
    assert output.faces == []


def test_face_analysis_runs_only_face_module(image, db_path, calls):
    output = analysis.run_analysis(image, "a.jpg", "face", db_path=db_path)

    assert calls == {"faces": 1, "objects": 0}
    assert len(output.faces) == 1
    assert output.objects == []


def test_both_runs_both_modules(image, db_path, calls):
    output = analysis.run_analysis(image, "a.jpg", "both", db_path=db_path)

    assert calls == {"faces": 1, "objects": 1}
    assert len(output.faces) == 1 and len(output.objects) == 2


def test_results_are_saved_to_database(image, db_path, calls):
    output = analysis.run_analysis(image, "a.jpg", "both", db_path=db_path)

    details = database.get_analysis_details(output.analysis_id, db_path)
    assert details["status"] == "success"
    assert details["analysis_type"] == "both"
    assert len(details["faces"]) == 1
    assert {o["label"] for o in details["objects"]} == {"bus", "person"}
    # Yüz kutusu (x, y, w, h) -> (x1, y1, x2, y2) olarak kaydedilmeli
    face = details["faces"][0]
    assert (face["x1"], face["y1"], face["x2"], face["y2"]) == (
        200, 50, 240, 100
    )


def test_save_false_does_not_touch_database(image, db_path, calls):
    output = analysis.run_analysis(
        image, "a.jpg", "object", save=False, db_path=db_path
    )

    assert output.analysis_id is None
    assert not db_path.exists()


def test_marked_image_is_drawn_and_original_unchanged(image, db_path, calls):
    original = image.copy()
    output = analysis.run_analysis(image, "a.jpg", "both", db_path=db_path)

    assert np.array_equal(image, original)
    assert output.marked_image.shape == image.shape
    assert not np.array_equal(output.marked_image, image)


def test_no_results_returns_copy(image, db_path, monkeypatch):
    monkeypatch.setattr(
        face_matching, "identify_faces", lambda img, known=None: []
    )
    monkeypatch.setattr(
        object_detection, "detect_objects", lambda img, conf=0.25: []
    )
    output = analysis.run_analysis(image, "bos.jpg", "both", db_path=db_path)

    assert output.faces == [] and output.objects == []
    assert np.array_equal(output.marked_image, image)
    assert output.marked_image is not image


def test_invalid_analysis_type_raises(image, db_path, calls):
    with pytest.raises(ValueError):
        analysis.run_analysis(image, "a.jpg", "car", db_path=db_path)


@pytest.mark.parametrize("error", [ValueError("bozuk"),
                                   FileNotFoundError("model yok")])
def test_module_error_is_saved_as_failed(image, db_path, monkeypatch, error):
    def broken(img, min_confidence=0.25):
        raise error

    monkeypatch.setattr(object_detection, "detect_objects", broken)

    with pytest.raises(analysis.AnalysisError):
        analysis.run_analysis(image, "a.jpg", "object", db_path=db_path)

    history = database.get_analysis_history(db_path=db_path)
    assert history[0]["status"] == "failed"
    assert str(error) in history[0]["error_message"]
