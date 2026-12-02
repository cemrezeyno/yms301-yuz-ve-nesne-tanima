"""face_flow için birim testleri (gerçek model gerektirmez)."""

import numpy as np
import pytest
from PIL import Image

from src.core.face_recognition import FaceResult
from src.data import database as db
from src.web import face_flow as ff


@pytest.fixture
def image() -> Image.Image:
    return Image.new("RGB", (60, 40), color=(255, 0, 0))


def test_pil_to_bgr_swaps_channels(image):
    bgr = ff.pil_to_bgr(image)
    assert bgr.shape == (40, 60, 3)
    assert tuple(bgr[0, 0]) == (0, 0, 255)


def test_run_face_analysis_saves_result(monkeypatch, tmp_path, image):
    db_path = tmp_path / "t.db"
    db.initialize_database(db_path)
    face = FaceResult(box=(5, 5, 20, 20), name="Bilinmeyen kişi", confidence=0.9)
    monkeypatch.setattr(ff, "identify_faces", lambda img, known: [face])

    drawn, results = ff.run_face_analysis(image, "a.png", db_path=db_path)

    assert results == [face]
    assert drawn.shape == (40, 60, 3)
    history = db.get_analysis_history(db_path=db_path)
    assert len(history) == 1
    assert history[0]["status"] == "success"


def test_run_face_analysis_records_failure(monkeypatch, tmp_path, image):
    db_path = tmp_path / "t.db"
    db.initialize_database(db_path)

    def boom(img, known):
        raise RuntimeError("model yok")

    monkeypatch.setattr(ff, "identify_faces", boom)
    with pytest.raises(RuntimeError):
        ff.run_face_analysis(image, "a.png", db_path=db_path)

    history = db.get_analysis_history(db_path=db_path)
    assert history[0]["status"] == "failed"


def test_register_person_saves_embedding(monkeypatch, tmp_path, image):
    db_path = tmp_path / "t.db"
    db.initialize_database(db_path)
    monkeypatch.setattr(ff, "enroll_person", lambda name, bgr, db_path: 5)
    assert ff.register_person("Ayşe", image, db_path=db_path) == 5