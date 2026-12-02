"""Uçtan uca testler: gerçek modellerle tüm sistem birlikte.

Görsel -> yüz tespiti (YuNet) + nesne tespiti (YOLO) -> çizim ->
veritabanı kaydı -> geçmişten geri okuma zinciri sahte fonksiyon
kullanılmadan test edilir.

Model dosyaları depoda olmadığı için biri eksikse bu testler hata
vermek yerine atlanır (skipped).
"""

from pathlib import Path

import numpy as np
import pytest

from src.core import face_recognition, object_detection
from src.core.analysis import run_analysis
from src.data import database

TEST_IMAGE = Path(__file__).parent / "assets" / "bus.jpg"

pytestmark = pytest.mark.skipif(
    not (
        object_detection.MODEL_PATH.is_file()
        and face_recognition.MODEL_PATH.is_file()
    ),
    reason="YOLO veya YuNet model dosyası bulunamadı",
)


@pytest.fixture
def db_path(tmp_path):
    """Her test için boş, geçici bir veritabanı."""
    return tmp_path / "e2e.db"


@pytest.fixture(scope="module")
def bus_image():
    """Test görseli, uygulamanın kullandığı BGR biçiminde."""
    return object_detection.load_image(TEST_IMAGE)


def _center_inside(inner: tuple, outer: list) -> bool:
    """inner kutusunun merkezi outer kutusunun içinde mi?"""
    cx = (inner[0] + inner[2]) / 2
    cy = (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def test_full_analysis_finds_faces_and_objects(bus_image, db_path):
    """bus.jpg'de otobüs, insanlar ve en az bir yüz bulunmalı."""
    output = run_analysis(bus_image, "bus.jpg", "both", db_path=db_path)

    labels = [item["label"] for item in output.objects]
    assert "bus" in labels
    assert labels.count("person") >= 2
    assert len(output.faces) >= 1


def test_faces_are_inside_person_boxes(bus_image, db_path):
    """İki modelin sonuçları tutarlı olmalı: her yüz bir insanın içinde."""
    output = run_analysis(bus_image, "bus.jpg", "both", db_path=db_path)
    person_boxes = [o["box"] for o in output.objects
                    if o["label"] == "person"]

    for face in output.faces:
        assert any(
            _center_inside(face.box_xyxy(), box) for box in person_boxes
        ), f"Yüz hiçbir insan kutusunun içinde değil: {face.box_xyxy()}"


def test_results_saved_and_read_back(bus_image, db_path):
    """Ekranda görülen sonuçlar veritabanından aynen geri okunmalı."""
    output = run_analysis(bus_image, "bus.jpg", "both", db_path=db_path)

    details = database.get_analysis_details(output.analysis_id, db_path)
    assert details["status"] == "success"
    assert details["image_name"] == "bus.jpg"
    assert len(details["faces"]) == len(output.faces)
    assert len(details["objects"]) == len(output.objects)
    assert sorted(o["label"] for o in details["objects"]) == sorted(
        o["label"] for o in output.objects
    )

    history = database.get_analysis_history(db_path=db_path)
    assert history[0]["analysis_id"] == output.analysis_id
    assert history[0]["face_count"] == len(output.faces)
    assert history[0]["object_count"] == len(output.objects)


def test_marked_image_has_boxes_and_original_unchanged(bus_image, db_path):
    """İşaretli görsel farklı olmalı, orijinal görsel değişmemeli."""
    original = bus_image.copy()
    output = run_analysis(bus_image, "bus.jpg", "both", db_path=db_path)

    assert np.array_equal(bus_image, original)
    assert output.marked_image.shape == bus_image.shape
    assert not np.array_equal(output.marked_image, bus_image)


@pytest.mark.parametrize(
    "analysis_type, expect_faces, expect_objects",
    [("face", True, False), ("object", False, True)],
)
def test_single_type_runs_only_that_module(
    bus_image, db_path, analysis_type, expect_faces, expect_objects
):
    """Yalnızca seçilen modülün sonuçları dönmeli ve kaydedilmeli."""
    output = run_analysis(bus_image, "bus.jpg", analysis_type,
                          db_path=db_path)

    assert bool(output.faces) is expect_faces
    assert bool(output.objects) is expect_objects
    details = database.get_analysis_details(output.analysis_id, db_path)
    assert details["analysis_type"] == analysis_type


def test_empty_image_is_saved_with_no_results(db_path):
    """Boş görselde hata olmamalı; sonuçsuz başarılı analiz kaydedilmeli."""
    blank = np.full((480, 640, 3), 127, dtype=np.uint8)
    output = run_analysis(blank, "bos.png", "both", db_path=db_path)

    assert output.faces == [] and output.objects == []
    history = database.get_analysis_history(db_path=db_path)
    assert history[0]["status"] == "success"
    assert history[0]["face_count"] == 0
    assert history[0]["object_count"] == 0


def test_repeated_analyses_reuse_loaded_models(bus_image, db_path):
    """Modeller bir kez yüklenmeli; ikinci analizde yeniden yüklenmemeli."""
    run_analysis(bus_image, "bus.jpg", "both", db_path=db_path)
    yolo_model = object_detection.get_model()
    face_model = face_recognition.get_detector()

    run_analysis(bus_image, "bus2.jpg", "both", db_path=db_path)

    assert object_detection.get_model() is yolo_model
    assert face_recognition.get_detector() is face_model
    assert len(database.get_analysis_history(db_path=db_path)) == 2
