"""Web arayüzü için uçtan uca testler (gerçek modellerle).

Kullanıcının ekranda yaptığı işlemler baştan sona denenir: görsel
yükleme -> "Analiz et" -> sonuç tabloları -> Geçmiş sayfası; fotoğrafla
kişi ekleme -> aynı kişinin analizde adıyla tanınması. Ekran Streamlit'in
AppTest aracıyla tarayıcı açmadan çalıştırılır; her test geçici bir
veritabanı kullanır.

Kayıt için kullanılan tek yüzlü fotoğraf, depodaki test görselinden test
sırasında kırpılır; depoya yeni bir yüz fotoğrafı eklenmez. Model
dosyalarından biri yoksa testler atlanır (skipped).
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.core import face_matching, face_recognition, object_detection
from src.data import database as db
from src.web import app

ROOT = Path(__file__).resolve().parents[1]
MAIN_FILE = str(ROOT / "main.py")
TEST_IMAGE = Path(__file__).parent / "assets" / "bus.jpg"
APP_TIMEOUT = 180  # ilk çalıştırmada modeller yüklenir

pytestmark = pytest.mark.skipif(
    not (
        object_detection.MODEL_PATH.is_file()
        and face_recognition.MODEL_PATH.is_file()
        and face_matching.SFACE_PATH.is_file()
    ),
    reason="YOLO, YuNet veya SFace model dosyası bulunamadı",
)


# ---------------------------- Yardımcılar ---------------------------------

@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "ui_e2e.db"
    monkeypatch.setenv(app.DB_PATH_ENV, str(path))
    return path


@pytest.fixture(scope="module")
def bus_bytes() -> bytes:
    return TEST_IMAGE.read_bytes()


@pytest.fixture(scope="module")
def single_face_png() -> bytes:
    """Test görselindeki ilk yüzü kenar payıyla kırpar (yalnızca bellekte)."""
    image = cv2.imread(str(TEST_IMAGE))
    faces = face_recognition.detect_faces(image)
    assert faces, "Test görselinde yüz bulunamadı"
    x, y, w, h = faces[0].box
    margin = 2 * max(w, h)
    crop = image[max(0, y - margin): y + h + margin,
                 max(0, x - margin): x + w + margin]
    ok, encoded = cv2.imencode(".png", crop)
    assert ok
    return encoded.tobytes()


def _open(page: str = "Analiz") -> AppTest:
    at = AppTest.from_file(MAIN_FILE, default_timeout=APP_TIMEOUT).run()
    _go(at, page)
    return at


def _go(at: AppTest, page: str) -> None:
    if at.sidebar.radio[0].value != page:
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def _button(at: AppTest, label: str):
    return next(button for button in at.button if button.label == label)


def _analyze(at: AppTest, name: str, data: bytes) -> None:
    at.file_uploader[0].upload(name, data, "image/jpeg").run()
    _button(at, "Analiz et").click().run()
    assert not at.exception, at.exception


def _enroll(at: AppTest, name: str, photo: bytes) -> None:
    at.text_input(key="enroll_name").input(name)
    at.file_uploader(key="enroll_photo").upload("yuz.png", photo,
                                                "image/png")
    at.checkbox(key="enroll_consent").check()
    _button(at, "Kişiyi ekle").click().run()
    assert not at.exception, at.exception


def _table(at: AppTest, column: str) -> list:
    """Belirtilen sütunu içeren ilk tablonun o sütununu döndürür."""
    for frame in at.dataframe:
        if column in frame.value.columns:
            return list(frame.value[column])
    raise AssertionError(f"'{column}' sütunlu tablo bulunamadı")


# ---------------------------- Analiz akışı --------------------------------

def test_analysis_results_are_shown_and_saved(db_path: Path,
                                              bus_bytes: bytes) -> None:
    at = _open()
    _analyze(at, "bus.jpg", bus_bytes)

    assert "Analiz kaydedildi" in at.success[0].value
    labels = _table(at, "Nesne")
    assert "bus" in labels and "person" in labels
    assert len(_table(at, "Kişi")) == 2
    assert set(_table(at, "Kişi")) == {"Bilinmeyen kişi"}

    history = db.get_analysis_history(db_path=db_path)
    assert len(history) == 1
    assert history[0]["status"] == "success"
    assert history[0]["face_count"] == 2


def test_saved_analysis_appears_on_history_page(db_path: Path,
                                                bus_bytes: bytes) -> None:
    at = _open()
    _analyze(at, "bus.jpg", bus_bytes)

    _go(at, "Geçmiş")
    assert _table(at, "Görsel") == ["bus.jpg"]
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Analiz"] == "1"
    assert metrics["Bulunan yüz"] == "2"
    assert "bus" in _table(at, "Etiket")


def test_object_only_analysis_skips_faces(db_path: Path,
                                          bus_bytes: bytes) -> None:
    at = _open()
    at.radio[0].set_value("Nesne tanıma").run()
    _analyze(at, "bus.jpg", bus_bytes)

    assert "bus" in _table(at, "Nesne")
    history = db.get_analysis_history(db_path=db_path)
    assert history[0]["analysis_type"] == "object"
    assert history[0]["face_count"] == 0


def test_corrupt_upload_shows_error_and_saves_nothing(db_path: Path) -> None:
    at = _open()
    at.file_uploader[0].upload("bozuk.jpg", b"resim degil",
                               "image/jpeg").run()
    assert not at.exception
    assert "okunamadı" in at.error[0].value
    assert all(button.label != "Analiz et" for button in at.button)
    assert db.get_analysis_history(db_path=db_path) == []


# ---------------------------- Kişi kaydı ve tanıma ------------------------

def test_enrolled_person_is_recognized_in_analysis(
        db_path: Path, bus_bytes: bytes, single_face_png: bytes) -> None:
    at = _open("Kişiler")
    _enroll(at, "Deneme Kişi", single_face_png)
    assert "eklendi" in at.success[0].value
    assert _table(at, "Yüz örneği") == ["Var"]

    _go(at, "Analiz")
    _analyze(at, "bus.jpg", bus_bytes)
    assert "Deneme Kişi" in _table(at, "Kişi")

    _go(at, "Geçmiş")
    assert "Deneme Kişi" in at.caption[0].value  # en sık tanınan kişiler


def test_same_face_cannot_be_enrolled_twice(db_path: Path,
                                            single_face_png: bytes) -> None:
    at = _open("Kişiler")
    _enroll(at, "Deneme Kişi", single_face_png)
    _enroll(at, "Başka İsim", single_face_png)

    assert "zaten kayıtlı: Deneme Kişi" in at.error[0].value
    assert len(db.list_persons(only_active=False, db_path=db_path)) == 1


def test_group_photo_is_rejected_for_enrollment(db_path: Path,
                                                bus_bytes: bytes) -> None:
    at = _open("Kişiler")
    _enroll(at, "Grup", bus_bytes)
    assert "tam 1 yüz" in at.error[0].value
    assert db.list_persons(only_active=False, db_path=db_path) == []


def test_face_added_later_and_deactivated_person(
        db_path: Path, bus_bytes: bytes, single_face_png: bytes) -> None:
    db.initialize_database(db_path)
    person_id = db.add_person("Sonradan Eklenen", db_path=db_path)

    at = _open("Kişiler")
    at.file_uploader(key=f"face_sample_{person_id}").upload(
        "yuz.png", single_face_png, "image/png").run()
    at.button(key=f"save_face_{person_id}").click().run()
    assert "Yüz örneği kaydedildi" in at.success[0].value

    _go(at, "Analiz")
    _analyze(at, "bus.jpg", bus_bytes)
    assert "Sonradan Eklenen" in _table(at, "Kişi")

    # Pasif kişi artık tanınmamalı
    db.set_person_active(person_id, False, db_path=db_path)
    at = _open()
    _analyze(at, "bus.jpg", bus_bytes)
    assert "Sonradan Eklenen" not in _table(at, "Kişi")


def test_database_rows_match_screen(db_path: Path, bus_bytes: bytes) -> None:
    """Ekranda görülen nesne sayısı veritabanına yazılanla aynı olmalı."""
    at = _open()
    _analyze(at, "bus.jpg", bus_bytes)
    shown = len(_table(at, "Nesne"))

    analysis_id = db.get_analysis_history(db_path=db_path)[0]["analysis_id"]
    details = db.get_analysis_details(analysis_id, db_path=db_path)
    assert details is not None
    assert len(details["objects"]) == shown
    assert np.all([obj["x2"] >= obj["x1"] for obj in details["objects"]])
