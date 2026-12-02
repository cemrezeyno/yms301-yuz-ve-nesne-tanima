"""src/web/app.py için testler.

Yardımcı fonksiyonlar doğrudan, ekranın kendisi Streamlit'in AppTest
aracıyla (tarayıcı açmadan) test edilir. Her ekran testi geçici bir
veritabanı kullanır.
"""

import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.core import face_matching
from src.core.face_recognition import FaceResult
from src.data import database as db
from src.web import app

MAIN_FILE = str(Path(__file__).resolve().parents[1] / "main.py")

# Yavaş bilgisayarlarda ekranın bir kez çizilmesi uzun sürebilir.
APP_TIMEOUT = 120


def _image_bytes(image_format: str = "PNG", size: tuple[int, int] = (40, 30),
                 mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color=0).save(buffer, format=image_format)
    return buffer.getvalue()


# ---------------------------- Uzantı kontrolü -----------------------------

@pytest.mark.parametrize(
    "filename, expected",
    [("foto.jpg", "jpg"), ("FOTO.JPEG", "jpeg"), ("a.b.png", "png")],
)
def test_validate_extension_accepts_images(filename: str,
                                           expected: str) -> None:
    assert app.validate_extension(filename) == expected


@pytest.mark.parametrize("filename", ["belge.pdf", "virus.exe", "dosya"])
def test_validate_extension_rejects_others(filename: str) -> None:
    with pytest.raises(app.ImageValidationError):
        app.validate_extension(filename)


# ---------------------------- Görsel yükleme ------------------------------

def test_load_image_returns_rgb_image() -> None:
    image = app.load_image(_image_bytes(), "foto.png")
    assert image.size == (40, 30)
    assert image.mode == "RGB"


def test_load_image_converts_rgba_and_grayscale() -> None:
    rgba = app.load_image(_image_bytes(mode="RGBA"), "a.png")
    gray = app.load_image(_image_bytes(mode="L"), "b.png")
    assert rgba.mode == "RGB" and gray.mode == "RGB"


def test_load_image_accepts_jpeg() -> None:
    image = app.load_image(_image_bytes("JPEG"), "foto.jpg")
    assert image.size == (40, 30)


def test_load_image_rejects_empty_file() -> None:
    with pytest.raises(app.ImageValidationError, match="boş"):
        app.load_image(b"", "foto.png")


def test_load_image_rejects_corrupt_file() -> None:
    with pytest.raises(app.ImageValidationError, match="okunamadı"):
        app.load_image(b"bu bir resim degil", "foto.png")


def test_load_image_rejects_truncated_file() -> None:
    data = _image_bytes("PNG", size=(200, 200))
    with pytest.raises(app.ImageValidationError):
        app.load_image(data[: len(data) // 2], "yarim.png")


def test_load_image_rejects_wrong_extension() -> None:
    with pytest.raises(app.ImageValidationError, match="Desteklenmeyen"):
        app.load_image(_image_bytes(), "foto.gif")


def test_load_image_rejects_too_large_file(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "MAX_FILE_SIZE_BYTES", 10)
    with pytest.raises(app.ImageValidationError, match="büyük"):
        app.load_image(_image_bytes(), "foto.png")


# ---------------------------- Tablo yardımcıları -------------------------

def test_format_timestamp_converts_to_local_time() -> None:
    text = app.format_timestamp("2026-11-05 12:00:00")
    assert re.fullmatch(r"05\.11\.2026 \d{2}:\d{2}", text)


@pytest.mark.parametrize("value", ["", "dün", None])
def test_format_timestamp_keeps_unknown_values(value) -> None:
    assert app.format_timestamp(value) == str(value)


def test_history_rows_uses_turkish_labels() -> None:
    rows = app.history_rows([{
        "analysis_id": 7, "created_at": "2026-11-05 12:00:00",
        "image_name": "a.jpg", "analysis_type": "both",
        "status": "failed", "face_count": 0, "object_count": 2,
        "error_message": "Görsel okunamadı",
    }])
    assert rows[0]["Tür"] == "Yüz ve nesne tanıma"
    assert rows[0]["Durum"] == "Hatalı"
    assert rows[0]["Nesne"] == 2
    assert rows[0]["Hata"] == "Görsel okunamadı"


def test_person_rows_hides_embedding() -> None:
    rows = app.person_rows([{
        "person_id": 1, "name": "Ayşe", "is_active": 0,
        "has_face_embedding": 1, "created_at": "2026-11-05 12:00:00",
    }])
    assert rows[0]["Durum"] == "Pasif"
    assert rows[0]["Yüz örneği"] == "Var"
    assert "embedding" not in rows[0]


# ---------------------------- Ekran ---------------------------------------

@pytest.fixture
def db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "app.db"
    monkeypatch.setenv(app.DB_PATH_ENV, str(path))
    return path


def _open(page: str = "Analiz") -> AppTest:
    at = AppTest.from_file(MAIN_FILE, default_timeout=APP_TIMEOUT).run()
    if page != "Analiz":
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


def test_app_starts_and_creates_database(db_path: Path) -> None:
    at = _open()
    assert at.title[0].value == "Yüz ve Nesne Tanıma Sistemi"
    assert list(at.sidebar.radio[0].options) == ["Analiz", "Geçmiş",
                                                 "Kişiler"]
    assert db_path.exists()


def test_analysis_page_offers_three_types(db_path: Path) -> None:
    at = _open()
    radio = at.radio[0]
    assert list(radio.options) == list(app.ANALYSIS_OPTIONS)
    assert radio.value == "Yüz ve nesne tanıma"
    radio.set_value("Nesne tanıma").run()
    assert not at.exception


def test_analysis_page_asks_for_upload_first(db_path: Path) -> None:
    at = _open()
    assert "görsel yükleyin" in at.info[0].value
    assert len(at.button) == 0  # görsel yokken "Analiz et" görünmez


def test_database_error_is_shown(tmp_path: Path,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    # Klasör veritabanı dosyası olarak açılamaz
    monkeypatch.setenv(app.DB_PATH_ENV, str(tmp_path))
    at = AppTest.from_file(MAIN_FILE, default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    assert "Veritabanı açılamadı" in at.error[0].value


# ---------------------------- Geçmiş sayfası ------------------------------

def test_history_empty(db_path: Path) -> None:
    at = _open("Geçmiş")
    assert "Henüz kayıtlı analiz yok" in at.info[0].value


def test_history_lists_and_shows_details(db_path: Path) -> None:
    db.initialize_database(db_path)
    person_id = db.add_person("Ayşe", db_path=db_path)
    db.save_analysis(
        "sinif.jpg", "both",
        face_results=[{"person_id": person_id, "confidence": 0.9,
                       "box": [1, 2, 30, 40]}],
        object_results=[{"label": "laptop", "confidence": 0.8,
                         "box": [5, 5, 50, 50]}],
        db_path=db_path,
    )
    db.save_failed_analysis("bozuk.png", "face", "Görsel okunamadı",
                            db_path=db_path)

    at = _open("Geçmiş")
    table = at.dataframe[0].value
    assert list(table["Görsel"]) == ["bozuk.png", "sinif.jpg"]

    # Varsayılan olarak en yeni (hatalı) analiz seçili
    assert "Görsel okunamadı" in at.error[0].value

    at.selectbox[1].set_value(at.selectbox[1].options[1]).run()
    assert not at.exception
    faces, objects = at.dataframe[1].value, at.dataframe[2].value
    assert list(faces["Kişi"]) == ["Ayşe"]
    assert list(objects["Etiket"]) == ["laptop"]


def test_history_filter_by_type(db_path: Path) -> None:
    db.initialize_database(db_path)
    db.save_analysis("yuz.jpg", "face", db_path=db_path)
    db.save_analysis("nesne.jpg", "object", db_path=db_path)

    at = _open("Geçmiş")
    at.selectbox[0].set_value("Nesne tanıma").run()
    assert list(at.dataframe[0].value["Görsel"]) == ["nesne.jpg"]


def test_history_delete_requires_confirmation(db_path: Path) -> None:
    db.initialize_database(db_path)
    db.save_analysis("a.jpg", "object", db_path=db_path)

    analysis_id = db.get_analysis_history(db_path=db_path)[0]["analysis_id"]
    at = _open("Geçmiş")
    assert at.button(key=f"delete_analysis_{analysis_id}").disabled

    at.checkbox(key=f"confirm_delete_analysis_{analysis_id}").check().run()
    at.button(key=f"delete_analysis_{analysis_id}").click().run()
    assert not at.exception
    assert db.get_analysis_history(db_path=db_path) == []
    assert "Henüz kayıtlı analiz yok" in at.info[0].value


# ---------------------------- Kişiler sayfası -----------------------------

FACE = FaceResult(box=(10, 10, 20, 20), name="Bilinmeyen kişi",
                  confidence=0.9, landmarks=tuple(float(i) for i in range(10)))


def _vector(index: int, size: int = 8) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index] = 1.0
    return vector


@pytest.fixture
def fake_face(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Yüz modellerini sahte fonksiyonlarla değiştirir.

    Testler state["faces"] ile bulunacak yüz sayısını, state["vector"]
    ile çıkarılacak embedding'i ayarlar.
    """
    state = {"faces": 1, "vector": _vector(0)}
    monkeypatch.setattr(face_matching, "detect_faces",
                        lambda image: [FACE] * state["faces"])
    monkeypatch.setattr(face_matching, "extract_embedding",
                        lambda image, face: state["vector"])
    return state


def _add_person_via_form(at: AppTest, name: str, consent: bool = True,
                         photo: bytes | None = None,
                         photo_name: str = "yuz.png") -> None:
    at.text_input(key="enroll_name").input(name)
    if photo is not None:
        at.file_uploader(key="enroll_photo").upload(photo_name, photo,
                                                    "image/png")
    if consent:
        at.checkbox(key="enroll_consent").check()
    at.button[0].click().run()
    assert not at.exception, at.exception


def test_add_person_requires_consent(db_path: Path, fake_face) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe", consent=False, photo=_image_bytes())
    assert "İzin alınmadan" in at.error[0].value
    assert db.list_persons(db_path=db_path) == []


def test_add_person_rejects_empty_name(db_path: Path, fake_face) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "   ", photo=_image_bytes())
    assert "boş olamaz" in at.error[0].value


def test_add_person_without_photo_is_saved_without_face(
        db_path: Path, fake_face) -> None:
    """Fotoğraf isteğe bağlı: kişi eklenir ama yüz örneği olmaz."""
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe", photo=None)
    assert "eklendi" in at.success[0].value
    assert "henüz tanınmaz" in at.caption[-1].value
    persons = db.list_persons(db_path=db_path)
    assert [p["has_face_embedding"] for p in persons] == [0]


def test_add_person_with_photo_saves_embedding(db_path: Path,
                                               fake_face) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe Yılmaz", photo=_image_bytes())
    assert "eklendi" in at.success[0].value

    known = db.get_known_face_embeddings(db_path=db_path)
    assert [k["name"] for k in known] == ["Ayşe Yılmaz"]
    np.testing.assert_array_equal(known[0]["embedding"], _vector(0))
    table = at.dataframe[0].value
    assert list(table["Yüz örneği"]) == ["Var"]


@pytest.mark.parametrize("faces", [0, 2])
def test_add_person_needs_exactly_one_face(db_path: Path, fake_face,
                                           faces: int) -> None:
    fake_face["faces"] = faces
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe", photo=_image_bytes())
    assert "tam 1 yüz" in at.error[0].value
    assert db.list_persons(db_path=db_path) == []


def test_add_person_rejects_already_registered_face(
        db_path: Path, fake_face) -> None:
    db.initialize_database(db_path)
    db.add_person("Ayşe", face_embedding=_vector(0), db_path=db_path)
    at = _open("Kişiler")
    _add_person_via_form(at, "Başka İsim", photo=_image_bytes())
    assert "zaten kayıtlı: Ayşe" in at.error[0].value
    assert len(db.list_persons(db_path=db_path)) == 1


def test_add_person_rejects_corrupt_photo(db_path: Path, fake_face) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe", photo=b"resim degil")
    assert "okunamadı" in at.error[0].value


def test_add_person_shows_missing_model_message(
        db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_model(image):
        raise FileNotFoundError("models/face_detection_yunet_2023mar.onnx")

    monkeypatch.setattr(face_matching, "detect_faces", missing_model)
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe", photo=_image_bytes())
    assert "Yüz modeli bulunamadı" in at.error[0].value


def test_face_sample_can_be_added_to_existing_person(db_path: Path,
                                                     fake_face) -> None:
    db.initialize_database(db_path)
    person_id = db.add_person("Ali", db_path=db_path)

    at = _open("Kişiler")
    assert at.button(key=f"save_face_{person_id}").disabled
    at.file_uploader(key=f"face_sample_{person_id}").upload(
        "ali.png", _image_bytes(), "image/png").run()
    at.button(key=f"save_face_{person_id}").click().run()
    assert not at.exception
    assert "kaydedildi" in at.success[0].value
    assert db.get_face_embedding(person_id, db_path=db_path) is not None


def test_toggle_person_active(db_path: Path) -> None:
    db.initialize_database(db_path)
    person_id = db.add_person("Ali", db_path=db_path)

    at = _open("Kişiler")
    at.button(key=f"toggle_{person_id}").click().run()
    assert not at.exception
    assert db.get_person(person_id, db_path=db_path)["is_active"] == 0
    assert at.button(key=f"toggle_{person_id}").label == "Aktif yap"


def test_clear_face_embedding_button(db_path: Path) -> None:
    db.initialize_database(db_path)
    with_embedding = db.add_person("Ali", face_embedding=[0.1, 0.2],
                                   db_path=db_path)

    at = _open("Kişiler")
    button = at.button(key=f"clear_{with_embedding}")
    assert not button.disabled
    button.click().run()
    assert db.get_face_embedding(with_embedding, db_path=db_path) is None


def test_delete_person_requires_confirmation(db_path: Path) -> None:
    db.initialize_database(db_path)
    person_id = db.add_person("Ali", db_path=db_path)

    at = _open("Kişiler")
    assert at.button(key=f"delete_person_{person_id}").disabled
    at.checkbox(key=f"confirm_delete_person_{person_id}").check().run()
    at.button(key=f"delete_person_{person_id}").click().run()
    assert not at.exception
    assert db.get_person(person_id, db_path=db_path) is None
    assert "Henüz kayıtlı kişi yok" in at.info[0].value


def test_add_person_from_form_without_photo(tmp_path) -> None:
    db_path = tmp_path / "t.db"
    db.initialize_database(db_path)
    person_id = app.add_person_from_form("Ali", None, None, db_path)
    assert db.get_person(person_id, db_path)["name"] == "Ali"
    assert db.get_known_face_embeddings(db_path) == []


def test_add_person_from_form_with_photo_enrolls(monkeypatch,
                                                 tmp_path) -> None:
    calls = {}

    def fake_enroll(name, bgr, db_path):
        calls["shape"] = bgr.shape
        return 7

    monkeypatch.setattr(app, "enroll_person", fake_enroll)
    buf = io.BytesIO()
    Image.new("RGB", (30, 20)).save(buf, format="PNG")
    result = app.add_person_from_form(
        "Ayşe", buf.getvalue(), "a.png", tmp_path / "t.db"
    )
    assert result == 7
    assert calls["shape"] == (20, 30, 3)


# ---------------------------- Yüz örneği güncelleme -----------------------

def _blank() -> np.ndarray:
    return np.zeros((50, 50, 3), dtype=np.uint8)


@pytest.fixture
def people_db(tmp_path: Path) -> Path:
    path = tmp_path / "people.db"
    db.initialize_database(path)
    return path


def test_update_face_sample_saves_embedding(people_db: Path,
                                            fake_face) -> None:
    person_id = db.add_person("Ali", db_path=people_db)
    app.update_face_sample(person_id, _blank(), people_db)
    np.testing.assert_array_equal(
        db.get_face_embedding(person_id, db_path=people_db), _vector(0))


def test_update_face_sample_allows_same_person_again(people_db: Path,
                                                     fake_face) -> None:
    """Kişinin kendi kayıtlı yüzü 'başkasına kayıtlı' sayılmamalı."""
    person_id = db.add_person("Ali", face_embedding=_vector(0),
                              db_path=people_db)
    app.update_face_sample(person_id, _blank(), people_db)


def test_update_face_sample_rejects_face_of_other_person(
        people_db: Path, fake_face) -> None:
    db.add_person("Ayşe", face_embedding=_vector(0), db_path=people_db)
    ali = db.add_person("Ali", db_path=people_db)
    with pytest.raises(ValueError, match="başka bir kişiye kayıtlı: Ayşe"):
        app.update_face_sample(ali, _blank(), people_db)
    assert db.get_face_embedding(ali, db_path=people_db) is None


@pytest.mark.parametrize("faces", [0, 3])
def test_update_face_sample_needs_one_face(people_db: Path, fake_face,
                                           faces: int) -> None:
    fake_face["faces"] = faces
    person_id = db.add_person("Ali", db_path=people_db)
    with pytest.raises(ValueError, match="tam 1 yüz"):
        app.update_face_sample(person_id, _blank(), people_db)


def test_update_face_sample_for_missing_person(people_db: Path,
                                               fake_face) -> None:
    with pytest.raises(ValueError, match="bulunamadı"):
        app.update_face_sample(999, _blank(), people_db)


def test_face_error_messages() -> None:
    assert "models/" in app.face_error_message(FileNotFoundError("x"))
    assert "Başka bir fotoğraf" in app.face_error_message(
        app.cv2.error("x"))
    assert app.face_error_message(ValueError("özel mesaj")) == "özel mesaj"


def test_image_to_bgr_swaps_channels() -> None:
    image = Image.new("RGB", (2, 1), color=(255, 0, 0))   # kırmızı
    assert app.image_to_bgr(image)[0, 0].tolist() == [0, 0, 255]


# ---------------------------- 6. hafta: geçmiş ----------------------------

def test_history_csv_is_excel_friendly() -> None:
    data = app.history_csv([{"Görsel": "şehir.jpg", "Yüz": 2}])
    assert data.startswith(b"\xef\xbb\xbf")           # BOM
    text = data.decode("utf-8-sig")
    assert text.splitlines() == ["Görsel;Yüz", "şehir.jpg;2"]


def test_history_csv_with_no_rows() -> None:
    assert app.history_csv([]).decode("utf-8-sig") == ""


def test_summary_text() -> None:
    stats = {"top_labels": [{"label": "bus", "count": 3}],
             "top_persons": [{"name": "Ayşe", "count": 2}]}
    text = app.summary_text(stats)
    assert "bus (3)" in text and "Ayşe (2)" in text
    assert app.summary_text({"top_labels": [], "top_persons": []}) == ""


@pytest.fixture
def filled_history(db_path: Path) -> Path:
    db.initialize_database(db_path)
    ayse = db.add_person("Ayşe", db_path=db_path)
    db.save_analysis(
        "sinif.jpg", "both",
        face_results=[{"person_id": ayse, "confidence": 0.9,
                       "box": [1, 1, 5, 5]}],
        object_results=[{"label": "bus", "confidence": 0.8,
                         "box": [1, 1, 5, 5]}],
        db_path=db_path,
    )
    db.save_analysis("sokak.jpg", "object", db_path=db_path)
    db.save_failed_analysis("bozuk.png", "face", "Bozuk", db_path=db_path)
    return db_path


def test_history_shows_statistics(filled_history: Path) -> None:
    at = _open("Geçmiş")
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Analiz"] == "3"
    assert metrics["Hatalı"] == "1"
    assert metrics["Bulunan yüz"] == "1"
    assert metrics["Bulunan nesne"] == "1"
    assert "bus (1)" in at.caption[0].value
    assert "Ayşe (1)" in at.caption[0].value


def test_history_search_box(filled_history: Path) -> None:
    at = _open("Geçmiş")
    at.text_input(key="history_search").input("SOK").run()
    assert not at.exception
    assert list(at.dataframe[0].value["Görsel"]) == ["sokak.jpg"]


def test_history_search_without_match(filled_history: Path) -> None:
    at = _open("Geçmiş")
    at.text_input(key="history_search").input("yok-boyle-dosya").run()
    assert "filtrelere uyan analiz yok" in at.info[0].value


def test_history_offers_csv_download(filled_history: Path) -> None:
    at = _open("Geçmiş")
    assert not at.exception
    buttons = at.get("download_button")
    assert len(buttons) == 1
