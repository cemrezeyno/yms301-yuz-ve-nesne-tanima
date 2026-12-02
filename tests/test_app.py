"""src/web/app.py için testler.

Yardımcı fonksiyonlar doğrudan, ekranın kendisi Streamlit'in AppTest
aracıyla (tarayıcı açmadan) test edilir. Her ekran testi geçici bir
veritabanı kullanır.
"""

import io
import re
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.data import database as db
from src.web import app

MAIN_FILE = str(Path(__file__).resolve().parents[1] / "main.py")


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
    at = AppTest.from_file(MAIN_FILE, default_timeout=30).run()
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
    at = AppTest.from_file(MAIN_FILE, default_timeout=30).run()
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

    at = _open("Geçmiş")
    delete_button = at.button(key=at.button[0].key)
    assert delete_button.disabled

    at.checkbox[0].check().run()
    at.button[0].click().run()
    assert not at.exception
    assert db.get_analysis_history(db_path=db_path) == []
    assert "Henüz kayıtlı analiz yok" in at.info[0].value


# ---------------------------- Kişiler sayfası -----------------------------

def _add_person_via_form(at: AppTest, name: str, consent: bool) -> None:
    at.text_input[0].input(name)
    if consent:
        at.checkbox[0].check()
    at.button[0].click().run()
    assert not at.exception


def test_add_person_requires_consent(db_path: Path) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe", consent=False)
    assert "İzin alınmadan" in at.error[0].value
    assert db.list_persons(db_path=db_path) == []


def test_add_person_rejects_empty_name(db_path: Path) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "   ", consent=True)
    assert "boş olamaz" in at.error[0].value


def test_add_person_with_consent(db_path: Path) -> None:
    at = _open("Kişiler")
    _add_person_via_form(at, "Ayşe Yılmaz", consent=True)
    assert "eklendi" in at.success[0].value
    persons = db.list_persons(db_path=db_path)
    assert [p["name"] for p in persons] == ["Ayşe Yılmaz"]
    assert list(at.dataframe[0].value["Ad"]) == ["Ayşe Yılmaz"]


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


def test_add_person_from_form_with_photo_enrolls(
    monkeypatch, tmp_path
) -> None:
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
