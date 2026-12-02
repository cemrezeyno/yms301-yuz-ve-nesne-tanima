"""Streamlit web arayüzü.

Üç sayfadan oluşur:
- Analiz: görsel yükleme, doğrulama, önizleme ve analiz türü seçimi.
  "Analiz et" düğmesi src/core/analysis.py içindeki ortak analiz akışını
  çalıştırır; işaretli görsel ve sonuç tabloları gösterilir.
- Geçmiş: özet istatistikler, arama ve filtreleme, CSV indirme ve
  seçilen analizin ayrıntıları
- Kişiler: izinli kişilerin fotoğraftan kaydı (yalnızca yüz embedding'i
  saklanır, fotoğraf saklanmaz) ve yönetimi

Çalıştırma (proje kök dizininde):
    streamlit run main.py
"""

import csv
import io
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# app.py doğrudan çalıştırılırsa ("streamlit run src/web/app.py") yalnızca
# src/web klasörü sys.path'e eklenir; src paketini bulabilmek için proje
# kökü eklenir. main.py ile çalıştırmada bu satırlar etkisizdir.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src.core import face_matching  # noqa: E402
from src.core.analysis import (  # noqa: E402
    AnalysisError,
    AnalysisOutput,
    run_analysis,
)
from src.core.face_matching import enroll_person  # noqa: E402
from src.data import database  # noqa: E402

logger = logging.getLogger(__name__)

# Testlerde geçici bir veritabanı kullanabilmek için yol ortam
# değişkeniyle değiştirilebilir.
DB_PATH_ENV = "YMS_DB_PATH"

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {"jpg", "jpeg", "png", "bmp", "webp"}
)
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Ekranda görünen ad -> veritabanındaki analysis_type değeri
ANALYSIS_OPTIONS: dict[str, str] = {
    "Yüz tanıma": "face",
    "Nesne tanıma": "object",
    "Yüz ve nesne tanıma": "both",
}


class ImageValidationError(Exception):
    """Yüklenen dosya geçerli bir görsel olmadığında fırlatılır.

    Mesajı doğrudan kullanıcıya gösterilecek şekilde yazılır.
    """


# --------------------------------------------------------------------------
# Görsel doğrulama (Streamlit'ten bağımsız, test edilebilir fonksiyonlar)
# --------------------------------------------------------------------------

def validate_extension(filename: str) -> str:
    """Dosya uzantısını kontrol eder ve küçük harfli uzantıyı döndürür."""
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ImageValidationError(
            f"Desteklenmeyen dosya türü: '.{extension or '?'}'. "
            f"İzin verilen türler: {allowed}"
        )
    return extension


def load_image(data: bytes, filename: str) -> Image.Image:
    """Yüklenen baytları doğrular ve RGB bir PIL görseline çevirir.

    Boş, çok büyük, desteklenmeyen uzantılı veya bozuk dosyalarda
    ImageValidationError fırlatır.

    Görsel OpenCV ile çözülür (yüz ve nesne modülleriyle aynı). Pillow'un
    Image.open fonksiyonu kullanılmaz: ultralytics yüklendiğinde bu
    fonksiyonu değiştirir ve tanımadığı dosyada çalışma anında paket
    kurmaya çalışır; kurulamazsa uygulama çöker.
    """
    validate_extension(filename)

    if not data:
        raise ImageValidationError("Dosya boş.")
    if len(data) > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            f"Dosya çok büyük. En fazla {MAX_FILE_SIZE_MB} MB yüklenebilir."
        )

    try:
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_COLOR)
    except cv2.error as error:
        logger.warning("Bozuk görsel yüklendi: %s (%s)", filename, error)
        bgr = None
    if bgr is None or bgr.size == 0:
        logger.warning("Bozuk görsel yüklendi: %s", filename)
        raise ImageValidationError("Görsel okunamadı. Dosya bozuk olabilir.")

    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


# --------------------------------------------------------------------------
# Yardımcılar (Streamlit'ten bağımsız, test edilebilir)
# --------------------------------------------------------------------------

ANALYSIS_TYPE_LABELS: dict[str, str] = {
    value: label for label, value in ANALYSIS_OPTIONS.items()
}
STATUS_LABELS: dict[str, str] = {"success": "Başarılı", "failed": "Hatalı"}
HISTORY_FILTERS: dict[str, str | None] = {"Tümü": None, **ANALYSIS_OPTIONS}


def get_db_path() -> Path:
    """Kullanılacak veritabanı dosyasının yolunu döndürür."""
    return Path(os.environ.get(DB_PATH_ENV, database.DATABASE_PATH))


def format_timestamp(value: str) -> str:
    """Veritabanındaki UTC zamanı yerel saate çevirip okunur yazar.

    Beklenmeyen bir biçim gelirse değeri olduğu gibi döndürür.
    """
    try:
        utc_time = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=timezone.utc
        )
    except (TypeError, ValueError):
        return str(value)
    return utc_time.astimezone().strftime("%d.%m.%Y %H:%M")


def history_rows(analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Analiz geçmişini ekrandaki tablo satırlarına çevirir."""
    return [
        {
            "No": item["analysis_id"],
            "Tarih": format_timestamp(item["created_at"]),
            "Görsel": item["image_name"],
            "Tür": ANALYSIS_TYPE_LABELS.get(
                item["analysis_type"], item["analysis_type"]),
            "Durum": STATUS_LABELS.get(item["status"], item["status"]),
            "Yüz": item["face_count"],
            "Nesne": item["object_count"],
            "Hata": item["error_message"] or "",
        }
        for item in analyses
    ]


def person_rows(persons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Kişi listesini ekrandaki tablo satırlarına çevirir."""
    return [
        {
            "No": person["person_id"],
            "Ad": person["name"],
            "Durum": "Aktif" if person["is_active"] else "Pasif",
            "Yüz örneği": "Var" if person["has_face_embedding"] else "Yok",
            "Kayıt tarihi": format_timestamp(person["created_at"]),
        }
        for person in persons
    ]


def history_csv(rows: list[dict[str, Any]]) -> bytes:
    """Geçmiş tablosunu Excel'in Türkçe ayarlarıyla açılan CSV'ye çevirir.

    Ayraç noktalı virgüldür ve dosya BOM ile başlar; böylece Excel hem
    sütunları hem Türkçe karakterleri doğru gösterir.
    """
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]),
                                delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def summary_text(stats: dict[str, Any]) -> str:
    """En sık bulunan nesneleri ve tanınan kişileri tek satırda yazar."""
    parts = []
    if stats["top_labels"]:
        labels = ", ".join(f"{item['label']} ({item['count']})"
                           for item in stats["top_labels"])
        parts.append(f"En sık nesneler: {labels}")
    if stats["top_persons"]:
        persons = ", ".join(f"{item['name']} ({item['count']})"
                            for item in stats["top_persons"])
        parts.append(f"En sık tanınan kişiler: {persons}")
    return "  •  ".join(parts)


def image_to_bgr(image: Image.Image) -> np.ndarray:
    """PIL (RGB) görseli modüllerin beklediği OpenCV (BGR) dizisine çevirir."""
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def update_face_sample(person_id: int, image_bgr: np.ndarray,
                       db_path: Path) -> None:
    """Kayıtlı bir kişinin yüz örneğini fotoğraftan ekler veya günceller.

    Fotoğrafta tam bir yüz olmalı ve bu yüz başka bir kişiye kayıtlı
    olmamalı. Fotoğraf saklanmaz, yalnızca embedding kaydedilir.

    Hatalar:
        ValueError: Yüz sayısı 1 değilse, yüz başkasına kayıtlıysa veya
            kişi bulunamazsa.
        FileNotFoundError: Yüz modeli dosyası yoksa.
    """
    faces = face_matching.detect_faces(image_bgr)
    if len(faces) != 1:
        raise ValueError(
            f"Fotoğrafta tam 1 yüz olmalı, {len(faces)} bulundu."
        )
    embedding = face_matching.extract_embedding(image_bgr, faces[0])

    known = database.get_known_face_embeddings(db_path)
    others = [person for person in known if person["person_id"] != person_id]
    match_id, _ = face_matching.find_best_match(
        embedding, {person["person_id"]: person["embedding"]
                    for person in others}
    )
    if match_id is not None:
        name = next(person["name"] for person in others
                    if person["person_id"] == match_id)
        raise ValueError(f"Bu yüz başka bir kişiye kayıtlı: {name}")

    if not database.set_face_embedding(person_id, embedding, db_path=db_path):
        raise ValueError("Kişi bulunamadı. Silinmiş olabilir.")
    logger.info("Yüz örneği güncellendi (person_id=%d)", person_id)


def face_error_message(error: Exception) -> str:
    """Yüz işlemindeki hatayı kullanıcıya gösterilecek metne çevirir."""
    if isinstance(error, FileNotFoundError):
        return ("Yüz modeli bulunamadı. models/ klasöründeki ONNX "
                "dosyalarını README'deki adımlarla indirin.")
    if isinstance(error, cv2.error):
        return "Fotoğraftaki yüz işlenemedi. Başka bir fotoğraf deneyin."
    return str(error)


FACE_ERRORS = (ValueError, FileNotFoundError, cv2.error)


@st.cache_resource(show_spinner=False)
def _initialize_database_once(db_path: str) -> None:
    """Veritabanını uygulama boyunca yalnızca bir kez hazırlar."""
    database.initialize_database(Path(db_path))


def ensure_database() -> bool:
    """Veritabanını hazırlar; hata olursa ekranda gösterip False döner."""
    try:
        _initialize_database_once(str(get_db_path()))
    except database.DatabaseError as error:
        st.error(f"Veritabanı açılamadı: {error}")
        return False
    return True


# --------------------------------------------------------------------------
# Analiz sayfası
# --------------------------------------------------------------------------

def render_analysis_page() -> None:
    """Görsel yükleme, önizleme ve analiz düğmesini çizer."""
    st.header("Analiz")
    selected_label = st.radio(
        "Analiz türü",
        options=list(ANALYSIS_OPTIONS),
        index=2,
        horizontal=True,
    )
    analysis_type = ANALYSIS_OPTIONS[selected_label]

    uploaded_file = st.file_uploader(
        "Analiz edilecek görseli seçin",
        type=sorted(ALLOWED_EXTENSIONS),
        help=(f"Desteklenen türler: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
              f" En fazla {MAX_FILE_SIZE_MB} MB."),
    )
    if uploaded_file is None:
        st.info("Başlamak için bir görsel yükleyin.")
        return

    try:
        image = load_image(uploaded_file.getvalue(), uploaded_file.name)
    except ImageValidationError as error:
        st.error(str(error))
        return

    st.image(image, caption=uploaded_file.name, width="stretch")
    st.caption(
        f"Boyut: {image.width} × {image.height} piksel  •  "
        f"Dosya: {uploaded_file.size / 1024:.0f} KB"
    )

    if st.button("Analiz et", type="primary"):
        logger.info(
            "Analiz istendi: %s (%s)", uploaded_file.name, analysis_type
        )
        image_bgr = image_to_bgr(image)
        try:
            with st.spinner("Analiz ediliyor..."):
                output = run_analysis(
                    image_bgr,
                    uploaded_file.name,
                    analysis_type,
                    db_path=get_db_path(),
                )
        except AnalysisError as error:
            st.error(str(error))
            return
        render_results(output)


def render_results(output: AnalysisOutput) -> None:
    """İşaretli görseli ve bulunan yüz / nesne sonuçlarını gösterir."""
    marked_rgb = cv2.cvtColor(output.marked_image, cv2.COLOR_BGR2RGB)
    st.image(
        marked_rgb,
        caption="Analiz sonucu (yüzler yeşil, nesneler turuncu)",
        width="stretch",
    )

    if output.analysis_type in ("face", "both"):
        st.subheader(f"Yüzler ({len(output.faces)})")
        if output.faces:
            st.dataframe(
                [
                    {
                        "Kişi": face.name,
                        "Güven": round(face.confidence, 2),
                        "Kutu (x1, y1, x2, y2)": str(face.box_xyxy()),
                    }
                    for face in output.faces
                ],
                width="stretch",
            )
        else:
            st.info("Görselde yüz bulunamadı.")

    if output.analysis_type in ("object", "both"):
        st.subheader(f"Nesneler ({len(output.objects)})")
        if output.objects:
            st.dataframe(
                [
                    {
                        "Nesne": item["label"],
                        "Güven": round(item["confidence"], 2),
                        "Kutu (x1, y1, x2, y2)": str(
                            [round(value) for value in item["box"]]
                        ),
                    }
                    for item in output.objects
                ],
                width="stretch",
            )
        else:
            st.info("Görselde nesne bulunamadı.")

    if output.analysis_id is not None:
        st.success(f"Analiz kaydedildi (kayıt no: {output.analysis_id}).")


# --------------------------------------------------------------------------
# Geçmiş sayfası
# --------------------------------------------------------------------------

def render_history_page() -> None:
    """Özet istatistikleri, filtrelenmiş geçmişi ve seçilen analizi çizer."""
    st.header("Analiz geçmişi")
    db_path = get_db_path()

    try:
        stats = database.get_statistics(db_path=db_path)
    except database.DatabaseError as error:
        st.error(f"Geçmiş okunamadı: {error}")
        return
    if stats["total"] == 0:
        st.info("Henüz kayıtlı analiz yok.")
        return
    _render_statistics(stats)

    type_col, search_col, limit_col = st.columns([2, 2, 1])
    filter_label = type_col.selectbox("Tür", options=list(HISTORY_FILTERS),
                                      key="history_type")
    image_query = search_col.text_input("Görsel adında ara",
                                        key="history_search")
    limit = limit_col.number_input(
        "Kayıt sayısı", min_value=10, max_value=500, value=50, step=10,
        key="history_limit",
    )

    analysis_type = HISTORY_FILTERS[filter_label]
    try:
        analyses = database.get_analysis_history(
            limit=int(limit),
            analysis_type=analysis_type,  # type: ignore[arg-type]
            image_query=image_query,
            db_path=db_path,
        )
    except database.DatabaseError as error:
        st.error(f"Geçmiş okunamadı: {error}")
        return

    if not analyses:
        st.info("Seçilen filtrelere uyan analiz yok.")
        return

    rows = history_rows(analyses)
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button(
        "Tabloyu CSV olarak indir",
        data=history_csv(rows),
        file_name="analiz_gecmisi.csv",
        mime="text/csv",
        key="history_csv",
    )

    options = {
        f"#{item['analysis_id']} – {item['image_name']}": item["analysis_id"]
        for item in analyses
    }
    selected = st.selectbox("Ayrıntısını görmek istediğiniz analiz",
                            options=list(options), key="history_selected")
    _render_analysis_details(options[selected], db_path)


def _render_statistics(stats: dict[str, Any]) -> None:
    total_col, failed_col, face_col, object_col = st.columns(4)
    total_col.metric("Analiz", stats["total"])
    failed_col.metric("Hatalı", stats["failed"])
    face_col.metric("Bulunan yüz", stats["faces"],
                    help=f"{stats['unknown_faces']} tanesi bilinmeyen kişi")
    object_col.metric("Bulunan nesne", stats["objects"])
    summary = summary_text(stats)
    if summary:
        st.caption(summary)


def _render_analysis_details(analysis_id: int, db_path: Path) -> None:
    try:
        details = database.get_analysis_details(analysis_id, db_path=db_path)
    except database.DatabaseError as error:
        st.error(f"Analiz okunamadı: {error}")
        return
    if details is None:
        st.warning("Analiz bulunamadı. Silinmiş olabilir.")
        return

    if details["status"] == "failed":
        st.error(f"Analiz başarısız: {details['error_message']}")

    if details["faces"]:
        st.subheader(f"Yüzler ({len(details['faces'])})")
        st.dataframe(
            [
                {"Kişi": face["person_name"],
                 "Güven": face["confidence"],
                 "Kutu (x1, y1, x2, y2)":
                     f"{face['x1']}, {face['y1']}, {face['x2']}, {face['y2']}"}
                for face in details["faces"]
            ],
            hide_index=True, width="stretch",
        )
    if details["objects"]:
        st.subheader(f"Nesneler ({len(details['objects'])})")
        st.dataframe(
            [
                {"Etiket": obj["label"],
                 "Güven": round(obj["confidence"], 3),
                 "Kutu (x1, y1, x2, y2)":
                     f"{obj['x1']}, {obj['y1']}, {obj['x2']}, {obj['y2']}"}
                for obj in details["objects"]
            ],
            hide_index=True, width="stretch",
        )
    if (details["status"] == "success" and not details["faces"]
            and not details["objects"]):
        st.info("Bu analizde yüz veya nesne bulunmadı.")

    confirm = st.checkbox("Bu analizi silmek istediğimi onaylıyorum",
                          key=f"confirm_delete_analysis_{analysis_id}")
    if st.button("Analizi sil", disabled=not confirm,
                 key=f"delete_analysis_{analysis_id}"):
        try:
            database.delete_analysis(analysis_id, db_path=db_path)
        except database.DatabaseError as error:
            st.error(f"Analiz silinemedi: {error}")
            return
        st.toast("Analiz silindi.")
        st.rerun()


# --------------------------------------------------------------------------
# Kişiler sayfası
# --------------------------------------------------------------------------

def render_persons_page() -> None:
    """Kişi ekleme formunu, kişi listesini ve yönetim düğmelerini çizer."""
    st.header("Kayıtlı kişiler")
    db_path = get_db_path()
    _render_add_person_form(db_path)

    try:
        persons = database.list_persons(only_active=False, db_path=db_path)
    except database.DatabaseError as error:
        st.error(f"Kişiler okunamadı: {error}")
        return

    if not persons:
        st.info("Henüz kayıtlı kişi yok.")
        return

    st.dataframe(person_rows(persons), hide_index=True,
                 width="stretch")
    _render_person_actions(persons, db_path)


def add_person_from_form(
    name: str,
    photo_bytes: bytes | None,
    photo_name: str | None,
    db_path: Path,
) -> int:
    """Kişiyi ekler. Fotoğraf varsa yüz embedding'i de kaydedilir.

    Fotoğraf saklanmaz, yalnızca embedding. Hatalar ValueError,
    ImageValidationError, FileNotFoundError (yüz modeli yoksa),
    cv2.error veya DatabaseError olarak yükselir.
    """
    if not name.strip():
        raise ValueError("Kişi adı boş olamaz.")
    if photo_bytes is None:
        return database.add_person(name, db_path=db_path)
    image = load_image(photo_bytes, photo_name or "foto.jpg")
    return enroll_person(name, image_to_bgr(image), db_path=db_path)


def _render_add_person_form(db_path: Path) -> None:
    with st.form("add_person", clear_on_submit=True):
        st.subheader("Yeni kişi ekle")
        name = st.text_input("Ad Soyad", key="enroll_name")
        photo = st.file_uploader(
            "Yüz fotoğrafı (isteğe bağlı, yalnızca bu kişinin yüzü "
            "görünmeli)",
            type=sorted(ALLOWED_EXTENSIONS),
            key="enroll_photo",
        )
        consent = st.checkbox(
            "Bu kişiden yüz tanıma için açık izin alındı.",
            key="enroll_consent",
        )
        st.caption("Fotoğraf saklanmaz; yalnızca yüzün sayısal özelliği "
                   "(embedding) kaydedilir.")
        submitted = st.form_submit_button("Kişiyi ekle")

    if not submitted:
        return
    if not consent:
        st.error("İzin alınmadan kişi eklenemez.")
        return

    try:
        with st.spinner("Kaydediliyor..."):
            add_person_from_form(
                name,
                photo.getvalue() if photo is not None else None,
                photo.name if photo is not None else None,
                db_path,
            )
    except ImageValidationError as error:
        st.error(str(error))
        return
    except FACE_ERRORS as error:
        st.error(face_error_message(error))
        return
    except database.DatabaseError as error:
        st.error(f"Kişi eklenemedi: {error}")
        return
    st.success(f"{name.strip()} eklendi.")
    if photo is None:
        st.caption(
            "Fotoğraf eklenmediği için bu kişi henüz tanınmaz. Aşağıdaki "
            "Kişi işlemleri bölümünden yüz örneği ekleyebilirsiniz."
        )


def _render_person_actions(persons: list[dict[str, Any]],
                           db_path: Path) -> None:
    st.subheader("Kişi işlemleri")
    options = {
        f"#{person['person_id']} – {person['name']}": person
        for person in persons
    }
    person = options[st.selectbox("Kişi", options=list(options))]
    person_id = person["person_id"]

    toggle_col, clear_col = st.columns(2)
    toggle_label = "Pasif yap" if person["is_active"] else "Aktif yap"
    try:
        if toggle_col.button(toggle_label, key=f"toggle_{person_id}"):
            database.set_person_active(
                person_id, not person["is_active"], db_path=db_path)
            st.rerun()
        if clear_col.button(
            "Yüz örneğini sil",
            key=f"clear_{person_id}",
            disabled=not person["has_face_embedding"],
        ):
            database.clear_face_embedding(person_id, db_path=db_path)
            st.rerun()

        _render_face_sample_update(person, db_path)

        confirm = st.checkbox(
            "Bu kişiyi ve yüz örneğini kalıcı olarak silmek istiyorum",
            key=f"confirm_delete_person_{person_id}",
        )
        if st.button("Kişiyi sil", disabled=not confirm,
                     key=f"delete_person_{person_id}"):
            database.delete_person(person_id, db_path=db_path)
            st.rerun()
    except database.DatabaseError as error:
        st.error(f"İşlem yapılamadı: {error}")


def _render_face_sample_update(person: dict[str, Any],
                               db_path: Path) -> None:
    person_id = person["person_id"]
    action = "güncelle" if person["has_face_embedding"] else "ekle"
    photo = st.file_uploader(
        f"Yüz örneğini {action}",
        type=sorted(ALLOWED_EXTENSIONS),
        key=f"face_sample_{person_id}",
    )
    if not st.button("Yüz örneğini kaydet", disabled=photo is None,
                     key=f"save_face_{person_id}") or photo is None:
        return
    try:
        image = load_image(photo.getvalue(), photo.name)
        with st.spinner("Yüz işleniyor..."):
            update_face_sample(person_id, image_to_bgr(image), db_path)
    except ImageValidationError as error:
        st.error(str(error))
        return
    except FACE_ERRORS as error:
        st.error(face_error_message(error))
        return
    st.success("Yüz örneği kaydedildi.")


# --------------------------------------------------------------------------
# Giriş noktası
# --------------------------------------------------------------------------

PAGES = {
    "Analiz": render_analysis_page,
    "Geçmiş": render_history_page,
    "Kişiler": render_persons_page,
}


def main() -> None:
    """Uygulamayı başlatır: veritabanını hazırlar ve sayfayı çizer."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    st.set_page_config(page_title="Yüz ve Nesne Tanıma", layout="centered")
    st.title("Yüz ve Nesne Tanıma Sistemi")

    page = st.sidebar.radio("Sayfa", options=list(PAGES))
    if not ensure_database():
        return
    PAGES[page]()
