"""SQLite veritabanı katmanı.

Kişi, analiz ve analiz sonuçlarının (yüz / nesne) saklanması ve
sorgulanmasından sorumludur. Diğer modüller veritabanına doğrudan SQL
yazmak yerine bu dosyadaki fonksiyonları kullanmalıdır.
"""

import logging
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

DATABASE_PATH = Path(__file__).resolve().parents[2] / "data" / "project.db"

# Yüz embedding'leri küçük-endian float32 olarak BLOB içinde saklanır.
EMBEDDING_DTYPE = np.dtype("<f4")

# persons tablosundan okunurken ham embedding yerine yalnızca
# embedding olup olmadığı döndürülür (biyometrik veri gereksiz yere taşınmaz).
PERSON_COLUMNS = (
    "person_id, name, created_at, is_active, "
    "face_embedding IS NOT NULL AS has_face_embedding"
)

AnalysisType = Literal["face", "object", "both"]
VALID_ANALYSIS_TYPES: frozenset[str] = frozenset({"face", "object", "both"})


class DatabaseError(Exception):
    """Veritabanı işlemleri sırasında oluşan hatalar için ortak istisna."""


# Kutu, sol üst (x1, y1) ve sağ alt (x2, y2) köşeleriyle verilir.
# İki yazım da kabul edilir:
#   [x1, y1, x2, y2]                              (liste / tuple)
#   {"x1": .., "y1": .., "x2": .., "y2": ..}      (sözlük)
BoxCoordinates = Sequence[float] | Mapping[str, float]
BOX_KEYS: tuple[str, str, str, str] = ("x1", "y1", "x2", "y2")


class FaceResult(TypedDict):
    """Yüz modülünden beklenen tek bir sonuç.

    person_id None ise kişi "Bilinmeyen kişi" kabul edilir.
    """

    person_id: int | None
    confidence: float | None
    box: BoxCoordinates


class ObjectResult(TypedDict):
    """Nesne modülünden beklenen tek bir sonuç."""

    label: str
    confidence: float
    box: BoxCoordinates


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS persons (
    person_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    is_active INTEGER NOT NULL DEFAULT 1
        CHECK (is_active IN (0, 1)),
    face_embedding BLOB
);

CREATE TABLE IF NOT EXISTS analyses (
    analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_name TEXT NOT NULL,
    analysis_type TEXT NOT NULL
        CHECK (analysis_type IN ('face', 'object', 'both')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status TEXT NOT NULL DEFAULT 'success'
        CHECK (status IN ('success', 'failed')),
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS face_results (
    face_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    person_id INTEGER,
    confidence REAL
        CHECK (confidence IS NULL OR
               (confidence >= 0 AND confidence <= 1)),
    x1 INTEGER NOT NULL CHECK (x1 >= 0),
    y1 INTEGER NOT NULL CHECK (y1 >= 0),
    x2 INTEGER NOT NULL,
    y2 INTEGER NOT NULL,
    CHECK (x2 >= x1 AND y2 >= y1),
    FOREIGN KEY (analysis_id)
        REFERENCES analyses(analysis_id)
        ON DELETE CASCADE,
    FOREIGN KEY (person_id)
        REFERENCES persons(person_id)
        ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS object_results (
    object_result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL
        CHECK (confidence >= 0 AND confidence <= 1),
    x1 INTEGER NOT NULL CHECK (x1 >= 0),
    y1 INTEGER NOT NULL CHECK (y1 >= 0),
    x2 INTEGER NOT NULL,
    y2 INTEGER NOT NULL,
    CHECK (x2 >= x1 AND y2 >= y1),
    FOREIGN KEY (analysis_id)
        REFERENCES analyses(analysis_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_face_analysis
    ON face_results(analysis_id);

CREATE INDEX IF NOT EXISTS idx_object_analysis
    ON object_results(analysis_id);

CREATE INDEX IF NOT EXISTS idx_analysis_date
    ON analyses(created_at);
"""


# --------------------------------------------------------------------------
# Bağlantı ve kurulum
# --------------------------------------------------------------------------

@contextmanager
def get_connection(
    db_path: Path = DATABASE_PATH,
) -> Iterator[sqlite3.Connection]:
    """Yapılandırılmış bir bağlantı açar; işlem bitince commit edip kapatır.

    Hata olursa rollback yapılır ve hata DatabaseError olarak yükseltilir.
    PRAGMA foreign_keys bağlantıya özel olduğu için her bağlantıda açılır.
    """
    try:
        connection = sqlite3.connect(db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
    except sqlite3.Error as error:
        logger.exception("Veritabanına bağlanılamadı: %s", db_path)
        raise DatabaseError(
            f"Veritabanı dosyası açılamadı ({db_path}): {error}"
        ) from error
    try:
        yield connection
        connection.commit()
    except sqlite3.Error as error:
        connection.rollback()
        logger.exception("Veritabanı işlemi başarısız oldu")
        raise DatabaseError(str(error)) from error
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path: Path = DATABASE_PATH) -> None:
    """Tablolar yoksa oluşturur.

    Eski şemayla (x, y, width, height) oluşturulmuş bir veritabanı
    bulunursa anlaşılır bir hata verir.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as connection:
        columns = {
            row["name"] for row in connection.execute(
                "PRAGMA table_info(object_results)"
            )
        }
        if columns and "x1" not in columns:
            raise DatabaseError(
                f"{db_path} eski tablo yapısıyla oluşturulmuş. "
                "Dosyayı silip uygulamayı yeniden çalıştırın."
            )
        connection.executescript(SCHEMA_SQL)

        # 2. hafta veritabanlarında face_embedding sütunu yok; veri
        # kaybetmeden sütunu ekle.
        person_columns = {
            row["name"] for row in connection.execute(
                "PRAGMA table_info(persons)"
            )
        }
        if "face_embedding" not in person_columns:
            connection.execute(
                "ALTER TABLE persons ADD COLUMN face_embedding BLOB"
            )
            logger.info("persons tablosuna face_embedding sütunu eklendi")
    logger.info("Veritabanı hazır: %s", db_path)


# --------------------------------------------------------------------------
# Doğrulama yardımcıları
# --------------------------------------------------------------------------

def _last_id(cursor: sqlite3.Cursor) -> int:
    """INSERT sonrası oluşan satırın id değerini döndürür."""
    if cursor.lastrowid is None:
        raise DatabaseError("Eklenen kaydın id değeri alınamadı.")
    return cursor.lastrowid


def _validate_confidence(confidence: float | None, allow_none: bool) -> None:
    if confidence is None:
        if not allow_none:
            raise ValueError("confidence boş olamaz.")
        return
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(
            f"confidence 0 ile 1 arasında olmalı, gelen: {confidence}"
        )


def _box_values(box: BoxCoordinates) -> tuple[int, int, int, int]:
    """Kutuyu doğrular ve (x1, y1, x2, y2) tamsayılarına çevirir.

    Liste/tuple ([x1, y1, x2, y2]) veya sözlük ({"x1": .., ...}) kabul
    eder. Ondalıklı değerler en yakın tam sayıya yuvarlanır.
    """
    try:
        if isinstance(box, Mapping):
            raw = [box[key] for key in BOX_KEYS]
        elif isinstance(box, (str, bytes)):
            raise TypeError("Kutu metin olamaz.")
        else:
            raw = list(box)
        if len(raw) != 4:
            raise ValueError("Kutu 4 değerden oluşmalı.")
        x1, y1, x2, y2 = (int(round(float(value))) for value in raw)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Geçersiz kutu verisi: {box}") from error

    if x1 < 0 or y1 < 0:
        raise ValueError(f"Kutu koordinatları negatif olamaz: {box}")
    if x2 < x1 or y2 < y1:
        raise ValueError(
            f"x2 >= x1 ve y2 >= y1 olmalı (sol üst, sağ alt): {box}"
        )
    return x1, y1, x2, y2


def _embedding_to_blob(embedding: npt.ArrayLike) -> bytes:
    """Embedding'i doğrular ve veritabanına yazılacak baytlara çevirir.

    Tek boyutlu, boş olmayan ve yalnızca sonlu sayılardan oluşan bir dizi
    bekler. (1, N) şeklindeki diziler (N,) olarak kabul edilir.
    """
    try:
        array = np.squeeze(np.asarray(embedding, dtype=EMBEDDING_DTYPE))
    except (TypeError, ValueError) as error:
        raise ValueError("Embedding sayılardan oluşmalı.") from error
    if array.ndim != 1 or array.size == 0:
        raise ValueError(
            f"Embedding tek boyutlu ve boş olmayan bir dizi olmalı, "
            f"gelen şekil: {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("Embedding NaN veya sonsuz değer içeremez.")
    return array.tobytes()


def _blob_to_embedding(blob: bytes) -> npt.NDArray[np.float32]:
    """Veritabanındaki baytları numpy dizisine çevirir."""
    return np.frombuffer(blob, dtype=EMBEDDING_DTYPE).astype(np.float32)


def _check_embedding_size(
    connection: sqlite3.Connection,
    blob: bytes,
    exclude_person_id: int | None = None,
) -> None:
    """Yeni embedding'in boyutu kayıtlı olanlarla aynı mı kontrol eder.

    Farklı boyut, farklı bir modelle üretildiğini gösterir; bu tür
    embedding'ler birbiriyle karşılaştırılamaz.
    """
    row = connection.execute(
        """
        SELECT length(face_embedding) AS size FROM persons
        WHERE face_embedding IS NOT NULL AND person_id IS NOT ?
        LIMIT 1
        """,
        (exclude_person_id,),
    ).fetchone()
    if row is not None and row["size"] != len(blob):
        expected = row["size"] // EMBEDDING_DTYPE.itemsize
        given = len(blob) // EMBEDDING_DTYPE.itemsize
        raise ValueError(
            f"Embedding boyutu {given}, kayıtlı embedding'ler {expected} "
            "boyutlu. Aynı yüz modelinin kullanıldığından emin olun."
        )


# --------------------------------------------------------------------------
# Kişi işlemleri
# --------------------------------------------------------------------------

def add_person(
    name: str,
    face_embedding: npt.ArrayLike | None = None,
    db_path: Path = DATABASE_PATH,
) -> int:
    """Yeni bir kişi ekler ve person_id değerini döndürür.

    face_embedding verilirse kişiyle birlikte kaydedilir; daha sonra
    set_face_embedding() ile de eklenebilir.
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Kişi adı boş olamaz.")
    blob = (
        _embedding_to_blob(face_embedding)
        if face_embedding is not None else None
    )

    with get_connection(db_path) as connection:
        if blob is not None:
            _check_embedding_size(connection, blob)
        cursor = connection.execute(
            "INSERT INTO persons (name, face_embedding) VALUES (?, ?)",
            (clean_name, blob),
        )
        person_id = _last_id(cursor)
    logger.info("Kişi eklendi: %s (id=%d)", clean_name, person_id)
    return person_id


def get_person(
    person_id: int, db_path: Path = DATABASE_PATH
) -> dict[str, Any] | None:
    """Kişiyi döndürür; bulunamazsa None."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            f"SELECT {PERSON_COLUMNS} FROM persons WHERE person_id = ?",
            (person_id,),
        ).fetchone()
    return dict(row) if row else None


def list_persons(
    only_active: bool = True, db_path: Path = DATABASE_PATH
) -> list[dict[str, Any]]:
    """Kişileri ada göre sıralı listeler (embedding'in kendisi dönmez)."""
    query = f"SELECT {PERSON_COLUMNS} FROM persons"
    if only_active:
        query += " WHERE is_active = 1"
    query += " ORDER BY name"
    with get_connection(db_path) as connection:
        rows = connection.execute(query).fetchall()
    return [dict(row) for row in rows]


def set_person_active(
    person_id: int, is_active: bool, db_path: Path = DATABASE_PATH
) -> bool:
    """Kişiyi aktif/pasif yapar. Kişi bulunduysa True döner."""
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "UPDATE persons SET is_active = ? WHERE person_id = ?",
            (int(is_active), person_id),
        )
    return cursor.rowcount > 0


def delete_person(person_id: int, db_path: Path = DATABASE_PATH) -> bool:
    """Kişiyi tamamen siler (rıza geri çekildiğinde kullanılır).

    Geçmiş yüz sonuçlarındaki person_id otomatik olarak NULL olur.
    """
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM persons WHERE person_id = ?", (person_id,)
        )
    return cursor.rowcount > 0


# --------------------------------------------------------------------------
# Yüz embedding işlemleri
# --------------------------------------------------------------------------

def set_face_embedding(
    person_id: int,
    face_embedding: npt.ArrayLike,
    db_path: Path = DATABASE_PATH,
) -> bool:
    """Kişinin yüz embedding'ini kaydeder veya günceller.

    Kişi bulunduysa True döner.
    """
    blob = _embedding_to_blob(face_embedding)
    with get_connection(db_path) as connection:
        _check_embedding_size(connection, blob, exclude_person_id=person_id)
        cursor = connection.execute(
            "UPDATE persons SET face_embedding = ? WHERE person_id = ?",
            (blob, person_id),
        )
    if cursor.rowcount:
        logger.info("Yüz embedding'i kaydedildi (person_id=%d)", person_id)
    return cursor.rowcount > 0


def get_face_embedding(
    person_id: int, db_path: Path = DATABASE_PATH
) -> npt.NDArray[np.float32] | None:
    """Kişinin embedding'ini döndürür; kişi veya embedding yoksa None."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT face_embedding FROM persons WHERE person_id = ?",
            (person_id,),
        ).fetchone()
    if row is None or row["face_embedding"] is None:
        return None
    return _blob_to_embedding(row["face_embedding"])


def clear_face_embedding(
    person_id: int, db_path: Path = DATABASE_PATH
) -> bool:
    """Kişinin embedding'ini siler, kişi kaydını korur.

    Kişi bulunduysa True döner.
    """
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "UPDATE persons SET face_embedding = NULL WHERE person_id = ?",
            (person_id,),
        )
    if cursor.rowcount:
        logger.info("Yüz embedding'i silindi (person_id=%d)", person_id)
    return cursor.rowcount > 0


def get_known_face_embeddings(
    db_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """Eşleştirme için aktif ve embedding'i olan kişileri döndürür.

    Her eleman: {"person_id": int, "name": str, "embedding": np.ndarray}
    """
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT person_id, name, face_embedding FROM persons
            WHERE is_active = 1 AND face_embedding IS NOT NULL
            ORDER BY person_id
            """
        ).fetchall()
    return [
        {
            "person_id": row["person_id"],
            "name": row["name"],
            "embedding": _blob_to_embedding(row["face_embedding"]),
        }
        for row in rows
    ]


# --------------------------------------------------------------------------
# Analiz kayıt işlemleri
# --------------------------------------------------------------------------

def save_analysis(
    image_name: str,
    analysis_type: AnalysisType,
    face_results: Sequence[FaceResult] = (),
    object_results: Sequence[ObjectResult] = (),
    db_path: Path = DATABASE_PATH,
) -> int:
    """Başarılı bir analizi ve tüm sonuçlarını tek işlemde kaydeder.

    Sonuçlardan biri hatalıysa hiçbir şey kaydedilmez (transaction).
    analysis_id döndürür.
    """
    if not image_name.strip():
        raise ValueError("Görsel adı boş olamaz.")
    if analysis_type not in VALID_ANALYSIS_TYPES:
        raise ValueError(f"Geçersiz analiz türü: {analysis_type}")

    face_rows = []
    for face in face_results:
        _validate_confidence(face.get("confidence"), allow_none=True)
        face_rows.append(
            (face.get("person_id"), face.get("confidence"),
             *_box_values(face["box"]))
        )

    object_rows = []
    for obj in object_results:
        label = str(obj.get("label", "")).strip()
        if not label:
            raise ValueError("Nesne etiketi (label) boş olamaz.")
        _validate_confidence(obj.get("confidence"), allow_none=False)
        object_rows.append(
            (label, float(obj["confidence"]), *_box_values(obj["box"]))
        )

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "INSERT INTO analyses (image_name, analysis_type) VALUES (?, ?)",
            (image_name.strip(), analysis_type),
        )
        analysis_id = _last_id(cursor)

        connection.executemany(
            """
            INSERT INTO face_results
                (analysis_id, person_id, confidence, x1, y1, x2, y2)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [(analysis_id, *row) for row in face_rows],
        )
        connection.executemany(
            """
            INSERT INTO object_results
                (analysis_id, label, confidence, x1, y1, x2, y2)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [(analysis_id, *row) for row in object_rows],
        )

    logger.info(
        "Analiz kaydedildi (id=%d): %d yüz, %d nesne",
        analysis_id, len(face_rows), len(object_rows),
    )
    return analysis_id


def save_failed_analysis(
    image_name: str,
    analysis_type: AnalysisType,
    error_message: str,
    db_path: Path = DATABASE_PATH,
) -> int:
    """Başarısız bir analizi hata mesajıyla birlikte kaydeder."""
    if analysis_type not in VALID_ANALYSIS_TYPES:
        raise ValueError(f"Geçersiz analiz türü: {analysis_type}")

    with get_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO analyses
                (image_name, analysis_type, status, error_message)
            VALUES (?, ?, 'failed', ?)
            """,
            (image_name.strip() or "bilinmeyen", analysis_type,
             error_message),
        )
        analysis_id = _last_id(cursor)
    logger.warning(
        "Başarısız analiz kaydedildi (id=%d): %s", analysis_id, error_message
    )
    return analysis_id


# --------------------------------------------------------------------------
# Sorgulama işlemleri
# --------------------------------------------------------------------------

def _escape_like(text: str) -> str:
    """LIKE sorgusunda %, _ ve \\ karakterlerini düz metin yapar."""
    return (
        text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )


def get_analysis_history(
    limit: int = 50,
    analysis_type: AnalysisType | None = None,
    image_query: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """Analiz geçmişini en yeniden eskiye, sonuç sayılarıyla döndürür.

    image_query verilirse yalnızca görsel adında bu metni (büyük/küçük
    harf duyarsız) içeren analizler döner.
    """
    if limit <= 0:
        raise ValueError("limit pozitif olmalı.")

    query = """
        SELECT a.*,
               (SELECT COUNT(*) FROM face_results f
                 WHERE f.analysis_id = a.analysis_id) AS face_count,
               (SELECT COUNT(*) FROM object_results o
                 WHERE o.analysis_id = a.analysis_id) AS object_count
        FROM analyses a
    """
    conditions: list[str] = []
    params: list[Any] = []
    if analysis_type is not None:
        if analysis_type not in VALID_ANALYSIS_TYPES:
            raise ValueError(f"Geçersiz analiz türü: {analysis_type}")
        conditions.append("a.analysis_type = ?")
        params.append(analysis_type)
    if image_query and image_query.strip():
        conditions.append("a.image_name LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(image_query.strip())}%")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY a.created_at DESC, a.analysis_id DESC LIMIT ?"
    params.append(limit)

    with get_connection(db_path) as connection:
        rows = connection.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def get_analysis_details(
    analysis_id: int, db_path: Path = DATABASE_PATH
) -> dict[str, Any] | None:
    """Bir analizin tüm yüz ve nesne sonuçlarını döndürür.

    Yüz sonuçlarında person_name alanı bulunur; eşleşme yoksa
    "Bilinmeyen kişi" yazılır.
    """
    with get_connection(db_path) as connection:
        analysis = connection.execute(
            "SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)
        ).fetchone()
        if analysis is None:
            return None

        faces = connection.execute(
            """
            SELECT f.*, COALESCE(p.name, 'Bilinmeyen kişi') AS person_name
            FROM face_results f
            LEFT JOIN persons p ON p.person_id = f.person_id
            WHERE f.analysis_id = ?
            ORDER BY f.face_result_id
            """,
            (analysis_id,),
        ).fetchall()
        objects = connection.execute(
            """
            SELECT * FROM object_results
            WHERE analysis_id = ?
            ORDER BY confidence DESC
            """,
            (analysis_id,),
        ).fetchall()

    result = dict(analysis)
    result["faces"] = [dict(row) for row in faces]
    result["objects"] = [dict(row) for row in objects]
    return result


def get_statistics(
    top_n: int = 5, db_path: Path = DATABASE_PATH
) -> dict[str, Any]:
    """Geçmiş ekranı için özet sayıları döndürür.

    Dönen sözlük:
        total, success, failed: analiz sayıları
        by_type: {"face": n, "object": n, "both": n}
        faces, unknown_faces, objects: bulunan toplam sonuç sayıları
        top_labels: en sık bulunan nesneler [{"label", "count"}]
        top_persons: en sık tanınan kişiler [{"name", "count"}]
    """
    if top_n <= 0:
        raise ValueError("top_n pozitif olmalı.")

    with get_connection(db_path) as connection:
        totals = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(status = 'success'), 0) AS success,
                   COALESCE(SUM(status = 'failed'), 0) AS failed
            FROM analyses
            """
        ).fetchone()
        by_type = {
            row["analysis_type"]: row["count"]
            for row in connection.execute(
                """
                SELECT analysis_type, COUNT(*) AS count
                FROM analyses GROUP BY analysis_type
                """
            )
        }
        faces = connection.execute(
            """
            SELECT COUNT(*) AS faces,
                   COALESCE(SUM(person_id IS NULL), 0) AS unknown_faces
            FROM face_results
            """
        ).fetchone()
        objects = connection.execute(
            "SELECT COUNT(*) FROM object_results"
        ).fetchone()[0]
        top_labels = connection.execute(
            """
            SELECT label, COUNT(*) AS count FROM object_results
            GROUP BY label ORDER BY count DESC, label LIMIT ?
            """,
            (top_n,),
        ).fetchall()
        top_persons = connection.execute(
            """
            SELECT p.name AS name, COUNT(*) AS count
            FROM face_results f JOIN persons p ON p.person_id = f.person_id
            GROUP BY f.person_id ORDER BY count DESC, p.name LIMIT ?
            """,
            (top_n,),
        ).fetchall()

    return {
        "total": totals["total"],
        "success": totals["success"],
        "failed": totals["failed"],
        "by_type": {kind: by_type.get(kind, 0)
                    for kind in ("face", "object", "both")},
        "faces": faces["faces"],
        "unknown_faces": faces["unknown_faces"],
        "objects": objects,
        "top_labels": [dict(row) for row in top_labels],
        "top_persons": [dict(row) for row in top_persons],
    }


def delete_analysis(analysis_id: int, db_path: Path = DATABASE_PATH) -> bool:
    """Analizi ve (CASCADE ile) tüm sonuçlarını siler."""
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM analyses WHERE analysis_id = ?", (analysis_id,)
        )
    return cursor.rowcount > 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    initialize_database()
    print(f"Database initialized: {DATABASE_PATH}")
