"""Ortak analiz akışı.

Web arayüzü ile yüz / nesne modülleri ve veritabanı arasındaki köprüdür.
Seçilen analiz türüne göre modülleri çalıştırır, kutuları görselin
üzerine çizer ve sonucu veritabanına kaydeder. Hata olursa hata da
kaydedilir.

Arayüz yalnızca run_analysis() fonksiyonunu çağırır; modüllerin
ayrıntılarını bilmek zorunda kalmaz.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.core import face_matching, face_recognition, object_detection
from src.data import database

logger = logging.getLogger(__name__)


class AnalysisError(Exception):
    """Analiz tamamlanamadığında fırlatılır.

    Mesajı doğrudan kullanıcıya gösterilecek şekilde yazılır.
    """


@dataclass
class AnalysisOutput:
    """Bir analizin sonucu."""

    analysis_type: str
    marked_image: np.ndarray  # kutular çizilmiş BGR görsel
    objects: list[dict] = field(default_factory=list)
    faces: list[face_recognition.FaceResult] = field(default_factory=list)
    analysis_id: int | None = None  # kaydedilmediyse None


def run_analysis(
    image_bgr: np.ndarray,
    image_name: str,
    analysis_type: str,
    min_confidence: float = object_detection.DEFAULT_MIN_CONFIDENCE,
    save: bool = True,
    db_path: Path = database.DATABASE_PATH,
) -> AnalysisOutput:
    """Görseli seçilen türe göre analiz eder ve sonucu kaydeder.

    Args:
        image_bgr: OpenCV biçiminde (BGR) görsel. Değiştirilmez.
        image_name: Veritabanına yazılacak görsel adı.
        analysis_type: "face", "object" veya "both".
        min_confidence: Nesne tespiti için güven eşiği.
        save: False ise veritabanına yazılmaz.
        db_path: Veritabanı dosyası (testlerde geçici dosya verilir).

    Hatalar:
        ValueError: analysis_type geçersizse.
        AnalysisError: Modüllerden biri ya da kayıt başarısız olursa.
    """
    if analysis_type not in database.VALID_ANALYSIS_TYPES:
        raise ValueError(f"Geçersiz analiz türü: {analysis_type}")

    run_faces = analysis_type in ("face", "both")
    run_objects = analysis_type in ("object", "both")

    if save:
        database.initialize_database(db_path)

    try:
        faces = (
            face_matching.identify_faces(
                image_bgr, database.get_known_face_embeddings(db_path)
            )
            if run_faces
            else []
        )
        objects = (
            object_detection.detect_objects(image_bgr, min_confidence)
            if run_objects
            else []
        )
    except (ValueError, FileNotFoundError) as error:
        logger.warning("Analiz başarısız (%s): %s", image_name, error)
        if save:
            _save_failure(image_name, analysis_type, str(error), db_path)
        raise AnalysisError(f"Analiz yapılamadı: {error}") from error

    marked = image_bgr
    if faces:
        marked = face_recognition.draw_faces(marked, faces)
    if objects:
        marked = object_detection.draw_objects(marked, objects)
    if marked is image_bgr:
        marked = image_bgr.copy()  # orijinal görsel hiçbir zaman değişmez

    analysis_id = None
    if save:
        try:
            analysis_id = database.save_analysis(
                image_name,
                analysis_type,
                face_results=[face.to_dict() for face in faces],
                object_results=objects,
                db_path=db_path,
            )
        except (ValueError, database.DatabaseError) as error:
            logger.error("Analiz kaydedilemedi (%s): %s", image_name, error)
            raise AnalysisError(
                f"Sonuçlar kaydedilemedi: {error}"
            ) from error

    logger.info(
        "Analiz tamamlandı (%s, %s): %d yüz, %d nesne",
        image_name, analysis_type, len(faces), len(objects),
    )
    return AnalysisOutput(
        analysis_type=analysis_type,
        marked_image=marked,
        objects=objects,
        faces=faces,
        analysis_id=analysis_id,
    )


def _save_failure(
    image_name: str, analysis_type: str, message: str, db_path: Path
) -> None:
    """Başarısız analizi kaydeder; kayıt da olmazsa yalnızca loglar."""
    try:
        database.save_failed_analysis(
            image_name, analysis_type, message, db_path=db_path
        )
    except (ValueError, database.DatabaseError):
        logger.exception("Başarısız analiz kaydedilemedi: %s", image_name)
