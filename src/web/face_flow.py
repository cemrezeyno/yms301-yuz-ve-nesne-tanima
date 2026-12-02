"""Web arayüzü için yüz tanıma akışı (Streamlit'ten bağımsız)."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.core.face_matching import enroll_person, identify_faces
from src.core.face_recognition import FaceResult, draw_faces
from src.data.database import (
    DATABASE_PATH,
    get_known_face_embeddings,
    save_analysis,
    save_failed_analysis,
)

logger = logging.getLogger(__name__)


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Streamlit'in PIL (RGB) görselini OpenCV BGR dizisine çevirir."""
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """OpenCV BGR dizisini ekranda göstermek için RGB'ye çevirir."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def run_face_analysis(
    image: Image.Image,
    image_name: str,
    db_path: Path = DATABASE_PATH,
) -> tuple[np.ndarray, list[FaceResult]]:
    """Görseldeki yüzleri tanır, kutuları çizer ve sonucu kaydeder.

    Döndürür: (kutuları çizilmiş RGB görsel, FaceResult listesi).
    Hata olursa başarısız analiz olarak kaydedilir ve hata yeniden fırlatılır.
    """
    bgr = pil_to_bgr(image)
    try:
        known = get_known_face_embeddings(db_path)
        results = identify_faces(bgr, known)
    except Exception as error:
        logger.exception("Yüz analizi başarısız: %s", image_name)
        save_failed_analysis(image_name, "face", str(error), db_path=db_path)
        raise

    save_analysis(
        image_name, "face", [r.to_dict() for r in results], [], db_path=db_path
    )
    return bgr_to_rgb(draw_faces(bgr, results)), results


def register_person(
    name: str, image: Image.Image, db_path: Path = DATABASE_PATH
) -> int:
    """Fotoğraftan kişi kaydeder; hatalar ValueError olarak yükselir."""
    return enroll_person(name, pil_to_bgr(image), db_path=db_path)