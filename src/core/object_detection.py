"""YOLO ile nesne tespiti modülü.

Görseldeki nesneleri bulur, her nesne için etiket, güven skoru ve
(x1, y1, x2, y2) kutusunu döndürür. Sonuçlar database.save_analysis()
fonksiyonunun beklediği biçimdedir.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# Model dosyasının proje ana klasöründeki konumu
MODEL_PATH = Path(__file__).resolve().parents[2] / "yolo26n.pt"

# Varsayılan güven eşiği: bu değerin altındaki tespitler döndürülmez
DEFAULT_MIN_CONFIDENCE = 0.25

# Yüz modülü ve web arayüzüyle aynı izinli uzantılar
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)

# Çizim rengi (BGR): yüz kutularının yeşilinden ayırt edilsin diye turuncu
BOX_COLOR: tuple[int, int, int] = (0, 140, 255)
TEXT_COLOR: tuple[int, int, int] = (255, 255, 255)

_model: YOLO | None = None


def get_model() -> YOLO:
    """YOLO modelini yalnızca ilk çağrıda yükler."""
    global _model

    if _model is None:
        if not MODEL_PATH.is_file():
            logger.error("YOLO model dosyası bulunamadı: %s", MODEL_PATH)
            raise FileNotFoundError(
                f"YOLO model dosyası bulunamadı: {MODEL_PATH}"
            )
        _model = YOLO(str(MODEL_PATH))
        logger.info("YOLO modeli yüklendi: %s", MODEL_PATH.name)

    return _model


def load_image(image_path: str | Path) -> np.ndarray:
    """Görseli diskten BGR numpy dizisi olarak okur.

    Hatalar:
        ValueError: Uzantı desteklenmiyorsa veya dosya bozuksa.
        FileNotFoundError: Dosya yoksa.
    """
    path = Path(image_path)

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        logger.warning("Desteklenmeyen uzantı: %s", path.name)
        raise ValueError(f"Desteklenmeyen dosya uzantısı: {path.suffix}")

    if not path.is_file():
        logger.warning("Görsel bulunamadı: %s", path)
        raise FileNotFoundError(f"Görsel bulunamadı: {path}")

    # Dosya önce bayt olarak okunur; cv2.imread Türkçe karakterli
    # Windows yollarında sorun çıkarabilir. OpenCV, Pillow'un aksine
    # tanımadığı dosyada ek paket kurmaya çalışmaz.
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

    if image is None:
        logger.warning("Bozuk görsel: %s", path)
        raise ValueError(f"Görsel okunamadı veya bozuk: {path}")

    return image


def _validate_array(image: np.ndarray) -> None:
    """Dizinin dolu, 3 kanallı bir görsel olduğunu kontrol eder."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise ValueError(
            "Geçersiz görsel: dolu, 3 kanallı (BGR) bir numpy dizisi "
            "bekleniyor."
        )


def detect_objects(
    image: str | Path | np.ndarray,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> list[dict]:
    """Görseldeki nesneleri bulur.

    Args:
        image: Dosya yolu (str / Path) ya da OpenCV biçiminde BGR numpy
            dizisi. Streamlit'ten gelen RGB görsel önce BGR'ye
            çevrilmelidir:
            ``cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)``
        min_confidence: 0-1 arası güven eşiği.

    Returns:
        Her nesne için {"label", "confidence", "box": [x1, y1, x2, y2]}
        sözlüklerinden oluşan liste. Nesne yoksa boş liste.

    Hatalar:
        ValueError: Eşik 0-1 dışındaysa, uzantı desteklenmiyorsa,
            dosya bozuksa veya dizi geçersizse.
        FileNotFoundError: Görsel ya da model dosyası bulunamazsa.
    """
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence 0 ile 1 arasında olmalıdır.")

    if isinstance(image, (str, Path)):
        image = load_image(image)
    _validate_array(image)
    # Dilimlenmiş ([:, :, ::-1] gibi) diziler OpenCV'de hata verebilir
    image = np.ascontiguousarray(image)

    model = get_model()
    results = model(image, conf=min_confidence, verbose=False)

    detections = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            detections.append({
                "label": result.names[class_id],
                "confidence": float(box.conf[0]),
                "box": [float(value) for value in box.xyxy[0].tolist()],
            })

    if detections:
        logger.info("%d nesne bulundu.", len(detections))
    else:
        logger.info("Nesne bulunamadı.")

    return detections


def draw_objects(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Nesne kutularını ve etiketlerini görselin kopyası üzerine çizer.

    Orijinal görsel değiştirilmez. Etiket "bus 0.88" biçiminde yazılır.
    """
    _validate_array(image)
    output = image.copy()
    height, width = output.shape[:2]

    # Çizgi ve yazı kalınlığı görselin boyutuna göre ölçeklenir
    thickness = max(2, max(height, width) // 300)
    font_scale = max(0.5, max(height, width) / 1200)

    for item in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in item["box"])
        cv2.rectangle(output, (x1, y1), (x2, y2), BOX_COLOR, thickness)

        text = f"{item['label']} {item['confidence']:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        # Etiket kutunun üstüne; görselin dışına taşarsa içine yazılır
        top = y1 - text_h - baseline - 4
        if top < 0:
            top = y1
        # Sağ kenardan taşan etiket sola kaydırılır
        left = max(0, min(x1, width - text_w - 4))
        cv2.rectangle(
            output,
            (left, top),
            (left + text_w + 4, top + text_h + baseline + 4),
            BOX_COLOR,
            cv2.FILLED,
        )
        cv2.putText(
            output,
            text,
            (left + 2, top + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            TEXT_COLOR,
            1,
            cv2.LINE_AA,
        )

    return output
