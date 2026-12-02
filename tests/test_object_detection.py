import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.object_detection import (
    MODEL_PATH,
    detect_objects,
    draw_objects,
    load_image,
)

# Test görseli depoda tests/assets klasöründe durur,
# böylece testler her bilgisayarda aynı dosyayla çalışır.
TEST_IMAGE = Path(__file__).parent / "assets" / "bus.jpg"

# Model dosyası GitHub'a yüklenmediği için yoksa bu testler atlanır.
requires_model = pytest.mark.skipif(
    not MODEL_PATH.is_file(),
    reason="yolo26n.pt proje ana klasöründe bulunamadı",
)


@requires_model
def test_detect_objects_returns_detections():
    """Geçerli bir görselde nesne tespiti yapılabilmeli."""
    results = detect_objects(str(TEST_IMAGE))

    assert isinstance(results, list)
    assert len(results) > 0

    for item in results:
        assert set(item.keys()) == {"label", "confidence", "box"}
        assert isinstance(item["label"], str)
        assert 0 <= item["confidence"] <= 1
        assert len(item["box"]) == 4


@requires_model
def test_detect_objects_finds_bus_and_person():
    """Test görselinde otobüs ve insan bulunmalı."""
    labels = {item["label"] for item in detect_objects(str(TEST_IMAGE))}

    assert "bus" in labels
    assert "person" in labels


@requires_model
def test_box_coordinates_are_valid():
    """Kutularda x1 < x2 ve y1 < y2 olmalı, değerler negatif olmamalı."""
    for item in detect_objects(str(TEST_IMAGE)):
        x1, y1, x2, y2 = item["box"]

        assert x1 < x2
        assert y1 < y2
        assert min(x1, y1, x2, y2) >= 0


@requires_model
def test_higher_confidence_filters_results():
    """Güven eşiği yükselince daha az (veya eşit) sonuç dönmeli."""
    all_results = detect_objects(str(TEST_IMAGE), min_confidence=0.25)
    strict_results = detect_objects(str(TEST_IMAGE), min_confidence=0.85)

    assert len(strict_results) <= len(all_results)
    assert all(item["confidence"] >= 0.85 for item in strict_results)


def test_detect_objects_missing_image():
    """Olmayan görsel için FileNotFoundError oluşmalı."""
    with pytest.raises(FileNotFoundError):
        detect_objects("olmayan_gorsel.jpg")


@pytest.mark.parametrize("bad_value", [-0.1, 1.5])
def test_invalid_confidence_raises(bad_value):
    """0-1 aralığı dışındaki güven eşiği ValueError vermeli."""
    with pytest.raises(ValueError):
        detect_objects(str(TEST_IMAGE), min_confidence=bad_value)


def test_corrupt_image_raises(tmp_path):
    """Görsel olmayan bir dosya ValueError vermeli."""
    fake_image = tmp_path / "bozuk.jpg"
    fake_image.write_text("bu bir resim değil", encoding="utf-8")

    with pytest.raises(ValueError):
        detect_objects(str(fake_image))


# --------------------------------------------------------------------------
# 4. hafta: uzantı kontrolü, numpy girdisi, çizim ve loglama
# --------------------------------------------------------------------------

FAKE_DETECTIONS = [
    {"label": "bus", "confidence": 0.88, "box": [10.0, 20.0, 120.0, 90.0]},
    {"label": "person", "confidence": 0.66, "box": [0.0, 0.0, 30.0, 60.0]},
]


@pytest.fixture
def blank_image():
    """640x480 boyutunda gri bir BGR görsel."""
    return np.full((480, 640, 3), 127, dtype=np.uint8)


@pytest.mark.parametrize("name", ["belge.pdf", "notlar.txt", "dosya"])
def test_unsupported_extension_raises(tmp_path, name):
    """İzin verilmeyen uzantılar ValueError vermeli (dosya var olsa bile)."""
    path = tmp_path / name
    path.write_bytes(b"icerik")

    with pytest.raises(ValueError):
        detect_objects(str(path))


def test_extension_check_is_case_insensitive(tmp_path):
    """BUS.JPG gibi büyük harfli uzantılar da kabul edilmeli."""
    upper = tmp_path / "BUS.JPG"
    upper.write_bytes(TEST_IMAGE.read_bytes())

    image = load_image(upper)
    assert image.ndim == 3


def test_load_image_returns_bgr_array():
    """load_image, 3 kanallı uint8 bir dizi döndürmeli."""
    image = load_image(TEST_IMAGE)

    assert isinstance(image, np.ndarray)
    assert image.dtype == np.uint8
    assert image.shape[2] == 3


@pytest.mark.parametrize(
    "bad_input",
    [
        np.zeros((10, 10), dtype=np.uint8),        # tek kanal
        np.zeros((0, 0, 3), dtype=np.uint8),       # boş
        np.zeros((10, 10, 4), dtype=np.uint8),     # 4 kanal
        None,
        123,
    ],
)
def test_invalid_array_raises(bad_input):
    """Geçersiz dizi ya da tür ValueError vermeli."""
    with pytest.raises(ValueError):
        detect_objects(bad_input)


@requires_model
def test_detect_objects_accepts_numpy_array():
    """Dosya yolu ve numpy dizisi aynı sonuçları vermeli."""
    from_path = detect_objects(str(TEST_IMAGE))
    from_array = detect_objects(load_image(TEST_IMAGE))

    assert len(from_array) == len(from_path)
    assert {d["label"] for d in from_array} == {d["label"] for d in from_path}


@requires_model
def test_blank_image_returns_empty_list(blank_image):
    """Nesne olmayan görselde boş liste dönmeli, hata olmamalı."""
    assert detect_objects(blank_image) == []


def test_draw_objects_does_not_modify_original(blank_image):
    """Çizim orijinal görseli değiştirmemeli, kopya üzerinde yapılmalı."""
    original = blank_image.copy()
    output = draw_objects(blank_image, FAKE_DETECTIONS)

    assert np.array_equal(blank_image, original)
    assert output.shape == blank_image.shape
    assert not np.array_equal(output, blank_image)


def test_draw_objects_draws_inside_box_area(blank_image):
    """Kutunun kenarındaki pikseller değişmiş olmalı."""
    output = draw_objects(blank_image, FAKE_DETECTIONS[:1])

    # Kutunun sağ kenarı (x=120), dikey ortası
    assert not np.array_equal(output[55, 120], blank_image[55, 120])


def test_draw_objects_with_no_detections(blank_image):
    """Tespit yoksa görselin aynısı (kopyası) dönmeli."""
    output = draw_objects(blank_image, [])

    assert np.array_equal(output, blank_image)
    assert output is not blank_image


def test_draw_objects_rejects_invalid_image():
    """Çizim fonksiyonu geçersiz görselde ValueError vermeli."""
    with pytest.raises(ValueError):
        draw_objects(np.zeros((10, 10), dtype=np.uint8), FAKE_DETECTIONS)


def test_corrupt_image_is_logged(tmp_path, caplog):
    """Bozuk görsel uyarı olarak loglanmalı."""
    fake_image = tmp_path / "bozuk.jpg"
    fake_image.write_text("bu bir resim değil", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="src.core.object_detection"):
        with pytest.raises(ValueError):
            detect_objects(str(fake_image))

    assert "Bozuk görsel" in caplog.text


def test_label_near_right_edge_stays_inside_image():
    """Sağ kenardaki kutunun etiketi görselin dışına taşmamalı."""
    image = np.full((100, 200, 3), 127, dtype=np.uint8)
    near_edge = [{"label": "person", "confidence": 0.9,
                  "box": [170.0, 40.0, 199.0, 99.0]}]
    output = draw_objects(image, near_edge)

    # Etiket sola kaydırıldığı için kutunun solundaki alan da boyanmalı
    assert not np.array_equal(output[25:35, 120:150], image[25:35, 120:150])
