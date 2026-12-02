# yms301-yuz-ve-nesne-tanima

Bu proje, Python ve görüntü işleme teknikleri kullanılarak geliştirilen bir yüz ve nesne tanıma sistemidir.

## Proje Hakkında
Sistem, kullanıcı tarafından verilen görüntüleri analiz ederek görüntü içerisindeki yüzleri ve belirlenen nesneleri tespit etmeyi ve tanımayı amaçlamaktadır. Proje kapsamında görüntü işleme, yüz tanıma ve nesne tespiti yöntemleri kullanılacaktır.

## Hızlı Başlangıç

Aşağıdaki adımlar Windows PowerShell içindir ve proje ana klasöründe çalıştırılır. Ekipte ortak sürüm **Python 3.14**'tür.

**1. Depoyu indirin ve sanal ortamı kurun**

```powershell
git clone https://github.com/cemrezeyno/yms301-yuz-ve-nesne-tanima.git
cd yms301-yuz-ve-nesne-tanima
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`Activate.ps1` çalışmazsa önce `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` komutunu çalıştırın. `ultralytics` paketi PyTorch'u da kurduğu için ilk kurulum uzun sürebilir.

**2. Model dosyalarını indirin**

Model dosyaları büyük olduğu için depoda yoktur (`.gitignore`). PowerShell'de `curl` değil `curl.exe` yazılmalıdır:

```powershell
mkdir models
curl.exe -L -o models\face_detection_yunet_2023mar.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl.exe -L -o models\face_recognition_sface_2021dec.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
curl.exe -L -o yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
```

| Dosya | Konum | Boyut (bayt) |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | `models/` | 232 589 |
| `face_recognition_sface_2021dec.onnx` | `models/` | 38 696 353 |
| `yolo26n.pt` | proje ana klasörü | 5 544 453 |

**3. Uygulamayı çalıştırın**

```powershell
streamlit run main.py
```

Tarayıcıda `http://localhost:8501` açılır. Veritabanı (`data/project.db`) ilk açılışta otomatik oluşturulur. Kapatmak için terminalde `Ctrl+C`.

**4. Testleri çalıştırın**

```powershell
python -m pytest
```

Model dosyaları yoksa modele ihtiyaç duyan testler hata vermez, atlanır (skipped).

## Mimari

Her bileşen ayrı bir dosyadadır. `main.py` yalnızca uygulamayı başlatır; arayüz modüllere doğrudan bağlanmaz, ortak akış `src/core/analysis.py` üzerinden yürür. Veritabanına yalnızca `src/data/database.py` erişir.

```mermaid
flowchart LR
    U([Kullanıcı]) --> M[main.py]
    M --> W[Web arayüzü<br/>src/web/app.py]
    W -->|Analiz et| A[Ortak analiz akışı<br/>src/core/analysis.py]
    A --> F[Yüz tespiti<br/>face_recognition.py<br/>YuNet]
    A --> FM[Kişi eşleştirme<br/>face_matching.py<br/>SFace]
    A --> O[Nesne tespiti<br/>object_detection.py<br/>YOLO]
    W -->|Kişi ekle| FM
    A -->|kaydet| D[Veritabanı katmanı<br/>src/data/database.py]
    FM -->|kayıtlı yüzler| D
    W -->|Geçmiş, Kişiler| D
    D <--> DB[(SQLite<br/>data/project.db)]
```

```
yms301-yuz-ve-nesne-tanima/
├── main.py                     # Giriş noktası (yalnızca başlatır)
├── src/
│   ├── core/
│   │   ├── analysis.py         # Ortak analiz akışı
│   │   ├── face_recognition.py # Yüz tespiti (YuNet)
│   │   ├── face_matching.py    # Yüz embedding ve kişi eşleştirme (SFace)
│   │   └── object_detection.py # Nesne tespiti (YOLO)
│   ├── data/
│   │   └── database.py         # SQLite veritabanı katmanı
│   └── web/
│       └── app.py              # Streamlit arayüzü (Analiz, Geçmiş, Kişiler)
├── tests/                      # pytest testleri ve test görseli
├── docs/                       # Yöntem notları ve ekran görüntüleri
├── models/                     # ONNX yüz modelleri (depoda yok)
└── data/                       # project.db (çalışınca oluşur, depoda yok)
```

**Bir analizin yolu:** Kullanıcı görsel yükler → `app.py` dosyayı doğrular (uzantı, boyut, bozuk dosya) → `run_analysis()` seçilen türe göre yüzleri bulup kayıtlı kişilerle eşleştirir ve/veya nesneleri tespit eder → kutular görselin kopyasına çizilir → sonuçlar tek işlemde veritabanına yazılır → ekranda işaretli görsel ve tablolar gösterilir. Hata olursa analiz "başarısız" olarak kaydedilir ve kullanıcıya anlaşılır bir mesaj gösterilir.

**Verimlilik:** Modeller yalnızca ilk kullanımda bir kez yüklenir; veritabanı uygulama açılışında bir kez hazırlanır; sonuç tablolarında analiz numarasına göre indeks vardır.

**Gizlilik:** Yalnızca izni alınmış kişiler eklenir. Kişi fotoğrafları saklanmaz, yalnızca yüz embedding'i kaydedilir; kişi silinince embedding'i de silinir. Veritabanı, model dosyaları ve sanal ortam depoya eklenmez.

## Ekran Görüntüleri

**Analiz:** Yüzler yeşil, nesneler turuncu kutuyla işaretlenir; altında yüz ve nesne tabloları gösterilir.

![Analiz sonucu](docs/images/analiz.png)

**Geçmiş:** Özet sayılar, en sık bulunan nesneler ve tanınan kişiler, filtre, arama, CSV indirme ve analiz ayrıntıları.

![Analiz geçmişi](docs/images/gecmis.png)

**Kişiler:** Ad, isteğe bağlı yüz fotoğrafı ve izin onayıyla kişi ekleme; aktif/pasif yapma, yüz örneği ekleme ve silme.

![Kişiler](docs/images/kisiler.png)

## Kullanılan Teknolojiler
- Python 3.14
- Streamlit (web arayüzü)
- OpenCV: YuNet (yüz tespiti) ve SFace (yüz tanıma)
- Ultralytics YOLO (nesne tespiti)
- SQLite (veritabanı)
- pytest (testler)

## YOLO Nesne Tespiti Modülü

Proje kapsamında geliştirilen YOLO modülü, verilen görüntülerdeki nesneleri tespit eder ve her tespit için aşağıdaki bilgileri döndürür:

Nesne etiketi: Tespit edilen nesnenin sınıfı.

Güven skoru: Modelin tespit sonucuna ilişkin güven değeri.

Koordinatlar: Tespit edilen nesnenin sınırlayıcı kutusunun x1, y1, x2, y2 koordinatları.

Modül dosyası:

src/core/object_detection.py

Modülün özellikleri:

- Girdi olarak dosya yolu ya da OpenCV biçiminde (BGR) numpy dizisi kabul eder.
- YOLO modeli yalnızca ilk kullanımda bir kez yüklenir.
- `draw_objects()` ile tespit edilen nesneler görselin üzerinde kutu ve etiketle (ör. `bus 0.88`) işaretlenir. Yüz kutuları yeşil, nesne kutuları turuncu çizilir.
- Tüm önemli olaylar (model yükleme, bulunan nesne sayısı, hatalı girdiler) `logging` ile kaydedilir.

## Kurulum

Ekipte ortak sürüm olarak **Python 3.14** kullanılır. Farklı sürümlerde bağımlılıklar (PyTorch, Ultralytics) sorun çıkarabilir.

Projeyi bilgisayarınıza indirdikten sonra proje ana klasöründe bir Python sanal ortamı oluşturun ve etkinleştirin.

Windows PowerShell:

py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

YOLO model dosyası yolo26n.pt, modülün beklediği şekilde proje ana klasöründe bulunmalıdır. Model dosyası GitHub deposuna eklenmez; ilk kurulumda ayrıca edinilmesi gerekir.

## Kullanım

Proje ana klasöründe aşağıdaki komutla nesne tespiti fonksiyonu çalıştırılabilir:

python -c "from src.core.object_detection import detect_objects; print(detect_objects('tests/assets/bus.jpg'))"

Görsel yolu yerine analiz edilecek herhangi bir görüntünün yolu kullanılabilir. İsteğe bağlı `min_confidence` parametresi (varsayılan 0.25) bu değerin altındaki tespitleri eler:

detect_objects('tests/assets/bus.jpg', min_confidence=0.5)

Fonksiyon, her tespit için label, confidence ve box alanlarını içeren bir liste döndürür. Nesne bulunamazsa boş liste döner.

Görsel bellekteyse (ör. Streamlit'ten gelen yükleme) doğrudan numpy dizisi verilebilir. Streamlit görseli RGB verdiği için önce BGR'ye çevrilmelidir:

```python
import cv2
import numpy as np
from src.core.object_detection import detect_objects, draw_objects

bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
detections = detect_objects(bgr)
marked = draw_objects(bgr, detections)  # orijinal görsel değişmez
```

Desteklenen uzantılar: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` (yüz modülü ve web arayüzüyle aynı).

Hata durumları:

- Görsel ya da model dosyası bulunamazsa `FileNotFoundError` oluşur.
- Uzantı desteklenmiyorsa `ValueError` oluşur.
- Dosya geçerli bir görsel değilse (bozuk veya farklı türde dosya) `ValueError` oluşur.
- Numpy dizisi boşsa ya da 3 kanallı değilse `ValueError` oluşur.
- `min_confidence` 0 ile 1 arasında değilse `ValueError` oluşur.

## Testler

Test araçları requirements.txt ile birlikte kurulur. Testleri çalıştırmak için:

python -m pytest tests/test_object_detection.py -v

Testler depodaki `tests/assets/bus.jpg` görselini kullanır. Model dosyası (yolo26n.pt) proje ana klasöründe yoksa, modele ihtiyaç duyan testler hata vermek yerine atlanır (skipped).

YOLO modülü için uygulanan testler:

- Geçerli bir görüntüden doğru biçimde sonuç döndürülmesi
- Test görselinde otobüs ve insan bulunması
- Kutu koordinatlarının geçerli olması (x1 < x2, y1 < y2, negatif değer yok)
- Güven eşiği yükseltildiğinde sonuçların filtrelenmesi
- Dosya yolu ve numpy dizisiyle aynı sonucun alınması
- Nesne olmayan görselde boş liste dönmesi
- Görüntü bulunamadığında FileNotFoundError oluşması
- Geçersiz güven eşiğinde, desteklenmeyen uzantıda, bozuk dosyada ve geçersiz dizide ValueError oluşması
- Büyük harfli uzantıların (ör. `.JPG`) kabul edilmesi
- Çizimin orijinal görseli değiştirmemesi ve kutuları doğru yere çizmesi
- Bozuk görselin loglanması

## Veritabanı Katmanı

Uygulamanın tüm verisi SQLite ile `data/project.db` dosyasında tutulur.
Kayıtlı kişiler, yapılan analizler ve bu analizlerde bulunan yüz ve nesne sonuçları burada saklanır.
Diğer modüller veritabanına doğrudan SQL yazmaz; tüm işlemler `database.py` içindeki fonksiyonlarla yapılır.

### Tablolar

```mermaid
erDiagram
    persons ||--o{ face_results : "eşleşir"
    analyses ||--o{ face_results : "içerir"
    analyses ||--o{ object_results : "içerir"

    persons {
        int person_id PK
        text name
        text created_at
        int is_active
    }
    analyses {
        int analysis_id PK
        text image_name
        text analysis_type "face / object / both"
        text created_at
        text status "success / failed"
        text error_message
    }
    face_results {
        int face_result_id PK
        int analysis_id FK
        int person_id FK "NULL = Bilinmeyen kişi"
        real confidence
        int x1
        int y1
        int x2
        int y2
    }
    object_results {
        int object_result_id PK
        int analysis_id FK
        text label
        real confidence
        int x1
        int y1
        int x2
        int y2
    }
```

| Tablo | İçerik |
|---|---|
| `persons` | İzinli kayıtlı kişiler: ad, kayıt tarihi, aktif/pasif durumu |
| `analyses` | Her analiz: görsel adı, analiz türü, durum ve varsa hata mesajı |
| `face_results` | Bulunan yüzler: kutu konumu, güven skoru, eşleşen kişi |
| `object_results` | Bulunan nesneler: etiket (`label`), güven skoru, kutu konumu |

### Kutu koordinatları

Yüz ve nesne kutuları, YOLO modülüyle aynı şekilde `x1, y1, x2, y2` olarak saklanır:
`(x1, y1)` kutunun sol üst köşesi, `(x2, y2)` sağ alt köşesidir. Değerler piksel cinsindendir.

`save_analysis()` sonuçları şu formatta bekler; kutu liste veya sözlük olarak verilebilir:

```python
# Nesne sonucu (detect_objects() çıktısıyla aynı alanlar)
{"label": "bus", "confidence": 0.91, "box": [22, 231, 805, 756]}

# Yüz sonucu (person_id None ise "Bilinmeyen kişi")
{"person_id": 3, "confidence": 0.87, "box": {"x1": 10, "y1": 20, "x2": 60, "y2": 80}}
```

Ondalıklı koordinatlar kayıt sırasında tam sayıya yuvarlanır.

### Veri kuralları

- Bir analiz silinince ona ait tüm yüz ve nesne sonuçları da silinir (`ON DELETE CASCADE`).
- Bir kişi silinince eski yüz sonuçları korunur ve "Bilinmeyen kişi" olarak görünür (`ON DELETE SET NULL`).
- Güven skorları 0 ile 1 arasında olmalıdır.
- Kutu koordinatları negatif olamaz; `x2 ≥ x1` ve `y2 ≥ y1` olmalıdır.
- Analiz türü yalnızca `face`, `object` veya `both` olabilir.
- Bir analiz ve tüm sonuçları tek işlemde (transaction) kaydedilir. Sonuçlardan biri hatalıysa hiçbiri kaydedilmez.
- Kayıt zamanları (`created_at`) UTC olarak tutulur.

### Fonksiyonlar

| Fonksiyon | Görevi |
|---|---|
| `initialize_database()` | Tablolar yoksa oluşturur |
| `add_person(name, face_embedding=None)` | Kişi ekler, `person_id` döndürür |
| `get_person(person_id)` | Kişiyi getirir, yoksa `None` |
| `list_persons(only_active=True)` | Kişileri ada göre sıralı listeler |
| `set_person_active(person_id, is_active)` | Kişiyi silmeden pasif/aktif yapar |
| `delete_person(person_id)` | Kişiyi tamamen siler (izin geri çekildiğinde) |
| `save_analysis(image_name, analysis_type, face_results, object_results)` | Başarılı analizi sonuçlarıyla kaydeder, `analysis_id` döndürür |
| `save_failed_analysis(image_name, analysis_type, error_message)` | Başarısız analizi hata mesajıyla kaydeder |
| `set_face_embedding()`, `get_face_embedding()`, `clear_face_embedding()` | Kişinin yüz embedding'ini kaydeder, okur, siler |
| `get_known_face_embeddings()` | Eşleştirme için aktif ve embedding'i olan kişileri getirir |
| `get_analysis_history(limit=50, analysis_type=None, image_query=None)` | Geçmişi en yeniden eskiye, yüz/nesne sayılarıyla getirir; görsel adına göre aranabilir |
| `get_statistics(top_n=5)` | Toplam/hatalı analiz, bulunan yüz/nesne sayıları, en sık nesneler ve tanınan kişiler |
| `get_analysis_details(analysis_id)` | Tek bir analizin tüm sonuçlarını getirir |
| `delete_analysis(analysis_id)` | Analizi ve sonuçlarını siler |

Hatalı girdilerde `ValueError`, SQLite kaynaklı hatalarda `DatabaseError` fırlatılır.
Tüm işlemler `logging` ile loglanır.

### Testler

```powershell
pytest tests/test_database.py -v
```

Her test geçici bir veritabanı kullanır, gerçek `data/project.db` etkilenmez.
66 test şunları kontrol eder:

- tabloların oluşması, yabancı anahtarların açık olması, açılamayan dosyada anlaşılır hata,
- kişi ekleme, listeleme, pasif yapma ve silme; yüz embedding'inin kaydı, boyut kontrolü ve gizlenmesi,
- yüz ve nesne sonuçlarıyla analiz kaydı,
- kutunun liste veya sözlük olarak verilebilmesi ve ondalıklı değerlerin yuvarlanması,
- hatalı girdilerin reddedilmesi (geçersiz tür, skor, etiket, kutu, embedding),
- hatalı kayıtta tüm işlemin geri alınması (500 sonuçluk kayıtta tek hatalı sonuç dahil),
- eski tablo yapısındaki veritabanının fark edilmesi ve güncellenmesi,
- geçmişin sırası, sayıları, filtreleri ve görsel adına göre arama (`%` ve `_` düz karakter sayılır, SQL enjeksiyonuna karşı güvenli),
- istatistiklerin doğruluğu (silinen kişinin yüzleri "Bilinmeyen kişi" sayılır),
- sonuç sorgularının indeks kullanması ve kayıtların yeniden açılışta korunması,
- analiz silinince sonuçların da silinmesi.

### Web arayüzündeki veritabanı ekranları

- **Geçmiş:** Üstte özet sayılar (analiz, hatalı, bulunan yüz ve nesne) ve en sık bulunan nesneler/tanınan kişiler. Türe göre filtre, görsel adında arama, tabloyu Excel'de açılan CSV olarak indirme ve seçilen analizin ayrıntıları.
- **Kişiler:** Ad, yüz fotoğrafı ve izin onayıyla kişi ekleme. Fotoğraf saklanmaz, yalnızca yüz embedding'i kaydedilir. Fotoğrafta tam bir yüz olmalı ve bu yüz başka birine kayıtlı olmamalıdır. Kayıtlı kişinin yüz örneği sonradan eklenebilir, güncellenebilir veya silinebilir.

## Yüz Tanıma Modülü

**Durum:** Yüz tespiti, embedding çıkarma, kişi eşleştirme ve fotoğraftan kişi kaydı tamamlandı; web arayüzüne bağlı.

### Yöntem
- Yüz tespiti: OpenCV YuNet (ONNX), `src/core/face_recognition.py`
- Kişi tanıma: OpenCV SFace (ONNX, 128 boyutlu embedding) ve kosinüs benzerliği, `src/core/face_matching.py`
- Ayrıntılı gerekçe: [docs/face_method.md](docs/face_method.md)

### Model dosyaları
Model dosyaları depoya eklenmez. `models/` klasörüne elle indirilir:

```powershell
mkdir models
curl.exe -L -o models\face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl.exe -L -o models\face_recognition_sface_2021dec.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

### Kullanım
```python
from src.core.face_recognition import analyze
from src.core.face_matching import enroll_person, identify_faces
from src.data.database import get_known_face_embeddings

faces = analyze("gorsel.jpg")      # yalnızca tespit (dosya yolu veya BGR numpy)
person_id = enroll_person("Ad Soyad", bgr_image)   # tek yüzlü fotoğraftan kayıt
results = identify_faces(bgr_image, get_known_face_embeddings())
for face in results:
    print(face.name, face.person_id, face.to_dict())
```

- `FaceResult.box` biçimi `(x, y, genişlik, yükseklik)`, `to_dict()` ise veritabanının beklediği `[x1, y1, x2, y2]` biçimini üretir.
- Kayıtlı kişi eşleşirse `name` ve `person_id` dolar, eşleşmezse "Bilinmeyen kişi" ve `None` kalır.
- Dosya yoksa `FileNotFoundError`, geçersiz uzantı veya bozuk görselde `ValueError` oluşur.

### Web'den kişi ekleme
`streamlit run main.py` ile uygulamayı açın. **Kişiler** sayfasında açık izin kutusunu işaretleyip isteğe bağlı olarak tek yüzlü bir fotoğraf yükleyin. Fotoğraf varsa yalnızca yüz embedding'i kaydedilir (fotoğraf saklanmaz); fotoğrafsız eklenen kişi tanınmaz. Aynı yüz ikinci kez kaydedilmez ("Bu yüz zaten kayıtlı"), görselde 0 ya da birden fazla yüz varsa kayıt reddedilir.

### Testler
```powershell
python -m pytest tests/test_face_recognition.py tests/test_face_matching.py -v
```
Testler `models/` içindeki ONNX dosyalarına ihtiyaç duyar. Tüm testler Python 3.14.6 ile çalıştırılmıştır. Python 3.15'te bazı paketlerin hazır sürümü olmadığı için 3.14 önerilir. Gereksinimlerde `opencv-python<5` kullanılır.

### Önemli bulgular
- YuNet çok büyük görsellerde (örn. 2048 px) güven skorunu düşürüyor. Bu yüzden görselin uzun kenarı yaklaşık 640 piksele küçültülüp tespit yapılıyor, kutular orijinal boyuta geri ölçekleniyor.
- Eşleşme eşiği (kosinüs 0.363) OpenCV'nin önerisidir. Aynı kişinin iki fotoğrafında 0.67 ölçüldü; farklı kişiler için eşik henüz gerçek veriyle doğrulanmadı. Çok benzeyen iki kişi yanlışlıkla "zaten kayıtlı" sayılabilir.

### Veri güvenliği
Yalnızca izni alınmış kişilerin görselleri kullanılır. Fotoğraflar depoya eklenmez ve saklanmaz, yalnızca embedding tutulur. Biyometrik veri ve `data/*.db` dosyası Git'e girmez.

## Web Uygulaması ve Ortak Analiz Akışı

Uygulamayı başlatmak için proje ana klasöründe:

streamlit run main.py

Tarayıcıda açılan Analiz sayfasında görsel yüklenir, analiz türü (yüz, nesne veya ikisi) seçilir ve **Analiz et** düğmesine basılır. Sonuçta yüzlerin yeşil, nesnelerin turuncu kutuyla işaretlendiği görsel ve bulunan yüz / nesne tabloları gösterilir. Her analiz veritabanına kaydedilir.

Arayüz modüllere doğrudan bağlanmaz; tüm akış `src/core/analysis.py` içindeki `run_analysis()` fonksiyonundadır:

1. Seçilen türe göre `face_matching.identify_faces()` (yüz tespiti ve kayıtlı kişilerle eşleştirme) ve/veya `object_detection.detect_objects()` çalıştırılır.
2. Kutular `draw_faces()` ve `draw_objects()` ile görselin kopyasına çizilir.
3. Sonuçlar `database.save_analysis()` ile tek işlemde kaydedilir.
4. Bir modül hata verirse analiz `save_failed_analysis()` ile "başarısız" olarak kaydedilir ve kullanıcıya anlaşılır bir hata mesajı gösterilir.

Akışın testleri model dosyası gerektirmez (modeller testte sahte fonksiyonlarla değiştirilir):

python -m pytest tests/test_analysis.py -v

### Uçtan uca testler

`tests/test_end_to_end.py`, sahte fonksiyon kullanmadan gerçek modellerle (YOLO + YuNet) tüm zinciri test eder: görsel → yüz ve nesne tespiti → çizim → veritabanı kaydı → geçmişten geri okuma. Kontrol edilenler:

- `bus.jpg`'de otobüs, en az iki insan ve en az bir yüz bulunması
- Her yüzün bir insan kutusunun içinde olması (iki modelin tutarlılığı)
- Ekranda görülen sonuçların veritabanından aynen geri okunması
- Yalnızca seçilen modülün çalışması ve doğru analiz türüyle kaydedilmesi
- Boş görselde hatasız, sonuçsuz kayıt
- Modellerin tekrar yüklenmemesi

Model dosyalarından biri yoksa bu testler atlanır (skipped).

python -m pytest tests/test_end_to_end.py -v

### Arayüz uçtan uca testleri

`tests/test_ui_end_to_end.py`, kullanıcının ekranda yaptığı işlemleri gerçek modellerle baştan sona dener (Streamlit AppTest ile, tarayıcı açmadan):

- Görsel yükleyip **Analiz et**'e basınca sonuç tablolarının gösterilmesi ve analizin kaydedilmesi
- Kaydedilen analizin Geçmiş sayfasında ve özet sayılarda görünmesi
- Yalnızca nesne analizi seçilince yüz modülünün çalışmaması
- Bozuk dosyada hata mesajı gösterilmesi ve hiçbir şey kaydedilmemesi
- Fotoğrafla eklenen kişinin analizde adıyla tanınması
- Aynı yüzün ikinci kez, çok yüzlü fotoğrafın ise hiç kaydedilmemesi
- Sonradan yüz örneği eklenen kişinin tanınması, pasif yapılan kişinin tanınmaması
- Ekranda görülen sonuçların veritabanındakilerle aynı olması

Kayıt için kullanılan tek yüzlü fotoğraf test sırasında depodaki görselden bellekte kırpılır; depoya yüz fotoğrafı eklenmez.

python -m pytest tests/test_ui_end_to_end.py -v

## Proje Ekibi
- Zeynep Cemre KELEŞ
- Melike KAYA
- Nazar DEMİR
