# Yüz Tanıma Yöntemi

## Durum
Yüz tespiti, embedding çıkarma, kişi eşleştirme ve fotoğraftan kişi kaydı tamamlandı ve web arayüzüne bağlandı.

## Seçilen yöntem
- Yüz tespiti: OpenCV YuNet (ONNX), `src/core/face_recognition.py`
- Kişi tanıma: OpenCV SFace (ONNX), `src/core/face_matching.py`. YuNet'in verdiği 5 yüz noktasıyla yüz hizalanır (`alignCrop`), 128 boyutlu embedding çıkarılır (`feature`) ve kayıtlı kişilerle kosinüs benzerliğiyle karşılaştırılır.

## Neden bu yöntem?
- Proje zaten OpenCV kullanıyor; TensorFlow veya dlib gibi ağır bağımlılık gerekmiyor.
- Windows'ta kurulum sorunsuz (cmake gerekmez).
- Hızlı çalışıyor, verimlilik kriterine uygun.

## Alternatifler
- face_recognition (dlib): kurulum zahmetli.
- DeepFace: TensorFlow bağımlılığı ağır.

## Denemeler ve bulgular

### Tespit
- Tam çözünürlüklü görselde (2048 piksel) skor 0.65'te kaldı, yüz bulunamadı.
- Görsel uzun kenarı 320-960 piksele küçültülünce skor 0.92-0.94 oldu.
- Karar: Görsel uzun kenarı ~640 piksele küçültülüyor, kutular ve yüz noktaları orijinal boyuta geri ölçekleniyor.

### Model yükleme
- Modeller OneDrive altındaki Türkçe karakterli bir yolda dosya yolundan açılırken OpenCV "Can't read ONNX file" hatası verdi, aynı dosya Python ile sorunsuz okunuyordu.
- Karar: Her iki model de bayt olarak okunup OpenCV'ye bellekten veriliyor. Bu her yolda çalışıyor. Hatanın kesin sebebi (Türkçe karakter mi, OneDrive mı) doğrulanmadı.
- Modeller yalnızca ilk çağrıda yükleniyor, sonraki analizlerde yeniden yüklenmiyor.

### Eşleştirme ve kayıt
- Eşleşme eşiği: kosinüs 0.363 (OpenCV'nin SFace için önerisi). Eşik altında sonuç "Bilinmeyen kişi" olur.
- Aynı kişinin iki farklı fotoğrafında benzerlik 0.67 ölçüldü.
- Farklı kişiler için eşik henüz gerçek veriyle doğrulanmadı. Çok benzeyen iki kişi yanlışlıkla eşleşebilir.
- Kayıt (`enroll_person`): görselde tam 1 yüz olmalı; aynı yüz ikinci kez kaydedilmez ("Bu yüz zaten kayıtlı").

### Ortam
- Ekipte ortak sürüm Python 3.14. Python 3.15'te bir paketin hazır sürümü olmadığı için derleme hatası alındı.
- OpenCV 5.0.0 ve 4.14.0 aynı sonucu verdi. 5.0 ek uyarı mesajı çıkardığı için `opencv-python<5` tercih edildi.
- Temiz bir klasöre sıfırdan kurulumda torch 2.16.0'ın DLL'i Windows Akıllı Uygulama Denetimi'nde engellendi. `requirements.txt`'e `torch<2.16` eklendi; torch 2.15.0 ile temiz kurulumda 204 testin tamamı geçti.

## Veri güvenliği
- Yalnızca izni alınmış kişilerin görselleri kullanılır. Web'de kişi eklerken açık izin kutusu zorunludur.
- Fotoğraflar saklanmaz; veritabanında yalnızca yüz embedding'i tutulur.
- Test fotoğrafları, model dosyaları ve `data/*.db` depoya eklenmez.
