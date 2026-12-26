# MotionTrack Pro — Çoklu Kişi Poz Tespiti ve Biyomekanik Eklem Açısı Analizi

**MotionTrack Pro**, video dosyaları ve canlı kamera görüntüleri üzerinden **çoklu kişi tespiti**, **iskelet/poz tahmini** ve **biyomekanik eklem açısı analizi** gerçekleştiren tam kapsamlı bir bilgisayarlı görü ve sinyal işleme web uygulamasıdır.

---

## Temel Özellikler

- **Çoklu Kişi Tespiti (YOLOv8):** Video karelerindeki kişileri (`person` sınıfı) gerçek zamanlı olarak tespit eder ve her kişi için ayrı ROI (ilgi alanı) çıkarır.
- **Poz Tahmini (MediaPipe Pose):** Tespit edilen her kişi üzerinde vücut eklem noktalarını (landmark) çıkarır ve görselleştirir.
- **8 Eklem İçin Açı Hesaplama:** Sağ/sol dirsek, diz, omuz ve kalça açılarını 3 nokta vektör geometrisiyle derece cinsinden hesaplar ve zaman damgalı CSV olarak kaydeder.
- **Sinyal Filtreleme & Tepe Noktası Analizi (SciPy):**
  - **Savitzky-Golay (Moving Average)** ve **Gaussian** filtreleri ile gürültü azaltma
  - `find_peaks` ile tepe (`peaks`) ve dip (`valleys`) noktası tespiti
- **Biyomekanik Metrikler:**
  - Hareket Aralığı (**Range of Motion - RoM**)
  - Ortalama Açısal Hız (**Average Velocity**)
  - Hareket Düzgünlüğü (**Smoothness**)
  - Minimum / Maksimum / Ortalama açı ve Tepe sayısı
  - Landmark görünürlük skorlarına dayalı **Tespit Başarı Oranı (%)**
- **Web Arayüzü & Kamera Desteği:** Video yükleme (`.mp4`, `.mov`, `.avi`, `.webm` → otomatik `ffmpeg` dönüştürme) ve web kamerasından canlı kayıt alma.

---

## Mimari ve Teknoloji Yığını

| Katman | Teknolojiler |
|---|---|
| **Bilgisayarlı Görü & Poz** | Ultralytics YOLOv8 (`yolov8n.pt`), MediaPipe Pose, OpenCV |
| **Sinyal İşleme & Analiz** | SciPy (`savgol_filter`, `gaussian_filter1d`, `find_peaks`), NumPy, Pandas |
| **Görselleştirme** | Matplotlib |
| **Backend API** | Python, Flask, Flask-CORS |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |

---

## Kurulum ve Çalıştırma

1. Depoyu klonlayın ve backend dizinine geçin:
   ```bash
   git clone https://github.com/Edanurkoroglu/multi-person-pose-detection.git
   cd multi-person-pose-detection/backend
   ```

2. Sanal ortam oluşturup bağımlılıkları yükleyin:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

3. Uygulamayı başlatın (`yolov8n.pt` ilk çalıştırmada Ultralytics tarafından otomatik indirilir; `.webm` dönüştürme için sistemde `ffmpeg` bulunmalıdır):
   ```bash
   python app.py
   ```

4. Tarayıcıdan **`http://127.0.0.1:5000`** adresine gidin.

---

## API Uç Noktaları (Endpoints)

| Yöntem | Yol | Açıklama |
|---|---|---|
| `GET` | `/` | Ana web arayüzünü (`index.html`) sunar |
| `GET` | `/start_camera` | Kamera erişilebilirliğini kontrol eder |
| `POST` | `/capture_video` | Web kamerasından belirli sürede video kaydeder |
| `POST` | `/upload` | Video işler; çıktı videosu, eklem açısı CSV'si ve istatistikleri döner |
| `POST` | `/analyze` | Seçilen kişi ve ekleme filtre uygulayarak grafik ve biyomekanik metrik üretir |
| `GET` | `/outputs/<filename>` | İşlenmiş video ve CSV dosyalarını sunar |
| `GET` | `/analysis_results/<filename>` | Oluşturulan analiz grafiklerini sunar |
| `GET` | `/list_processed_outputs` | İşlenmiş video ve CSV dosyalarını listeler |

---

## Proje Yapısı

```text
├── backend/
│   ├── app.py                 # Flask API, YOLOv8 + MediaPipe video işleme ve SciPy analiz motoru
│   ├── requirements.txt       # Python bağımlılıkları
│   └── templates/
│       └── index.html         # Web arayüzü
├── .gitignore
└── README.md
```

---

## Geliştirici

**Edanur Köroğlu** — Yazılım Mühendisliği
