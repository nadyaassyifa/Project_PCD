# Virtual Piano – Hand Gesture Music

## Pengembangan Aplikasi Pengenalan Gestur Tangan untuk Menghasilkan Nada dan Chord Musik secara Real-Time Menggunakan MediaPipe

## Deskripsi Project

Virtual Piano merupakan aplikasi yang memungkinkan pengguna memainkan musik menggunakan gerakan tangan di depan webcam tanpa harus menggunakan keyboard piano secara langsung.

Aplikasi ini menggunakan teknologi Computer Vision untuk mendeteksi posisi tangan dan mengenali pola gestur jari. Gestur yang terdeteksi kemudian diterjemahkan menjadi nada melodi dan chord musik yang dapat didengar secara langsung.

Project ini dikembangkan menggunakan Python, OpenCV, dan MediaPipe Hand Landmarker.

## Fitur Utama

- **Real-Time Hand Detection:** Mendeteksi gerakan tangan secara langsung menggunakan webcam.
- **21 Hand Landmarks:** Menggunakan 21 titik landmark untuk mengetahui posisi bagian-bagian tangan.
- **Hand Gesture Recognition:** Mengenali tujuh pola gestur untuk menghasilkan nada melodi.
- **Two-Hand Interaction:** Menggunakan kedua tangan dengan fungsi berbeda:
  - Tangan kiri untuk menghasilkan chord.
  - Tangan kanan untuk memainkan melodi.
- **Major & Minor Chords:** Menghasilkan chord Major dan Minor berdasarkan kemiringan tangan.
- **Note Selection:** Memilih nada dasar mulai dari C sampai B.
- **Real-Time Audio:** Menghasilkan suara berdasarkan gestur yang terdeteksi.

## Teknologi yang Digunakan

| Teknologi | Kegunaan                                                   |
| --------- | ---------------------------------------------------------- |
| Python    | Bahasa pemrograman utama                                   |
| OpenCV    | Mengakses webcam dan menampilkan gambar                    |
| MediaPipe | Mendeteksi tangan dan menghasilkan landmark                |
| NumPy     | Membantu perhitungan numerik dan pembuatan gelombang suara |
| Pygame    | Mengelola dan memainkan audio                              |

## Cara Kerja Aplikasi

1. Webcam mengambil gambar tangan pengguna secara real-time.
2. OpenCV membaca gambar dari kamera.
3. MediaPipe Hand Landmarker mendeteksi tangan dan menghasilkan 21 titik landmark.
4. Program mengolah posisi landmark untuk mengenali pola gestur jari.
5. Tangan kiri digunakan untuk menentukan chord, sedangkan tangan kanan digunakan untuk menghasilkan melodi.
6. Program menentukan nada berdasarkan gestur dan nada dasar yang dipilih.
7. Pygame memainkan suara sesuai hasil pengenalan gestur.

## Struktur Project

```text
VirtualPiano/
│
├── assets/
│   ├── hand_landmarker.task
│   └── piano/
│       └── ogg/
│
├── outputs/
│
├── src/
│   └── hand_gesture_music.py
│
├── tests/
│   ├── tes_gesture.py
│   └── tes_piano.py
│
├── .gitignore
└── README.md
```

## Instalasi dan Menjalankan Project

### 1. Clone Repository

```bash
git clone (https://github.com/nadyaassyifa/Project_PCD.git)
```

Masuk ke folder project:

```bash
cd VirtualPiano
```

### 2. Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment menggunakan Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Library

```bash
pip install opencv-python mediapipe pygame-ce numpy
```

### 4. Menjalankan Aplikasi

```bash
python src/hand_gesture_music.py
```

Pastikan webcam dapat digunakan dan file model serta sampel suara tersedia di dalam folder `assets`.

## Model Deteksi Tangan

Project ini menggunakan **MediaPipe Hand Landmarker** sebagai model untuk mendeteksi tangan.

Model yang digunakan merupakan pretrained model, sehingga tidak dilakukan proses training dari awal. MediaPipe menghasilkan 21 landmark pada setiap tangan yang terdeteksi. Informasi tersebut kemudian diolah menggunakan aturan pengenalan gestur yang dibuat dalam program.

Dengan demikian, MediaPipe bertugas mendeteksi tangan, sedangkan proses pemetaan gestur menjadi nada dan chord dilakukan melalui logika program.

## Sistem Audio

Aplikasi menggunakan dua pendekatan untuk menghasilkan suara:

- **Melodi:** Menggunakan sampel suara piano berformat OGG.
- **Chord:** Dibuat secara sintetis menggunakan gelombang suara dengan bantuan NumPy.

Pygame digunakan untuk mengelola pemutaran suara tersebut.

## Catatan

- Aplikasi membutuhkan webcam untuk mendeteksi gerakan tangan.
- Pencahayaan dan posisi tangan dapat memengaruhi hasil deteksi.
- Gestur yang dikenali terbatas pada pola yang telah ditentukan dalam program.
- File model dan sampel audio harus tersedia agar aplikasi dapat berjalan.

## Pengembang

Project ini dikembangkan sebagai project pembelajaran dalam bidang Computer Vision dan pengenalan gestur tangan menggunakan Python.

**Project Name:** Virtual Piano – Hand Gesture Music

**Programming Language:** Python

**Main Framework:** MediaPipe

---

*Developed with Python, OpenCV, MediaPipe, NumPy, and Pygame.*
