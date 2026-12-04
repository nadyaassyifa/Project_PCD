import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================
# KONFIGURASI
# =====================================

MODEL_PATH = "hand_landmarker.task"

JUMLAH_TUTS = 14

NAMA_NOT = [
    "C4", "D4", "E4", "F4", "G4", "A4", "B4",
    "C5", "D5", "E5", "F5", "G5", "A5", "B5"
]

AREA_KIRI = 0.10
AREA_KANAN = 0.90
AREA_ATAS = 0.20
AREA_BAWAH = 0.85

# Ambang gerakan jari
AMBANG_TEKAN = 0.075
AMBANG_LEPAS = 0.025

# Penghalusan posisi
FAKTOR_SMOOTHING = 0.15

UJUNG_JARI = [4, 8, 12, 16, 20]

# Data setiap jari
data_jari = {}


# =====================================
# MEDIAPIPE HAND LANDMARKER
# =====================================

BaseOptions = python.BaseOptions

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

detector = vision.HandLandmarker.create_from_options(options)


# =====================================
# KAMERA
# =====================================

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    detector.close()
    exit()

print("Tes Press dan Release dimulai.")
print("Tekan Q untuk keluar.")


# =====================================
# FUNGSI MAPPING TUTS
# =====================================

def cari_tuts(x):

    if x < AREA_KIRI or x > AREA_KANAN:
        return None

    lebar = AREA_KANAN - AREA_KIRI

    indeks = int(
        (x - AREA_KIRI) / lebar * JUMLAH_TUTS
    )

    indeks = min(indeks, JUMLAH_TUTS - 1)

    return indeks


# =====================================
# PROGRAM UTAMA
# =====================================

while True:

    berhasil, frame = kamera.read()

    if not berhasil:
        print("Gagal membaca kamera.")
        break

    # Membalik kamera agar seperti cermin
    frame = cv2.flip(frame, 1)

    tinggi, lebar, _ = frame.shape

    # Konversi BGR ke RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    gambar_mp = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    waktu = time.monotonic_ns() // 1_000_000

    hasil = detector.detect_for_video(
        gambar_mp,
        waktu
    )

    # =================================
    # GAMBAR AREA TUTS
    # =================================

    x_kiri = int(AREA_KIRI * lebar)
    x_kanan = int(AREA_KANAN * lebar)

    y_atas = int(AREA_ATAS * tinggi)
    y_bawah = int(AREA_BAWAH * tinggi)

    cv2.rectangle(
        frame,
        (x_kiri, y_atas),
        (x_kanan, y_bawah),
        (255, 255, 255),
        2
    )

    lebar_area = x_kanan - x_kiri
    lebar_tuts = lebar_area / JUMLAH_TUTS

    for i in range(JUMLAH_TUTS):

        x1 = int(x_kiri + i * lebar_tuts)
        x2 = int(x_kiri + (i + 1) * lebar_tuts)

        cv2.rectangle(
            frame,
            (x1, y_atas),
            (x2, y_bawah),
            (180, 180, 180),
            1
        )

        cv2.putText(
            frame,
            NAMA_NOT[i],
            (x1 + 5, y_bawah - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

    # =================================
    # DETEKSI TANGAN DAN JARI
    # =================================

    jumlah_tangan = 0
    daftar_ditekan = []

    jari_terlihat = set()

    if hasil.hand_landmarks:

        jumlah_tangan = len(
            hasil.hand_landmarks
        )

        for nomor_tangan, landmarks in enumerate(
            hasil.hand_landmarks
        ):

            for nomor_jari, id_titik in enumerate(
                UJUNG_JARI
            ):

                titik = landmarks[id_titik]

                x = titik.x
                y = titik.y

                indeks_tuts = cari_tuts(x)

                kunci = (
                    nomor_tangan,
                    nomor_jari
                )

                jari_terlihat.add(kunci)

                # Jari di luar area piano
                if (
                    indeks_tuts is None
                    or y < AREA_ATAS
                    or y > AREA_BAWAH
                ):

                    data_jari.pop(kunci, None)
                    continue

                # =================================
                # INISIALISASI POSISI JARI
                # =================================

                if kunci not in data_jari:

                    data_jari[kunci] = {
                        "baseline": y,
                        "smooth_y": y,
                        "pressed": False,
                        "tuts": indeks_tuts
                    }

                data = data_jari[kunci]

                # =================================
                # SMOOTHING POSISI
                # =================================

                data["smooth_y"] = (
                    data["smooth_y"] *
                    (1 - FAKTOR_SMOOTHING)
                    +
                    y * FAKTOR_SMOOTHING
                )

                smooth_y = data["smooth_y"]

                baseline = data["baseline"]

                # =================================
                # DETEKSI PRESS
                # =================================

                if not data["pressed"]:

                    # Baseline mengikuti gerakan kecil
                    data["baseline"] = (
                        baseline * 0.90
                        +
                        smooth_y * 0.10
                    )

                    baseline = data["baseline"]

                    # Jari turun cukup jauh
                    if (
                        smooth_y >
                        baseline + AMBANG_TEKAN
                    ):

                        data["pressed"] = True

                        # Simpan tuts ketika ditekan
                        data["tuts"] = indeks_tuts

                        print(
                            "PRESS:",
                            NAMA_NOT[indeks_tuts]
                        )

                # =================================
                # DETEKSI RELEASE
                # =================================

                else:

                    if (
                        smooth_y <
                        baseline + AMBANG_LEPAS
                    ):

                        data["pressed"] = False

                        data["baseline"] = smooth_y

                        data["tuts"] = indeks_tuts

                        print(
                            "RELEASE:",
                            NAMA_NOT[indeks_tuts]
                        )

                # =================================
                # TAMPILAN JARI
                # =================================

                px = int(x * lebar)
                py = int(y * tinggi)

                if data["pressed"]:

                    warna = (0, 255, 0)
                    status = "PRESS"

                    daftar_ditekan.append(
                        NAMA_NOT[data["tuts"]]
                    )

                else:

                    warna = (0, 200, 255)
                    status = "READY"

                cv2.circle(
                    frame,
                    (px, py),
                    10,
                    warna,
                    -1
                )

                cv2.putText(
                    frame,
                    status,
                    (px + 10, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    warna,
                    2
                )

    # =================================
    # HAPUS DATA JARI YANG HILANG
    # =================================

    for kunci in list(data_jari.keys()):

        if kunci not in jari_terlihat:

            data_jari.pop(kunci, None)

    # =================================
    # INFORMASI LAYAR
    # =================================

    cv2.putText(
        frame,
        f"Tangan terdeteksi: {jumlah_tangan}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    teks = "Tuts ditekan: " + (
        ", ".join(sorted(set(daftar_ditekan)))
        if daftar_ditekan
        else "-"
    )

    cv2.putText(
        frame,
        teks,
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Virtual Piano - Press Release Test",
        frame
    )

    # Tekan Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =====================================
# SELESAI
# =====================================

kamera.release()

cv2.destroyAllWindows()

detector.close()

print("Program selesai.")