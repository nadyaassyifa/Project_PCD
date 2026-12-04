import cv2
import mediapipe as mp
import time

# =====================================
# 1. KONFIGURASI NADA PIANO
# =====================================

nama_tuts = [
    "C4", "D4", "E4", "F4", "G4", "A4", "B4",
    "C5", "D5", "E5", "F5", "G5", "A5", "B5"
]

JUMLAH_TUTS = len(nama_tuts)

# =====================================
# 2. INISIALISASI MEDIAPIPE
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

# =====================================
# 3. KONFIGURASI AREA PIANO
# =====================================

ujung_jari = [4, 8, 12, 16, 20]

# Area aktif pada kamera
AREA_KIRI = 0.10
AREA_KANAN = 0.90
AREA_ATAS = 0.20
AREA_BAWAH = 0.85

# =====================================
# 4. MEMBUKA KAMERA
# =====================================

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

print("Tes Key Mapping dimulai.")
print("Tekan Q untuk keluar.")

# =====================================
# 5. PROSES UTAMA
# =====================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        berhasil, frame = kamera.read()

        if not berhasil:
            print("Gagal membaca kamera!")
            break

        frame = cv2.flip(frame, 1)

        tinggi, lebar, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000

        hasil = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        # Salinan frame untuk tampilan
        tampilan = frame.copy()

        # =================================
        # 6. MENGGAMBAR AREA PEMETAAN
        # =================================

        x_kiri = int(lebar * AREA_KIRI)
        x_kanan = int(lebar * AREA_KANAN)
        y_atas = int(tinggi * AREA_ATAS)
        y_bawah = int(tinggi * AREA_BAWAH)

        cv2.rectangle(
            tampilan,
            (x_kiri, y_atas),
            (x_kanan, y_bawah),
            (255, 255, 0),
            2
        )

        lebar_area = x_kanan - x_kiri
        lebar_kolom = lebar_area / JUMLAH_TUTS

        # Garis dan label setiap tuts
        for i, nama in enumerate(nama_tuts):

            x = int(x_kiri + i * lebar_kolom)

            cv2.line(
                tampilan,
                (x, y_atas),
                (x, y_bawah),
                (255, 180, 0),
                1
            )

            cv2.putText(
                tampilan,
                nama,
                (x + 2, y_atas - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1
            )

        # =================================
        # 7. PEMETAAN UJUNG JARI
        # =================================

        jumlah_tangan = len(hasil.hand_landmarks)
        jumlah_jari = 0

        if hasil.hand_landmarks:

            for tangan in hasil.hand_landmarks:

                for titik_id in ujung_jari:

                    titik = tangan[titik_id]

                    x = int(titik.x * lebar)
                    y = int(titik.y * tinggi)

                    # Periksa apakah jari berada
                    # di dalam area pemetaan
                    di_area = (
                        x_kiri <= x < x_kanan
                        and y_atas <= y <= y_bawah
                    )

                    if di_area:

                        indeks = int(
                            (x - x_kiri) / lebar_kolom
                        )

                        indeks = max(
                            0,
                            min(indeks, JUMLAH_TUTS - 1)
                        )

                        nama = nama_tuts[indeks]
                        jumlah_jari += 1

                        warna = (0, 255, 255)

                        cv2.circle(
                            tampilan,
                            (x, y),
                            10,
                            warna,
                            -1
                        )

                        cv2.putText(
                            tampilan,
                            nama,
                            (x + 10, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 255),
                            2
                        )

                    else:

                        cv2.circle(
                            tampilan,
                            (x, y),
                            7,
                            (0, 0, 255),
                            -1
                        )

        # =================================
        # 8. INFORMASI
        # =================================

        cv2.putText(
            tampilan,
            f"Tangan terdeteksi: {jumlah_tangan}/2",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            tampilan,
            f"Jari dalam area: {jumlah_jari}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            tampilan,
            "Arahkan ujung jari ke kolom nada",
            (20, tinggi - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Virtual Piano AI - Key Mapping",
            tampilan
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# =====================================
# 9. MENUTUP PROGRAM
# =====================================

kamera.release()
cv2.destroyAllWindows()

print("Tes Key Mapping selesai.")