import cv2
import mediapipe as mp
import time

# =====================================
# 1. INISIALISASI MEDIAPIPE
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
# 2. KONEKSI LANDMARK
# =====================================

koneksi = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

ujung_jari = [4, 8, 12, 16, 20]

# =====================================
# 3. MEMBUKA KAMERA
# =====================================

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

# =====================================
# 4. PROSES DETEKSI
# =====================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        berhasil, frame = kamera.read()

        if not berhasil:
            print("Gagal membaca kamera!")
            break

        frame = cv2.flip(frame, 1)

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

        jumlah_tangan = len(hasil.hand_landmarks)

        # =================================
        # 5. GAMBAR LANDMARK
        # =================================

        if hasil.hand_landmarks:

            for indeks, tangan in enumerate(hasil.hand_landmarks):

                # Gambar garis penghubung
                for awal, akhir in koneksi:

                    x1 = int(tangan[awal].x * frame.shape[1])
                    y1 = int(tangan[awal].y * frame.shape[0])

                    x2 = int(tangan[akhir].x * frame.shape[1])
                    y2 = int(tangan[akhir].y * frame.shape[0])

                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                # Gambar semua 21 titik
                for nomor, titik in enumerate(tangan):

                    x = int(titik.x * frame.shape[1])
                    y = int(titik.y * frame.shape[0])

                    warna = (
                        (0, 255, 255)
                        if nomor in ujung_jari
                        else (255, 150, 0)
                    )

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        warna,
                        -1
                    )

                # Label tangan
                label = f"Tangan {indeks + 1}"

                cv2.putText(
                    frame,
                    label,
                    (20, 40 + indeks * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        # =================================
        # 6. INFORMASI DETEKSI
        # =================================

        cv2.putText(
            frame,
            f"Jumlah tangan: {jumlah_tangan}/2",
            (20, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Virtual Piano AI - Hand Tracking",
            frame
        )

        # Tekan Q untuk keluar
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# =====================================
# 7. MENUTUP KAMERA
# =====================================

kamera.release()
cv2.destroyAllWindows()

print("Tes hand tracking selesai.")