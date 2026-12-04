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
# 2. MEMBUKA KAMERA
# =====================================

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    raise SystemExit

# =====================================
# 3. KONEKSI ANTAR LANDMARK
# =====================================

koneksi = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# Lima ujung jari
ujung_jari = [4, 8, 12, 16, 20]

print("================================")
print(" VIRTUAL PIANO - HAND TRACKING")
print("================================")
print("Deteksi dua tangan aktif!")
print("Tekan ESC untuk keluar.")

# =====================================
# 4. PROSES DETEKSI TANGAN
# =====================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        berhasil, frame = kamera.read()

        if not berhasil:
            print("Gagal membaca kamera!")
            break

        # Membalik kamera secara horizontal
        frame = cv2.flip(frame, 1)

        tinggi, lebar, _ = frame.shape

        # Konversi warna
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

        jumlah_tangan = 0

        # =====================================
        # 5. MENGGAMBAR LANDMARK TANGAN
        # =====================================

        if hasil.hand_landmarks:

            jumlah_tangan = len(hasil.hand_landmarks)

            for indeks, tangan in enumerate(hasil.hand_landmarks):

                # Menggambar garis penghubung
                for awal, akhir in koneksi:

                    x1 = int(tangan[awal].x * lebar)
                    y1 = int(tangan[awal].y * tinggi)

                    x2 = int(tangan[akhir].x * lebar)
                    y2 = int(tangan[akhir].y * tinggi)

                    cv2.line(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                # Menggambar seluruh 21 landmark
                for titik in tangan:

                    x = int(titik.x * lebar)
                    y = int(titik.y * tinggi)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (255, 255, 255),
                        -1
                    )

                # Menandai lima ujung jari
                for nomor in ujung_jari:

                    x = int(tangan[nomor].x * lebar)
                    y = int(tangan[nomor].y * tinggi)

                    cv2.circle(
                        frame,
                        (x, y),
                        9,
                        (0, 0, 255),
                        -1
                    )

                # =====================================
                # 6. LABEL TANGAN KIRI DAN KANAN
                # =====================================

                if hasil.handedness:

                    label = hasil.handedness[indeks][0].category_name

                    # Kamera sudah di-flip,
                    # sehingga label perlu disesuaikan.
                    if label == "Left":
                        label = "Right"
                    else:
                        label = "Left"

                else:
                    label = f"Tangan {indeks + 1}"

                cv2.putText(
                    frame,
                    label,
                    (
                        int(tangan[0].x * lebar),
                        int(tangan[0].y * tinggi) - 20
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )

        # =====================================
        # 7. INFORMASI JUMLAH TANGAN
        # =====================================

        cv2.putText(
            frame,
            f"Jumlah tangan: {jumlah_tangan}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        # =====================================
        # 8. MENAMPILKAN HASIL
        # =====================================

        cv2.imshow(
            "Virtual Piano - Two Hand Tracking",
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

# =====================================
# 9. MENUTUP KAMERA
# =====================================

kamera.release()
cv2.destroyAllWindows()

print("Program selesai.")