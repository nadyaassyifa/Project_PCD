from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Lokasi model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "hand_landmarker.task"
)

# Koneksi antar-landmark tangan
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def hitung_jari(landmarks):
    """
    Menghitung jari telunjuk, tengah, manis, dan kelingking.
    Ibu jari belum dihitung.
    """
    pasangan_jari = [
        (8, 6),    # Telunjuk
        (12, 10),  # Jari tengah
        (16, 14),  # Jari manis
        (20, 18)   # Kelingking
    ]

    jumlah = 0

    for tip, pip in pasangan_jari:
        if landmarks[tip].y < landmarks[pip].y:
            jumlah += 1

    return jumlah


def gambar_tangan(frame, landmarks):
    tinggi, lebar, _ = frame.shape

    titik = []

    for landmark in landmarks:
        x = int(landmark.x * lebar)
        y = int(landmark.y * tinggi)
        titik.append((x, y))

    for awal, akhir in CONNECTIONS:
        cv2.line(
            frame,
            titik[awal],
            titik[akhir],
            (0, 255, 0),
            2
        )

    for x, y in titik:
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


def main():
    if not MODEL_PATH.exists():
        print("Model hand_landmarker.task tidak ditemukan!")
        print("Periksa folder assets.")
        return

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():
        print("Kamera tidak dapat dibuka!")
        return

    print("Kamera aktif. Tekan Q untuk keluar.")

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:

            waktu_sebelumnya = 0

            while True:
                berhasil, frame = kamera.read()

                if not berhasil:
                    print("Gagal membaca gambar dari kamera.")
                    break

                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                gambar = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                waktu_sekarang = time.monotonic_ns() // 1_000_000
                waktu_sekarang = max(
                    waktu_sekarang,
                    waktu_sebelumnya + 1
                )
                waktu_sebelumnya = waktu_sekarang

                hasil = detector.detect_for_video(
                    gambar,
                    waktu_sekarang
                )

                jumlah_tangan = len(hasil.hand_landmarks)

                cv2.putText(
                    frame,
                    f"Tangan terdeteksi: {jumlah_tangan}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                for i, landmarks in enumerate(hasil.hand_landmarks):
                    gambar_tangan(frame, landmarks)

                    jumlah_jari = hitung_jari(landmarks)

                    posisi_y = 90 + (i * 100)

                    cv2.putText(
                        frame,
                        f"Tangan {i + 1}: {jumlah_jari} jari",
                        (20, posisi_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                cv2.imshow(
                    "Tes Deteksi Gestur Tangan",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        kamera.release()
        cv2.destroyAllWindows()
        print("Program selesai.")


if __name__ == "__main__":
    main()