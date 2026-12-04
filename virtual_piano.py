import cv2
import mediapipe as mp
import pygame
import time
import math
import array

# ==================================
# 1. INISIALISASI
# ==================================

pygame.mixer.pre_init(44100, -16, 1, 512)
pygame.init()

LEBAR = 1000
TINGGI = 700

layar = pygame.display.set_mode((LEBAR, TINGGI))
pygame.display.set_caption("Virtual Piano | Hand Tracking")

clock = pygame.time.Clock()

# Warna
BACKGROUND = (18, 22, 35)
PANEL = (29, 36, 54)
PUTIH = (245, 247, 250)
ABU = (160, 170, 190)
KUNING = (255, 204, 70)
BIRU = (80, 180, 255)
HITAM = (25, 30, 42)
HIJAU = (80, 220, 160)

# Font
font_judul = pygame.font.SysFont("Arial", 34, bold=True)
font_sub = pygame.font.SysFont("Arial", 17)
font_nada = pygame.font.SysFont("Arial", 23, bold=True)
font_kecil = pygame.font.SysFont("Arial", 16)

nada = ["DO", "RE", "MI", "FA", "SOL", "LA", "SI"]

# Frekuensi nada
frekuensi = [261.63, 293.66, 329.63, 349.23,
             392.00, 440.00, 493.88]

# ==================================
# 2. MEMBUAT SUARA PIANO
# ==================================

def buat_suara(freq):

    sample_rate = 44100
    durasi = 0.5
    jumlah_sample = int(sample_rate * durasi)

    data = array.array("h")

    for i in range(jumlah_sample):

        t = i / sample_rate

        # Gabungan beberapa harmonik
        suara = (
            math.sin(2 * math.pi * freq * t)
            + 0.35 * math.sin(2 * math.pi * freq * 2 * t)
            + 0.15 * math.sin(2 * math.pi * freq * 3 * t)
        )

        # Volume perlahan mengecil
        envelope = math.exp(-5 * t)

        nilai = int(
            10000 * suara * envelope
        )

        nilai = max(-32767, min(32767, nilai))

        data.append(nilai)

    return pygame.mixer.Sound(buffer=data.tobytes())


suara_nada = [
    buat_suara(freq) for freq in frekuensi
]

# ==================================
# 3. HAND TRACKING
# ==================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    pygame.quit()
    raise SystemExit

# ==================================
# 4. VARIABEL
# ==================================

jalan = True
posisi_halus = None
tuts_aktif = -1
tuts_sebelumnya = -1

CAM_X = 180
CAM_Y = 115
CAM_W = 640
CAM_H = 360

PIANO_X = 30
PIANO_Y = 510
PIANO_W = 940
PIANO_H = 150

LEBAR_TUTS = PIANO_W / 7

# ==================================
# 5. PROGRAM UTAMA
# ==================================

with HandLandmarker.create_from_options(options) as landmarker:

    while jalan:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                jalan = False

        berhasil, frame = kamera.read()

        if not berhasil:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000

        hasil = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        tuts_aktif = -1

        # ==================================
        # 6. DETEKSI JARI
        # ==================================

        if hasil.hand_landmarks:

            tangan = hasil.hand_landmarks[0]
            telunjuk = tangan[8]

            x_asli = telunjuk.x

            if posisi_halus is None:
                posisi_halus = x_asli
            else:
                posisi_halus = (
                    0.75 * posisi_halus
                    + 0.25 * x_asli
                )

            tuts_aktif = min(
                int(posisi_halus * 7),
                6
            )

            titik_x = CAM_X + int(posisi_halus * CAM_W)
            titik_y = CAM_Y + int(telunjuk.y * CAM_H)

        else:
            posisi_halus = None
            tuts_sebelumnya = -1

        # ==================================
        # 7. MEMAINKAN SUARA
        # ==================================

        if tuts_aktif != -1:

            if tuts_aktif != tuts_sebelumnya:

                suara_nada[tuts_aktif].play()

            tuts_sebelumnya = tuts_aktif

        # ==================================
        # 8. TAMPILAN
        # ==================================

        layar.fill(BACKGROUND)

        teks = font_judul.render(
            "VIRTUAL PIANO",
            True,
            PUTIH
        )
        layar.blit(teks, (30, 25))

        sub = font_sub.render(
            "Hand Tracking Computer Vision",
            True,
            ABU
        )
        layar.blit(sub, (32, 68))

        pygame.draw.rect(
            layar,
            PANEL,
            (CAM_X - 8, CAM_Y - 8, CAM_W + 16, CAM_H + 16),
            border_radius=14
        )

        ukuran_frame = cv2.resize(
            rgb,
            (CAM_W, CAM_H)
        )

        permukaan = pygame.surfarray.make_surface(
            ukuran_frame.swapaxes(0, 1)
        )

        layar.blit(permukaan, (CAM_X, CAM_Y))

        if tuts_aktif != -1:

            pygame.draw.circle(
                layar,
                BIRU,
                (titik_x, titik_y),
                13
            )

            pygame.draw.circle(
                layar,
                PUTIH,
                (titik_x, titik_y),
                13,
                2
            )

        if tuts_aktif != -1:
            status = "TANGAN TERDETEKSI"
            warna_status = HIJAU
            info_nada = "Nada: " + nada[tuts_aktif]
        else:
            status = "ARAHKAN TANGAN KE KAMERA"
            warna_status = ABU
            info_nada = "Belum ada nada dipilih"

        teks_status = font_kecil.render(
            status,
            True,
            warna_status
        )
        layar.blit(teks_status, (30, 475))

        # ==================================
        # 9. TUTS PIANO
        # ==================================

        for i, nama in enumerate(nada):

            x = int(PIANO_X + i * LEBAR_TUTS)

            warna = (
                KUNING
                if i == tuts_aktif
                else PUTIH
            )

            pygame.draw.rect(
                layar,
                warna,
                (
                    x,
                    PIANO_Y,
                    int(LEBAR_TUTS) - 3,
                    PIANO_H
                ),
                border_radius=8
            )

            teks_nada = font_nada.render(
                nama,
                True,
                HITAM
            )

            teks_rect = teks_nada.get_rect(
                center=(
                    x + int(LEBAR_TUTS / 2),
                    PIANO_Y + 105
                )
            )

            layar.blit(teks_nada, teks_rect)

        # Informasi nada
        teks_info = font_nada.render(
            info_nada,
            True,
            KUNING
        )
        layar.blit(teks_info, (30, 665))

        pygame.display.flip()
        clock.tick(30)

# ==================================
# 10. KELUAR
# ==================================

kamera.release()
pygame.quit()