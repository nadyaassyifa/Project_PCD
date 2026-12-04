import cv2
import mediapipe as mp
import pygame
import numpy as np
import time

# ==========================================
# 1. INISIALISASI
# ==========================================

pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.init()

pygame.mixer.quit()
pygame.mixer.init(
    frequency=44100,
    size=-16,
    channels=2,
    buffer=512
)

LEBAR = 1100
TINGGI = 750

layar = pygame.display.set_mode((LEBAR, TINGGI))
pygame.display.set_caption("Virtual Piano AI")

clock = pygame.time.Clock()

# Warna
BG = (17, 21, 34)
PANEL = (29, 36, 54)
PUTIH = (245, 247, 250)
HITAM = (25, 29, 40)
BIRU = (65, 180, 255)
KUNING = (255, 205, 70)
ABU = (160, 170, 190)
HIJAU = (70, 220, 160)

font_judul = pygame.font.SysFont("Arial", 34, bold=True)
font_sub = pygame.font.SysFont("Arial", 17)
font_nada = pygame.font.SysFont("Arial", 17, bold=True)
font_kecil = pygame.font.SysFont("Arial", 15)

# ==========================================
# 2. KONFIGURASI PIANO
# ==========================================

frekuensi_putih = [
    261.63, 293.66, 329.63, 349.23,
    392.00, 440.00, 493.88,
    523.25, 587.33, 659.25, 698.46,
    783.99, 880.00, 987.77
]

nama_putih = [
    "C4", "D4", "E4", "F4", "G4", "A4", "B4",
    "C5", "D5", "E5", "F5", "G5", "A5", "B5"
]

posisi_hitam = [0, 1, 3, 4, 5, 7, 8, 10, 11, 12]

frekuensi_hitam = [
    277.18, 311.13, 369.99, 415.30, 466.16,
    554.37, 622.25, 739.99, 830.61, 932.33
]

nama_hitam = [
    "C#4", "D#4", "F#4", "G#4", "A#4",
    "C#5", "D#5", "F#5", "G#5", "A#5"
]

JUMLAH_TUTS = len(nama_putih)

# ==========================================
# 3. MEMBUAT SUARA
# ==========================================

def buat_suara(freq):

    sample_rate = 44100
    durasi = 0.7

    t = np.arange(
        int(sample_rate * durasi)
    ) / sample_rate

    gelombang = (
        np.sin(2 * np.pi * freq * t)
        + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
        + 0.1 * np.sin(2 * np.pi * freq * 3 * t)
    )

    envelope = np.exp(-4 * t)

    audio = gelombang * envelope * 10000

    audio = np.clip(
        audio, -32767, 32767
    ).astype(np.int16)

    audio_stereo = np.column_stack((audio, audio))

    return pygame.sndarray.make_sound(audio_stereo.copy())


semua_frekuensi = frekuensi_putih + frekuensi_hitam

suara = [
    buat_suara(freq)
    for freq in semua_frekuensi
]

# ==========================================
# 4. MEDIAPIPE
# ==========================================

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

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    pygame.quit()
    raise SystemExit

# ==========================================
# 5. LAYOUT
# ==========================================

CAM_X = 250
CAM_Y = 115
CAM_W = 600
CAM_H = 340

PIANO_X = 35
PIANO_Y = 520
PIANO_W = 1030
PIANO_H = 170

LEBAR_TUTS = PIANO_W / JUMLAH_TUTS

# ==========================================
# 6. VARIABEL
# ==========================================

jalan = True
suara_aktif = set()

ujung_jari = [4, 8, 12, 16, 20]
ruas_jari = [3, 6, 10, 14, 18]

koneksi = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# ==========================================
# 7. GAMBAR PIANO
# ==========================================

def gambar_piano(tuts_ditekan):

    for i, nama in enumerate(nama_putih):

        x = int(PIANO_X + i * LEBAR_TUTS)

        warna = KUNING if i in tuts_ditekan else PUTIH

        pygame.draw.rect(
            layar,
            warna,
            (x, PIANO_Y, int(LEBAR_TUTS) - 2, PIANO_H),
            border_radius=5
        )

        pygame.draw.rect(
            layar,
            HITAM,
            (x, PIANO_Y, int(LEBAR_TUTS) - 2, PIANO_H),
            2,
            border_radius=5
        )

        teks = font_nada.render(nama, True, HITAM)

        layar.blit(
            teks,
            (x + 12, PIANO_Y + 135)
        )

    # Tuts hitam
    lebar_hitam = int(LEBAR_TUTS * 0.58)

    for i, posisi in enumerate(posisi_hitam):

        x = int(
            PIANO_X
            + (posisi + 1) * LEBAR_TUTS
            - lebar_hitam / 2
        )

        pygame.draw.rect(
            layar,
            HITAM,
            (x, PIANO_Y, lebar_hitam, 95),
            border_radius=4
        )

        teks = font_kecil.render(
            nama_hitam[i], True, PUTIH
        )

        layar.blit(
            teks,
            (x + 2, PIANO_Y + 65)
        )

# ==========================================
# 8. PROGRAM UTAMA
# ==========================================

with HandLandmarker.create_from_options(options) as landmarker:

    while jalan:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                jalan = False

        berhasil, frame = kamera.read()

        if not berhasil:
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

        # Frame tampilan terpisah agar garis panduan
        # tidak ikut diproses oleh MediaPipe.
        frame_display = frame.copy()

        tuts_ditekan = set()
        jumlah_jari_ditekuk = 0

        # ======================================
        # 9. DETEKSI TANGAN DAN JARI
        # ======================================

        if hasil.hand_landmarks:

            for indeks, tangan in enumerate(hasil.hand_landmarks):

                # Gambar koneksi tangan
                for awal, akhir in koneksi:

                    x1 = int(tangan[awal].x * lebar)
                    y1 = int(tangan[awal].y * tinggi)

                    x2 = int(tangan[akhir].x * lebar)
                    y2 = int(tangan[akhir].y * tinggi)

                    cv2.line(
                        frame_display,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                # Deteksi lima ujung jari
                for nomor, titik_id in enumerate(ujung_jari):

                    titik = tangan[titik_id]
                    ruas = tangan[ruas_jari[nomor]]

                    x = int(titik.x * lebar)
                    y = int(titik.y * tinggi)

                    # Deteksi jari ditekuk
                    jari_ditekuk = (
                        titik.y > ruas.y + 0.025
                    )

                    # Tentukan kolom tuts berdasarkan posisi X
                    indeks_tuts = int(
                        titik.x * JUMLAH_TUTS
                    )

                    indeks_tuts = max(
                        0,
                        min(indeks_tuts, JUMLAH_TUTS - 1)
                    )

                    if jari_ditekuk:
                        jumlah_jari_ditekuk += 1
                        tuts_ditekan.add(indeks_tuts)
                        warna_titik = (0, 255, 255)
                    else:
                        warna_titik = (0, 0, 255)

                    cv2.circle(
                        frame_display,
                        (x, y),
                        10,
                        warna_titik,
                        -1
                    )

                    # Tampilkan nomor kolom di dekat ujung jari
                    cv2.putText(
                        frame_display,
                        nama_putih[indeks_tuts],
                        (x + 8, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        2
                    )

        # ======================================
        # 10. PANDUAN KOLOM PIANO DI KAMERA
        # ======================================

        lebar_kolom = lebar / JUMLAH_TUTS

        # Garis pembatas setiap tuts
        for i in range(JUMLAH_TUTS + 1):

            x = int(i * lebar_kolom)

            cv2.line(
                frame_display,
                (x, 0),
                (x, tinggi),
                (255, 180, 50),
                1
            )

        # Label nama tuts di bagian atas kamera
        for i, nama in enumerate(nama_putih):

            x = int(i * lebar_kolom + 4)

            cv2.putText(
                frame_display,
                nama,
                (x, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )

        # ======================================
        # 11. MEMAINKAN SUARA
        # ======================================

        suara_baru = set(tuts_ditekan)

        for indeks in suara_baru - suara_aktif:
            suara[indeks].play()

        suara_aktif = suara_baru

        # ======================================
        # 12. TAMPILAN APLIKASI
        # ======================================

        layar.fill(BG)

        judul = font_judul.render(
            "VIRTUAL PIANO AI",
            True,
            PUTIH
        )

        layar.blit(judul, (35, 25))

        sub = font_sub.render(
            "Computer Vision | MediaPipe Hand Tracking",
            True,
            ABU
        )

        layar.blit(sub, (37, 68))

        status = font_kecil.render(
            f"CAMERA ACTIVE | HANDS: {len(hasil.hand_landmarks)}",
            True,
            HIJAU
        )

        layar.blit(status, (760, 35))

        # Panel kamera
        pygame.draw.rect(
            layar,
            PANEL,
            (
                CAM_X - 8,
                CAM_Y - 8,
                CAM_W + 16,
                CAM_H + 16
            ),
            border_radius=12
        )

        ukuran_frame = cv2.resize(
            frame_display,
            (CAM_W, CAM_H)
        )

        rgb_display = cv2.cvtColor(
            ukuran_frame,
            cv2.COLOR_BGR2RGB
        )

        permukaan = pygame.surfarray.make_surface(
            rgb_display.swapaxes(0, 1)
        )

        layar.blit(
            permukaan,
            (CAM_X, CAM_Y)
        )

        # Informasi jari
        info = font_sub.render(
            f"Fingers pressed: {jumlah_jari_ditekuk}",
            True,
            BIRU
        )

        layar.blit(info, (35, 475))

        # Panel piano
        pygame.draw.rect(
            layar,
            PANEL,
            (
                PIANO_X - 8,
                PIANO_Y - 8,
                PIANO_W + 16,
                PIANO_H + 16
            ),
            border_radius=12
        )

        gambar_piano(tuts_ditekan)

        petunjuk = font_kecil.render(
            "Follow the vertical guides to choose a piano key",
            True,
            ABU
        )

        layar.blit(petunjuk, (35, 715))

        pygame.display.flip()

        clock.tick(30)

# ==========================================
# 13. MENUTUP PROGRAM
# ==========================================

kamera.release()
pygame.quit()

print("Virtual Piano selesai.")