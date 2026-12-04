from pathlib import Path
import time
import math

import cv2
import mediapipe as mp
import pygame
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================================
# 1. LOKASI FILE
# =====================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "assets" / "hand_landmarker.task"
SAMPLE_DIR = BASE_DIR / "assets" / "piano" / "ogg"


# =====================================================
# 2. NADA DASAR
# =====================================================

NADA_DASAR = {
    "C": 0, "C#": 1, "D": 2, "D#": 3,
    "E": 4, "F": 5, "F#": 6, "G": 7,
    "G#": 8, "A": 9, "A#": 10, "B": 11
}

DAFTAR_NADA_DASAR = list(NADA_DASAR.keys())

NADA_DASAR_TERPILIH = "C"
JENIS_CHORD = "Major"

TOMBOL_NADA = []


# =====================================================
# 3. GESTUR MELODI
# Urutan: ibu jari, telunjuk, tengah, manis, kelingking
# =====================================================

GESTUR_NADA = {
    (0, 1, 0, 0, 0): 1,
    (0, 1, 1, 0, 0): 2,
    (0, 1, 1, 1, 0): 3,
    (0, 1, 1, 1, 1): 4,
    (1, 1, 0, 0, 0): 5,
    (0, 1, 0, 0, 1): 6,
    (1, 1, 0, 0, 1): 7
}


# =====================================================
# 4. PENGATURAN DETEKSI
# =====================================================

BATAS_KEMIRINGAN = 20

JUMLAH_FRAME_STABIL_NADA = 5
JUMLAH_FRAME_LEPAS_NADA = 5

JUMLAH_FRAME_STABIL_CHORD = 7
JUMLAH_FRAME_LEPAS_CHORD = 7


# =====================================================
# 5. PENGATURAN AUDIO
# =====================================================

FREKUENSI_AUDIO = 44100

CHANNEL_CHORD = 0
CHANNEL_CHORD_ALT = 2
CHANNEL_NADA = 1

VOLUME_NADA = 0.65
VOLUME_CHORD = 1.0
AMPLITUDO_CHORD = 0.24

DURASI_FADEOUT = 450
JEDA_CHORD = 0.8

VELOCITY_LAYER = "Vel02"


# =====================================================
# 6. KONVERSI MIDI
# =====================================================

NAMA_NADA = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]


def midi_ke_nama(nomor_midi):
    nomor_nada = nomor_midi % 12
    oktaf = (nomor_midi // 12) - 1
    return NAMA_NADA[nomor_nada] + str(oktaf)


def nama_nada_ke_file(nama_nada):
    return nama_nada.replace("#", "s")


# =====================================================
# 7. MEMUAT SAMPLE PIANO
# =====================================================

def muat_semua_suara():

    suara = {}

    for nomor_midi in range(60, 83):

        nama_nada = midi_ke_nama(nomor_midi)

        nama_file = (
            f"INSPiano_{VELOCITY_LAYER}_"
            f"{nama_nada_ke_file(nama_nada)}_01.ogg"
        )

        lokasi_file = SAMPLE_DIR / nama_file

        if not lokasi_file.exists():
            raise FileNotFoundError(
                f"Sample piano tidak ditemukan: {lokasi_file}"
            )

        suara[nama_nada] = pygame.mixer.Sound(
            str(lokasi_file)
        )

    print(f"{len(suara)} sample piano berhasil dimuat.")

    return suara


# =====================================================
# 8. INFORMASI CHORD
# =====================================================

def informasi_chord(nama_chord):

    minor = nama_chord.endswith("m")

    if minor:
        nada_dasar = nama_chord[:-1]
        interval_chord = [0, 3, 7]
        interval_skala = [0, 2, 3, 5, 7, 8, 10]

    else:
        nada_dasar = nama_chord
        interval_chord = [0, 4, 7]
        interval_skala = [0, 2, 4, 5, 7, 9, 11]

    nomor_dasar = 60 + NADA_DASAR[nada_dasar]

    return nomor_dasar, interval_chord, interval_skala


def buat_nada_chord(nama_chord):

    nomor_dasar, interval_chord, _ = informasi_chord(
        nama_chord
    )

    return [
        midi_ke_nama(nomor_dasar + interval)
        for interval in interval_chord
    ]


def buat_nada_melodi(nama_chord, derajat):

    nomor_dasar, _, interval_skala = informasi_chord(
        nama_chord
    )

    indeks = derajat - 1

    if indeks < 0 or indeks >= len(interval_skala):
        return None

    return midi_ke_nama(
        nomor_dasar + interval_skala[indeks]
    )


# =====================================================
# 9. MEMBUAT SUARA WARM SYNTH
# =====================================================

def buat_suara_chord(nama_chord):

    daftar_nada = buat_nada_chord(nama_chord)

    durasi = 1.0
    jumlah_sample = int(FREKUENSI_AUDIO * durasi)

    waktu = np.arange(
        jumlah_sample,
        dtype=np.float32
    ) / FREKUENSI_AUDIO

    hasil = np.zeros(
        jumlah_sample,
        dtype=np.float32
    )

    for nama_nada in daftar_nada:

        nama_dasar = nama_nada[:-1]
        oktaf = int(nama_nada[-1])

        nomor_midi = (
            NADA_DASAR[nama_dasar]
            + (oktaf + 1) * 12
        )

        frekuensi = (
            440.0 * (2.0 ** ((nomor_midi - 69) / 12))
        )

        fase = 2 * np.pi * frekuensi * waktu

        suara_nada = (
            0.65 * np.sin(fase)
            + 0.22 * np.sin(2 * fase)
            + 0.08 * np.sin(3 * fase)
            + 0.05 * (
                2 / np.pi * np.arcsin(np.sin(fase))
            )
        )

        hasil += suara_nada

    hasil /= len(daftar_nada)
    hasil *= AMPLITUDO_CHORD

    jumlah_fade = int(FREKUENSI_AUDIO * 0.08)

    envelope = np.ones(
        jumlah_sample,
        dtype=np.float32
    )

    envelope[:jumlah_fade] = np.linspace(
        0, 1, jumlah_fade
    )

    envelope[-jumlah_fade:] = np.linspace(
        1, 0, jumlah_fade
    )

    hasil *= envelope
    hasil = np.clip(hasil, -1.0, 1.0)

    audio_int16 = (
        hasil * 32767
    ).astype(np.int16)

    audio_stereo = np.column_stack(
        (audio_int16, audio_int16)
    )

    return pygame.mixer.Sound(
        buffer=audio_stereo.tobytes()
    )


# =====================================================
# 10. FUNGSI GEOMETRI
# =====================================================

def jarak_titik(a, b):

    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
    )


def sudut_tiga_titik(a, b, c):

    v1 = np.array([
        a.x - b.x,
        a.y - b.y
    ])

    v2 = np.array([
        c.x - b.x,
        c.y - b.y
    ])

    panjang1 = np.linalg.norm(v1)
    panjang2 = np.linalg.norm(v2)

    if panjang1 == 0 or panjang2 == 0:
        return 0

    nilai_cos = np.dot(v1, v2) / (
        panjang1 * panjang2
    )

    nilai_cos = np.clip(
        nilai_cos, -1.0, 1.0
    )

    return math.degrees(
        math.acos(nilai_cos)
    )


# =====================================================
# 11. DETEKSI JARI
# =====================================================

def hitung_pola_jari(landmarks):

    wrist = landmarks[0]

    lebar_telapak = jarak_titik(
        landmarks[5],
        landmarks[17]
    )

    if lebar_telapak < 0.001:
        return (0, 0, 0, 0, 0)

    pola = []

    sudut_jempol = sudut_tiga_titik(
        landmarks[1],
        landmarks[2],
        landmarks[4]
    )

    jarak_jempol = (
        jarak_titik(landmarks[4], landmarks[5])
        / lebar_telapak
    )

    jempol_terbuka = (
        sudut_jempol > 130
        and jarak_jempol > 0.38
    )

    pola.append(int(jempol_terbuka))

    data_jari = [
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20)
    ]

    for mcp, pip, tip in data_jari:

        sudut = sudut_tiga_titik(
            landmarks[mcp],
            landmarks[pip],
            landmarks[tip]
        )

        jarak_tip = jarak_titik(
            landmarks[tip],
            wrist
        )

        jarak_pip = jarak_titik(
            landmarks[pip],
            wrist
        )

        terbuka = (
            sudut > 145
            and jarak_tip > jarak_pip * 1.04
        )

        pola.append(int(terbuka))

    return tuple(pola)


# =====================================================
# 12. DETEKSI MAJOR / MINOR
# =====================================================

def deteksi_jenis_chord(landmarks):

    wrist = landmarks[0]
    middle_mcp = landmarks[9]

    dx = middle_mcp.x - wrist.x
    dy = wrist.y - middle_mcp.y

    sudut = math.degrees(
        math.atan2(dx, dy)
    )

    if sudut <= -BATAS_KEMIRINGAN:
        return "Major", sudut

    elif sudut >= BATAS_KEMIRINGAN:
        return "Minor", sudut

    return None, sudut


# =====================================================
# 13. STABILISASI GESTUR
# =====================================================

def buat_status_gestur():

    return {
        "kandidat": None,
        "jumlah": 0,
        "aktif": None,
        "jumlah_lepas": 0,
        "suara_sebelumnya": None
    }


def perbarui_gestur(
    gestur_baru,
    status,
    jumlah_frame_stabil,
    jumlah_frame_lepas
):

    if gestur_baru is None:

        status["jumlah"] = 0
        status["kandidat"] = None
        status["jumlah_lepas"] += 1

        if status["jumlah_lepas"] >= jumlah_frame_lepas:
            status["aktif"] = None

        return status["aktif"]

    status["jumlah_lepas"] = 0

    if gestur_baru == status["kandidat"]:
        status["jumlah"] += 1

    else:
        status["kandidat"] = gestur_baru
        status["jumlah"] = 1

    if status["jumlah"] >= jumlah_frame_stabil:
        status["aktif"] = gestur_baru

    return status["aktif"]


# =====================================================
# 14. TOMBOL NADA DASAR
# =====================================================

def buat_tombol_nada(lebar_frame):

    global TOMBOL_NADA

    TOMBOL_NADA = []

    jumlah_kolom = 6
    margin = 10
    jarak = 5

    lebar_tombol = (
        lebar_frame
        - (margin * 2)
        - (jarak * (jumlah_kolom - 1))
    ) // jumlah_kolom

    tinggi_tombol = 30

    for indeks, nada in enumerate(DAFTAR_NADA_DASAR):

        baris = indeks // jumlah_kolom
        kolom = indeks % jumlah_kolom

        x1 = margin + kolom * (
            lebar_tombol + jarak
        )

        y1 = 12 + baris * (
            tinggi_tombol + jarak
        )

        x2 = x1 + lebar_tombol
        y2 = y1 + tinggi_tombol

        TOMBOL_NADA.append({
            "nada": nada,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2
        })


def klik_tombol_nada(event, x, y, flags, parameter):

    global NADA_DASAR_TERPILIH

    if event == cv2.EVENT_LBUTTONDOWN:

        for tombol in TOMBOL_NADA:

            if (
                tombol["x1"] <= x <= tombol["x2"]
                and tombol["y1"] <= y <= tombol["y2"]
            ):

                NADA_DASAR_TERPILIH = tombol["nada"]

                print(
                    f"Nada dasar dipilih: {NADA_DASAR_TERPILIH}"
                )

                break


def gambar_tombol_nada(frame):

    for tombol in TOMBOL_NADA:

        nada = tombol["nada"]

        if nada == NADA_DASAR_TERPILIH:
            warna = (70, 170, 100)
            warna_teks = (255, 255, 255)

        else:
            warna = (55, 55, 55)
            warna_teks = (220, 220, 220)

        cv2.rectangle(
            frame,
            (tombol["x1"], tombol["y1"]),
            (tombol["x2"], tombol["y2"]),
            warna,
            -1
        )

        cv2.rectangle(
            frame,
            (tombol["x1"], tombol["y1"]),
            (tombol["x2"], tombol["y2"]),
            (150, 150, 150),
            1
        )

        ukuran_teks = cv2.getTextSize(
            nada,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            1
        )[0]

        teks_x = (
            tombol["x1"]
            + (
                tombol["x2"]
                - tombol["x1"]
                - ukuran_teks[0]
            ) // 2
        )

        teks_y = (
            tombol["y1"]
            + (
                tombol["y2"]
                - tombol["y1"]
                + ukuran_teks[1]
            ) // 2
        )

        cv2.putText(
            frame,
            nada,
            (teks_x, teks_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            warna_teks,
            1
        )


# =====================================================
# 15. GAMBAR TANGAN
# =====================================================

KONEKSI_TANGAN = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def gambar_tangan(frame, landmarks, label, warna):

    tinggi, lebar, _ = frame.shape

    titik = []

    for landmark in landmarks:

        x = int(landmark.x * lebar)
        y = int(landmark.y * tinggi)

        titik.append((x, y))

    for awal, akhir in KONEKSI_TANGAN:

        cv2.line(
            frame,
            titik[awal],
            titik[akhir],
            warna,
            2
        )

    for x, y in titik:

        cv2.circle(
            frame,
            (x, y),
            4,
            (255, 180, 50),
            -1
        )

    x_label = titik[0][0]
    y_label = max(45, titik[0][1] - 20)

    cv2.putText(
        frame,
        label,
        (x_label - 30, y_label),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        warna,
        2
    )


# =====================================================
# 16. AUDIO
# =====================================================

def mulai_chord(nama_chord, status_audio):
    """Crossfade chord lama ke chord baru agar transisi lebih halus."""

    channel_lama = status_audio.get("channel_chord")

    if channel_lama is None:
        nomor_channel_baru = CHANNEL_CHORD
    elif channel_lama == CHANNEL_CHORD:
        nomor_channel_baru = CHANNEL_CHORD_ALT
    else:
        nomor_channel_baru = CHANNEL_CHORD

    if channel_lama is not None:
        pygame.mixer.Channel(channel_lama).fadeout(400)

    suara_chord = buat_suara_chord(nama_chord)
    channel_baru = pygame.mixer.Channel(nomor_channel_baru)
    channel_baru.set_volume(VOLUME_CHORD)
    channel_baru.play(suara_chord, loops=-1, fade_ms=400)

    status_audio["chord"] = nama_chord
    status_audio["suara_chord"] = suara_chord
    status_audio["channel_chord"] = nomor_channel_baru

    print(f"Chord synth aktif: {nama_chord}")


def hentikan_chord():

    pygame.mixer.Channel(CHANNEL_CHORD).fadeout(DURASI_FADEOUT)
    pygame.mixer.Channel(CHANNEL_CHORD_ALT).fadeout(DURASI_FADEOUT)


def mainkan_nada(nama_nada, suara):

    channel = pygame.mixer.Channel(CHANNEL_NADA)

    channel.stop()
    channel.set_volume(VOLUME_NADA)

    if nama_nada in suara:
        channel.play(suara[nama_nada])


def hentikan_nada():

    pygame.mixer.Channel(
        CHANNEL_NADA
    ).fadeout(DURASI_FADEOUT)


# =====================================================
# 17. TAMPILAN INFORMASI
# =====================================================

def gambar_informasi(
    frame,
    chord_aktif,
    jenis_aktif,
    derajat_aktif,
    nada_aktif,
    pola_kanan,
    sudut_kiri,
    tangan_kanan_terlihat,
    tangan_kiri_terlihat
):

    tinggi, lebar, _ = frame.shape

    tinggi_panel = 92
    y_panel = tinggi - tinggi_panel

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, y_panel),
        (lebar, tinggi),
        (22, 25, 22),
        -1
    )

    cv2.addWeighted(
        overlay,
        0.82,
        frame,
        0.18,
        0,
        frame
    )

    warna_putih = (245, 245, 240)
    warna_abu = (165, 170, 160)
    warna_lime = (110, 220, 130)
    warna_kuning = (90, 205, 245)

    cv2.putText(
        frame,
        "HAND GESTURE MUSIC",
        (24, y_panel + 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        warna_putih,
        2,
        cv2.LINE_AA
    )

    status_kiri = (
        "CHORD ACTIVE"
        if tangan_kiri_terlihat
        else "CHORD READY"
    )

    status_kanan = (
        "MELODY ACTIVE"
        if tangan_kanan_terlihat
        else "MELODY READY"
    )

    cv2.putText(
        frame,
        status_kiri,
        (24, y_panel + 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        warna_lime if tangan_kiri_terlihat else warna_abu,
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        status_kanan,
        (24, y_panel + 77),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        warna_kuning if tangan_kanan_terlihat else warna_abu,
        1,
        cv2.LINE_AA
    )

    x_chord = int(lebar * 0.48)

    cv2.putText(
        frame,
        "CHORD",
        (x_chord, y_panel + 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        warna_abu,
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        str(chord_aktif),
        (x_chord, y_panel + 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        warna_lime,
        2,
        cv2.LINE_AA
    )

    x_melodi = int(lebar * 0.72)

    cv2.putText(
        frame,
        "MELODY",
        (x_melodi, y_panel + 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        warna_abu,
        1,
        cv2.LINE_AA
    )

    teks_melodi = (
        nada_aktif
        if nada_aktif is not None
        else "--"
    )

    cv2.putText(
        frame,
        str(teks_melodi),
        (x_melodi, y_panel + 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        warna_kuning,
        2,
        cv2.LINE_AA
    )

    x_jenis = int(lebar * 0.88)

    cv2.putText(
        frame,
        "TYPE",
        (x_jenis, y_panel + 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        warna_abu,
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        str(jenis_aktif),
        (x_jenis, y_panel + 63),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        warna_putih,
        1,
        cv2.LINE_AA
    )


# =====================================================
# 18. PROGRAM UTAMA
# =====================================================

def main():

    global NADA_DASAR_TERPILIH
    global JENIS_CHORD

    if not MODEL_PATH.exists():
        print("Model hand_landmarker.task tidak ditemukan!")
        return

    if not SAMPLE_DIR.exists():
        print("Folder sample piano tidak ditemukan!")
        return

    pygame.mixer.init(
        frequency=FREKUENSI_AUDIO,
        size=-16,
        channels=2,
        buffer=512
    )

    pygame.mixer.set_num_channels(8)

    try:
        suara = muat_semua_suara()

    except Exception as error:
        print("Gagal memuat sample piano:", error)
        pygame.quit()
        return

    status_kanan = buat_status_gestur()
    status_kiri = buat_status_gestur()

    status_audio = {
        "chord": None,
        "suara_chord": None,
        "channel_chord": None,
        "waktu_gestur": 0
    }

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    landmarker = vision.HandLandmarker.create_from_options(
        options
    )

    kamera = cv2.VideoCapture(0)

    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    kamera.set(cv2.CAP_PROP_FPS, 30)

    if not kamera.isOpened():
        print("Kamera tidak dapat dibuka.")
        landmarker.close()
        pygame.quit()
        return

    cv2.namedWindow(
        "HAND GESTURE MUSIC",
        cv2.WINDOW_NORMAL
    )

    cv2.setWindowProperty(
        "HAND GESTURE MUSIC",
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    cv2.setMouseCallback(
        "HAND GESTURE MUSIC",
        klik_tombol_nada
    )

    waktu_mulai = time.perf_counter()

    print("\n====================================")
    print("        HAND GESTURE MUSIC")
    print("====================================")
    print("Tangan kiri tubuh: CHORD.")
    print("Tangan kanan tubuh: MELODI.")
    print("Major dan Minor menggunakan kemiringan tangan kiri.")
    print("Tekan Q atau ESC untuk keluar.")
    print("====================================\n")

    try:

        while True:

            berhasil, frame = kamera.read()

            if not berhasil:
                print("Gagal membaca kamera.")
                break

            frame = cv2.flip(frame, 1)

            # Kamera ditampilkan tanpa mirror.

            tinggi, lebar, _ = frame.shape

            buat_tombol_nada(lebar)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            gambar_mp = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp = int(
                (time.perf_counter() - waktu_mulai) * 1000
            )

            hasil = landmarker.detect_for_video(
                gambar_mp,
                timestamp
            )

            landmarks_kanan = None
            landmarks_kiri = None

            gestur_kanan = None
            gestur_kiri = None

            pola_kanan = "-----"
            sudut_kiri = 0

            # -----------------------------------------
            # IDENTITAS TANGAN DARI MEDIAPIPE
            # -----------------------------------------

            if hasil.hand_landmarks:

                for landmarks, handedness in zip(
                    hasil.hand_landmarks,
                    hasil.handedness
                ):

                    nama_tangan = (
                        handedness[0].category_name
                    )

                    # Mapping mengikuti kode asli yang sudah diuji.
                    if nama_tangan == "Right":
                        landmarks_kiri = landmarks

                    elif nama_tangan == "Left":
                        landmarks_kanan = landmarks

            # -----------------------------------------
            # TANGAN KANAN: MELODI
            # -----------------------------------------

            if landmarks_kanan is not None:

                pola = hitung_pola_jari(
                    landmarks_kanan
                )

                pola_kanan = "".join(
                    str(angka) for angka in pola
                )

                gestur_kanan = GESTUR_NADA.get(pola)

                gambar_tangan(
                    frame,
                    landmarks_kanan,
                    "TANGAN KANAN - MELODI",
                    (255, 200, 50)
                )

            # -----------------------------------------
            # TANGAN KIRI: CHORD
            # -----------------------------------------

            if landmarks_kiri is not None:

                gestur_kiri, sudut_kiri = (
                    deteksi_jenis_chord(
                        landmarks_kiri
                    )
                )

                gambar_tangan(
                    frame,
                    landmarks_kiri,
                    "TANGAN KIRI - CHORD",
                    (80, 255, 120)
                )

            # -----------------------------------------
            # STABILISASI MAJOR / MINOR
            # -----------------------------------------

            jenis_aktif = perbarui_gestur(
                gestur_kiri,
                status_kiri,
                JUMLAH_FRAME_STABIL_CHORD,
                JUMLAH_FRAME_LEPAS_CHORD
            )

            if jenis_aktif is not None:

                if jenis_aktif != JENIS_CHORD:
                    JENIS_CHORD = jenis_aktif

                    print(
                        f"Jenis chord: {JENIS_CHORD}"
                    )

            if JENIS_CHORD == "Minor":
                chord_aktif = NADA_DASAR_TERPILIH + "m"

            else:
                chord_aktif = NADA_DASAR_TERPILIH

            # -----------------------------------------
            # STABILISASI MELODI
            # -----------------------------------------

            derajat_aktif = perbarui_gestur(
                gestur_kanan,
                status_kanan,
                JUMLAH_FRAME_STABIL_NADA,
                JUMLAH_FRAME_LEPAS_NADA
            )

            waktu_sekarang = time.perf_counter()

            if derajat_aktif is not None:

                status_audio["waktu_gestur"] = waktu_sekarang

                nada_aktif = buat_nada_melodi(
                    chord_aktif,
                    derajat_aktif
                )

            else:
                nada_aktif = None

            # -----------------------------------------
            # CHORD WARM SYNTH
            # -----------------------------------------

            tangan_masih_aktif = (
                derajat_aktif is not None
                or (
                    waktu_sekarang
                    - status_audio["waktu_gestur"]
                    < JEDA_CHORD
                    and status_audio["waktu_gestur"] > 0
                )
            )

            channel_aktif = status_audio.get("channel_chord")

            channel_sedang_bunyi = (
                channel_aktif is not None
                and pygame.mixer.Channel(channel_aktif).get_busy()
            )

            if tangan_masih_aktif:

                if (
                    status_audio["chord"] != chord_aktif
                    or not channel_sedang_bunyi
                ):
                    mulai_chord(
                        chord_aktif,
                        status_audio
                    )

            else:

                if status_audio["chord"] is not None:

                    hentikan_chord()

                    status_audio["chord"] = None
                    status_audio["suara_chord"] = None
                    status_audio["channel_chord"] = None

            # -----------------------------------------
            # MELODI
            # -----------------------------------------

            if (
                nada_aktif
                != status_kanan["suara_sebelumnya"]
            ):

                if nada_aktif is not None:
                    mainkan_nada(nada_aktif, suara)

                status_kanan["suara_sebelumnya"] = nada_aktif

            # -----------------------------------------
            # TAMPILAN
            # -----------------------------------------

            gambar_tombol_nada(frame)

            status_jenis = (
                jenis_aktif
                if jenis_aktif is not None
                else "NETRAL"
            )

            gambar_informasi(
                frame,
                chord_aktif,
                status_jenis,
                derajat_aktif,
                nada_aktif,
                pola_kanan,
                sudut_kiri,
                landmarks_kanan is not None,
                landmarks_kiri is not None
            )

            cv2.imshow(
                "HAND GESTURE MUSIC",
                frame
            )

            tombol = cv2.waitKey(1) & 0xFF

            if tombol == ord("q") or tombol == 27:
                break

    finally:

        hentikan_chord()
        hentikan_nada()

        pygame.time.wait(
            DURASI_FADEOUT + 100
        )

        kamera.release()
        cv2.destroyAllWindows()

        landmarker.close()
        pygame.quit()

        print("Program Hand Gesture Music selesai.")


# =====================================================
# 19. MENJALANKAN PROGRAM
# =====================================================

if __name__ == "__main__":
    main()