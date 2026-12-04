from pathlib import Path
import pygame
import time

# Lokasi sampel piano
FOLDER_PIANO = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "piano"
    / "ogg"
)

# Inisialisasi audio
pygame.mixer.init()

# Memuat sampel nada C4
file_piano = FOLDER_PIANO / "INSPiano_Vel03_C4_01.ogg"

if not file_piano.exists():
    print("File piano tidak ditemukan!")
else:
    suara = pygame.mixer.Sound(str(file_piano))

    print("Memainkan nada C4...")
    suara.play()

    time.sleep(suara.get_length() + 0.5)

    print("Tes suara piano berhasil!")
    
pygame.quit()