import pygame

pygame.init()

# Ukuran layar
LEBAR = 1000
TINGGI = 500

layar = pygame.display.set_mode((LEBAR, TINGGI))
pygame.display.set_caption("Virtual Piano")

# Warna
PUTIH = (255, 255, 255)
HITAM = (30, 30, 30)
ABU = (220, 220, 220)

# Daftar nada
nada = ["DO", "RE", "MI", "FA", "SOL", "LA", "SI"]

# Ukuran tuts
lebar_tuts = 120
tinggi_tuts = 250

# Font
font = pygame.font.SysFont("Arial", 25, bold=True)
judul = pygame.font.SysFont("Arial", 35, bold=True)

jalan = True

while jalan:
    layar.fill(ABU)

    # Judul
    teks_judul = judul.render("VIRTUAL PIANO", True, HITAM)
    layar.blit(teks_judul, (LEBAR // 2 - 140, 60))

    # Menggambar 7 tuts piano
    posisi_awal = (LEBAR - (7 * lebar_tuts)) // 2

    for i, nama in enumerate(nada):
        x = posisi_awal + (i * lebar_tuts)
        y = 150

        pygame.draw.rect(
            layar,
            PUTIH,
            (x, y, lebar_tuts, tinggi_tuts)
        )

        pygame.draw.rect(
            layar,
            HITAM,
            (x, y, lebar_tuts, tinggi_tuts),
            3
        )

        teks = font.render(nama, True, HITAM)
        layar.blit(teks, (x + 35, y + 190))

    pygame.display.update()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            jalan = False

pygame.quit()