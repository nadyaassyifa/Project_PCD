import cv2

kamera = cv2.VideoCapture(0)

if not kamera.isOpened():
    print("Kamera tidak dapat dibuka!")
    exit()

print("Kamera berhasil dibuka!")
print("Tekan tombol ESC untuk keluar.")

while True:
    berhasil, frame = kamera.read()

    if not berhasil:
        print("Gagal membaca gambar dari kamera!")
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(
        frame,
        "Virtual Piano - Camera Test",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Tes Webcam", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

kamera.release()
cv2.destroyAllWindows()