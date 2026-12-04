import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

kamera = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        berhasil, frame = kamera.read()

        if not berhasil:
            break

        frame = cv2.flip(frame, 1)
        tinggi, lebar, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = int(
            cv2.getTickCount() / cv2.getTickFrequency() * 1000
        )

        hasil = landmarker.detect_for_video(mp_image, timestamp)

        if hasil.hand_landmarks:
            tangan = hasil.hand_landmarks[0]

            # Titik nomor 8 adalah ujung jari telunjuk
            telunjuk = tangan[8]

            x = int(telunjuk.x * lebar)
            y = int(telunjuk.y * tinggi)

            cv2.circle(frame, (x, y), 15, (0, 0, 255), -1)

            cv2.putText(
                frame,
                f"X: {x} Y: {y}",
                (x + 20, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        cv2.imshow("Virtual Piano - Finger Position", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

kamera.release()
cv2.destroyAllWindows()