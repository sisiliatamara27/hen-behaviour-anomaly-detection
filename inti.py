import cv2
import os
import sys
from ultralytics import YOLO

# Path video dan model (relatif terhadap folder repo).
# Bisa diganti lewat argumen: python inti.py [video.mp4] [model/best.pt]
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "ayam.mp4"
MODEL_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join("model", "best.pt")

def main():
    # Cek apakah file ada secara fisik
    if not os.path.exists(VIDEO_PATH):
        print(f"\n[ERROR] File TIDAK ADA di: {VIDEO_PATH}")
        print("Silakan cek nama dan lokasi file videonya.")
        return

    print("Sedang memuat model AI...")
    model = YOLO(MODEL_PATH)

    # Membuka video
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("[ERROR] OpenCV tetap tidak bisa membuka file. Kemungkinan file video rusak atau format tidak didukung.")
        return

    print("BERHASIL! Video terbuka.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=0.4, verbose=False)
        annotated_frame = results[0].plot()

        cv2.imshow("MONITORING AYAM", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()