import cv2
import numpy as np
from ultralytics import YOLO

CAMERA_INDEXES = [0]
MODEL_PATH = r".\trained_yolo_street.pt"
CONFIDENCE_THRESHOLD = 0.5

cameras = [cv2.VideoCapture(index) for index in CAMERA_INDEXES]
model = YOLO(MODEL_PATH)

def detect_objects(frame):
    """Return object data and an annotated frame for one camera."""
    results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    detections = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        width = x2 - x1
        height = y2 - y1

        detections.append(
            {
                "class": model.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                "x": x1,
                "y": y1,
                "width": width,
                "height": height,
                "size": width * height,
            }
        )

    return detections, results[0].plot()


def main():
    try:
        while True:
            for camera_number, camera in enumerate(cameras, start=1):
                window_name = f"Camera {camera_number}"

                if not camera.isOpened():
                    print(f"Camera {camera_number} could not be opened")
                    frame = np.zeros((640, 640, 3), dtype="uint8")
                    cv2.putText(
                        frame,
                        f"Camera {camera_number} unavailable",
                        (150, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow(window_name, frame)
                    continue

                success, frame = camera.read()
                if not success:
                    print(f"Camera {camera_number} could not read a frame")
                    frame = np.zeros((640, 640, 3), dtype="uint8")
                    cv2.putText(
                        frame,
                        f"Camera {camera_number} unavailable",
                        (150, 180),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow(window_name, frame)
                    continue

                detections, annotated_frame = detect_objects(frame)
                print(f"Camera {camera_number}: {detections}")

                display_frame = cv2.resize(annotated_frame, (640, 480))
                cv2.imshow(window_name, display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        for camera in cameras:
            camera.release()
        cv2.destroyAllWindows()

def test_image(path):
    frame = cv2.imread(path) 
        detections, annotated_frame = detect_objects(frame)
        display_frame = cv2.resize(annotated_frame, (640, 640))
        cv2.imshow("Test Image", display_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
