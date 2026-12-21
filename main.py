import cv2
import numpy as np
from ultralytics import YOLO

CAMERA_INDEXES = [0]
OD_MODEL_PATH = r".\trained_yolo_street.pt"
D_MODEL_PATH = "yolo26n-depth.pt"
CONFIDENCE_THRESHOLD = 0.5
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

cameras = [cv2.VideoCapture(index) for index in CAMERA_INDEXES]
model = YOLO(OD_MODEL_PATH)
depth_model = YOLO(D_MODEL_PATH)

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
                "width_px": width,
                "height_px": height,
                "size": width * height,
                "height_cm": 0,
                "width_cm": 0,
                "depth_m": 0,
                "distance_m": 0,
            }
        )

    return detections, results[0].plot()

def calculate_distance(frame, detections):
    depth_results = depth_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    centers_x = [(det["x"] + det["width_px"] // 2) for det in detections]
    centers_y = [(det["y"] + det["height_px"] // 2) for det in detections]
    depth_values = depth_results[0].depth[centers_y.astype(int), centers_x.astype(int)]
    for i, det in enumerate(detections):
        det["distance_m"] = depth_values[i]
    return detections
    

def percept_location(detections, camera_angle=60):
    for detection in detections:
        detection["distance_m"] = calculate_distance(detection["height_px"], detection["height_cm"], detection["focal_length_px"])
        detection["angle_deg"] = (detection["x"] - (FRAME_WIDTH / 2)) * camera_angle / FRAME_WIDTH
    return detections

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

                display_frame = cv2.resize(annotated_frame, (FRAME_WIDTH, FRAME_HEIGHT))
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
    results = depth_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    cv2.imshow("Annotated Frame", annotated_frame)
    cv2.imshow("Depth Frame", results[0].plot())
    display_frame = cv2.resize(annotated_frame, (FRAME_WIDTH, FRAME_HEIGHT))
    cv2.imshow("Test Image", display_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_image(r"C:\Users\mcc\Desktop\CamFusionMapping\test_img.png")
