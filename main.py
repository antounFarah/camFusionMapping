import cv2
import numpy as np
from ultralytics import YOLO

CAMERA_INDEXES = [1, 2, 3]
OD_MODEL_PATH = "yolo26n.pt"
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
    """Set each detection's distance from the model's metric depth map."""
    if not detections:
        return detections

    depth_result = depth_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
    depth_map = depth_result.depth
    if depth_map is None:
        for det in detections:
            det["distance_m"] = None
        return detections

    depth_values = np.asarray(depth_map.numpy().data)
    if depth_values.ndim != 2:
        for det in detections:
            det["distance_m"] = None
        return detections

    frame_height, frame_width = frame.shape[:2]
    map_height, map_width = depth_values.shape
    scale_x = map_width / frame_width
    scale_y = map_height / frame_height

    for det in detections:
        x1 = int(det["x"] * scale_x)
        y1 = int(det["y"] * scale_y)
        x2 = int((det["x"] + det["width_px"]) * scale_x)
        y2 = int((det["y"] + det["height_px"]) * scale_y)
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Use a small central patch to reduce single-pixel depth noise.
        radius_x = max(1, (x2 - x1) // 10)
        radius_y = max(1, (y2 - y1) // 10)
        left = max(0, center_x - radius_x)
        right = min(map_width, center_x + radius_x + 1)
        top = max(0, center_y - radius_y)
        bottom = min(map_height, center_y + radius_y + 1)
        patch = depth_values[top:bottom, left:right]
        valid_depths = patch[np.isfinite(patch) & (patch > 0)]
        det["distance_m"] = (
            float(np.median(valid_depths)) if valid_depths.size else None
        )

    return detections
    

def percept_location(detections, camera_angle=60):
    
    for detection in detections:
        detection["angle_deg"] = (detection["x"] - (FRAME_WIDTH / 2)) * camera_angle / FRAME_WIDTH
    return detections

def main():
    td_map = np.zeros((600, 600, 3), dtype=np.float32)
    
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
                detections = calculate_distance(frame, detections)
                detections = percept_location(detections, 30)
                if camera_number == 1:
                    cv2.rotate(td_map, cv2.ROTATE_90_CLOCKWISE, td_map)
                elif camera_number == 2:
                    cv2.rotate(td_map, cv2.ROTATE_90_COUNTERCLOCKWISE, td_map)
                elif camera_number == 3:
                    cv2.rotate(td_map, cv2.ROTATE_180, td_map)
                for detection in detections:
                    temp_x = int(detection["distance_m"] * 100 * np.cos(np.radians(detection["angle_deg"]))) - (FRAME_WIDTH // 2)
                    temp_y = -1 * int(detection["distance_m"] * 100 * np.sin(np.radians(detection["angle_deg"]))) - (FRAME_HEIGHT // 2)    
                    cv2.rectangle(
                        td_map,
                        (temp_x, temp_y),
                        (temp_x + 10, temp_y + 10),
                        (0, 255, 0),
                        2,
                    )
                
                
                if camera_number == 1:
                    cv2.rotate(td_map, cv2.ROTATE_90_COUNTERCLOCKWISE, td_map)
                elif camera_number == 2:
                    cv2.rotate(td_map, cv2.ROTATE_90_CLOCKWISE, td_map)
                elif camera_number == 3:
                    cv2.rotate(td_map, cv2.ROTATE_180, td_map)
                
                cv2.imshow("Top-Down Map", td_map)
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
    main()
