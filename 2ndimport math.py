import math
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# الكاميرتين الخارجيتين الشغالتين (عدّلهم إذا تغيّر ترتيب ويندوز)
CAMERA_INDEXES = [1, 2]

OD_MODEL_PATH = "yolo26n.pt"
D_MODEL_PATH = "yolo26n-depth.pt"
CONFIDENCE_THRESHOLD = 0.5
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_HFOV_DEG = 60.0

# زوايا تركيب الكاميرتين على الروبوت بالدرجات (0 = أمام)
CAMERA_MOUNT_ANGLES = {
    1: -45.0,
    2: 45.0,
}

# تخفيف الضغط والحرارة على المعالج/الجهاز
FRAME_SKIP = 2
DEPTH_EVERY_N_FRAMES = 5

# إعدادات خريطة 2D
MAP_SIZE = 600
MAX_RANGE_M = 4.0

DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE != "cpu"


def open_cameras(indexes):
    caps = []
    for idx in indexes:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        caps.append(cap)
    return caps


cameras = open_cameras(CAMERA_INDEXES)
model = YOLO(OD_MODEL_PATH)
depth_model = YOLO(D_MODEL_PATH)


def detect_objects(frame):
    """Return object data and an annotated frame for one camera."""
    results = model(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        half=USE_HALF,
        verbose=False,
    )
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
                "depth_m": None,
                "distance_m": None,
                "angle_deg": None,
            }
        )

    return detections, results[0].plot()


def calculate_distance(frame, detections):
    """Set each detection's distance from the model's metric depth map."""
    if not detections:
        return detections

    depth_result = depth_model(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        half=USE_HALF,
        verbose=False,
    )[0]
    depth_map = getattr(depth_result, "depth", None)
    if depth_map is None:
        return detections

    depth_values = np.asarray(
        depth_map.detach().cpu().numpy()
        if hasattr(depth_map, "detach")
        else depth_map.numpy().data
    )
    if depth_values.ndim != 2:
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

        radius_x = max(1, (x2 - x1) // 10)
        radius_y = max(1, (y2 - y1) // 10)
        left = max(0, center_x - radius_x)
        right = min(map_width, center_x + radius_x + 1)
        top = max(0, center_y - radius_y)
        bottom = min(map_height, center_y + radius_y + 1)

        patch = depth_values[top:bottom, left:right]
        valid_depths = patch[np.isfinite(patch) & (patch > 0)]
        if valid_depths.size:
            val = round(float(np.median(valid_depths)), 2)
            det["depth_m"] = val
            det["distance_m"] = val

    return detections


def percept_location(detections, frame_width=FRAME_WIDTH, hfov_deg=CAMERA_HFOV_DEG):
    for det in detections:
        center_x = det["x"] + det["width_px"] / 2.0
        offset = (center_x - frame_width / 2.0) / (frame_width / 2.0)
        det["angle_deg"] = round(offset * (hfov_deg / 2.0), 1)
    return detections
def draw_2d_map(all_detections):
    canvas = np.zeros((MAP_SIZE, MAP_SIZE, 3), dtype=np.uint8)
    cx, cy = MAP_SIZE // 2, MAP_SIZE // 2
    scale = (MAP_SIZE * 0.44) / MAX_RANGE_M

    for r_m in range(1, int(MAX_RANGE_M) + 1):
        radius_px = int(r_m * scale)
        cv2.circle(canvas, (cx, cy), radius_px, (55, 55, 55), 1)
        cv2.putText(
            canvas,
            f"{r_m}m",
            (cx + 6, cy - radius_px + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (130, 130, 130),
            1,
        )

    cv2.line(canvas, (0, cy), (MAP_SIZE, cy), (40, 40, 40), 1)
    cv2.line(canvas, (cx, 0), (cx, MAP_SIZE), (40, 40, 40), 1)

    cv2.rectangle(canvas, (cx - 18, cy - 24), (cx + 18, cy + 24), (0, 200, 255), 2)
    cv2.putText(
        canvas,
        "ROBOT",
        (cx - 24, cy + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 200, 255),
        1,
    )

    colors = [(0, 255, 0), (255, 180, 0), (0, 140, 255), (255, 0, 200)]

    for cam_num, detections in all_detections.items():
        mount_deg = CAMERA_MOUNT_ANGLES.get(cam_num, 0.0)
        color = colors[(cam_num - 1) % len(colors)]

        for det in detections:
            dist = det.get("distance_m")
            angle = det.get("angle_deg")
            if dist is None or angle is None or dist <= 0:
                continue

            global_rad = math.radians(mount_deg + angle)
            px = int(cx + dist * math.sin(global_rad) * scale)
            py = int(cy - dist * math.cos(global_rad) * scale)

            if 0 <= px < MAP_SIZE and 0 <= py < MAP_SIZE:
                cv2.circle(canvas, (px, py), 7, color, -1)
                label = f"C{cam_num}:{det['class']} {dist:.1f}m"
                cv2.putText(
                    canvas,
                    label,
                    (min(px + 10, MAP_SIZE - 140), max(py + 4, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                )

    return canvas


def main():
    frame_count = 0
    last_depths = {}

    try:
        while True:
            frame_count += 1
            if frame_count % FRAME_SKIP != 0:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            run_depth = frame_count % DEPTH_EVERY_N_FRAMES == 0
            all_detections = {}

            for camera_number, camera in enumerate(cameras, start=1):
                window_name = f"Camera {camera_number}"

                if not camera.isOpened():
                    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(
                        frame,
                        f"Camera {camera_number} unavailable",
                        (140, 220),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow(window_name, frame)
                    all_detections[camera_number] = []
                    continue

                success, frame = camera.read()
                if not success:
                    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(
                        frame,
                        f"Camera {camera_number} read failed",
                        (140, 220),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    cv2.imshow(window_name, frame)
                    all_detections[camera_number] = []
                    continue

                detections, annotated_frame = detect_objects(frame)
                detections = percept_location(detections, frame_width=frame.shape[1])
                if run_depth:
                    detections = calculate_distance(frame, detections)
                    last_depths[camera_number] = [d["distance_m"] for d in detections]
                elif camera_number in last_depths and len(last_depths[camera_number]) == len(detections):
                    for det, prev_d in zip(detections, last_depths[camera_number]):
                        det["distance_m"] = prev_d
                        det["depth_m"] = prev_d

                all_detections[camera_number] = detections
                print(f"Camera {camera_number}: {detections}")

                display_frame = cv2.resize(annotated_frame, (FRAME_WIDTH, FRAME_HEIGHT))
                cv2.imshow(window_name, display_frame)

            map_canvas = draw_2d_map(all_detections)
            cv2.imshow("Top-Down Map", map_canvas)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        for camera in cameras:
            camera.release()
        cv2.destroyAllWindows()


def test_image(path):
    frame = cv2.imread(path)
    detections, annotated_frame = detect_objects(frame)
    detections = percept_location(detections, frame_width=frame.shape[1])
    detections = calculate_distance(frame, detections)
    print(detections)
    cv2.imshow("Annotated Frame", annotated_frame)
    cv2.imshow("Top-Down Map", draw_2d_map({1: detections}))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()