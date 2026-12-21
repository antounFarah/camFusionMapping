import math
import cv2
import numpy as np
from ultralytics import YOLO

CAMERA_INDEXES = [1]
MODEL_PATH = "yolo26n.pt"
CONFIDENCE_THRESHOLD = 0.5

# إعدادات تقريبية للكاميرا (عدّلها حسب كاميرا الـ USB الخاصة فيك)
CAMERA_HFOV_DEG = 65.0  # مجال الرؤية الأفقي بالدرجات

# ارتفاعات متوقعة تقريبية للأغراض بالمتر (عدّلها وأضف أصناف مشروعك)
KNOWN_OBJECT_HEIGHTS_M = {
    "person": 1.70,
    "cup": 0.12,
    "bottle": 0.22,
    "chair": 0.85,
    "box": 0.40,
}
DEFAULT_OBJECT_HEIGHT_M = 0.30


def estimate_distance_and_angle(
    box_height_px: float,
    box_center_x_px: float,
    frame_width_px: int,
    class_name: str,
    hfov_deg: float = CAMERA_HFOV_DEG,
):
    """
    يحسب المسافة التقريبية بالمتر والزاوية الأفقية بالدرجات بالنسبة لمنتصف الكاميرا.
    """
    if box_height_px <= 0 or frame_width_px <= 0:
        return None, None

    real_height_m = KNOWN_OBJECT_HEIGHTS_M.get(class_name.lower(), DEFAULT_OBJECT_HEIGHT_M)

    half_hfov_rad = math.radians(hfov_deg / 2.0)
    focal_length_px = frame_width_px / (2.0 * math.tan(half_hfov_rad))

    # المسافة التقريبية بالمتر
    distance_m = (real_height_m * focal_length_px) / float(box_height_px)

    # الزاوية الأفقية بالدرجات (يسار سالب، يمين موجب)
    frame_center_x = frame_width_px / 2.0
    dx_px = box_center_x_px - frame_center_x
    angle_deg = (dx_px / frame_center_x) * (hfov_deg / 2.0)

    return round(distance_m, 2), round(angle_deg, 1)

cameras = [cv2.VideoCapture(index) for index in CAMERA_INDEXES]
model = YOLO(MODEL_PATH)


def detect_objects(frame):
    """Return object data and an annotated frame for one camera."""
    results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    detections = []
    frame_width = frame.shape[1]

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        width = x2 - x1
        height = y2 - y1
        class_name = model.names[int(box.cls[0])]

        center_x = x1 + (width / 2.0)
        distance_m, angle_deg = estimate_distance_and_angle(
            box_height_px=height,
            box_center_x_px=center_x,
            frame_width_px=frame_width,
            class_name=class_name,
        )

        detections.append(
            {
                "class": class_name,
                "confidence": round(float(box.conf[0]), 3),
                "x": x1,
                "y": y1,
                "width": width,
                "height": height,
                "size": width * height,
                "distance_m": distance_m,
                "angle_deg": angle_deg,
            }
        )

    return detections, results[0].plot()


def main():
    try:
        while True:
            frames = []

            for camera_number, camera in enumerate(cameras, start=1):
                if not camera.isOpened():
                    print(f"Camera {camera_number} could not be opened")
                    frames.append(None)
                    continue

                success, frame = camera.read()
                if not success:
                    print(f"Camera {camera_number} could not read a frame")
                    frames.append(None)
                    continue

                detections, annotated_frame = detect_objects(frame)
                print(f"Camera {camera_number}: {detections}")

                frames.append(cv2.resize(annotated_frame, (640, 640)))

            display_frames = []
            for camera_number, frame in enumerate(frames, start=1):
                if frame is None:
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
                display_frames.append(frame)
    # Construct the grid based on the number of cameras.
            if len(display_frames) == 1:
                grid = display_frames[0]
            elif len(display_frames) == 2:
                grid = cv2.hconcat(display_frames)
            else:
                if len(display_frames) % 2 != 0:
                    display_frames.append(
                        np.zeros((640, 640, 3), dtype="uint8")
                    )

                rows = []
                for index in range(0, len(display_frames), 2):
                    rows.append(cv2.hconcat(display_frames[index:index + 2]))

                grid = cv2.vconcat(rows)

            cv2.imshow("Camera Detection", grid)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        for camera in cameras:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__": 
    main()