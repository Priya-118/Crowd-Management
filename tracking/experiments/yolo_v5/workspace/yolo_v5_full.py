import cv2
import torch
import pandas as pd
import time
from pathlib import Path

BASE = Path("../../../../person_detection").resolve()
VIDEO = BASE / "input" / "testvideo.mp4"
YOLOV5_DIR = BASE / "yolov5"
WEIGHTS = YOLOV5_DIR / "yolov5s.pt"

OUT = Path("yolo_v5_full_output")
OUT.mkdir(exist_ok=True)

print("Loading YOLOv5s...")

model = torch.hub.load(
    str(YOLOV5_DIR),
    "custom",
    path=str(WEIGHTS),
    source="local",
    device="cpu"
)

model.classes = [0]
model.conf = 0.25
model.iou = 0.45

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Could not open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

writer = cv2.VideoWriter(
    str(OUT / "detected_full.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video")

records = []
times = []
frame_no = 0

print("Total frames:", total_frames)
print("Resolution:", width, "x", height)
print("Starting full-video detection...")

overall_start = time.perf_counter()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_no += 1

    start = time.perf_counter()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with torch.inference_mode():
        result = model(rgb, size=640)

    detections = result.xyxy[0].cpu().numpy()

    times.append(time.perf_counter() - start)

    for detection in detections:
        x1, y1, x2, y2, confidence, class_id = detection

        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        records.append({
            "frame": frame_no,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "confidence": round(float(confidence), 4)
        })

        cv2.rectangle(
            frame, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            frame,
            f"Person {confidence:.2f}",
            (x1, max(15, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2
        )

    cv2.putText(
        frame,
        f"Persons: {len(detections)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (0, 255, 255), 2
    )

    writer.write(frame)

    if frame_no % 100 == 0:
        print(f"Processed {frame_no}/{total_frames} frames", flush=True)

cap.release()
writer.release()

df = pd.DataFrame(
    records,
    columns=["frame", "x1", "y1", "x2", "y2", "confidence"]
)

df.to_csv(OUT / "detections.csv", index=False)

inference_time = sum(times)
overall_time = time.perf_counter() - overall_start

if frame_no == 0:
    raise RuntimeError("No frames processed")

summary = {
    "model": "YOLOv5s",
    "frames_processed": frame_no,
    "detection_records": len(df),
    "average_detections_per_frame": round(len(df) / frame_no, 2),
    "inference_time_seconds": round(inference_time, 2),
    "average_inference_fps": round(frame_no / inference_time, 2),
    "overall_processing_time_seconds": round(overall_time, 2),
    "confidence_threshold": 0.25,
    "iou_threshold": 0.45,
    "image_size": 640
}

pd.DataFrame([summary]).to_csv(
    OUT / "experiment_summary.csv", index=False
)

print("\nYOLOv5 full-video experiment completed.")

for key, value in summary.items():
    print(f"{key}: {value}")

print("Output:", OUT.resolve())
