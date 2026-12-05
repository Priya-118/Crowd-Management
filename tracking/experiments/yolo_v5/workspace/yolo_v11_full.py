import cv2
import pandas as pd
import time
from pathlib import Path
from ultralytics import YOLO

VIDEO = Path("../../../../person_detection/input/testvideo.mp4")
OUT = Path("yolo_v11_full_output")
OUT.mkdir(exist_ok=True)

print("Loading YOLO11s...")

model = YOLO("yolo11s.pt")
cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO.resolve()}")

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
print("Starting full-video detection...")

overall_start = time.perf_counter()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_no += 1

    start = time.perf_counter()

    result = model.predict(
        frame,
        classes=[0],
        conf=0.25,
        iou=0.45,
        imgsz=640,
        verbose=False,
        device="cpu"
    )[0]

    times.append(time.perf_counter() - start)

    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu())

            records.append({
                "frame": frame_no,
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "confidence": round(confidence, 4)
            })

    writer.write(result.plot())

    if frame_no % 100 == 0:
        print(f"Processed {frame_no}/{total_frames} frames", flush=True)

cap.release()
writer.release()

if frame_no == 0:
    raise RuntimeError("No frames processed")

df = pd.DataFrame(
    records,
    columns=["frame", "x1", "y1", "x2", "y2", "confidence"]
)

df.to_csv(OUT / "detections.csv", index=False)

inference_time = sum(times)
overall_time = time.perf_counter() - overall_start

summary = {
    "model": "YOLO11s",
    "frames_processed": frame_no,
    "detection_records": len(df),
    "average_detections_per_frame": round(len(df)/frame_no, 2),
    "inference_time_seconds": round(inference_time, 2),
    "average_inference_fps": round(frame_no/inference_time, 2),
    "overall_processing_time_seconds": round(overall_time, 2),
    "confidence_threshold": 0.25,
    "iou_threshold": 0.45,
    "image_size": 640
}

pd.DataFrame([summary]).to_csv(
    OUT / "experiment_summary.csv", index=False
)

print("\nYOLOv8 full-video experiment completed.")

for key, value in summary.items():
    print(f"{key}: {value}")

print("Output:", OUT.resolve())

