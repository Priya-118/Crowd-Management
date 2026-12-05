import cv2
import pandas as pd
import time
from pathlib import Path
from ultralytics import YOLO

VIDEO = Path("../../../../person_detection/input/testvideo.mp4")
OUT = Path("yolo_v8_output")
OUT.mkdir(exist_ok=True)

model = YOLO("yolov8s.pt")
cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO.resolve()}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(OUT / "yolov8_150frames.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

records = []
times = []
frame_no = 0

while frame_no < 150:
    ret, frame = cap.read()
    if not ret:
        break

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
                "frame": frame_no + 1,
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "confidence": round(confidence, 4)
            })

    writer.write(result.plot())
    frame_no += 1

cap.release()
writer.release()

df = pd.DataFrame(
    records,
    columns=["frame", "x1", "y1", "x2", "y2", "confidence"]
)
df.to_csv(OUT / "detections.csv", index=False)

total_time = sum(times)

print("\nYOLOv8 experiment completed.")
print("Frames processed:", frame_no)
print("Detection records:", len(df))
print("Average detections/frame:", round(len(df) / frame_no, 2))
print("Inference time (seconds):", round(total_time, 2))
print("Average inference FPS:", round(frame_no / total_time, 2))
print("Output:", OUT.resolve())
