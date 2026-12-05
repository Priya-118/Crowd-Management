import cv2
import numpy as np
from pathlib import Path

VIDEO = Path("../../../../person_detection/input/testvideo.mp4")
OUTPUT = Path("ground_truth_10/images")
OUTPUT.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(VIDEO))

if not cap.isOpened():
    raise RuntimeError("Cannot open video")

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
indices = set(np.linspace(0, total - 1, 10, dtype=int))

frame_idx = 0
saved = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_idx in indices:
        filename = OUTPUT / f"frame_{frame_idx + 1:06d}.jpg"

        if cv2.imwrite(str(filename), frame):
            saved += 1
            print("Saved:", filename.name)

    frame_idx += 1

cap.release()

print("\nExtraction completed.")
print("Total video frames:", total)
print("Extracted frames:", saved)
print("Output:", OUTPUT.resolve())
