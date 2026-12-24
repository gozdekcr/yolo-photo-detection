from pathlib import Path

import cv2
import supervision as sv
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
total = 0

for path in sorted(Path("photos").glob("*.jpeg")):
    image = cv2.imread(str(path))
    results = model(image, conf=0.25, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Keep only the cats
    cats = detections[detections["class_name"] == "cat"]

    total += len(cats)
    print(f"{path.stem}: {len(cats)} cat(s)")

print(f"Total: {total}")