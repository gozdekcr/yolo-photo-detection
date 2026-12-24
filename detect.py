from pathlib import Path

import cv2
import supervision as sv
from ultralytics import YOLO

thresholds = [0.1, 0.25, 0.6]

model = YOLO("yolov8n.pt")
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator(smart_position=True)

Path("results").mkdir(exist_ok=True)

for path in sorted(Path("photos").glob("*.jpeg")):
    image = cv2.imread(str(path))

    for conf in thresholds:
        results = model(image, conf=conf, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Example label: "cat 0.89"
        labels = [
            f"{name} {score:.2f}"
            for name, score in zip(detections["class_name"], detections.confidence)
        ]

        # Draw on a copy, so the next threshold starts with a clean photo
        annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
        annotated = label_annotator.annotate(
            scene=annotated, detections=detections, labels=labels
        )

        cv2.imwrite(f"results/{path.stem}_conf{int(conf * 100)}.jpeg", annotated)
        print(f"{path.stem} | conf {conf} | {', '.join(labels) or 'nothing found'}")