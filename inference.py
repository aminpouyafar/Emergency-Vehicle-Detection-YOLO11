from ultralytics import YOLO
import cv2
import os
import matplotlib.pyplot as plt

print(os.getcwd())

# Load trained model
model = YOLO(
    r"D:\AI 2026\AI course\Session 15 (YOLO)\YOLO_Emergency_Vehicle_Detection\runs\detect\runs\emergency_vehicle_detection\weights\best.pt"
)

# Image for inference
img_path = r"D:\AI 2026\AI course\Session 15 (YOLO)\YOLO_Emergency_Vehicle_Detection\emergency_vehicle_dataset\images\test\5dd7dcd0-1865.jpg"

# Prediction
results = model.predict(img_path, conf=0.5)

# Read image
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Draw predictions
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])

        label = f"{model.names[cls]} {conf:.2f}"

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Put label inside image
        text_y = y1 - 8 if y1 > 20 else y1 + 18

        cv2.putText(
            img,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 0),
            1,
            cv2.LINE_AA
        )

# Display
plt.figure(figsize=(8, 8), dpi=150)
plt.imshow(img)
plt.axis("off")
plt.show()