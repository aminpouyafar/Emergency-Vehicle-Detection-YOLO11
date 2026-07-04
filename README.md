# Emergency Vehicle Detection using YOLO11

This project trains a YOLO11 object detection model to classify vehicles into two categories:

- Emergency Vehicle
- Non-Emergency Vehicle

The project includes data preparation, training, evaluation, visualization, and inference using a trained YOLO11 model.

---

## Project Structure

```text
YOLO_Emergency_Vehicle_Detection/
│
├── assets/
│   ├── Prediction.png
│   ├── results.png
│   └── confusion_matrix.png
│
├── emergency_vehicle_dataset/
├── notebooks/
│   └── YOLO_Emergency_Vehicle_Detection.ipynb
│
├── runs/
├── inference.py
├── README.md
├── .gitignore
```

---

## Training

Training was performed using the Ultralytics YOLO11 framework.

```python
model.train(
    data="emergency_vehicle_dataset/data.yaml",
    epochs=50,
    imgsz=640
)
```

The best model weights are automatically saved as:

```
runs/detect/.../weights/best.pt
```

---

## Evaluation

Model performance was evaluated on the test set.

Metrics include:

- Precision
- Recall
- mAP@0.5
- mAP@0.5:0.95

Training curves and evaluation plots are available in the **assets/** directory.

---
## Results

Performance on the test set:

| Metric | Value |
|--------|------:|
| Precision | 93.3% |
| Recall | 83.1% |
| mAP@50 | 86.0% |
| mAP@50-95 | 69.0% |

The project also includes:

- Training curves (`results.png`)
- Confusion Matrix (`confusion_matrix.png`)
- Sample Predictions (`Prediction.png`)

These figures are available in the **assets/** directory.

---

## Inference

Run inference on a custom image using:

```bash
python inference.py

```
or load the trained model in Python:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/.../weights/best.pt")results = model.predict("image.jpg")

```

## Technologies

- Python
- PyTorch
- Ultralytics YOLO11
- OpenCV
- Matplotlib

---
This project was developed for educational purposes and demonstrates a complete YOLO11 object detection pipeline, including training, evaluation, visualization, and inference.
