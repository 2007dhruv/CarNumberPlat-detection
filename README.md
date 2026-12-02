# Vehicle Number Plate Detection and Recognition (ANPR)

An end-to-end deep learning system for automated vehicle license plate detection, cropping, optical character recognition (OCR), and entry logging.

---

## Features

- **High-Accuracy Plate Detection**: Powered by fine-tuned **YOLOv8** (`runs/detect/plate_detector/weights/best.pt`) and custom **CNN** (`best_plate_detector.keras`).
- **Clean License Plate Cropping**: Extracts the license plate patch at full resolution without clipping.
- **Character Recognition (OCR)**: Integrates EasyOCR to automatically read vehicle registration numbers.
- **Interactive Web Frontend**: Built with Streamlit (`app.py`), supporting:
  - Drag-and-drop vehicle photo upload
  - Live camera / webcam snapshot capture
  - Plate details & visual bounding box display
  - Automated vehicle entry logging into CSV
  - Log download as CSV
- **Standalone CLI Tool**: Run inference on images, videos, or real-time webcam streams (`detect.py`).

---

## Installation

```bash
pip install -r requirements.txt
```

---

## How to Run

### 1. Launch the Web Application
```bash
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run CLI Detection

**On a Single Image:**
```bash
python detect.py --image path/to/car.jpg
```

**On Live Webcam Stream:**
```bash
python detect.py --webcam
```

**On a Video File:**
```bash
python detect.py --video path/to/video.mp4
```

---

## Project Structure

```
├── app.py                             # Streamlit web application
├── detect.py                          # Standalone CLI inference script
├── train_yolo.py                      # YOLOv8 training script
├── test_yolo.py                       # YOLO testing script
├── prepare_yolo_data.py               # VOC XML to YOLO format converter
├── number_plate_detection.ipynb       # Step-by-step Jupyter training notebook
├── best_plate_detector.keras          # Trained custom CNN model
├── runs/detect/plate_detector/weights # Trained YOLOv8 model weights (best.pt)
├── requirements.txt                   # Project dependencies
├── plate_records.csv                  # Vehicle entry log database
├── detected_crops/                    # Cropped license plate images
├── yolo_dataset/                      # YOLO train/val splits and data.yaml
└── photos/                            # Raw dataset images and annotations
```
