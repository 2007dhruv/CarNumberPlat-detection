"""
Test Trained YOLOv8 License Plate Detection Model
Usage:
    python test_yolo.py --image path/to/car.jpg
"""

import os
import sys
import argparse
import cv2

def main():
    parser = argparse.ArgumentParser(description="Test YOLO License Plate Detector")
    parser.add_argument("--image", type=str, default="crop_platimage.jpg", help="Path to car image")
    parser.add_argument("--model", type=str, default="runs/detect/plate_detector/weights/best.pt", help="Path to trained best.pt")
    args = parser.parse_args()
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[-] Error: 'ultralytics' is not installed. Run: pip install ultralytics")
        sys.exit(1)
        
    if not os.path.exists(args.model):
        print(f"[-] Error: Trained model weights '{args.model}' not found.")
        print("    Please run 'python train_yolo.py' first to train the model.")
        sys.exit(1)
        
    print(f"[+] Loading trained YOLO model from '{args.model}'...")
    model = YOLO(args.model)
    
    if not os.path.exists(args.image):
        print(f"[-] Error: Test image '{args.image}' not found.")
        sys.exit(1)
        
    print(f"[+] Running inference on '{args.image}'...")
    results = model.predict(source=args.image, conf=0.25, save=False)[0]
    
    img = cv2.imread(args.image)
    boxes = results.boxes
    
    if len(boxes) == 0:
        print("[-] No license plates detected with confidence >= 0.25.")
        return
        
    print(f"[+] Detected {len(boxes)} license plate(s)!")
    
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        print(f"    Plate {i+1}: Box=({x1}, {y1}, {x2}, {y2}) | Confidence: {conf:.2%}")
        
        # Crop plate
        crop = img[y1:y2, x1:x2]
        crop_path = f"yolo_crop_{i+1}.jpg"
        cv2.imwrite(crop_path, crop)
        print(f"    Saved cropped plate to: {os.path.abspath(crop_path)}")
        
        # Draw on image
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = f"PLATE {conf:.0%}"
        cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        
    out_path = "yolo_detected_output.jpg"
    cv2.imwrite(out_path, img)
    print(f"[+] Saved annotated image to: {os.path.abspath(out_path)}")

if __name__ == "__main__":
    main()
