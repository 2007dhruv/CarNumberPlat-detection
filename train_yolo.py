"""
Train Custom YOLOv8 Model on Vehicle License Plate Dataset
Run:
    python train_yolo.py
"""

import os
import sys

def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[-] Error: 'ultralytics' is not installed.")
        print("[+] Please install it by running:")
        print("    pip install ultralytics")
        sys.exit(1)
        
    yaml_path = os.path.abspath("yolo_dataset/data.yaml")
    if not os.path.exists(yaml_path):
        print(f"[-] Error: Dataset config '{yaml_path}' not found!")
        sys.exit(1)
        
    print("[+] Loading pre-trained YOLOv8 nano backbone...")
    model = YOLO("yolov8n.pt")
    
    print("[+] Starting training on custom license plate dataset...")
    print(f"[+] Dataset config: {yaml_path}")
    
    # Train the model
    results = model.train(
        data=yaml_path,
        epochs=25,
        imgsz=640,
        batch=16,
        name="plate_detector",
        save=True,
        verbose=True
    )
    
    best_weights = os.path.join("runs", "detect", "plate_detector", "weights", "best.pt")
    if os.path.exists(best_weights):
        print("\n" + "="*50)
        print("[+] TRAINING COMPLETED SUCCESSFULLY!")
        print(f"[+] Best trained model saved at: {os.path.abspath(best_weights)}")
        print("="*50)

if __name__ == "__main__":
    main()
