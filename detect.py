"""
Vehicle Number Plate Detection (Inference Script)
Supports:
  1. Single Image Detection:  python detect.py --image path/to/car.jpg
  2. Live Webcam Detection:   python detect.py --webcam
  3. Video File Detection:    python detect.py --video path/to/video.mp4
"""

import os
import sys
import time
import argparse
import cv2
import numpy as np

# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf

MODEL_PATH = "best_plate_detector.keras"
IMG_SIZE = 224

def load_model(model_path=MODEL_PATH):
    """Loads the trained Keras model for inference."""
    if not os.path.exists(model_path):
        print(f"[-] Error: Model file '{model_path}' not found in current directory!")
        print("    Please ensure 'best_plate_detector.keras' is in the workspace.")
        sys.exit(1)
    print(f"[+] Loading model from '{model_path}'...")
    model = tf.keras.models.load_model(model_path, compile=False)
    print("[+] Model loaded successfully!")
    return model

def refine_plate_box(x1, y1, x2, y2, img_w, img_h):
    """
    Refines raw CNN coordinates:
    Enforces real-world plate aspect ratio (width / height ~ 3.3).
    Prevents the 'thin slit' problem.
    """
    w = max(10, x2 - x1)
    h = max(2, y2 - y1)
    
    expected_h = int(w / 3.3)
    if h < expected_h:
        center_y = (y1 + y2) // 2
        y1 = max(0, center_y - expected_h // 2)
        y2 = min(img_h, center_y + expected_h // 2)
        
    return max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)

def predict_plate_box(model, frame):
    """
    Takes an OpenCV BGR frame, preprocesses it, runs inference,
    and returns refined pixel coordinates (x1, y1, x2, y2).
    """
    h, w, _ = frame.shape
    
    # Preprocess
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype(np.float32) / 255.0
    input_tensor = np.expand_dims(normalized, axis=0)
    
    # Inference: [xmin, ymin, xmax, ymax] normalized [0, 1]
    pred = model.predict(input_tensor, verbose=0)[0]
    p_xmin, p_ymin, p_xmax, p_ymax = pred
    
    raw_x1 = int(p_xmin * w)
    raw_y1 = int(p_ymin * h)
    raw_x2 = int(p_xmax * w)
    raw_y2 = int(p_ymax * h)
    
    # Refine aspect ratio
    x1, y1, x2, y2 = refine_plate_box(raw_x1, raw_y1, raw_x2, raw_y2, w, h)
    return x1, y1, x2, y2

def draw_plate_box(frame, box, label="NUMBER PLATE"):
    """Draws a bounding box and label on the frame."""
    x1, y1, x2, y2 = box
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    label_w, label_h = label_size
    banner_y1 = max(0, y1 - label_h - 10)
    cv2.rectangle(frame, (x1, banner_y1), (x1 + label_w + 10, y1), (0, 255, 0), -1)
    
    cv2.putText(frame, label, (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return frame

def run_on_image(model, image_path, save=True, show=True):
    """Detects number plate on a single image file."""
    if not os.path.exists(image_path):
        print(f"[-] Error: Image path '{image_path}' does not exist.")
        return
        
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[-] Error: Could not read image from '{image_path}'.")
        return
        
    start_t = time.time()
    x1, y1, x2, y2 = predict_plate_box(model, frame)
    inference_time = (time.time() - start_t) * 1000
    
    print(f"[+] Plate Detected: Box=({x1}, {y1}, {x2}, {y2}) | Inference Time: {inference_time:.1f}ms")
    
    # Crop plate region with slight padding
    h_f, w_f = frame.shape[:2]
    pad_y = int((y2 - y1) * 0.1)
    pad_x = int((x2 - x1) * 0.05)
    cy1 = max(0, y1 - pad_y)
    cy2 = min(h_f, y2 + pad_y)
    cx1 = max(0, x1 - pad_x)
    cx2 = min(w_f, x2 + pad_x)
    
    cropped_plate = frame[cy1:cy2, cx1:cx2]
    annotated = draw_plate_box(frame.copy(), (x1, y1, x2, y2))
    
    if save:
        base_name = os.path.basename(image_path)
        out_path = f"detected_{base_name}"
        cv2.imwrite(out_path, annotated)
        print(f"[+] Saved annotated result to: {os.path.abspath(out_path)}")
        
        if cropped_plate.size > 0:
            crop_out = f"crop_{base_name}"
            cv2.imwrite(crop_out, cropped_plate)
            print(f"[+] Saved cropped plate to:    {os.path.abspath(crop_out)}")
            
    if show:
        cv2.imshow("Number Plate Detection", annotated)
        if cropped_plate.size > 0:
            cv2.imshow("Cropped License Plate", cropped_plate)
        print("[+] Press any key in the image window to exit...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def run_on_video(model, video_source, is_webcam=False, save=False):
    """Detects number plate on a live webcam feed or video file."""
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[-] Error: Could not open video source '{video_source}'.")
        return
        
    source_name = "Webcam" if is_webcam else f"Video ({video_source})"
    print(f"[+] Started {source_name}. Press 'q' to quit.")
    
    writer = None
    if save and not is_webcam:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter("output_detected.mp4", fourcc, fps, (w, h))

    prev_time = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        x1, y1, x2, y2 = predict_plate_box(model, frame)
        draw_plate_box(frame, (x1, y1, x2, y2))
        
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        if writer:
            writer.write(frame)
            
        cv2.imshow("Live Plate Detection - Press 'q' to Quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[+] Quitting stream...")
            break
            
    cap.release()
    if writer:
        writer.release()
        print("[+] Saved video output to 'output_detected.mp4'")
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Vehicle Number Plate Detection (CNN Inference)")
    parser.add_argument("--image", type=str, help="Path to input image")
    parser.add_argument("--video", type=str, help="Path to input video file")
    parser.add_argument("--webcam", action="store_true", help="Run detection on live webcam")
    parser.add_argument("--cam-id", type=int, default=0, help="Webcam device ID (default: 0)")
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window (headless/server)")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Path to .keras model file")
    args = parser.parse_args()
    
    model = load_model(args.model)
    
    if args.image:
        run_on_image(model, args.image, save=True, show=not args.no_show)
    elif args.video:
        run_on_video(model, args.video, is_webcam=False, save=True)
    elif args.webcam:
        run_on_video(model, args.cam_id, is_webcam=True, save=False)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
