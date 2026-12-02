import os
import time
import datetime
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import streamlit as st

# Configure page settings
st.set_page_config(
    page_title="Vehicle License Plate Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom minimal styling
st.markdown("""
    <style>
        .main-header {
            font-size: 24px;
            font-weight: 600;
            color: #1f2937;
            margin-bottom: 4px;
        }
        .sub-header {
            font-size: 14px;
            color: #6b7280;
            margin-bottom: 24px;
        }
        .info-box {
            background-color: #f3f4f6;
            border-left: 3px solid #3b82f6;
            padding: 8px 12px;
            font-size: 13px;
            color: #374151;
            margin-bottom: 12px;
        }
    </style>
""", unsafe_allow_html=True)

YOLO_MODEL_PATH = "runs/detect/plate_detector/weights/best.pt"
KERAS_MODEL_PATH = "best_plate_detector.keras"
RECORDS_FILE = "plate_records.csv"
CROPS_DIR = "detected_crops"
IMG_SIZE = 224

os.makedirs(CROPS_DIR, exist_ok=True)

if not os.path.exists(RECORDS_FILE):
    df_init = pd.DataFrame(columns=["Timestamp", "Plate_Number", "Source_File", "Crop_File", "Coordinates"])
    df_init.to_csv(RECORDS_FILE, index=False)


@st.cache_resource
def check_ocr_availability():
    """Checks if easyocr or pytesseract is installed."""
    try:
        import easyocr
        return "easyocr"
    except ImportError:
        pass
    try:
        import pytesseract
        return "pytesseract"
    except ImportError:
        pass
    return None


@st.cache_resource
def load_detection_model():
    """
    Smart model loader:
    Prefers high-accuracy YOLOv8 model if trained (runs/detect/plate_detector/weights/best.pt).
    Falls back to Keras CNN model otherwise.
    """
    if os.path.exists(YOLO_MODEL_PATH):
        try:
            from ultralytics import YOLO
            model = YOLO(YOLO_MODEL_PATH)
            return model, "YOLOv8"
        except Exception:
            pass
            
    if os.path.exists(KERAS_MODEL_PATH):
        import tensorflow as tf
        model = tf.keras.models.load_model(KERAS_MODEL_PATH, compile=False)
        return model, "CNN (Keras)"
        
    return None, "None"


def run_yolo_inference(model, image_bgr):
    """Runs inference using trained YOLOv8 model."""
    results = model.predict(source=image_bgr, conf=0.25, verbose=False)[0]
    boxes = results.boxes
    annotated = image_bgr.copy()
    
    if len(boxes) == 0:
        return annotated, None, (0, 0, 0, 0)
        
    best_box = sorted(boxes, key=lambda b: float(b.conf[0]), reverse=True)[0]
    x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
    conf = float(best_box.conf[0])
    
    h_img, w_img = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    cropped = image_bgr[y1:y2, x1:x2]
    
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 3)
    cv2.putText(annotated, f"PLATE {conf:.0%}", (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2, cv2.LINE_AA)
                
    return annotated, cropped, (x1, y1, x2, y2)


def run_cnn_inference(model, image_bgr):
    """Runs inference using Keras CNN model with aspect ratio refinement."""
    h_orig, w_orig, _ = image_bgr.shape
    
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
    normalized = resized.astype(np.float32) / 255.0
    input_tensor = np.expand_dims(normalized, axis=0)
    
    pred = model.predict(input_tensor, verbose=0)[0]
    p_xmin, p_ymin, p_xmax, p_ymax = pred
    
    raw_x1 = int(p_xmin * w_orig)
    raw_y1 = int(p_ymin * h_orig)
    raw_x2 = int(p_xmax * w_orig)
    raw_y2 = int(p_ymax * h_orig)
    
    w = max(10, raw_x2 - raw_x1)
    h = max(2, raw_y2 - raw_y1)
    expected_h = int(w / 3.3)
    if h < expected_h:
        center_y = (raw_y1 + raw_y2) // 2
        y1 = max(0, center_y - expected_h // 2)
        y2 = min(h_orig, center_y + expected_h // 2)
    else:
        y1, y2 = raw_y1, raw_y2
    x1, x2 = max(0, raw_x1), min(w_orig, raw_x2)
    
    # Slight padding to ensure characters near borders aren't cut off
    pad_x = int((x2 - x1) * 0.04)
    pad_y = int((y2 - y1) * 0.08)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w_orig, x2 + pad_x)
    cy2 = min(h_orig, y2 + pad_y)
    
    cropped = image_bgr[cy1:cy2, cx1:cx2]
    annotated = image_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 3)
    cv2.putText(annotated, "NUMBER PLATE", (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2, cv2.LINE_AA)
                
    return annotated, cropped, (x1, y1, x2, y2)


def read_plate_ocr(cropped_bgr):
    """
    Attempts to read license plate characters using easyocr.
    Applies image enhancement (scaling + contrast normalization) for clear reading.
    """
    if cropped_bgr is None or cropped_bgr.size == 0:
        return ""
        
    h, w = cropped_bgr.shape[:2]
    # Resize up to standard OCR resolution
    if h < 80:
        scale = 80.0 / max(1, h)
        cropped_bgr = cv2.resize(cropped_bgr, (int(w * scale), 80), interpolation=cv2.INTER_CUBIC)
        
    # EasyOCR
    try:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        results = reader.readtext(cropped_bgr)
        if results:
            # Combine detected text blocks
            full_text = " ".join([r[1] for r in results]).strip()
            # Clean alphanumeric
            cleaned = "".join([c for c in full_text if c.isalnum() or c == ' ']).upper()
            if cleaned:
                return cleaned
    except Exception:
        pass
        
    return ""


def log_record(plate_number, source_file, crop_file, box_coords):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    coords_str = f"{box_coords[0]},{box_coords[1]},{box_coords[2]},{box_coords[3]}"
    new_entry = pd.DataFrame([{
        "Timestamp": timestamp,
        "Plate_Number": plate_number,
        "Source_File": source_file,
        "Crop_File": crop_file,
        "Coordinates": coords_str
    }])
    new_entry.to_csv(RECORDS_FILE, mode='a', header=not os.path.exists(RECORDS_FILE), index=False)


# Main App Layout
st.markdown('<div class="main-header">Vehicle Number Plate Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Automated license plate localization, recognition, and record logging.</div>', unsafe_allow_html=True)

model, model_name = load_detection_model()
if model is None:
    st.error("No model found. Please train either YOLO or CNN model.")
    st.stop()

ocr_engine = check_ocr_availability()

with st.sidebar:
    st.markdown("### System Configuration")
    input_mode = st.radio("Input Source", ["Upload Image", "Webcam Capture"])
    
    st.markdown("---")
    st.markdown("### Model Information")
    st.text(f"Detection Engine: {model_name}")
    if ocr_engine:
        st.text(f"OCR Engine: {ocr_engine} (Active)")
    else:
        st.text("OCR Engine: Not Installed")
        st.info("Run in terminal:\npip install easyocr\nto enable automatic character reading.")
        
    st.markdown("---")
    st.markdown("### Log Management")
    if os.path.exists(RECORDS_FILE):
        log_df_sidebar = pd.read_csv(RECORDS_FILE)
        st.text(f"Total Logged Plates: {len(log_df_sidebar)}")
    else:
        st.text("Total Logged Plates: 0")
        
    if st.button("Clear All Records"):
        pd.DataFrame(columns=["Timestamp", "Plate_Number", "Source_File", "Crop_File", "Coordinates"]).to_csv(RECORDS_FILE, index=False)
        st.success("All records cleared.")
        st.rerun()

input_image_bgr = None
source_filename = "unknown"

col_input, col_results = st.columns([1, 1], gap="medium")

with col_input:
    st.markdown("#### 1. Input Image")
    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader("Select vehicle photo", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            source_filename = uploaded_file.name
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            input_image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            st.image(cv2.cvtColor(input_image_bgr, cv2.COLOR_BGR2RGB), caption=f"Selected: {source_filename}", use_container_width=True)
    else:
        camera_image = st.camera_input("Capture vehicle image via camera")
        if camera_image is not None:
            source_filename = f"capture_{int(time.time())}.jpg"
            file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
            input_image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

with col_results:
    st.markdown("#### 2. Detection and Extraction")
    if input_image_bgr is not None:
        with st.spinner("Detecting license plate..."):
            if "YOLO" in model_name:
                annotated_bgr, cropped_bgr, box = run_yolo_inference(model, input_image_bgr)
            else:
                annotated_bgr, cropped_bgr, box = run_cnn_inference(model, input_image_bgr)
            
            ocr_text = read_plate_ocr(cropped_bgr) if ocr_engine else ""
            
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption="Detected Vehicle with Bounding Box", use_container_width=True)
        
        st.markdown("---")
        st.markdown("#### 3. Plate Details & Save")
        crop_col1, crop_col2 = st.columns([1, 2])
        
        with crop_col1:
            if cropped_bgr is not None and cropped_bgr.size > 0:
                crop_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
                st.image(crop_rgb, caption="Cropped Plate", use_container_width=True)
            else:
                st.warning("Plate region not found.")
                
        with crop_col2:
            st.text(f"Coordinates: ({box[0]}, {box[1]}) to ({box[2]}, {box[3]})")
            st.text(f"Dimensions: {box[2] - box[0]}px x {box[3] - box[1]}px")
            
            # Form ensures text input and button submit together without losing data
            with st.form("plate_record_form"):
                default_val = ocr_text if ocr_text else ""
                plate_number_input = st.text_input(
                    "License Plate Number",
                    value=default_val,
                    placeholder="Type or verify plate number (e.g. KL11BD3333)"
                )
                
                if not ocr_engine:
                    st.caption("Automatic OCR is not installed. Type the plate number above, or run 'pip install easyocr' in terminal.")
                
                submitted = st.form_submit_button("Save Record to Log", type="primary")
                
                if submitted:
                    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    crop_filename = f"crop_{timestamp_str}.jpg"
                    crop_save_path = os.path.join(CROPS_DIR, crop_filename)
                    if cropped_bgr is not None and cropped_bgr.size > 0:
                        cv2.imwrite(crop_save_path, cropped_bgr)
                        
                    clean_number = plate_number_input.strip().upper()
                    if not clean_number:
                        clean_number = "UNRECOGNIZED"
                        
                    log_record(clean_number, source_filename, crop_save_path, box)
                    st.success(f"Record for '{clean_number}' saved successfully.")
                    time.sleep(0.5)
                    st.rerun()
    else:
        st.info("Upload an image or take a photo on the left to run detection.")

st.markdown("---")
st.markdown("#### Vehicle Entry Records")
if os.path.exists(RECORDS_FILE):
    log_df = pd.read_csv(RECORDS_FILE)
    if not log_df.empty:
        st.dataframe(log_df.iloc[::-1].reset_index(drop=True), use_container_width=True)
        csv_data = log_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Log as CSV", data=csv_data, file_name="plate_records.csv", mime="text/csv")
    else:
        st.text("No records logged yet.")
else:
    st.text("No records logged yet.")
