import os
import glob
import shutil
import xml.etree.ElementTree as ET
import pandas as pd
from sklearn.model_selection import train_test_split

def convert_voc_to_yolo():
    base_dir = "photos"
    output_dir = "yolo_dataset"
    
    # Setup directories
    train_img_dir = os.path.join(output_dir, "train", "images")
    train_lbl_dir = os.path.join(output_dir, "train", "labels")
    val_img_dir = os.path.join(output_dir, "val", "images")
    val_lbl_dir = os.path.join(output_dir, "val", "labels")
    
    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)
        
    xml_files = glob.glob(os.path.join(base_dir, "**", "*.xml"), recursive=True)
    img_exts = ('.jpg', '.jpeg', '.png')
    records = []
    
    print(f"Scanning {len(xml_files)} XML files...")
    
    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            dirname = os.path.dirname(xml_file)
            
            # Find matching image file
            filename = root.findtext('filename')
            candidate_paths = []
            if filename:
                candidate_paths.append(os.path.join(dirname, filename))
            
            base_no_ext = os.path.splitext(xml_file)[0]
            for ext in img_exts:
                candidate_paths.append(base_no_ext + ext)
                candidate_paths.append(xml_file.replace('.xml', ext))
                
            img_path = None
            for cp in candidate_paths:
                if cp and os.path.exists(cp) and cp.lower().endswith(img_exts):
                    img_path = cp
                    break
                    
            if not img_path:
                clean_stem = os.path.splitext(os.path.basename(xml_file))[0].replace('.jpg','').replace('.jpeg','').replace('.png','')
                for f in os.listdir(dirname):
                    if clean_stem in f and f.lower().endswith(img_exts):
                        img_path = os.path.join(dirname, f)
                        break
                        
            if not img_path:
                continue
                
            size = root.find('size')
            if size is None:
                continue
            width = float(size.findtext('width'))
            height = float(size.findtext('height'))
            if width <= 0 or height <= 0:
                continue
                
            boxes = []
            for obj in root.findall('object'):
                bnd = obj.find('bndbox')
                if bnd is None:
                    continue
                xmin = float(bnd.findtext('xmin'))
                ymin = float(bnd.findtext('ymin'))
                xmax = float(bnd.findtext('xmax'))
                ymax = float(bnd.findtext('ymax'))
                
                # YOLO format: class_id, x_center, y_center, width, height (normalized 0 to 1)
                x_center = ((xmin + xmax) / 2.0) / width
                y_center = ((ymin + ymax) / 2.0) / height
                box_w = (xmax - xmin) / width
                box_h = (ymax - ymin) / height
                
                # Clip values
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                box_w = max(0.0, min(1.0, box_w))
                box_h = max(0.0, min(1.0, box_h))
                
                if box_w > 0 and box_h > 0:
                    boxes.append(f"0 {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
                    
            if boxes:
                records.append({
                    "img_path": img_path,
                    "boxes": boxes
                })
        except Exception:
            continue
            
    print(f"Successfully processed {len(records)} valid pairs.")
    
    # Train / Val Split (80% / 20%)
    train_records, val_records = train_test_split(records, test_size=0.20, random_state=42)
    print(f"Train split: {len(train_records)} | Validation split: {len(val_records)}")
    
    def copy_and_write(record_list, target_img_dir, target_lbl_dir):
        for idx, item in enumerate(record_list):
            src_img = item["img_path"]
            ext = os.path.splitext(src_img)[1].lower()
            unique_name = f"plate_{idx:05d}{ext}"
            dst_img = os.path.join(target_img_dir, unique_name)
            
            # Copy image
            shutil.copy2(src_img, dst_img)
            
            # Write label file
            label_name = f"plate_{idx:05d}.txt"
            dst_lbl = os.path.join(target_lbl_dir, label_name)
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(item["boxes"]))
                
    print("Writing training set...")
    copy_and_write(train_records, train_img_dir, train_lbl_dir)
    print("Writing validation set...")
    copy_and_write(val_records, val_img_dir, val_lbl_dir)
    
    # Create data.yaml
    yaml_content = f"""path: {os.path.abspath(output_dir).replace('\\\\', '/')}
train: train/images
val: val/images

nc: 1
names: ['license_plate']
"""
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
        
    print(f"\n[+] YOLO dataset prepared successfully in: {os.path.abspath(output_dir)}")
    print(f"[+] data.yaml generated at: {os.path.abspath(yaml_path)}")

if __name__ == "__main__":
    convert_voc_to_yolo()
