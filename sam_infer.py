import torch
import cv2
import numpy as np
import sys
import os
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

CHECKPOINT_PATH = "sam_vit_b_01ec64.pth" 
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GLOBAL_GENERATOR = None

def load_model():
    global GLOBAL_GENERATOR
    if GLOBAL_GENERATOR is not None:
        return GLOBAL_GENERATOR

    sys.stderr.write(f"--- [SAM] Loading model to {DEVICE}...\n")
    try:
        sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
        sam.to(device=DEVICE)

        GLOBAL_GENERATOR = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=32,           # Tăng lưới điểm để tìm vật thể nhỏ
            pred_iou_thresh=0.4,          # Giảm ngưỡng để không bỏ sót vật thể sát nhau
            stability_score_thresh=0.8,   # Giảm nhẹ để nhạy hơn
            crop_n_layers=1               # Cắt nhỏ ảnh để soi kỹ hơn
        )
        sys.stderr.write("--- [SAM] Model Loaded!\n")
    except Exception as e:
        sys.stderr.write(f"ERROR: {str(e)}\n")
        sys.exit(1)
    return GLOBAL_GENERATOR

def run_sam(image_path):
    if not os.path.exists(image_path): return []
    try:
        generator = load_model()
        image = cv2.imread(image_path)
        if image is None: return []
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        masks = generator.generate(image_rgb)
        results = []
        for mask_data in masks:
            x, y, w, h = mask_data['bbox']
            if w > 5 and h > 5: # Giảm ngưỡng kích thước vật thể
                results.append([int(x), int(y), int(w), int(h), round(float(mask_data['predicted_iou']), 4)])
        return results
    except Exception as e:
        sys.stderr.write(f"Error processing {image_path}: {str(e)}\n")
        return []