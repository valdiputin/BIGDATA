#!/usr/bin/env python3
import sys
import json
import os
sys.path.append(os.getcwd())
from nms import non_max_suppression

current_img = None
boxes_pool = []

for line in sys.stdin:
    line = line.strip()
    if not line: continue

    try:
        img_path, val_str = line.split('\t')
        parts = val_str.split(',')
        box_obj = {
            "path": img_path,
            "bbox": [int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])],
            "score": float(parts[4])
        }
    except: continue

    if current_img == img_path:
        boxes_pool.append(box_obj)
    else:
        if current_img:
            # Ngưỡng thấp (0.15) để giữ được nhiều quả táo nằm sát nhau
            final_boxes = non_max_suppression(boxes_pool, iou_threshold=0.15)
            print(json.dumps({"img": current_img, "detections": final_boxes}))
        current_img = img_path
        boxes_pool = [box_obj]

if current_img:
    final_boxes = non_max_suppression(boxes_pool, iou_threshold=0.15)
    print(json.dumps({"img": current_img, "detections": final_boxes}))