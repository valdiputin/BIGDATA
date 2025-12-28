def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1, xi2, yi2 = x1+w1, y1+h1, x2+w2, y2+h2
    xx1, yy1 = max(x1, x2), max(y1, y2)
    xx2, yy2 = min(xi1, xi2), min(yi1, yi2)
    w_inter, h_inter = max(0, xx2-xx1), max(0, yy2-yy1)
    area_inter = w_inter * h_inter
    area1, area2 = w1*h1, w2*h2
    return area_inter / (area1 + area2 - area_inter + 1e-6)

def non_max_suppression(boxes_list, iou_threshold=0.5):
    if not boxes_list: return []
    # Sắp xếp theo score giảm dần
    boxes_list = sorted(boxes_list, key=lambda x: x['score'], reverse=True)
    keep_boxes = []
    while boxes_list:
        current = boxes_list.pop(0)
        keep_boxes.append(current)
        boxes_list = [other for other in boxes_list if calculate_iou(current['bbox'], other['bbox']) < iou_threshold]
    return keep_boxes