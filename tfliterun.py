#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np, sys
import tflite_runtime.interpreter as tflite
from pathlib import Path
from pprint import pprint
# -----------------------------
# Config
# -----------------------------
IMG_PATH = "face-640x640.bmp"
TFLITE_PATH = "yolov8n-face_full_integer_quant.tflite"
INPUT_SIZE = (320, 320)  # (W, H)
CONF_THRES = 0.25
IOU_THRES = 0.45
CLASS_NAMES = [str(i) for i in range(80)]  # replace with real class names if needed
if len(sys.argv) > 1:
    TFLITE_PATH = sys.argv[1]
    print(f"Using model: {TFLITE_PATH}")
    if len(sys.argv) > 2:
        IMG_PATH = sys.argv[2]
        print(f"Using image: {IMG_PATH}")

# -----------------------------
# Optional: your postprocess hook
# You can replace this with your own yolov8n_post()
# Input: pred_f32 -> np.ndarray of shape (1, 84, 2100), float32 (dequantized)
# Output: list of detections: [ (x1,y1,x2,y2,score,cls_id) ... ] in original image coords
# -----------------------------
def yolov8n_post(pred_f32, img_shape_hw, conf_thres=0.25, iou_thres=0.45):
    """
    YOLOv8 post-processing implementation.
    - pred_f32: (1,84,2100) or (1,5,2100) float32 after dequantization
    - img_shape_hw: (H, W) of the original image
    Return: list of detections [x1, y1, x2, y2, score, cls_id]
    """
    H0, W0 = img_shape_hw
    INPUT_W, INPUT_H = 320, 320

    # Calculate scaling factors from model input to original image
    scale_x = W0 / INPUT_W
    scale_y = H0 / INPUT_H

    # Auto-detect tensor format based on shape
    if pred_f32.shape[1] == 84:
        # Format: (1, 84, 2100) = 4 bbox + 80 classes
        return _process_multi_class(pred_f32, scale_x, scale_y, conf_thres, iou_thres)
    elif pred_f32.shape[1] == 5:
        # Format: (1, 5, 2100) = 4 bbox + 1 confidence
        return _process_single_class(pred_f32, scale_x, scale_y, conf_thres, iou_thres)
    else:
        raise ValueError(f"Unsupported tensor shape: {pred_f32.shape}")


def _process_multi_class(pred_f32, scale_x, scale_y, conf_thres, iou_thres):
    """Process (1, 84, 2100) format: 4 bbox + 80 classes"""
    # Extract components
    boxes = pred_f32[0, :4, :]  # (4, 2100) - xywh format
    class_scores = pred_f32[0, 4:, :]  # (80, 2100) - class probabilities

    # Get max class score and class index for each detection
    max_scores = np.max(class_scores, axis=0)  # (2100,)
    class_ids = np.argmax(class_scores, axis=0)  # (2100,)

    # Apply confidence threshold
    valid_mask = max_scores > conf_thres
    if not np.any(valid_mask):
        return []

    # Filter valid detections
    boxes_valid = boxes[:, valid_mask]  # (4, N)
    scores_valid = max_scores[valid_mask]  # (N,)
    class_ids_valid = class_ids[valid_mask]  # (N,)

    # Convert to detections format and apply coordinate scaling
    detections = []
    for i in range(boxes_valid.shape[1]):
        cx, cy, w, h = boxes_valid[:, i]
        score = scores_valid[i]
        cls_id = class_ids_valid[i]

        # Convert xywh to xyxy and scale to original image dimensions
        x1, y1, x2, y2 = _xywh_to_xyxy_scaled(cx, cy, w, h, scale_x, scale_y)
        detections.append([x1, y1, x2, y2, score, cls_id])

    # Apply NMS
    return _simple_nms(detections, iou_thres)


def _process_single_class(pred_f32, scale_x, scale_y, conf_thres, iou_thres):
    """Process (1, 5, 2100) format: 4 bbox + 1 confidence"""
    # Extract components
    boxes = pred_f32[0, :4, :]  # (4, 2100) - xywh format
    confidences = pred_f32[0, 4, :]  # (2100,) - confidence scores

    # Apply confidence threshold
    valid_mask = confidences > conf_thres
    if not np.any(valid_mask):
        return []

    # Filter valid detections
    boxes_valid = boxes[:, valid_mask]  # (4, N)
    scores_valid = confidences[valid_mask]  # (N,)

    # Convert to detections format and apply coordinate scaling
    detections = []
    for i in range(boxes_valid.shape[1]):
        cx, cy, w, h = boxes_valid[:, i]
        score = scores_valid[i]
        cls_id = 0  # Single class (face detection)

        # Convert xywh to xyxy and scale to original image dimensions
        x1, y1, x2, y2 = _xywh_to_xyxy_scaled(cx, cy, w, h, scale_x, scale_y)
        detections.append([x1, y1, x2, y2, score, cls_id])

    # Apply NMS
    return _simple_nms(detections, iou_thres)

def _xywh_to_xyxy_scaled(cx, cy, w, h, scale_x, scale_y):
    """
    Convert xywh (center format) to xyxy (corner format) and scale to original image dimensions.
    - cx, cy: center coordinates (normalized [0,1])
    - w, h: width, height (normalized [0,1])
    - scale_x, scale_y: scaling factors to original image
    """
    # First convert normalized coordinates to model input coordinates (320x320)
    INPUT_SIZE = 320
    cx_model = cx * INPUT_SIZE
    cy_model = cy * INPUT_SIZE
    w_model = w * INPUT_SIZE
    h_model = h * INPUT_SIZE

    # Convert center + width/height to corner coordinates in model space
    x1_model = cx_model - w_model / 2
    y1_model = cy_model - h_model / 2
    x2_model = cx_model + w_model / 2
    y2_model = cy_model + h_model / 2

    # Scale to original image dimensions
    x1 = x1_model * scale_x
    y1 = y1_model * scale_y
    x2 = x2_model * scale_x
    y2 = y2_model * scale_y

    return x1, y1, x2, y2


def _calculate_iou(box1, box2):
    """Calculate IoU between two boxes [x1, y1, x2, y2, score, cls_id]"""
    x1_1, y1_1, x2_1, y2_1 = box1[:4]
    x1_2, y1_2, x2_2, y2_2 = box2[:4]

    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)

    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0

    # Intersection area
    intersection = (x2_i - x1_i) * (y2_i - y1_i)

    # Union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def _simple_nms(detections, iou_thres):
    """
    Simple Non-Maximum Suppression implementation.
    - detections: list of [x1, y1, x2, y2, score, cls_id]
    - iou_thres: IoU threshold for suppression
    """
    if not detections:
        return []

    # Sort by confidence score (descending)
    detections = sorted(detections, key=lambda x: x[4], reverse=True)

    keep = []
    while detections:
        # Take the detection with highest confidence
        current = detections.pop(0)
        keep.append(current)

        # Remove detections with high IoU overlap
        detections = [
            det for det in detections
            if _calculate_iou(current, det) < iou_thres
        ]

    return keep


# -----------------------------
# Utilities
# -----------------------------
def letterbox_resize(image_bgr, new_shape=(320, 320), color=(114,114,114)):
    """YOLO-style letterbox (if you need exact alignment). For strict resize use cv2.resize directly."""
    h0, w0 = image_bgr.shape[:2]
    w, h = new_shape
    r = min(w / w0, h / h0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw, dh = w - new_unpad[0], h - new_unpad[1]
    dw //= 2; dh //= 2
    if (w0, h0) != new_unpad:
        image_bgr = cv2.resize(image_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = dh, h - new_unpad[1] - dh
    left, right = dw, w - new_unpad[0] - dw
    out = cv2.copyMakeBorder(image_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out, r, (dw, dh)

def quantize_to_int8(x_float, scale, zp):
    """Quantize float32 -> int8 with given scale/zero_point."""
    pprint(f"Quantize: scale={scale}, zero_point={zp}")
    q = np.round(x_float / scale + zp).astype(np.int32)
    q = np.clip(q, -128, 127).astype(np.int8)
    return q

def dequantize_from_int(x_int, scale, zp):
    """Dequantize int8/uint8 -> float32 with given scale/zero_point."""
    return scale * (x_int.astype(np.float32) - zp)

def draw_detections(img_bgr, dets, class_names):
    """Draw boxes on image. dets: list of [x1,y1,x2,y2,score,cls_id]."""
    for (x1, y1, x2, y2, score, cls_id) in dets:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cls_id = int(cls_id)
        label = f"{class_names[cls_id] if 0 <= cls_id < len(class_names) else cls_id}:{score:.2f}"
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(img_bgr, label, (x1, max(0, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
    return img_bgr

def ensure_nhwc_int8(img_bgr, input_size, input_details):
    """
    Read/resize/convert to NHWC int8 according to model input quant params.
    We DO NOT normalize to [0,1] here; we trust the converter's calibration and quant params.
    """
    # Resize (simple); if you need letterbox, call letterbox_resize instead and track scale/pad.
    img_resized = cv2.resize(img_bgr, input_size, interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    # NHWC float32 in [0..255]
    x = img_rgb.astype(np.float32)

    # Get model's expected quantization
    scale, zp = input_details[0]['quantization']  # (scale, zero_point)
    if scale == 0:
        # Safety check: some models may report (0,0) if not quantized
        raise RuntimeError("Input quantization scale is 0; model may not be fully int8.")
    
    # Quantize to int8
    x_q = quantize_to_int8(x/255, scale, zp)
    x_q = np.expand_dims(x_q, axis=0)  # (1,H,W,3)
    return x_q

# -----------------------------
# Main
# -----------------------------

assert Path(IMG_PATH).exists(), f"Image not found: {IMG_PATH}"
assert Path(TFLITE_PATH).exists(), f"Model not found: {TFLITE_PATH}"

# Load image
img_bgr_src = cv2.imread(IMG_PATH, cv2.IMREAD_COLOR)
if img_bgr_src is None:
    raise RuntimeError(f"Failed to read image: {IMG_PATH}")

H0, W0 = img_bgr_src.shape[:2]

# Init interpreter
interpreter = tflite.Interpreter(model_path=TFLITE_PATH, num_threads=4)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Sanity check for input format (expect NHWC int8)
in_shape = input_details[0]['shape']
in_dtype = input_details[0]['dtype']
if not (len(in_shape) == 4 and in_shape[0] == 1 and in_shape[3] == 3 and in_dtype == np.int8):
	print(f"[Warn] Model input expected (1,H,W,3) int8, got shape={in_shape}, dtype={in_dtype}")

# Prepare input
x_q = ensure_nhwc_int8(img_bgr_src, INPUT_SIZE, input_details)

# Set input & run inference
interpreter.set_tensor(input_details[0]['index'], x_q)
interpreter.invoke()

# Collect output(s) -> expect single tensor (1,84,2100) quantized
# Some YOLOv8 TFLite exports have multiple outputs; handle that generically.
preds = []
print(f'Output tensors: {len(output_details)}')
for od in output_details:
    y = interpreter.get_tensor(od['index'])
    q_scale, q_zp = od['quantization']  # could be (scale, zp) or (0,0) for float
    if y.dtype in (np.int8, np.uint8) and q_scale != 0.0:
        y = dequantize_from_int(y, q_scale, q_zp)  # to float32
    else:
        y = y.astype(np.float32)
    print(f'Output shape: {y.shape}, dtype: {y.dtype}, quant: {od["quantization"]}')    
    pprint(f'cls >0: {np.where(y[0,4:, :]>0.0)}')

    # Debug: print some raw coordinate values for high-confidence detections
    if y.shape[1] >= 5:
        conf_scores = y[0, 4, :]
        high_conf_indices = np.where(conf_scores > 0.5)[0]
        print(f"High confidence detections (conf > 0.5):")
        for i in high_conf_indices[:5]:  # Show first 5 high-confidence detections
            print(f"  Detection {i}: x={y[0,0,i]:.4f}, y={y[0,1,i]:.4f}, w={y[0,2,i]:.4f}, h={y[0,3,i]:.4f}, conf={y[0,4,i]:.4f}")

    preds.append(y)

# If multiple outputs, try to find one with (1,84,2100) or (1,5,2100)
if len(preds) == 1:
    pred_tensor = preds[0]
else:
    # Find the main output tensor (look for shape with 84 or 5 in second dimension)
    pred_tensor = None
    for pred in preds:
        if len(pred.shape) == 3 and pred.shape[1] in [84, 5]:
            pred_tensor = pred
            break
    if pred_tensor is None:
        raise RuntimeError(f"Could not find suitable output tensor. Available shapes: {[p.shape for p in preds]}")

print(f"Using prediction tensor with shape: {pred_tensor.shape}")

# Run YOLOv8 post-processing
detections = yolov8n_post(pred_tensor, (H0, W0), conf_thres=CONF_THRES, iou_thres=IOU_THRES)

print(f"Found {len(detections)} detections:")
for i, det in enumerate(detections):
    x1, y1, x2, y2, score, cls_id = det
    print(f"  Detection {i+1}: bbox=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}), score={score:.4f}, class={int(cls_id)}")

# Convert to numpy array for verification
if detections:
    result_array = np.array(detections)
    print(f"\nResult array shape: {result_array.shape}")
    print("Result array:")
    print(result_array)
else:
    print("No detections found.")

# Draw and save result
if detections:
    img_result = draw_detections(img_bgr_src.copy(), detections, CLASS_NAMES)
    output_path = IMG_PATH.replace('.', '_result.')
    cv2.imwrite(output_path, img_result)
    print(f"Result saved to: {output_path}")
