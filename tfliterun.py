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

# -----------------------------
# Optional: your postprocess hook
# You can replace this with your own yolov8n_post()
# Input: pred_f32 -> np.ndarray of shape (1, 84, 2100), float32 (dequantized)
# Output: list of detections: [ (x1,y1,x2,y2,score,cls_id) ... ] in original image coords
# -----------------------------
def yolov8n_post(pred_f32, img_shape_hw, conf_thres=0.25, iou_thres=0.45):
    """
    Minimal placeholder.
    - pred_f32: (1,84,2100) float32 after dequantization
    - img_shape_hw: (H, W) of the original image
    Return: list of detections [x1, y1, x2, y2, score, cls_id]
    NOTE: Replace this with your own implementation that:
      1) decodes DFL (4*reg_max distribution) -> box
      2) applies sigmoid to class logits
      3) performs NMS
    Here we only raise to remind you to plug the real postprocessor.
    """
    raise NotImplementedError(
        "Please replace yolov8n_post() with your real YOLOv8 postprocess "
        "(DFL decode + sigmoid + NMS)."
    )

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
    x_q = quantize_to_int8(x, scale, zp)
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
    preds.append(y)
#pprint(f'bbox y: {y[0,:4, :10]}')
#pprint(f'cls y: {y[0,4:, 6:10]}')
cl = y[0,4:, :]
lz = np.where(y[0,4:, :] > 0)
pprint(cl[lz])
sys.exit(0)
# If multiple outputs, try to find one with (1,84,2100)
