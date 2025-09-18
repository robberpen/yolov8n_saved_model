#!/media/peter/share2507/AI/ultralytics_poetry/.venv/bin/python
# -*- coding: utf-8 -*-
import re
import sys
from ultralytics.cfg import entrypoint
# yolo predict model=yolov8n_full_integer_quant.tflite source=./face-640x640.bmp


#sys.argv += ["predict", "task=detect", "model=yolov8n_full_integer_quant.tflite", "source=./face-640x640.bmp"]
sys.argv += ["predict", "task=detect", "model=yolov8n-face_full_integer_quant.tflite", "source=./face-640x640.bmp"]


if __name__ == "__main__":
    sys.argv[0] = re.sub(r"(-script\.pyw|\.exe)?$", "", sys.argv[0])
    entrypoint()
    sys.exit(0)