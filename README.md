
# run it
> python3 ./tfliterun.py ./yolov8n_full_integer_quant.tflite face-640x640.bmp
> python3 ./tfliterun.py ./yolov8n-face_full_integer_quant.tflite face-640x640.bmp

# footprint

```
$ python3 ./tfliterun.py ./yolov8n-face_full_integer_quant.tflite face-640x640.bmp
Using model: ./yolov8n-face_full_integer_quant.tflite
Using image: face-640x640.bmp
'Quantize: scale=0.003921568859368563, zero_point=-128'
Output tensors: 1
Output shape: (1, 5, 2100), dtype: float32, quant: (0.0048567792400717735, -128)
('cls >0: (array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, '
 '0, 0,\n'
 '       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), '
 'array([  25,   26,   65,   66,  105,  106,  668,  674,  708, 1605, 1612,\n'
 '       1613, 1632, 1633, 1700, 1702, 1703, 1722, 1723, 1724, 1736, 1737,\n'
 '       1741, 1742, 1743, 1744, 1756, 1757, 1758, 1762, 1763, 1764, 1776,\n'
 '       1777, 1778, 1796, 1797, 2025, 2034, 2035, 2044, 2045, 2054, 2055]))')
High confidence detections (conf > 0.5):
  Detection 1703: x=0.1457, y=0.3400, w=0.2186, h=0.3254, conf=0.7771
  Detection 1722: x=0.1457, y=0.3400, w=0.2088, h=0.3254, conf=0.7771
  Detection 1723: x=0.1457, y=0.3400, w=0.2088, h=0.3303, conf=0.8062
  Detection 1724: x=0.1457, y=0.3400, w=0.2186, h=0.3303, conf=0.7771
  Detection 1736: x=0.8645, y=0.3837, w=0.1651, h=0.2623, conf=0.7771
Using prediction tensor with shape: (1, 5, 2100)
Found 2 detections:
  Detection 1: bbox=(26.4, 111.9, 160.1, 323.3), score=0.8062, class=0
  Detection 2: bbox=(500.4, 160.1, 606.1, 331.0), score=0.8062, class=0

Result array shape: (2, 6)
Result array:
[[ 26.42087936 111.90019608 160.07944107 323.26723099   0.80622536
    0.        ]
 [500.44254303 160.07944107 606.12606049 331.03807449   0.80622536
    0.        ]]
Result saved to: face-640x640_result.bmp

```


```
$ python3 ./tfliterun.py ./yolov8n_full_integer_quant.tflite face-640x640.bmp
High confidence detections (conf > 0.5):
  Detection 2041: x=0.2475, y=0.5327, w=0.4866, h=0.9479, conf=0.8934
  Detection 2050: x=0.2433, y=0.5285, w=0.4908, h=0.9312, conf=0.8641
  Detection 2051: x=0.2517, y=0.5285, w=0.4866, h=0.9270, conf=0.8641
  Detection 2052: x=0.2475, y=0.5327, w=0.4908, h=0.9228, conf=0.8934
  Detection 2058: x=0.8179, y=0.5830, w=0.3356, h=0.8137, conf=0.6879
Using prediction tensor with shape: (1, 84, 2100)
Found 4 detections:
  Detection 1: bbox=(2.7, 40.3, 314.1, 636.2), score=0.9144, class=0
  Detection 2: bbox=(197.3, 143.6, 479.2, 366.4), score=0.7886, class=77
  Detection 3: bbox=(413.4, 112.7, 638.9, 638.9), score=0.7424, class=0
  Detection 4: bbox=(159.7, -1.3, 285.9, 103.4), score=0.2559, class=77

Result array shape: (4, 6)
Result array:
[[ 2.68445969e+00  4.02668762e+01  3.14081707e+02  6.36216812e+02
   9.14393902e-01  0.00000000e+00]
 [ 1.97307739e+02  1.43618565e+02  4.79175949e+02  3.66428661e+02
   7.88559854e-01  7.70000000e+01]
 [ 4.13406706e+02  1.12747288e+02  6.38901262e+02  6.38901272e+02
   7.42420733e-01  0.00000000e+00]
 [ 1.59725308e+02 -1.34222984e+00  2.85894885e+02  1.03351679e+02
   2.55862504e-01  7.70000000e+01]]
Result saved to: face-640x640_result.bmp

```

# Files

yolo.py		- VSC debug purpose.
misc		- history and log
tfliterun.py	- inferecnce utils.
