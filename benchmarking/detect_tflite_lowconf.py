"""Same as detect_tflite.py (real postprocessing: confidence threshold +
NMS via cv2.dnn.NMSBoxes on a given image, printing class/confidence/box),
but with CONF_THRESH lowered to 0.1 instead of 0.25 -- for spot-checking
whether a "no detection" frame actually has a weak, below-the-usual-
threshold signal, rather than genuinely nothing. Not used for any
reported number; a diagnostic variant only.

Run ON the Pi:
    ~/tflite_venv/bin/python3 detect_tflite_lowconf.py <path-to-image>
"""
import sys
import time
import numpy as np
import cv2
from tflite_runtime.interpreter import Interpreter

NAMES = {
    0: 'Fentanyl_Vial_Label', 1: 'Bupivacaine_Vial_Label', 2: 'Ceftriaxone_Vial_Label',
    3: 'Paracetamol_Vial_Label', 4: 'Propofol_Vial_Label', 5: 'Cefazolin_Vial_Label',
    6: 'Suxamethonium_Vial_Label', 7: 'Dexmedetomidine_Vial_Label', 8: 'Atracurium_Vial_Label',
    9: 'Dexamethasone_Vial_Label', 10: 'Fentanyl_Syringe_Label', 11: 'Bupivacaine_Syringe_Label',
    12: 'Ceftriaxone_Syringe_Label', 13: 'Paracetamol_Syringe_Label', 14: 'Propofol_Syringe_Label',
    15: 'Cefazolin_Syringe_Label', 16: 'Suxamethonium_Syringe_Label', 17: 'Dexmedetomidine_Syringe_Label',
    18: 'Atracurium_Syringe_Label', 19: 'Dexamethasone_Syringe_Label',
}

CONF_THRESH = 0.1
NMS_THRESH = 0.45

interp = Interpreter(model_path="/home/pi/inference_files/yolov11-tenclasses.tflite")
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
_, _, IH, IW = inp["shape"]

image_path = sys.argv[1]
frame = cv2.imread(image_path)
if frame is None:
    print(f"Could not read {image_path}")
    sys.exit(1)
H, W = frame.shape[:2]

img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img, (IW, IH)).astype(np.float32) / 255.0
img_input = np.transpose(img_resized, (2, 0, 1))[None, ...]

t0 = time.time()
interp.set_tensor(inp["index"], img_input)
interp.invoke()
result = interp.get_tensor(out["index"])
latency_ms = (time.time() - t0) * 1000

# result: (1, 24, 8400) -> transpose to (8400, 24): [cx,cy,w,h, 20 class scores]
preds = result[0].T  # (8400, 24)
boxes_raw = preds[:, :4]
scores_raw = preds[:, 4:]

class_ids = np.argmax(scores_raw, axis=1)
confidences = scores_raw[np.arange(len(scores_raw)), class_ids]

keep = confidences > CONF_THRESH
boxes_raw, class_ids, confidences = boxes_raw[keep], class_ids[keep], confidences[keep]

print(f"{image_path}: {H}x{W} source, latency {latency_ms:.1f} ms, "
      f"{len(confidences)} candidate(s) above conf>{CONF_THRESH} pre-NMS")

if len(confidences) == 0:
    print("  No detections above threshold.")
    sys.exit(0)

# box coords are normalized [0,1] fractions of the (resized) image -- scale
# directly by the ORIGINAL image's W/H, not by the IW/IH resize ratio.
cx, cy, w, h = boxes_raw[:, 0] * W, boxes_raw[:, 1] * H, boxes_raw[:, 2] * W, boxes_raw[:, 3] * H
x1, y1 = cx - w / 2, cy - h / 2
cv2_boxes = np.stack([x1, y1, w, h], axis=1).tolist()

indices = cv2.dnn.NMSBoxes(cv2_boxes, confidences.tolist(), CONF_THRESH, NMS_THRESH)
indices = np.array(indices).flatten() if len(indices) > 0 else []

print(f"  {len(indices)} detection(s) after NMS:")
for i in indices:
    cls = NAMES[int(class_ids[i])]
    conf = confidences[i]
    bx1, by1, bw, bh = cv2_boxes[i]
    print(f"    {cls}: conf={conf:.3f}, box=({bx1:.0f},{by1:.0f},{bx1+bw:.0f},{by1+bh:.0f})")
