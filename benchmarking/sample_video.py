"""Quick, single-model, low-N sanity check: samples 15 frames evenly across
the evaluation video, runs YOLOv11n FP32 TFLite on each, prints per-frame
latency and any above-threshold detection. Hardcoded to yolov11-tenclasses.tflite
only -- an early exploratory script, superseded by benchmark_all_models.py
(all 3 architectures, N=40, plus thermal) for anything citable. Useful as a
fast (~30s) smoke test that the model/video paths are still working before
kicking off a longer run.

Run ON the Pi:
    ~/tflite_venv/bin/python3 sample_video.py
"""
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

cap = cv2.VideoCapture("/home/pi/inference_files/GH016301.MP4")
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
N_SAMPLES = 15
sample_indices = np.linspace(0, total_frames - 1, N_SAMPLES).astype(int)

latencies = []
for idx in sample_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    success, frame = cap.read()
    if not success:
        continue
    H, W = frame.shape[:2]
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IW, IH)).astype(np.float32) / 255.0
    img_input = np.transpose(img_resized, (2, 0, 1))[None, ...]

    t0 = time.time()
    interp.set_tensor(inp["index"], img_input)
    interp.invoke()
    result = interp.get_tensor(out["index"])
    latency_ms = (time.time() - t0) * 1000
    latencies.append(latency_ms)

    preds = result[0].T
    scores = preds[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    conf = scores[np.arange(len(scores)), class_ids]
    keep = conf > CONF_THRESH
    n_candidates = keep.sum()

    detected = "none"
    if n_candidates > 0:
        b = preds[keep, :4]
        c = class_ids[keep]
        cf = conf[keep]
        cx, cy, w, h = b[:, 0] * W, b[:, 1] * H, b[:, 2] * W, b[:, 3] * H
        x1, y1 = cx - w / 2, cy - h / 2
        cv2_boxes = np.stack([x1, y1, w, h], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(cv2_boxes, cf.tolist(), CONF_THRESH, NMS_THRESH)
        idxs = np.array(idxs).flatten() if len(idxs) > 0 else []
        if len(idxs) > 0:
            detected = ", ".join(f"{NAMES[int(c[i])]}({cf[i]:.2f})" for i in idxs)

    print(f"Frame {idx:5d}/{total_frames} (t={idx/59.94:.1f}s): {latency_ms:.1f} ms | {detected}")

print(f"\nMean latency across {len(latencies)} sampled real video frames: "
      f"{np.mean(latencies):.1f} ms (min={np.min(latencies):.1f}, max={np.max(latencies):.1f})")
