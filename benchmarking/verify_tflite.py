"""Same comparison as verify_inference.py, but against the TFLite-exported
version of the exact same model (yolov11-tenclasses.pt -> .tflite), using
the same video, same 3 frames, same style of latency measurement -- for a
direct, fair before/after comparison.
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

print("Loading TFLite model (exported from yolov11-tenclasses.pt)...")
t0 = time.time()
interp = Interpreter(model_path="/home/pi/inference_files/yolov11-tenclasses.tflite")
interp.allocate_tensors()
print(f"Model load time: {(time.time()-t0)*1000:.1f} ms")

inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
_, _, IH, IW = inp["shape"]

video_path = "/home/pi/inference_files/GH016301.MP4"
cap = cv2.VideoCapture(video_path)
print(f"Video opened: {cap.isOpened()}, frame size: "
      f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

N_FRAMES = 3
for i in range(N_FRAMES):
    success, frame = cap.read()
    if not success:
        print(f"Frame {i}: failed to read")
        break

    # Preprocess: BGR->RGB, resize, normalize 0-1, HWC->CHW, add batch dim
    t_pre0 = time.time()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IW, IH))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[None, ...]
    preprocess_ms = (time.time() - t_pre0) * 1000

    start_time = time.time()
    interp.set_tensor(inp["index"], img)
    interp.invoke()
    result = interp.get_tensor(out["index"])
    latency_ms = (time.time() - start_time) * 1000
    fps = 1000 / latency_ms if latency_ms > 0 else float("inf")

    # Minimal decode: YOLO output is (1, 24, 8400) = [4 box coords + 20 class
    # scores] x 8400 anchors. Just report the single highest-confidence
    # detection across all anchors/classes as a sanity check the exported
    # model still produces plausible (non-garbage) output -- not a full
    # NMS pipeline, this is a speed comparison, not an accuracy re-validation.
    scores = result[0, 4:, :]  # (20, 8400)
    best_flat_idx = np.argmax(scores)
    best_class_idx, best_anchor_idx = np.unravel_index(best_flat_idx, scores.shape)
    best_conf = scores[best_class_idx, best_anchor_idx]

    print(f"Frame {i}: Preprocess: {preprocess_ms:.1f} ms | Latency: {latency_ms:.1f} ms | "
          f"FPS: {fps:.2f} | Top detection: {NAMES[int(best_class_idx)]} "
          f"(conf={best_conf:.3f})")

cap.release()
print("Done.")
