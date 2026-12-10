"""Extract representative frames from the real evaluation video to use as
INT8 post-training-quantization calibration data. Calibration only needs
representative images (no ground-truth labels), unlike the accuracy
validation blocked on test-set access -- so this is legitimate to do now.

Run ON the Pi (has the video and opencv):
    ~/tflite_venv/bin/python3 extract_calibration_frames.py
"""
import cv2
import numpy as np
import os

VIDEO_PATH = "/home/pi/inference_files/GH016301.MP4"
OUT_DIR = "/home/pi/inference_files/calib_frames"
N_CALIB = 200

os.makedirs(OUT_DIR, exist_ok=True)
cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# offset by half a step relative to the 40-frame benchmark sample so the
# calibration set is not simply a superset of the frames used for latency/
# detection evaluation
indices = np.linspace(total_frames / (2 * N_CALIB), total_frames - 1, N_CALIB).astype(int)

saved = 0
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    if not ok:
        continue
    cv2.imwrite(os.path.join(OUT_DIR, f"calib_{idx:06d}.jpg"), frame)
    saved += 1

cap.release()
print(f"Saved {saved}/{N_CALIB} calibration frames to {OUT_DIR}")
