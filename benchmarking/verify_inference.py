"""Minimal, honest reproduction of inference.py's timing measurement --
same model file, same venv, same model(frame) call, same video source.
Skips cv2.imshow (GUI window) since that's irrelevant to verifying the
latency numbers and unreliable over a headless SSH session (the original
run even logged a Qt/Wayland platform-plugin warning for this reason).
Only runs a few frames to keep it quick, per request -- not the full video.
"""
import cv2
import time
import psutil
import os
from ultralytics import YOLO

def get_pi_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return float(f.read()) / 1000.0
    except Exception as e:
        return f"unavailable ({e})"

print("Loading model (same checkpoint as inference.py: yolov11-tenclasses.pt)...")
t0 = time.time()
model = YOLO("/home/pi/inference_files/yolov11-tenclasses.pt")
print(f"Model load time: {(time.time()-t0)*1000:.1f} ms")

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

    start_time = time.time()
    results = model(frame)
    latency_ms = (time.time() - start_time) * 1000
    fps = 1000 / latency_ms if latency_ms > 0 else float("inf")

    cpu_usage = psutil.cpu_percent()
    memory_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    temp = get_pi_temp()

    print(f"Frame {i}: Latency: {latency_ms:.1f} ms | FPS: {fps:.2f} | "
          f"CPU: {cpu_usage:.1f}% | RAM: {memory_mb:.1f} MB | TEMP: {temp}")

cap.release()
print("Done.")
