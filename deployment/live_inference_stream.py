"""Live visual inference demo: runs a single TFLite model against the real
evaluation video on the Pi and serves the annotated output as an MJPEG
HTTP stream, so it can be watched live in a browser on another machine
-- no GUI libs, X11 forwarding, or VNC needed on either end.

Run ON the Pi, one model at a time:
    ~/tflite_venv/bin/python3 live_inference_stream.py \
        --model /home/pi/inference_files/yolov11-tenclasses.tflite \
        --name "YOLOv11n (FP32)" --decode yolo --port 8090

Then open http://<pi-ip>:8090/ in a browser on the viewing machine.
Ctrl+C on the Pi to stop before switching to the next model.

Loops the evaluation video continuously (wraps back to frame 0 at the
end) so the stream runs indefinitely until stopped -- this is a speed
demo, not a benchmark (see benchmark_all_models.py / benchmark_int8_models.py
for the actual numbers).
"""
import argparse
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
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
VIDEO_PATH = "/home/pi/inference_files/GH016301.MP4"
DISPLAY_MAX_W = 960  # downscale the annotated frame before JPEG-encoding for the stream


def decode_yolo(result, W, H):
    preds = result[0].T
    boxes_raw, scores_raw = preds[:, :4], preds[:, 4:]
    class_ids = np.argmax(scores_raw, axis=1)
    confidences = scores_raw[np.arange(len(scores_raw)), class_ids]
    keep = confidences > CONF_THRESH
    boxes_raw, class_ids, confidences = boxes_raw[keep], class_ids[keep], confidences[keep]
    if len(confidences) == 0:
        return []
    cx, cy, w, h = boxes_raw[:, 0] * W, boxes_raw[:, 1] * H, boxes_raw[:, 2] * W, boxes_raw[:, 3] * H
    x1, y1 = cx - w / 2, cy - h / 2
    cv2_boxes = np.stack([x1, y1, w, h], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(cv2_boxes, confidences.tolist(), CONF_THRESH, NMS_THRESH)
    idxs = np.array(idxs).flatten() if len(idxs) > 0 else []
    dets = []
    for i in idxs:
        bx1, by1, bw, bh = cv2_boxes[i]
        dets.append({"class": NAMES[int(class_ids[i])], "conf": float(confidences[i]),
                     "box": [bx1, by1, bx1 + bw, by1 + bh]})
    return dets


def decode_rtdetr(result, W, H):
    preds = result[0]
    keep = preds[:, 4] > CONF_THRESH
    preds = preds[keep]
    dets = []
    for cx, cy, w, h, conf, cls in preds:
        cx, cy, w, h = cx * W, cy * H, w * W, h * H
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        dets.append({"class": NAMES[int(cls)], "conf": float(conf), "box": [x1, y1, x2, y2]})
    return dets


class SharedFrame:
    """Latest annotated JPEG frame, updated by the inference thread and
    read by any number of connected HTTP clients."""
    def __init__(self):
        self.jpeg = None
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

    def set(self, jpeg_bytes):
        with self.cond:
            self.jpeg = jpeg_bytes
            self.cond.notify_all()

    def get_next(self, last_seen=None):
        with self.cond:
            while self.jpeg is None or self.jpeg is last_seen:
                self.cond.wait()
            return self.jpeg


shared = SharedFrame()


def build_focus_sequence(focus_frames, radius, total_frames):
    """Concatenate [center-radius, center+radius] windows around each known
    detection-positive frame into one index sequence to loop through,
    instead of the whole (mostly-empty) video."""
    seq = []
    for center in focus_frames:
        lo = max(0, center - radius)
        hi = min(total_frames - 1, center + radius)
        seq.extend(range(lo, hi + 1))
    return seq


def inference_loop(model_path, model_name, decode_fn, start_frame=0, focus_frames=None, focus_radius=150):
    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    _, _, IH, IW = inp["shape"]

    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    latencies = []

    focus_seq = None
    seq_pos = 0
    if focus_frames:
        focus_seq = build_focus_sequence(focus_frames, focus_radius, total_frames)
        idx = focus_seq[0]
        print(f"Starting inference loop: {model_name} -- focus mode, "
              f"{len(focus_frames)} windows (±{focus_radius} frames), "
              f"{len(focus_seq)} frames total, looping")
    else:
        idx = start_frame % total_frames if total_frames else 0
        print(f"Starting inference loop: {model_name} ({total_frames} frames, looping)")

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            if focus_seq:
                seq_pos = 0
                idx = focus_seq[seq_pos]
            else:
                idx = 0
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
        if len(latencies) > 30:
            latencies.pop(0)
        avg_latency = sum(latencies) / len(latencies)

        dets = decode_fn(result, W, H)

        # downscale for a lighter stream
        scale = min(1.0, DISPLAY_MAX_W / W)
        disp = cv2.resize(frame, (int(W * scale), int(H * scale))) if scale < 1.0 else frame.copy()

        for d in dets:
            x1, y1, x2, y2 = [int(c * scale) for c in d["box"]]
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 220, 0), 2)
            label = f"{d['class']} {d['conf']:.2f}"
            cv2.putText(disp, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)

        # model name + live stats overlay (top-left)
        overlay_lines = [
            model_name,
            f"frame {idx}/{total_frames}  t={idx/59.94:.1f}s",
            f"latency {latency_ms:.0f} ms  (avg {avg_latency:.0f} ms, last {len(latencies)})",
            f"detections: {len(dets)}",
        ]
        y = 24
        for line in overlay_lines:
            cv2.putText(disp, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(disp, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
            y += 24

        ok, jpeg = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            shared.set(jpeg.tobytes())

        if focus_seq:
            seq_pos = (seq_pos + 1) % len(focus_seq)
            idx = focus_seq[seq_pos]
        else:
            idx += 1


class MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep the console clean

    def do_GET(self):
        if self.path != "/":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = None
        try:
            while True:
                jpeg = shared.get_next(last)
                last = jpeg
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    global VIDEO_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--decode", choices=["yolo", "rtdetr"], required=True)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--video", type=str, default=None,
                     help=f"video file to run inference on (default: the main evaluation video, "
                          f"{VIDEO_PATH}) -- e.g. one of media/video/demo_clips/*.mp4")
    ap.add_argument("--start-frame", type=int, default=0,
                     help="frame index to start (and wrap back to) playback from")
    ap.add_argument("--start-fraction", type=float, default=None,
                     help="alternative to --start-frame: 0.0-1.0 position in the video (e.g. 0.5 = middle)")
    ap.add_argument("--focus-frames", type=str, default=None,
                     help="comma-separated frame indices known to have detections (from prior benchmark "
                          "runs); loops windows around just these instead of the whole video")
    ap.add_argument("--focus-radius", type=int, default=150,
                     help="frames on each side of a focus frame to include (default 150, ~2.5s at 59.94fps)")
    args = ap.parse_args()

    if args.video:
        VIDEO_PATH = args.video

    decode_fn = decode_yolo if args.decode == "yolo" else decode_rtdetr

    start_frame = args.start_frame
    if args.start_fraction is not None:
        _cap = cv2.VideoCapture(VIDEO_PATH)
        _total = int(_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        _cap.release()
        start_frame = int(_total * args.start_fraction)

    focus_frames = None
    if args.focus_frames:
        focus_frames = [int(x) for x in args.focus_frames.split(",")]

    t = threading.Thread(target=inference_loop,
                          args=(args.model, args.name, decode_fn, start_frame, focus_frames, args.focus_radius),
                          daemon=True)
    t.start()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), MJPEGHandler)
    print(f"Streaming at http://0.0.0.0:{args.port}/  (view from your browser at http://<pi-ip>:{args.port}/)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
