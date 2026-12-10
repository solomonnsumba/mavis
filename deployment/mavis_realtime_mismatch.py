"""End-to-end vial/syringe drug-mismatch ("vial swap") detector for the
MAVIS wearable, for the Pi CM5 deployment.

Runs the trained detector against EITHER a video file stored on the
device OR a live camera stream (same script, just pass a different
--source), tracks the most recently seen vial-label drug and
syringe-label drug within a short recency window, and raises an alert
the moment they disagree (a "vial swap"). If a buzzer is wired up (via
RPi.GPIO -- buzzer on pin 18, mute button on pin 23, matching the
device's existing wiring), it sounds continuously until acknowledged;
if not, the alert is just printed -- the script auto-detects whether
GPIO hardware is available and falls back gracefully, so this runs the
same way on a bare dev machine as on the real device.

Model: default to YOLOv11n FP32 TFLite. This is the empirically best
speed/accuracy/robustness tradeoff measured on the Pi Zero 2 W in prior
benchmarking (best accuracy-preservation after export, lowest latency
of any FP32 model, no export/load crash) -- see
../benchmarking/README.md. RT-DETR is more accurate on paper (mAP50 0.857 vs.
0.828) but took 96.7s/frame on the Zero 2 W and its INT8 export crashes
outright; CM5 is materially faster hardware, so it's worth re-timing
RT-DETR fresh on this board if accuracy matters more than latency for
this deployment, but don't assume it's fast enough without measuring --
this script accepts any TFLite model via --model, so swapping is a
one-flag change once you have a number.

Class taxonomy (unchanged from all prior MAVIS scripts): classes 0-9 are
"{Drug}_Vial_Label", 10-19 are the same 10 drugs as
"{Drug}_Syringe_Label" in the same order -- i.e. class i and i+10 are
always the vial/syringe pair for the same drug.

Usage -- video file stored on the device:
    ~/tflite_venv/bin/python3 mavis_realtime_mismatch.py \
        --model /home/pi/inference_files/yolov11-tenclasses.tflite \
        --source /home/pi/inference_files/demo3_Clip23C_CefazolinBupivacaine.mp4 \
        --loop

Usage -- live camera stream (device index, usually 0 for the first
attached camera; libcamera/picamera2-backed devices may need
`--source /dev/video0` instead depending on how the Pi Camera Module is
exposed by opencv on this OS image):
    ~/tflite_venv/bin/python3 mavis_realtime_mismatch.py \
        --model /home/pi/inference_files/yolov11-tenclasses.tflite \
        --source 0

Optional live visual preview (same MJPEG-over-HTTP pattern as
live_inference_stream.py, since the Pi is normally headless): add
--stream-port 8090, then open http://<device-ip>:8090/ in a browser on
another machine on the same network.

Test clips with a verified (from dual_detection_results.json) real
simultaneous vial+syringe detection frame, to sanity-check this script
end to end before trusting it on new footage:
  - demo1_Clip13_BupivacainePair.mp4     -- SAME drug on both -> should
    NOT trigger the buzzer/alert.
  - demo3_Clip23C_CefazolinBupivacaine.mp4 -- DIFFERENT drugs -> SHOULD
    trigger.
Both are under MAVIS/media/demo_clips/ in the project repo; copy
whichever you want to test onto the device first.
"""
import argparse
import threading
import time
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
VIAL_SUFFIX = "_Vial_Label"
SYRINGE_SUFFIX = "_Syringe_Label"


def drug_of(class_name):
    return class_name.replace(VIAL_SUFFIX, "").replace(SYRINGE_SUFFIX, "")


def decode_yolo(result, W, H, conf_thresh, nms_thresh):
    preds = result[0].T
    boxes_raw, scores_raw = preds[:, :4], preds[:, 4:]
    class_ids = np.argmax(scores_raw, axis=1)
    confidences = scores_raw[np.arange(len(scores_raw)), class_ids]
    keep = confidences > conf_thresh
    boxes_raw, class_ids, confidences = boxes_raw[keep], class_ids[keep], confidences[keep]
    if len(confidences) == 0:
        return []
    cx, cy, w, h = boxes_raw[:, 0] * W, boxes_raw[:, 1] * H, boxes_raw[:, 2] * W, boxes_raw[:, 3] * H
    x1, y1 = cx - w / 2, cy - h / 2
    cv2_boxes = np.stack([x1, y1, w, h], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(cv2_boxes, confidences.tolist(), conf_thresh, nms_thresh)
    idxs = np.array(idxs).flatten() if len(idxs) > 0 else []
    dets = []
    for i in idxs:
        bx1, by1, bw, bh = cv2_boxes[i]
        dets.append({"cls": int(class_ids[i]), "class_name": NAMES[int(class_ids[i])],
                     "conf": float(confidences[i]), "box": [bx1, by1, bx1 + bw, by1 + bh]})
    return dets


class Buzzer:
    """Matches the wiring/library already used by the device's original
    mismatch_detector.py prototype: raw RPi.GPIO (BCM numbering), buzzer
    on pin 18, a tactile mute button on pin 23 (pulled up, active LOW).
    On an alert, buzzes on/off every 0.5s CONTINUOUSLY until either the
    mute button is pressed or the mismatch itself clears (a new vial or
    syringe reading arrives that matches) -- not a fixed-duration beep,
    since a medication error should stay flagged until a human
    acknowledges it, not time out on its own.

    Falls back to a printed alert only if RPi.GPIO isn't available (e.g.
    testing on a dev machine, or before the hardware team wires the
    pins) -- this is an expected, normal case, not an error, so it never
    raises."""

    def __init__(self, buzzer_pin=18, button_pin=23):
        self.gpio = None
        self.buzzer_pin = buzzer_pin
        self.button_pin = button_pin
        self._buzzing = threading.Event()
        self._thread = None
        try:
            import RPi.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(buzzer_pin, GPIO.OUT)
            GPIO.setup(button_pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
            GPIO.output(buzzer_pin, GPIO.LOW)
            self.gpio = GPIO
            print(f"[buzzer] GPIO active: buzzer=pin{buzzer_pin}, mute button=pin{button_pin}.")
        except Exception as e:
            print(f"[buzzer] No GPIO buzzer available ({e}); alerts will be printed only.")

    def _buzz_loop(self):
        while self._buzzing.is_set():
            if self.gpio.input(self.button_pin) == self.gpio.LOW:
                print("[buzzer] Mute button pressed -- silencing.")
                break
            self.gpio.output(self.buzzer_pin, self.gpio.HIGH)
            time.sleep(0.5)
            self.gpio.output(self.buzzer_pin, self.gpio.LOW)
            time.sleep(0.5)
        self._buzzing.clear()
        if self.gpio is not None:
            self.gpio.output(self.buzzer_pin, self.gpio.LOW)

    def alert(self, message):
        print(f"[ALERT] {message}")
        if self.gpio is not None and not self._buzzing.is_set():
            self._buzzing.set()
            self._thread = threading.Thread(target=self._buzz_loop, daemon=True)
            self._thread.start()

    def clear(self):
        """Call when the mismatch resolves on its own (a new matching
        reading arrives) so the alarm doesn't keep sounding for a
        problem that's no longer current."""
        if self._buzzing.is_set():
            print("[buzzer] Mismatch cleared -- silencing.")
            self._buzzing.clear()


class MismatchTracker:
    """Keeps the most recently seen vial-drug and syringe-drug label
    within a recency window (they don't need to be in the SAME frame --
    a provider typically shows the vial, then draws up with the syringe
    a moment later). Flags a mismatch the instant both are present and
    disagree; a matching pair resets the alert so the same swap isn't
    re-announced every frame, but a new/different swap fires again."""

    def __init__(self, window_sec):
        self.window_sec = window_sec
        self.last_vial = None      # (drug, timestamp)
        self.last_syringe = None
        self._last_alerted_pair = None

    def update(self, detections, now):
        for d in detections:
            name = d["class_name"]
            if name.endswith(VIAL_SUFFIX):
                self.last_vial = (drug_of(name), now)
            elif name.endswith(SYRINGE_SUFFIX):
                self.last_syringe = (drug_of(name), now)

    def check(self, now):
        """Returns (vial_drug, syringe_drug, is_mismatch, is_new) or None
        if we don't currently have both a recent vial and syringe
        reading to compare."""
        if not (self.last_vial and self.last_syringe):
            return None
        if now - self.last_vial[1] > self.window_sec or now - self.last_syringe[1] > self.window_sec:
            return None
        v_drug, s_drug = self.last_vial[0], self.last_syringe[0]
        is_mismatch = v_drug != s_drug
        pair = (v_drug, s_drug)
        is_new = is_mismatch and pair != self._last_alerted_pair
        if is_mismatch and is_new:
            self._last_alerted_pair = pair
        elif not is_mismatch:
            self._last_alerted_pair = None
        return v_drug, s_drug, is_mismatch, is_new


class SharedFrame:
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


shared_frame = SharedFrame()


class MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path != "/":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = None
        try:
            while True:
                jpeg = shared_frame.get_next(last)
                last = jpeg
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


def parse_source(source_arg):
    """cv2.VideoCapture takes an int for a camera device index, or a
    string for a file path / device path -- accept either from the CLI."""
    try:
        return int(source_arg)
    except ValueError:
        return source_arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to a .tflite detector")
    ap.add_argument("--source", required=True,
                     help="video file path, or camera device index (e.g. 0), or a device path (e.g. /dev/video0)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--window-sec", type=float, default=5.0,
                     help="how long a vial or syringe reading stays 'current' for matching purposes")
    ap.add_argument("--buzzer-pin", type=int, default=18, help="GPIO pin (BCM numbering) the buzzer is wired to")
    ap.add_argument("--button-pin", type=int, default=23,
                     help="GPIO pin (BCM numbering) the mute button is wired to (pulled up, active LOW)")
    ap.add_argument("--loop", action="store_true", help="loop back to the start at end-of-file (video files only)")
    ap.add_argument("--stream-port", type=int, default=None,
                     help="if set, also serve an annotated MJPEG preview at http://<device-ip>:<port>/")
    args = ap.parse_args()

    interp = Interpreter(model_path=args.model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    _, _, IH, IW = inp["shape"]

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open --source {args.source!r}")
    is_file = isinstance(source, str)

    buzzer = Buzzer(args.buzzer_pin, args.button_pin)
    tracker = MismatchTracker(args.window_sec)

    if args.stream_port:
        server = ThreadingHTTPServer(("0.0.0.0", args.stream_port), MJPEGHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"[stream] MJPEG preview at http://0.0.0.0:{args.stream_port}/")

    print(f"[mavis] model={args.model}  source={args.source}  "
          f"conf={args.conf}  window={args.window_sec}s")

    frame_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file and args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("[mavis] end of stream.")
                break

            H, W = frame.shape[:2]
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, (IW, IH)).astype(np.float32) / 255.0
            img_input = np.transpose(img_resized, (2, 0, 1))[None, ...]

            interp.set_tensor(inp["index"], img_input)
            interp.invoke()
            result = interp.get_tensor(out["index"])
            dets = decode_yolo(result, W, H, args.conf, args.nms_iou)

            now = time.time()
            tracker.update(dets, now)
            status = tracker.check(now)
            if status:
                v_drug, s_drug, is_mismatch, is_new = status
                if is_mismatch and is_new:
                    buzzer.alert(f"VIAL SWAP DETECTED -- vial={v_drug}, syringe={s_drug}")
                elif not is_mismatch:
                    buzzer.clear()
                    if frame_count % 60 == 0:
                        print(f"[mavis] OK -- vial={v_drug} matches syringe={s_drug}")

            if args.stream_port:
                for d in dets:
                    x1, y1, x2, y2 = [int(c) for c in d["box"]]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    cv2.putText(frame, f"{d['class_name']} {d['conf']:.2f}", (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
                ok2, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok2:
                    shared_frame.set(jpeg.tobytes())

            frame_count += 1
    except KeyboardInterrupt:
        print("\n[mavis] stopped.")


if __name__ == "__main__":
    main()
