# Deployment

Scripts meant to actually run on the wearable device.

## `mavis_realtime_mismatch.py` -- the current end-to-end detector

Runs the trained detector against **either** a video file stored on the
device **or** a live camera stream (same script -- just pass a different
`--source`), tracks the most recently seen vial-label drug and
syringe-label drug within a short recency window, and raises an alert the
instant they disagree (a "vial swap"). Sounds the buzzer if wired up;
otherwise prints the alert only -- GPIO availability is auto-detected, so
this runs the same way on a bare dev machine as on the real device.

```bash
# Video file stored on the device:
~/tflite_venv/bin/python3 mavis_realtime_mismatch.py \
    --model /home/pi/inference_files/yolov11-tenclasses.tflite \
    --source /home/pi/inference_files/some_clip.mp4 \
    --loop

# Live camera stream (device index; try --source /dev/video0 instead if
# the Pi Camera Module isn't exposed as a plain index by opencv on this
# OS image):
~/tflite_venv/bin/python3 mavis_realtime_mismatch.py \
    --model /home/pi/inference_files/yolov11-tenclasses.tflite \
    --source 0
```

Add `--stream-port 8090` for an optional annotated MJPEG preview at
`http://<device-ip>:8090/` (useful since the Pi is normally headless).

**Model:** defaults to none -- pass `--model` explicitly. Use YOLOv11n FP32
TFLite unless you've measured a reason not to (see `../benchmarking/README.md`
for why: best accuracy-preservation, lowest latency, no crash risk of
anything benchmarked so far on the Zero 2 W; worth re-measuring on CM5 if
you want to reconsider RT-DETR for its accuracy edge).

**Buzzer hardware:** matches the wiring already used by
`mismatch_detector_prototype.py` below -- raw `RPi.GPIO` (BCM numbering),
buzzer on pin 18, a tactile mute button on pin 23 (pulled up, active LOW).
On an alert, the buzzer sounds continuously (0.5s on/off) until either the
mute button is pressed or the mismatch clears on its own (a new matching
vial/syringe reading arrives) -- it does not time out on its own, since a
flagged error should stay flagged until a human acknowledges it.
Override with `--buzzer-pin` / `--button-pin` if your wiring differs.
`RPi.GPIO` needs to be installed in whichever Python environment you run
this from (`~/tflite_venv/bin/pip install RPi.GPIO` if using the TFLite
venv -- it is *not* included by default there, only in the system
`python3`, discovered the hard way while testing this).

**Class taxonomy:** classes 0-9 are `{Drug}_Vial_Label`, 10-19 are the same
10 drugs as `{Drug}_Syringe_Label` in the same order -- class `i` and
`i+10` are always the vial/syringe pair for the same drug. This is
unchanged from every other script in this repo.

### Test clips

Two demo clips (built by `../analysis/scan_clips_for_dual_detections.py`,
each containing a verified real simultaneous vial+syringe detection frame)
are the recommended first end-to-end sanity check before trusting this on
new footage:

- `demo1_Clip13_BupivacainePair.mp4` -- **same** drug on both -> should
  **not** trigger the buzzer/alert.
- `demo3_Clip23C_CefazolinBupivacaine.mp4` -- **different** drugs -> should
  trigger.

Not included in this repo (video files, kept out of git history, and this
is clinical footage -- contact the corresponding author for access, see
the top-level README). Copy whichever you want to test onto the device,
then run with `--loop` so you don't need to time it against a single pass.

**Known hardware constraint:** on a Pi Zero 2 W, YOLOv11n FP32 TFLite runs
at ~1.9s/frame -- a ~300-frame (10s @ 30fps) clip takes on the order of 10
real minutes to fully process. This should be substantially faster on the
CM5; re-time it once you have the model running there so you know what
`--window-sec` value is actually sensible for your hardware (the default,
5s, assumes a much faster device than the Zero 2 W).

## `live_inference_stream.py`

The earlier real-time visual demo this script's MJPEG-preview feature was
adapted from -- runs one model against a video file and serves the
annotated output as an MJPEG stream, for visually confirming a model works
at all (no mismatch/buzzer logic). Useful as a simpler first sanity check
before moving to the full end-to-end script above. Supports `--start-frame`
/ `--start-fraction` and `--focus-frames` (loop only windows around known
detection-positive frames) for skipping past long uninteresting stretches
of a video.

## `mismatch_detector_prototype.py`

The original prototype (renamed from `mismatch_detector.py.py`). Runs
detection repeatedly against a single **static image** (not video or a
camera stream), checks all vial-label x syringe-label pairs detected in
that one image for a mismatch, and buzzes continuously until the mute
button is pressed. Uses the raw PyTorch/Ultralytics model directly (not
TFLite), which is why the README elsewhere in this project describes this
path as taking "4-190+ seconds per frame." Kept for reference and because
it's where the pin numbers (buzzer=18, button=23) and continuous-buzz
behavior above come from; superseded by `mavis_realtime_mismatch.py` for
actual deployment, which adds real video/camera input, the TFLite speed
path, and correctly handles the vial and syringe being seen at different
moments rather than only within one single frame.
