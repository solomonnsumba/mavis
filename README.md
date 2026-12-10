# MAVIS: Medication-error detection from a head-mounted wearable camera

MAVIS is a line of work building an AI-powered wearable that detects medication-preparation errors --
specifically **vial/syringe swaps** during anesthetic drug administration --
in low-resource operating rooms, using a head-mounted camera and an on-device
object detector.

## Project history and papers

This repo spans several connected pieces of work, done in sequence:

1. **Detector training** -- trained and compared three object detectors
   (YOLOv11n, YOLOv12n, RT-DETR-large) on a custom 20-class syringe/vial-label
   dataset (10 anesthetic drugs x {vial-label, syringe-label}) collected via
   head-mounted cameras at a Ugandan referral hospital.
   Published: **Nsumba et al., "Modeling anesthetic-drug label detection for
   low-resource operating rooms," BMC Medical Informatics and Decision
   Making, 26:28, 2026.**
   https://doi.org/10.1186/s12911-025-03316-w

2. **Wearable hardware** -- designed and field-tested the physical device
   (Raspberry Pi-based head-mounted camera, buzzer alert, 3D-printed
   enclosure -- see `enclosure/`) the trained detectors are meant to run on.
   Published: **Nsumba et al., "Low-cost head-mounted camera system for
   medication-error detection," HardwareX, 27:e00812, 2026.**
   https://doi.org/10.1016/j.ohx.2026.e00812

3. **On-device benchmarking** -- ran the trained detectors on the real
   target hardware (Raspberry Pi Zero 2 W) for the first time, benchmarked
   TFLite export and INT8 quantization, and ran a formal
   accuracy-preservation validation against the held-out test set.

4. **Architecture-vs-environment baseline** -- a controlled experiment
   retraining the two-stage `mederrors` architecture (YOLOv5 detector + CLIP
   ViT-L/14 classifier, from Chan et al., *npj Digital Medicine* 2024,
   https://github.com/uw-x/mederrors) from scratch on this project's own data, to isolate whether
   accuracy differences come from architecture choice or from
   environment/data differences. See `data_prep/` (the clip-disjoint
   leakage-safe resplit built for this) and `training/train_clip_classifier.py`.
   Internal experiment; not a standalone publication, but directly informs
   the deployment decisions in this repo (confirms this project's own
   single-stage detectors substantially outperform the two-stage
   architecture on this project's own data).

5. **SAM box-refinement ablation** -- tested whether prompting the Segment
   Anything Model with the trained detector's boxes improves localization
   accuracy (it doesn't, for this label geometry -- see `sam_ablation/`).

6. **Real-time deployment** -- the actual end-to-end vial-swap detector
   meant to run on the wearable (`deployment/mavis_realtime_mismatch.py`),
   superseding the earlier prototype (`deployment/mismatch_detector_prototype.py`).

## Repo map

| Folder | Contents |
|---|---|
| `data_prep/` | Reconstructing the train/test split from raw annotations, the leakage-safe clip-disjoint resplit, and the `mederrors`-format dataset conversion. See `data_prep/README.md`. |
| `training/` | The original detector training notebook, and the CLIP classifier training script + its dependency for the architecture baseline. See `training/README.md`. |
| `export/` | PyTorch -> TFLite export scripts (FP32 and INT8). |
| `benchmarking/` | On-device (Pi Zero 2 W) latency/accuracy benchmark and validation scripts -- what produced the on-device numbers reported for this project. |
| `sam_ablation/` | The SAM box-refinement ablation experiment. |
| `analysis/` | Ad-hoc analysis scripts, e.g. scanning clips for simultaneous vial+syringe detections to build demo clips. |
| `deployment/` | Scripts meant to actually run on the device: live inference streaming, the real-time vial-swap detector with buzzer alert, and the original prototype. See `deployment/README.md`. |
| `enclosure/` | 3D-printable device casing design files (STL) for the wearable. |

Each folder with more than a couple of files has its own `README.md` --
start there for how to actually run things.

## Data and model access

The underlying clinical footage, derived annotations, trained model
weights, and all intermediate/derived datasets described throughout this
repo (reconstructed splits, baseline-experiment results, SAM-ablation
results, demo clips, raw/annotated source data) are **not public**. They
are stored in a private cloud storage location, access to which is
granted on request, subject to the same institutional approvals covering
the original data collection (see below). **Contact the corresponding
author for access** -- the exact storage location is intentionally not
published here, since this is a real-identity-attributed public repo and
the data is restricted-access human-subjects research data; publishing
the exact path would remove the one obscurity layer protecting it against
a future access-control misconfiguration. If you've been granted access,
you'll be given the location directly.

## Ethics and regulatory approvals

Data collection for the Uganda field site was approved by the Mildmay-Uganda
Research Ethics Committee (REC #MUREC-2024-378) and registered with the
Uganda National Council for Science and Technology (Registration Ref.
SIR360ES). See the BMC paper above for full details.

## License

See `LICENSE`.
