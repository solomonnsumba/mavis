# Training

## `YOLOandRTDETR_tenclasses.ipynb`

The original notebook: trains and compares YOLOv11n, YOLOv12n, and
RT-DETR-large on the 20-class syringe/vial-label dataset. COCO transfer
learning, 20 epochs, AdamW (lr=0.001, auto-tuned), batch size 16, run on an
NVIDIA A100 (40GB) via a cloud notebook service. This is the source of the
class remapping (50 raw annotation classes -> 20) that `../data_prep/reconstruct_test_split.py`
reproduces, and of the three checkpoints everything downstream (export,
benchmarking, deployment) uses.

## `train_clip_classifier.py` + `utils_classifier.py`

Fine-tunes a CLIP ViT-L/14-based classifier, replicating the `mederrors`
(Chan et al.) architecture's classifier stage for the architecture-vs-
environment baseline experiment (see the top-level README, item 4).
`mederrors`' own released code had no training script for this stage (only
an inference-only script and `utils_classifier.py`'s building blocks --
`ModelWrapper`, `cosine_lr`, `get_model_from_sd`); this fills that gap so
their architecture can be trained from scratch on this project's own
10-drug taxonomy, instead of running their pretrained (taxonomy-mismatched)
weights out-of-domain.

```bash
pip install ftfy regex git+https://github.com/openai/CLIP.git
python3 train_clip_classifier.py \
    --train-dir /path/to/classifier_vial_or_syringe/train \
    --val-dir /path/to/classifier_vial_or_syringe/test \
    --model ViT-L/14 --epochs 10 --lr 1e-5 --wd 0.1 --batch-size 32 \
    --out checkpoint.pt
```

Run once for the vial classifier's crop dataset and once for the syringe
classifier's (see `../data_prep/README.md` step 6 for how those crop
datasets are built). Needs a GPU with 24GB+ VRAM for full fine-tuning
(not a frozen linear probe) at a reasonable batch size; batch 32 fit
comfortably on a single RTX 4090/5090.

Results from this experiment (informing the architecture comparison, not
published standalone): vial classifier best val accuracy 69.2%, syringe
classifier 88.8%; the corresponding YOLOv5 detector stage reached mAP50
0.505 (vial) / 0.561 (syringe) -- well below this project's own
single-stage detectors (mAP50 0.828-0.857, see `../benchmarking/README.md`),
confirming the single-stage architecture is the better choice on this
project's own data.
