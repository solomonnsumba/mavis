"""Fine-tune a CLIP-based per-crop drug classifier, replicating mederrors'
(chan2024) classifier stage architecture -- ModelWrapper (CLIP image
encoder + linear classification head, text/transformer half deleted),
trained end-to-end with the SAME cosine_lr/assign_learning_rate schedule
utilities vendored in their utils_classifier.py (recognizable WiSE-FT
recipe). mederrors' own code.zip has no training script for this stage
(only Inference_vid.py, which is eval-only) -- this fills that gap so
their exact architecture can be trained from scratch on MAVIS's own
10-drug + background taxonomy, instead of running their pretrained
(taxonomy-mismatched) weights out-of-domain.

Run ON the instance (needs the `clip` package -- pip install
git+https://github.com/openai/CLIP.git -- and utils_classifier.py on
PYTHONPATH or copied alongside this file):
    python3 train_clip_classifier.py \
        --train-dir /workspace/mederrors_baseline/train/classifier_vial \
        --val-dir /workspace/mederrors_baseline/test/classifier_vial \
        --model ViT-L/14 --epochs 10 --lr 1e-5 --wd 0.1 --batch-size 64 \
        --out /workspace/checkpoints/clip_classifier_vial.pt
"""
import argparse
import json
import os
import time

import clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from utils_classifier import ModelWrapper, cosine_lr, assign_learning_rate


def evaluate(model, loader, device):
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            n += labels.size(0)
    return correct / n if n else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True, help="ImageFolder root: {train-dir}/{ClassName}/*.jpg")
    ap.add_argument("--val-dir", required=True, help="ImageFolder root for held-out evaluation")
    ap.add_argument("--model", default="ViT-L/14", help="CLIP backbone, matching mederrors' choice")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup-length", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True, help="checkpoint output path (.pt)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"Loading CLIP {args.model} ...")
    base_model, preprocess = clip.load(args.model, device, jit=False)

    train_dataset = ImageFolder(args.train_dir, transform=preprocess)
    val_dataset = ImageFolder(args.val_dir, transform=preprocess)
    classnames = train_dataset.classes
    assert classnames == val_dataset.classes, (
        f"train/val class lists differ: {classnames} vs {val_dataset.classes}")
    num_classes = len(classnames)
    print(f"Classes ({num_classes}): {classnames}")
    print(f"Train: {len(train_dataset)} crops, Val: {len(val_dataset)} crops")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers)

    model = ModelWrapper(base_model, base_model.visual.output_dim, num_classes, normalize=True)
    for p in model.parameters():
        p.data = p.data.float()
    model = model.to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * len(train_loader)
    scheduler = cosine_lr(optimizer, args.lr, args.warmup_length, total_steps)

    best_acc = 0.0
    history = []
    step = 0
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        for images, labels in train_loader:
            scheduler(step)
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            step += 1

        val_acc = evaluate(model, val_loader, device)
        avg_loss = running_loss / len(train_loader)
        elapsed = time.time() - t0
        print(f"epoch {epoch+1}/{args.epochs}  loss={avg_loss:.4f}  val_acc={val_acc:.4f}  ({elapsed:.0f}s)")
        history.append({"epoch": epoch + 1, "loss": avg_loss, "val_acc": val_acc})

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state_dict": model.state_dict(),
                        "classnames": classnames,
                        "clip_model": args.model,
                        "val_acc": val_acc,
                        "epoch": epoch + 1}, args.out)
            print(f"  -> saved new best checkpoint ({val_acc:.4f}) to {args.out}")

    history_path = args.out.rsplit(".", 1)[0] + "_history.json"
    with open(history_path, "w") as f:
        json.dump({"classnames": classnames, "best_val_acc": best_acc, "history": history}, f, indent=2)
    print(f"\nBest val_acc: {best_acc:.4f}. History saved to {history_path}")


if __name__ == "__main__":
    main()
