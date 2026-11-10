#!/usr/bin/env python3
"""Train Baseline RT-DETR model with Ultralytics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import torch

# Ensure local ultralytics repository is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics import RTDETR


def parse_args():
    """Parse command line arguments for baseline RT-DETR training."""
    parser = argparse.ArgumentParser(
        description="Train Baseline RT-DETR with Ultralytics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Model & Data
    parser.add_argument("--model", type=str, default="rtdetr-l.pt", help="Model checkpoint (.pt) or architecture (.yaml)")
    parser.add_argument("--data", type=str, default="coco128.yaml", help="Dataset configuration file")

    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size across GPUs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate (None for default)")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers per GPU")

    # Hardware & Precision
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu", help="Device (e.g. 0 or 0,1 or cpu)")
    parser.add_argument("--amp", action="store_true", default=True, help="Use Automatic Mixed Precision")
    parser.add_argument("--no-amp", action="store_false", dest="amp", help="Disable AMP (run FP32)")

    # Checkpoints & Project
    parser.add_argument("--project", type=str, default="/Data3/Abhishek/new_work/experiments", help="Save directory root")
    parser.add_argument("--name", type=str, default="baseline_rtdetr_run", help="Experiment name")
    parser.add_argument("--exist-ok", action="store_true", help="Existing project/name ok, do not increment")
    parser.add_argument("--save-period", type=int, default=-1, help="Save checkpoint every X epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt")
    parser.add_argument("--val", action="store_true", default=True, help="Run validation after training")

    return parser.parse_args()


def train(args):
    """Run baseline RT-DETR training pipeline."""
    print("=" * 70)
    print("🚀 Ultralytics Baseline RT-DETR Training")
    print(f"Model: {args.model} | Data: {args.data} | Device: {args.device}")
    print("=" * 70)

    # 1. Initialize Model
    model = RTDETR(args.model)

    # 2. Build training arguments
    train_kwargs = {
        "data": args.data,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "patience": args.patience,
        "workers": args.workers,
        "device": args.device,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "save_period": args.save_period,
        "amp": args.amp,
        "resume": args.resume,
        "deterministic": False,  # RT-DETR grid_sample does not support deterministic CUDA backward
        "plots": True,
        "verbose": True,
    }
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0

    # 3. Start Training
    results = model.train(**train_kwargs)

    # 4. Final Validation
    if args.val:
        print("\n📊 Running validation on validation split...")
        model.val()

    save_dir = getattr(model.trainer, "save_dir", Path(args.project) / args.name)
    best_pt = Path(save_dir) / "weights" / "best.pt"
    print("\n" + "=" * 70)
    print(f"🎉 Baseline training complete! Best weights saved at: {best_pt}")
    print(f"Results and plots saved at: {save_dir}")
    print("=" * 70)

    return results


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
