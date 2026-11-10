#!/usr/bin/env python3
"""Train Background-Aware RT-DETR model with Ultralytics."""
from __future__ import annotations

from ultralytics.nn.bg_rtdetr import BackgroundRTDETRDetectionModel
from ultralytics.models.rtdetr.bg_model import BackgroundRTDETRTrainer

import argparse
import sys
from pathlib import Path
import torch

# Ensure local ultralytics repository is in sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics.models.rtdetr.bg_model import BackgroundRTDETR


def parse_args():
    """Parse command line arguments for background-aware RT-DETR training."""
    parser = argparse.ArgumentParser(
        description="Train Background-Aware RT-DETR with Ultralytics",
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

    # Background-specific Settings
    parser.add_argument(
        "--bg-loss-weight",
        type=float,
        default=1.0,
        help="Weight for auxiliary background loss (default: 1.0)",
    )

    # Hardware & Precision
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu", help="Device (e.g. 0 or 0,1 or cpu)")
    parser.add_argument("--amp", action="store_true", default=True, help="Use Automatic Mixed Precision")
    parser.add_argument("--no-amp", action="store_false", dest="amp", help="Disable AMP (run FP32)")

    # Checkpoints & Project
    parser.add_argument("--project", type=str, default="/Data3/Abhishek/new_work/experiments", help="Save directory root")
    parser.add_argument("--name", type=str, default="bg_rtdetr_run", help="Experiment name")
    parser.add_argument("--exist-ok", action="store_true", help="Existing project/name ok, do not increment")
    parser.add_argument("--save-period", type=int, default=-1, help="Save checkpoint every X epochs")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt")
    parser.add_argument("--val", action="store_true", default=True, help="Run validation after training")

    return parser.parse_args()


def train(args):
    """Run background-aware RT-DETR training pipeline."""
    print("=" * 70)
    print("🚀 Ultralytics Background-Aware RT-DETR Training")
    print(f"Model: {args.model} | Data: {args.data} | Device: {args.device} | BG Loss Weight: {args.bg_loss_weight}")
    print("=" * 70)

    # 1. Initialize Background RT-DETR Model
    model = BackgroundRTDETR(args.model, bg_loss_weight=args.bg_loss_weight)
    print("\n========== MODEL VERIFICATION ==========")
    print("Model:", type(model.model).__name__)
    print("Trainer:", model.task_map["detect"]["trainer"].__name__)
    print("Background encoder:", hasattr(model.model, "background_encoder"))
    print("Background head:", hasattr(model.model, "background_head"))
    print("Background loss weight:", model.model.bg_loss_weight)

    assert isinstance(
        model.model,
        BackgroundRTDETRDetectionModel
    )

    assert model.task_map["detect"]["trainer"] is BackgroundRTDETRTrainer

    print("Custom model registration verified.")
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
    print(f"🎉 Background RT-DETR training complete! Best weights saved at: {best_pt}")
    print(f"Results, logs, and curves saved at: {save_dir}")
    print("=" * 70)

    return results


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
