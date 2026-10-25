#!/usr/bin/env python3
"""RT-DETR Training Script using Ultralytics.

This script trains Baidu's Real-Time Detection Transformer (RT-DETR) on a custom
or benchmark dataset (e.g. COCO, COCO8) using the Ultralytics Python API.

Key Features & RT-DETR Best Practices:
1. Model Options:
   - Pretrained fine-tuning (Recommended): 'rtdetr-l.pt', 'rtdetr-x.pt'
   - From scratch (YAML): 'rtdetr-l.yaml', 'rtdetr-x.yaml', 'rtdetr-resnet50.yaml', 'rtdetr-resnet101.yaml'
2. Deterministic Training:
   - deterministic=False is set by default. RT-DETR's deformable attention uses F.grid_sample,
     which lacks a deterministic CUDA backward pass in PyTorch. Setting deterministic=True
     does not ensure reproducibility and degrades throughput.
3. Aspect Ratio / Rectangular Training:
   - RT-DETR requires square images (rect=False is enforced internally).
4. Multi-GPU:
   - Easily specify single GPU (device=0) or multi-GPU (device=[0, 1, 2, 3]).

Usage Examples:
    # 1. Quick test on coco8 with default pretrained model:
    python train_rtdetr.py --data coco8.yaml --epochs 5 --imgsz 640

    # 2. Train on custom dataset with 8 GPUs:
    python train_rtdetr.py --model rtdetr-l.pt --data /path/to/custom_data.yaml --epochs 100 --batch 32 --device 0 1 2 3 4 5 6 7

    # 3. Resume interrupted training:
    python train_rtdetr.py --resume --model runs/train/rtdetr_experiment/weights/last.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import torch

from ultralytics import RTDETR


def parse_args():
    """Parse command line arguments for RT-DETR training."""
    parser = argparse.ArgumentParser(
        description="Train RT-DETR (Real-Time Detection Transformer) with Ultralytics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model & Data
    parser.add_argument(
        "--model",
        type=str,
        default="rtdetr-l.pt",
        help="Path to model checkpoint (.pt) or architecture YAML (.yaml). Options: rtdetr-l.pt, rtdetr-x.pt, rtdetr-l.yaml, rtdetr-resnet50.yaml",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="coco8.yaml",
        help="Path to dataset YAML file (e.g. coco8.yaml or custom_dataset.yaml)",
    )

    # Hyperparameters
    parser.add_argument("--epochs", type=int, default=100, help="Total number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Total batch size across all GPUs (-1 for AutoBatch)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (pixels)")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate (leave None for model default)")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience (epochs without improvement)")
    parser.add_argument("--workers", type=int, default=8, help="Number of dataloader worker threads per GPU")

    # Compute & Hardware
    parser.add_argument(
        "--device",
        nargs="+",
        default=None,
        help="Device to run on: e.g. 0, or 0 1 2 3 for multi-GPU, or 'cpu'. Defaults to GPU 0 if available.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=True,
        help="Use Automatic Mixed Precision (AMP) training. Recommended for faster training.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_false",
        dest="amp",
        help="Disable AMP (run full FP32). Useful if encountering NaN losses during bipartite matching.",
    )

    # Checkpoints & Logging
    parser.add_argument("--project", type=str, default="runs/train", help="Root directory for saving training runs")
    parser.add_argument("--name", type=str, default="rtdetr_run", help="Experiment name")
    parser.add_argument("--exist-ok", action="store_true", help="Existing project/name ok, do not increment")
    parser.add_argument("--save-period", type=int, default=-1, help="Save checkpoint every X epochs (-1 to disable)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt in checkpoint dir")

    # Post-training actions
    parser.add_argument("--val", action="store_true", default=True, help="Run validation after training completes")
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        choices=["onnx", "engine", "torchscript", None],
        help="Optionally export trained best.pt to given format (e.g. 'onnx' or 'engine')",
    )

    return parser.parse_args()


def train(args):
    """Run RT-DETR training pipeline."""
    print("=" * 70)
    print("🚀 Ultralytics RT-DETR Training Setup")
    print("=" * 70)

    # 1. Resolve Device
    if args.device is None:
        if torch.cuda.is_available():
            device = 0
            device_name = torch.cuda.get_device_name(0)
            print(f"CUDA detected. Using primary GPU: 0 ({device_name})")
        else:
            device = "cpu"
            print("CUDA not detected. Falling back to CPU.")
    else:
        if len(args.device) == 1:
            raw_dev = args.device[0].strip().strip('"').strip("'")
            if "," in raw_dev:
                device = [int(x.strip()) for x in raw_dev.split(",") if x.strip().isdigit()]
            elif raw_dev.isdigit():
                device = int(raw_dev)
            else:
                device = raw_dev
        else:
            # Multi-GPU list e.g. [0, 1, 2, 3]
            device = [int(d) if str(d).isdigit() else d for d in args.device]

        if device != "cpu" and not torch.cuda.is_available():
            print("\n" + "!" * 70)
            print("⚠️  ERROR: CUDA is not available in the current Python environment!")
            print(f"    PyTorch version : {torch.__version__}")
            print(f"    CUDA available  : {torch.cuda.is_available()}")
            print("\n    Why this happens:")
            print("    1. Your current environment (e.g., rt-detr-new) may have PyTorch compiled for a")
            print("       CUDA version higher than your system driver (Driver 535 supports up to CUDA 12.2).")
            print("    2. Solution: Switch to an environment with compatible PyTorch (e.g. yolo2025):")
            print("          conda activate yolo2025")
            print("          python train_rtdetr.py ...")
            print("    3. Or reinstall a compatible PyTorch in this environment:")
            print("          pip install torch==2.4.1 torchvision --index-url https://download.pytorch.org/whl/cu121")
            print("!" * 70 + "\n")
            sys.exit(1)

        print(f"Using user-specified device(s): {device}")

    # 2. Initialize Model
    print(f"\n📦 Loading model configuration / weights: {args.model}")
    if args.resume:
        print(f"Resuming training from checkpoint: {args.model}")
        model = RTDETR(args.model)
    else:
        model = RTDETR(args.model)

    # Display brief model architecture summary
    try:
        model.info()
    except Exception as e:
        print(f"Note: model.info() could not be displayed: {e}")

    # 3. Setup training keyword arguments
    train_kwargs = {
        "data": args.data,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "patience": args.patience,
        "workers": args.workers,
        "device": device,
        "project": args.project,
        "name": args.name,
        "exist_ok": args.exist_ok,
        "save_period": args.save_period,
        "amp": args.amp,
        # RT-DETR specific / recommended:
        # F.grid_sample does not support deterministic CUDA backward pass
        "deterministic": False,
        "plots": True,
        "verbose": True,
    }

    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0

    if args.resume:
        train_kwargs["resume"] = True

    print("\n🎯 Training Configuration:")
    for k, v in train_kwargs.items():
        print(f"  - {k}: {v}")
    print("=" * 70)

    # 4. Start Training
    print("\nStarting training...\n")
    results = model.train(**train_kwargs)
    print("\n✅ Training complete!")

    # 5. Validation metrics
    if args.val:
        print("\n📊 Running final validation on validation split...")
        metrics = model.val()
        map50 = getattr(metrics.box, "map50", None)
        map50_95 = getattr(metrics.box, "map", None)
        print(f"Validation Results -> mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f}" if map50 is not None else "")

    # 6. Optional Export
    if args.export:
        print(f"\n📤 Exporting model to {args.export} format...")
        export_path = model.export(format=args.export)
        print(f"Model exported to: {export_path}")

    save_dir = getattr(model.trainer, "save_dir", Path(args.project) / args.name)
    best_pt = Path(save_dir) / "weights" / "best.pt"
    print("\n" + "=" * 70)
    print("\n🎯 Training Configuration:")
    for k, v in train_kwargs.items():
        print(f"  - {k}: {v}")
    print("=" * 70)
    print(f"🎉 All done! Best weights saved at: {best_pt}")
    print(f"Training logs and curves saved at: {save_dir}")
    print("=" * 70)

    return results


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
