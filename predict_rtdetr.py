#!/usr/bin/env python3
"""Run inference with a trained RT-DETR model using Ultralytics.

Usage:
    python predict_rtdetr.py --model runs/train/rtdetr_run/weights/best.pt --source path/to/image.jpg
    python predict_rtdetr.py --model rtdetr-l.pt --source ultralytics/assets/bus.jpg --conf 0.35
"""

import argparse
from pathlib import Path
from ultralytics import RTDETR


def main():
    parser = argparse.ArgumentParser(description="Run inference using RT-DETR")
    parser.add_argument(
        "--model",
        type=str,
        default="rtdetr-l.pt",
        help="Path to trained checkpoint (.pt) or export file",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="ultralytics/assets/bus.jpg",
        help="Input source: path to image, folder, video, or webcam index (0)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index or 'cpu'")
    parser.add_argument("--save", action="store_true", default=True, help="Save annotated prediction outputs")
    parser.add_argument("--project", type=str, default="runs/predict", help="Project save directory")
    parser.add_argument("--name", type=str, default="rtdetr_preds", help="Experiment name")
    args = parser.parse_args()

    print(f"Loading RT-DETR model from: {args.model}")
    model = RTDETR(args.model)

    print(f"Running inference on: {args.source}")
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=args.save,
        project=args.project,
        name=args.name,
    )

    save_dir = Path(args.project) / args.name
    print(f"Predictions saved to: {save_dir}")


if __name__ == "__main__":
    main()
