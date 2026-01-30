import argparse
import os
import random
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def set_deterministic(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8s.pt")
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained weights")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="fruitveg_det_s")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_deterministic(args.seed)

    model = YOLO(args.model)
    model.train(
        data=str(Path(args.data)),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        lr0=args.lr0,
        pretrained=args.pretrained,
        device=args.device or None,
        project=args.project,
        name=args.name,
        workers=args.workers,
        seed=args.seed,
        exist_ok=True,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=0,
    )


if __name__ == "__main__":
    main()
