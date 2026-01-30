import argparse
from pathlib import Path

import cv2
import yaml

from src.pipeline import QualityPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Input folder with images")
    parser.add_argument("--output", type=str, required=True, help="Output folder")
    parser.add_argument("--preset", type=str, default="balanced", choices=["balanced", "recall+", "recall++"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path("config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf8"))

    presets = {
        "balanced": {"detect_conf": 0.25, "detect_iou": 0.7},
        "recall+": {"detect_conf": 0.15, "detect_iou": 0.7},
        "recall++": {"detect_conf": 0.10, "detect_iou": 0.65},
    }
    cfg["thresholds"].update(presets[args.preset])

    tmp_cfg = Path("config_preset.yaml")
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf8")

    pipeline = QualityPipeline(config_path=str(tmp_cfg))

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    for img_path in in_dir.rglob("*"):
        if img_path.suffix.lower() not in exts:
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        out = pipeline.predict(image)
        cv2.imwrite(str(out_dir / img_path.name), out["annotated"])

    tmp_cfg.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
