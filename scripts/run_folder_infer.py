import argparse
import json
from pathlib import Path

import cv2

from src.pipeline import QualityPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Input folder with images")
    parser.add_argument("--output", type=str, required=True, help="Output folder for annotated images")
    parser.add_argument("--config", type=str, default="config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = QualityPipeline(config_path=args.config)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [p for p in input_dir.rglob("*") if p.suffix.lower() in exts]

    summary = []
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        output = pipeline.predict(image)
        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), output["annotated"])
        summary.append(
            {
                "image": str(img_path),
                "stats": output["stats"],
                "results": output["results"],
            }
        )

    with (output_dir / "results.json").open("w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
