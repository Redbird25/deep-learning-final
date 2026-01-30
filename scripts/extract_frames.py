import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Folder with videos")
    parser.add_argument("--output", type=str, required=True, help="Folder to save frames")
    parser.add_argument("--every-n", type=int, default=30, help="Save every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames per video (0=all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = [p for p in in_dir.rglob("*") if p.suffix.lower() in exts]

    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            continue
        frame_idx = 0
        saved = 0
        stem = vid.stem
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % args.every_n == 0:
                out_path = out_dir / f"{stem}_f{frame_idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved += 1
                if args.max_frames and saved >= args.max_frames:
                    break
            frame_idx += 1
        cap.release()


if __name__ == "__main__":
    main()
