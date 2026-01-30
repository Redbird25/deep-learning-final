import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

LOGGER = logging.getLogger("quality_pipeline")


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


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf8") as f:
        return yaml.safe_load(f)


def clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(val, hi))


def box_iou(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int],
    font_scale: float,
    thickness: int,
    alpha: float,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    x1 = clamp(x, 0, img.shape[1] - 1)
    y1 = clamp(y, 0, img.shape[0] - 1)
    x2 = clamp(x1 + tw + pad * 2, 0, img.shape[1] - 1)
    y2 = clamp(y1 + th + pad * 2, 0, img.shape[0] - 1)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    text_org = (x1 + pad, y1 + th + pad - baseline)
    cv2.putText(img, text, text_org, font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


class QualityPipeline:
    def __init__(self, config_path: str = "config.yaml", device: str | None = None) -> None:
        self.config_path = Path(config_path)
        self.cfg = load_config(self.config_path)
        set_deterministic(int(self.cfg.get("seed", 42)))

        self.detect_conf = float(self.cfg["thresholds"].get("detect_conf", 0.25))
        self.detect_iou = float(self.cfg["thresholds"].get("detect_iou", 0.45))
        self.cls_defect_threshold = float(self.cfg["thresholds"].get("cls_defect_threshold", 0.5))
        self.max_det = int(self.cfg["thresholds"].get("max_det", 50))

        labels_cfg = self.cfg.get("labels", {})
        allowed = labels_cfg.get("allowed_detect_classes", [])
        self.allowed_classes = set(allowed) if allowed else None
        self.other_label = str(labels_cfg.get("other_label", "other"))
        self.other_conf = float(labels_cfg.get("other_conf", 0.0))

        self.box_thickness = int(self.cfg["visual"].get("box_thickness", 2))
        self.font_scale = float(self.cfg["visual"].get("font_scale", 0.6))
        self.label_offset = int(self.cfg["visual"].get("label_offset", 6))
        self.label_bg_alpha = float(self.cfg["visual"].get("label_bg_alpha", 0.6))

        tracking_cfg = self.cfg.get("tracking", {})
        self.track_enabled = bool(tracking_cfg.get("enabled", True))
        self.tracker = str(tracking_cfg.get("tracker", "bytetrack.yaml"))
        self.reclassify_interval = int(tracking_cfg.get("reclassify_interval", 10))
        self.simple_iou = float(tracking_cfg.get("simple_iou", 0.3))
        self.max_age = int(tracking_cfg.get("max_age", 30))
        self.frame_index = 0
        self.track_cache: Dict[int, Dict[str, Any]] = {}
        self.prev_tracks: List[Dict[str, Any]] = []
        self.next_track_id = 1

        quality_cfg = self.cfg.get("quality", {})
        self.defect_on = float(quality_cfg.get("defect_on", self.cls_defect_threshold))
        self.defect_off = float(quality_cfg.get("defect_off", max(0.0, self.defect_on - 0.1)))
        self.ema_alpha = float(quality_cfg.get("ema_alpha", 0.4))
        self.min_frames_on = int(quality_cfg.get("min_frames_on", 3))
        self.force_on = float(quality_cfg.get("force_on", 0.75))

        self.device = device or self._auto_device()
        self.detector = YOLO(str(Path(self.cfg["paths"]["detect_model"])))
        self.classifier = YOLO(str(Path(self.cfg["paths"]["cls_model"])))
        self._wrap_safe_fuse(self.detector)
        self._wrap_safe_fuse(self.classifier)

    def _wrap_safe_fuse(self, model_obj) -> None:
        try:
            model = getattr(model_obj, "model", None)
            if model is None or not hasattr(model, "fuse"):
                return
            orig_fuse = model.fuse

            def safe_fuse(verbose=True):
                try:
                    return orig_fuse(verbose=verbose)
                except AttributeError:
                    return model

            model.fuse = safe_fuse
        except Exception:
            return

    def _auto_device(self) -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _defect_probability(self, probs: Any, names: Dict[int, str]) -> float:
        if probs is None:
            return 0.0
        defect_idx = None
        for k, v in names.items():
            if v == "defected":
                defect_idx = int(k)
                break
        if defect_idx is None:
            defect_idx = 0
        try:
            return float(probs.data[defect_idx])
        except Exception:
            try:
                return float(probs[defect_idx])
            except Exception:
                return 0.0

    def reset_tracking(self) -> None:
        self.frame_index = 0
        self.track_cache.clear()
        self.prev_tracks.clear()
        self.next_track_id = 1

    def _classify_crop(self, crop: np.ndarray) -> Tuple[str, float, float]:
        cls_res = self.classifier.predict(source=crop, device=self.device, verbose=False)
        cls = cls_res[0]
        probs = cls.probs
        names = cls.names
        defect_prob = self._defect_probability(probs, names)
        quality = "defected" if defect_prob >= self.cls_defect_threshold else "not_defected"
        quality_conf = defect_prob if quality == "defected" else 1.0 - defect_prob
        return quality, float(quality_conf), float(defect_prob)

    def _apply_temporal_logic(self, state: Dict[str, Any] | None, defect_prob: float) -> Tuple[str, float, float, int]:
        if state is None:
            ema = defect_prob
            above_on = 0
            quality = "not_defected"
        else:
            prev_ema = float(state.get("ema", defect_prob))
            ema = self.ema_alpha * defect_prob + (1.0 - self.ema_alpha) * prev_ema
            above_on = int(state.get("above_on", 0))
            quality = str(state.get("quality", "not_defected"))

        if defect_prob >= self.defect_on:
            above_on += 1
        else:
            above_on = 0

        if quality == "defected":
            if ema < self.defect_off:
                quality = "not_defected"
        else:
            if defect_prob >= self.force_on or above_on >= self.min_frames_on:
                quality = "defected"

        quality_conf = ema if quality == "defected" else 1.0 - ema
        return quality, float(quality_conf), float(ema), int(above_on)

    def _simple_track(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        det_results = self.detector.predict(
            source=image_bgr,
            conf=self.detect_conf,
            iou=self.detect_iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        det = det_results[0]
        boxes = det.boxes
        if boxes is None or len(boxes) == 0:
            self.prev_tracks = [
                {**t, "age": t.get("age", 0) + 1}
                for t in self.prev_tracks
                if t.get("age", 0) + 1 <= self.max_age
            ]
            return []

        det_list: List[Dict[str, Any]] = []
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            x1 = clamp(x1, 0, image_bgr.shape[1] - 1)
            y1 = clamp(y1, 0, image_bgr.shape[0] - 1)
            x2 = clamp(x2, 0, image_bgr.shape[1] - 1)
            y2 = clamp(y2, 0, image_bgr.shape[0] - 1)
            if x2 <= x1 or y2 <= y1:
                continue
            det_list.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "det_conf": float(box.conf[0].cpu().numpy()),
                    "det_cls": int(box.cls[0].cpu().numpy()),
                    "raw_name": det.names.get(int(box.cls[0].cpu().numpy()), str(int(box.cls[0].cpu().numpy()))),
                }
            )

        used_prev = set()
        current: List[Dict[str, Any]] = []
        for det_item in det_list:
            best_iou = 0.0
            best_idx = None
            for idx, prev in enumerate(self.prev_tracks):
                if idx in used_prev:
                    continue
                iou = box_iou(det_item["bbox"], prev["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx is not None and best_iou >= self.simple_iou:
                track_id = int(self.prev_tracks[best_idx]["id"])
                used_prev.add(best_idx)
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
            current.append({**det_item, "track_id": track_id})

        new_prev: List[Dict[str, Any]] = []
        for idx, prev in enumerate(self.prev_tracks):
            if idx in used_prev:
                continue
            age = prev.get("age", 0) + 1
            if age <= self.max_age:
                new_prev.append({**prev, "age": age})
        for item in current:
            new_prev.append({"id": item["track_id"], "bbox": item["bbox"], "age": 0})

        self.prev_tracks = new_prev
        return current

    def predict(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image provided")

        annotated = image_bgr.copy()
        det_results = self.detector.predict(
            source=image_bgr,
            conf=self.detect_conf,
            iou=self.detect_iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        det = det_results[0]
        boxes = det.boxes

        if boxes is None or len(boxes) == 0:
            return {
                "annotated": annotated,
                "results": [],
                "stats": {"total": 0, "defected": 0, "defected_pct": 0.0},
                "message": "No objects detected",
            }

        results: List[Dict[str, Any]] = []
        defected_count = 0

        for i, box in enumerate(boxes):
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            x1 = clamp(x1, 0, image_bgr.shape[1] - 1)
            y1 = clamp(y1, 0, image_bgr.shape[0] - 1)
            x2 = clamp(x2, 0, image_bgr.shape[1] - 1)
            y2 = clamp(y2, 0, image_bgr.shape[0] - 1)
            if x2 <= x1 or y2 <= y1:
                continue

            det_conf = float(box.conf[0].cpu().numpy())
            det_cls = int(box.cls[0].cpu().numpy())
            raw_det_name = det.names.get(det_cls, str(det_cls))
            det_name = raw_det_name
            if self.allowed_classes and raw_det_name not in self.allowed_classes:
                det_name = self.other_label
            if self.other_conf > 0.0 and det_conf < self.other_conf:
                det_name = self.other_label

            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            quality, quality_conf, defect_prob = self._classify_crop(crop)

            if quality == "defected":
                defected_count += 1
                color = (0, 0, 255)
            else:
                color = (0, 180, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.box_thickness)
            label = f"{det_name} {quality} {quality_conf:.2f}"
            label_y = y1 - (20 + (i % 3) * 4)
            if label_y < 0:
                label_y = y1 + self.label_offset
            draw_label(
                annotated,
                label,
                x1,
                label_y,
                color,
                self.font_scale,
                1,
                self.label_bg_alpha,
            )

            results.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "det_class": det_name,
                    "det_raw_class": raw_det_name,
                    "det_conf": det_conf,
                    "quality": quality,
                    "quality_conf": float(quality_conf),
                    "defect_prob": float(defect_prob),
                }
            )

        total = len(results)
        defected_pct = (defected_count / total * 100.0) if total > 0 else 0.0

        return {
            "annotated": annotated,
            "results": results,
            "stats": {"total": total, "defected": defected_count, "defected_pct": defected_pct},
            "message": "ok",
        }

    def track(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image provided")

        self.frame_index += 1
        annotated = image_bgr.copy()

        if self.tracker == "simple":
            tracked = self._simple_track(image_bgr)
        else:
            try:
                det_results = self.detector.track(
                    source=image_bgr,
                    conf=self.detect_conf,
                    iou=self.detect_iou,
                    max_det=self.max_det,
                    device=self.device,
                    tracker=self.tracker,
                    persist=True,
                    verbose=False,
                )
                det = det_results[0]
                boxes = det.boxes
                tracked = []
                if boxes is not None and len(boxes) > 0:
                    ids = boxes.id if hasattr(boxes, "id") else None
                    for i, box in enumerate(boxes):
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        x1, y1, x2, y2 = [int(v) for v in xyxy]
                        x1 = clamp(x1, 0, image_bgr.shape[1] - 1)
                        y1 = clamp(y1, 0, image_bgr.shape[0] - 1)
                        x2 = clamp(x2, 0, image_bgr.shape[1] - 1)
                        y2 = clamp(y2, 0, image_bgr.shape[0] - 1)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        track_id = None
                        if ids is not None and i < len(ids):
                            try:
                                track_id = int(ids[i].cpu().numpy())
                            except Exception:
                                track_id = None
                        tracked.append(
                            {
                                "bbox": [x1, y1, x2, y2],
                                "det_conf": float(box.conf[0].cpu().numpy()),
                                "det_cls": int(box.cls[0].cpu().numpy()),
                                "raw_name": det.names.get(
                                    int(box.cls[0].cpu().numpy()),
                                    str(int(box.cls[0].cpu().numpy())),
                                ),
                                "track_id": track_id,
                            }
                        )
            except ModuleNotFoundError as exc:
                if "lap" in str(exc).lower():
                    LOGGER.warning("lap not available; falling back to simple tracker")
                    tracked = self._simple_track(image_bgr)
                else:
                    raise

        if not tracked:
            return {
                "annotated": annotated,
                "results": [],
                "stats": {"total": 0, "defected": 0, "defected_pct": 0.0},
                "message": "No objects detected",
            }

        results: List[Dict[str, Any]] = []
        defected_count = 0

        for i, item in enumerate(tracked):
            x1, y1, x2, y2 = item["bbox"]
            det_conf = float(item["det_conf"])
            det_cls = int(item["det_cls"])
            raw_det_name = item["raw_name"]
            det_name = raw_det_name
            if self.allowed_classes and raw_det_name not in self.allowed_classes:
                det_name = self.other_label
            if self.other_conf > 0.0 and det_conf < self.other_conf:
                det_name = self.other_label

            track_id = item.get("track_id")

            crop = image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            if track_id is None:
                quality, quality_conf, defect_prob = self._classify_crop(crop)
            else:
                cached = self.track_cache.get(track_id)
                if cached and (self.frame_index - cached["last_frame"]) < self.reclassify_interval:
                    quality = cached["quality"]
                    quality_conf = cached["quality_conf"]
                    defect_prob = cached["defect_prob"]
                else:
                    _, _, defect_prob = self._classify_crop(crop)
                    quality, quality_conf, ema_prob, above_on = self._apply_temporal_logic(
                        cached, defect_prob
                    )
                    self.track_cache[track_id] = {
                        "quality": quality,
                        "quality_conf": quality_conf,
                        "defect_prob": defect_prob,
                        "ema": ema_prob,
                        "above_on": above_on,
                        "last_frame": self.frame_index,
                    }

            if quality == "defected":
                defected_count += 1
                color = (0, 0, 255)
            else:
                color = (0, 180, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.box_thickness)
            track_txt = f" ID:{track_id}" if track_id is not None else ""
            label = f"{det_name} {quality} {quality_conf:.2f}{track_txt}"
            label_y = y1 - (20 + (i % 3) * 4)
            if label_y < 0:
                label_y = y1 + self.label_offset
            draw_label(
                annotated,
                label,
                x1,
                label_y,
                color,
                self.font_scale,
                1,
                self.label_bg_alpha,
            )

            results.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "det_class": det_name,
                    "det_raw_class": raw_det_name,
                    "det_conf": det_conf,
                    "track_id": track_id,
                    "quality": quality,
                    "quality_conf": float(quality_conf),
                    "defect_prob": float(defect_prob),
                }
            )

        total = len(results)
        defected_pct = (defected_count / total * 100.0) if total > 0 else 0.0

        return {
            "annotated": annotated,
            "results": results,
            "stats": {"total": total, "defected": defected_count, "defected_pct": defected_pct},
            "message": "ok",
        }


def bgr_from_pil(pil_image) -> np.ndarray:
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

