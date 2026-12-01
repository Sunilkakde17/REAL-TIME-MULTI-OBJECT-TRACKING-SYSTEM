"""Real-time multi-object detection and tracking.

YOLOv8 (Ultralytics) detects objects, ByteTrack gives each object a persistent
ID, and OpenCV handles video input, drawing and saving.

Examples:
    python ipcv_mini_project.py                       # asks for camera / video
    python ipcv_mini_project.py --source 0            # webcam
    python ipcv_mini_project.py --source cars.mp4 --save output.mp4
    python ipcv_mini_project.py --source cars.mp4 --no-display --metrics metrics.json
"""

import argparse
import json
import logging
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger("object_tracking")


class ModelType(Enum):
    YOLOV8N = "yolov8n.pt"  # fastest, least accurate
    YOLOV8S = "yolov8s.pt"  # good balance (default)
    YOLOV8M = "yolov8m.pt"  # slower, more accurate


@dataclass
class DetectionConfig:
    """Configuration for object detection and tracking."""
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    max_detections: int = 300
    display_resolution: Tuple[int, int] = (1280, 720)  # (width, height) limit
    enable_tracking: bool = True
    tracker_config: str = "bytetrack.yaml"
    trail_length: int = 30


class ObjectTracker:
    """Keeps the recent path (trail) of every tracked object.

    The IDs themselves come from ByteTrack inside Ultralytics; this class only
    stores the centre points so that trails can be drawn.
    """

    def __init__(self, max_history: int = 30, max_missing_frames: int = 60):
        self.max_history = max_history
        self.max_missing_frames = max_missing_frames
        self.tracking_history: Dict[int, Deque[Tuple[int, int]]] = {}
        self._last_seen: Dict[int, int] = {}
        self._frame_index = 0

    def update(self, detections: List[dict]) -> None:
        self._frame_index += 1
        for det in detections:
            track_id = det["track_id"]
            if track_id == -1:
                continue
            x1, y1, x2, y2 = det["bbox"]
            center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            if track_id not in self.tracking_history:
                self.tracking_history[track_id] = deque(maxlen=self.max_history)
            self.tracking_history[track_id].append(center)
            self._last_seen[track_id] = self._frame_index

        # Forget objects that have not been seen for a long time (saves memory)
        stale = [t for t, f in self._last_seen.items()
                 if self._frame_index - f > self.max_missing_frames]
        for t in stale:
            self.tracking_history.pop(t, None)
            self._last_seen.pop(t, None)


class PerformanceMetrics:
    """Collects FPS and per-class detection statistics."""

    def __init__(self) -> None:
        self.start_time = time.perf_counter()
        self.frames = 0
        self._recent: Deque[float] = deque(maxlen=30)
        self.detections_per_class: Dict[str, int] = defaultdict(int)
        self.unique_ids_per_class: Dict[str, set] = defaultdict(set)

    def update(self, detections: List[dict], frame_seconds: float) -> None:
        self.frames += 1
        self._recent.append(frame_seconds)
        for det in detections:
            self.detections_per_class[det["class_name"]] += 1
            if det["track_id"] != -1:
                self.unique_ids_per_class[det["class_name"]].add(det["track_id"])

    @property
    def current_fps(self) -> float:
        total = sum(self._recent)
        return len(self._recent) / total if total > 0 else 0.0

    @property
    def average_fps(self) -> float:
        elapsed = time.perf_counter() - self.start_time
        return self.frames / elapsed if elapsed > 0 else 0.0

    def summary(self) -> dict:
        return {
            "frames_processed": self.frames,
            "average_fps": round(self.average_fps, 2),
            "detections_per_class": dict(self.detections_per_class),
            "unique_objects_per_class": {
                name: len(ids) for name, ids in self.unique_ids_per_class.items()
            },
        }


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Same ID -> same colour on every frame."""
    if track_id == -1:
        return (0, 255, 0)
    rng = np.random.RandomState(track_id)
    return tuple(int(c) for c in rng.randint(60, 255, size=3))


class ObjectDetectionSystem:
    """Main class for the object detection and tracking system."""

    def __init__(self, model_type: ModelType, config: DetectionConfig):
        self.model = YOLO(model_type.value)
        self.config = config
        self.tracker = ObjectTracker(max_history=config.trail_length)

    # ------------------------------------------------------------------ #
    def _resize(self, frame: np.ndarray) -> np.ndarray:
        """Shrink/enlarge the frame to fit the display size, keeping aspect ratio."""
        max_w, max_h = self.config.display_resolution
        h, w = frame.shape[:2]
        scale = min(max_w / w, max_h / h)
        if abs(scale - 1.0) < 1e-6:
            return frame
        return cv2.resize(frame, (int(w * scale), int(h * scale)))

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """Detect (and track) objects in one frame; return annotated frame + detections."""
        frame = self._resize(frame)
        cfg = self.config

        if cfg.enable_tracking:
            # .track() is what actually runs ByteTrack. persist=True keeps the
            # IDs alive from one frame to the next.
            results = self.model.track(
                source=frame, conf=cfg.confidence_threshold, iou=cfg.iou_threshold,
                max_det=cfg.max_detections, persist=True,
                tracker=cfg.tracker_config, verbose=False,
            )[0]
        else:
            results = self.model.predict(
                source=frame, conf=cfg.confidence_threshold, iou=cfg.iou_threshold,
                max_det=cfg.max_detections, verbose=False,
            )[0]

        detections: List[dict] = []
        boxes = results.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)
            ids = (boxes.id.cpu().numpy().astype(int)
                   if boxes.id is not None else np.full(len(xyxy), -1, dtype=int))
            for bbox, conf, cls, track_id in zip(xyxy, confs, classes, ids):
                detections.append({
                    "bbox": bbox,
                    "confidence": float(conf),
                    "class_id": int(cls),
                    "class_name": results.names[int(cls)],
                    "track_id": int(track_id),
                })

        self.tracker.update(detections)
        return self._draw_detections(frame, detections), detections

    # ------------------------------------------------------------------ #
    def _draw_detections(self, frame: np.ndarray, detections: List[dict]) -> np.ndarray:
        """Draw boxes, labels with track ID, and movement trails."""
        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det["bbox"])
            track_id = det["track_id"]
            color = _color_for_id(track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            id_text = f"ID {track_id} " if track_id != -1 else ""
            label = f"{id_text}{det['class_name']} {det['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = max(y1 - th - 8, 0)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + 6), color, -1)
            cv2.putText(frame, label, (x1 + 2, top + th + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            trail = self.tracker.tracking_history.get(track_id)
            if trail and len(trail) > 1:
                pts = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(frame, [pts], False, color, 2)
        return frame

    @staticmethod
    def _draw_overlay(frame: np.ndarray, metrics: PerformanceMetrics, count: int) -> None:
        text = f"FPS: {metrics.current_fps:.1f} | Objects: {count}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (5, 5), (tw + 15, th + 17), (0, 0, 0), -1)
        cv2.putText(frame, text, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _open_source(source: Union[int, str]) -> Optional[cv2.VideoCapture]:
        if isinstance(source, str):
            if not os.path.isfile(source):
                logger.error("Video file not found: %s", source)
                return None
            cap = cv2.VideoCapture(source)
        else:
            # CAP_DSHOW is more reliable for webcams on Windows
            cap = (cv2.VideoCapture(source, cv2.CAP_DSHOW)
                   if os.name == "nt" else cv2.VideoCapture(source))
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            logger.error("Failed to open video source: %s", source)
            cap.release()
            return None
        return cap

    def start_detection(self, source: Union[int, str], save_path: Optional[str] = None,
                        display: bool = True, metrics_path: Optional[str] = None) -> Optional[dict]:
        """Run detection + tracking on a webcam (int) or a video file (str)."""
        cap = self._open_source(source)
        if cap is None:
            return None

        source_type = "camera" if isinstance(source, int) else "video file"
        logger.info("Detection started on %s. Press 'q' to quit.", source_type)

        metrics = PerformanceMetrics()
        writer: Optional[cv2.VideoWriter] = None
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not source_fps or source_fps != source_fps or source_fps < 1:
            source_fps = 30.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t0 = time.perf_counter()
                annotated, detections = self.process_frame(frame)
                metrics.update(detections, time.perf_counter() - t0)
                self._draw_overlay(annotated, metrics, len(detections))

                if save_path:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            save_path, cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (w, h))
                    writer.write(annotated)

                if display:
                    cv2.imshow("Object Detection and Tracking", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        summary = metrics.summary()
        logger.info("Summary: %s", json.dumps(summary))
        if save_path:
            logger.info("Saved processed video to %s", save_path)
        if metrics_path:
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            logger.info("Saved metrics to %s", metrics_path)
        return summary


def parse_source(value: str) -> Union[int, str]:
    """'0' -> camera 0, anything else -> file path (quotes removed)."""
    value = value.strip().strip('"').strip("'")
    return int(value) if value.isdigit() else value


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-time multi-object detection and tracking")
    p.add_argument("--source", help="camera index (e.g. 0) or path to a video file")
    p.add_argument("--model", choices=[m.name.lower() for m in ModelType], default="yolov8s")
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    p.add_argument("--max-det", type=int, default=300, help="maximum detections per frame")
    p.add_argument("--no-track", action="store_true", help="detection only, no tracking")
    p.add_argument("--save", nargs="?", const="output.mp4", metavar="PATH",
                   help="save annotated video (default name: output.mp4)")
    p.add_argument("--metrics", metavar="PATH", help="save summary metrics to a JSON file")
    p.add_argument("--no-display", action="store_true", help="do not open a window")
    return p


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("object_detection.log")],
    )
    args = build_arg_parser().parse_args()

    if args.source is None:
        choice = input("Choose detection source: (1) Camera or (2) Video File: ").strip()
        if choice == "1":
            source: Union[int, str] = 0
        elif choice == "2":
            source = parse_source(input("Enter the path to the video file: "))
        else:
            print("Invalid option. Please enter 1 or 2.")
            return
    else:
        source = parse_source(args.source)

    config = DetectionConfig(
        confidence_threshold=args.conf, iou_threshold=args.iou,
        max_detections=args.max_det, enable_tracking=not args.no_track,
    )
    model_type = ModelType[args.model.upper()]
    system = ObjectDetectionSystem(model_type, config)
    system.start_detection(source, save_path=args.save,
                           display=not args.no_display, metrics_path=args.metrics)


if __name__ == "__main__":
    main()
