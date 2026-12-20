"""
VISTA-J ByteTrack Wrapper
Ultralytics built-in ByteTrack integration for multi-object tracking

Matches core.py interface:
    tracker = ByteTrackWrapper(track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=30)
    tracks = tracker.update(detections, frame)
    # tracks: list of dicts with track_id, bbox, bbox_cxcy, class_id, confidence, confirmed
"""

from typing import List, Dict, Any, Optional
import numpy as np
from ultralytics import YOLO


class _SimpleBoxes:
    """Lightweight detection container matching Ultralytics BYTETracker.update() input."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
        cy = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
        w = xyxy[:, 2] - xyxy[:, 0]
        h = xyxy[:, 3] - xyxy[:, 1]
        self.xywh = np.stack([cx, cy, w, h], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx):
        return _SimpleBoxes(self.xyxy[idx], self.conf[idx], self.cls[idx])


class ByteTrackWrapper:
    """
    ByteTrack tracker using Ultralytics' built-in BYTETracker.
    Tracks detections across frames, maintains IDs.

    Interface matches core.py expectations:
        tracker = ByteTrackWrapper(track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=30)
        tracks = tracker.update(detections, frame)
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        frame_rate: int = 30,
        tracker_config: Optional[str] = None,
        reid_weights: Optional[str] = None,
    ):
        """
        Args:
            track_thresh: Detection confidence threshold for tracking
            track_buffer: Number of frames to keep lost tracks
            match_thresh: IoU threshold for matching
            frame_rate: Video FPS (for buffer calculation)
            tracker_config: Path to tracker YAML (default: Ultralytics' bytetrack.yaml)
            reid_weights: Optional ReID weights for appearance features
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.frame_rate = frame_rate

        if tracker_config is None:
            tracker_config = "bytetrack.yaml"  # Ultralytics built-in

        self.tracker_config = tracker_config
        self.reid_weights = reid_weights
        self._tracker = None
        self._model = None

    def _init_tracker(self, model: Optional[YOLO] = None):
        """Initialize BYTETracker with configured parameters."""
        if self._tracker is None:
            self._model = model
            from ultralytics.trackers import BYTETracker

            class Args:
                track_high_thresh = self.track_thresh
                track_low_thresh = 0.1
                new_track_thresh = self.track_thresh
                track_buffer = self.track_buffer
                match_thresh = self.match_thresh
                fuse_score = True

            self._tracker = BYTETracker(Args(), frame_rate=self.frame_rate)
            print(
                f"[TRACKER] ByteTrack initialized: thresh={self.track_thresh}, "
                f"buffer={self.track_buffer}, match_thresh={self.match_thresh}"
            )

    def update(
        self, detections: List[Dict[str, Any]], frame: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Update tracker with new detections.

        Args:
            detections: List of dicts from detector {xyxy, conf, cls, cls_name}
            frame: Current frame (BGR numpy array) - needed for shape

        Returns:
            List of tracked objects with:
            - track_id, bbox (xyxy), bbox_cxcy, conf, confidence, cls, class_id, cls_name, confirmed
        """
        if not detections:
            return []

        # Initialize tracker if needed
        if self._tracker is None:
            self._init_tracker()

        det_boxes = []
        det_scores = []
        det_classes = []
        det_names = []

        for det in detections:
            det_boxes.append(det["xyxy"])
            det_scores.append(det["conf"])
            det_classes.append(det["cls"])
            det_names.append(det.get("cls_name", str(det["cls"])))

        if len(det_boxes) == 0:
            return []

        det_boxes = np.array(det_boxes, dtype=np.float32)
        det_scores = np.array(det_scores, dtype=np.float32)
        det_classes = np.array(det_classes, dtype=np.float32)

        results = _SimpleBoxes(det_boxes, det_scores, det_classes)

        # Ultralytics BYTETracker.update expects (results, img)
        online_targets = self._tracker.update(results, frame)

        # Build output with correct per-track class names
        tracked = []
        for target in online_targets:
            # Handle numpy array row: [x1, y1, x2, y2, track_id, score, cls, idx]
            if isinstance(target, (np.ndarray, list, tuple)):
                tlbr = np.array(target[:4], dtype=float)
                track_id = int(target[4])
                score = float(target[5])
                cls_id = int(target[6])
            else:
                tlbr = np.array(target.tlbr, dtype=float)
                track_id = int(target.track_id)
                score = float(target.score)
                cls_id = int(target.class_id)

            cx = float((tlbr[0] + tlbr[2]) / 2.0)
            cy = float((tlbr[1] + tlbr[3]) / 2.0)

            cls_name = "unknown"
            for i, det_cls in enumerate(det_classes):
                if int(det_cls) == cls_id:
                    cls_name = det_names[i]
                    break

            tracked.append(
                {
                    "xyxy": tlbr,
                    "bbox": tlbr,
                    "bbox_cxcy": (cx, cy),
                    "conf": score,
                    "confidence": score,
                    "cls": cls_id,
                    "class_id": cls_id,
                    "cls_name": cls_name,
                    "track_id": track_id,
                    "confirmed": True,
                }
            )

        return tracked

    def reset(self):
        """Reset tracker state (new video)."""
        self._tracker = None
        print("[TRACKER] Reset")


# Alternative: Simple wrapper using Ultralytics model.track()
class UltralyticsByteTrack:
    """
    Simpler approach: use model.track() directly (detection + tracking in one call).
    Used when you want end-to-end Ultralytics pipeline.
    """

    def __init__(self, model: YOLO, tracker: str = "bytetrack.yaml"):
        self.model = model
        self.tracker = tracker

    def track(self, frame: np.ndarray, **kwargs) -> List[Dict[str, Any]]:
        """Run detection + tracking on frame."""
        results = self.model.track(
            source=frame,
            tracker=self.tracker,
            persist=True,  # maintain tracks across frames
            verbose=False,
            **kwargs,
        )[0]

        tracked = []
        if results.boxes is not None and results.boxes.id is not None:
            xyxy = results.boxes.xyxy.cpu().numpy()
            conf = results.boxes.conf.cpu().numpy()
            cls = results.boxes.cls.cpu().numpy().astype(int)
            ids = results.boxes.id.cpu().numpy().astype(int)
            names = self.model.names

            for i in range(len(xyxy)):
                tracked.append(
                    {
                        "xyxy": xyxy[i].astype(float),
                        "bbox": xyxy[i].astype(float),
                        "bbox_cxcy": (
                            float((xyxy[i][0] + xyxy[i][2]) / 2.0),
                            float((xyxy[i][1] + xyxy[i][3]) / 2.0),
                        ),
                        "conf": float(conf[i]),
                        "confidence": float(conf[i]),
                        "cls": int(cls[i]),
                        "class_id": int(cls[i]),
                        "cls_name": names[int(cls[i])],
                        "track_id": int(ids[i]),
                        "confirmed": True,
                    }
                )
        return tracked
