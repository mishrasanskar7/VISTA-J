"""
VISTA-J ByteTrack Wrapper
Ultralytics built-in ByteTrack integration for multi-object tracking
"""
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import torch
from ultralytics import YOLO


class ByteTrackWrapper:
    """
    ByteTrack tracker using Ultralytics' built-in tracker.
    Tracks detections across frames, maintains IDs.
    """
    def __init__(
        self,
        tracker_config: Optional[str] = None,
        reid_weights: Optional[str] = None,
    ):
        """
        Args:
            tracker_config: Path to tracker YAML (default: Ultralytics' bytetrack.yaml)
            reid_weights: Optional ReID weights for appearance features
        """
        # Use Ultralytics default ByteTrack config if not provided
        if tracker_config is None:
            tracker_config = "bytetrack.yaml"  # Ultralytics built-in
        
        self.tracker_config = tracker_config
        self.reid_weights = reid_weights
        self._tracker = None
        self._model = None

    def _init_tracker(self, model: YOLO):
        """Initialize tracker with model (lazy init)."""
        if self._tracker is None:
            self._model = model
            # Ultralytics creates tracker internally when calling model.track()
            # We just store config for reference
            print(f"[TRACKER] ByteTrack initialized with config: {self.tracker_config}")

    def update(self, detections: List[Dict[str, Any]], frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Update tracker with new detections.
        Args:
            detections: List of dicts from detector {xyxy, conf, cls, cls_name}
            frame: Current frame (BGR numpy array) - needed for Ultralytics track()
        Returns:
            List of tracked objects with added 'track_id'
        """
        if not detections:
            return []

        # Convert detections to Ultralytics format for tracking
        # We'll use model.track() on the frame directly for simplicity
        # since Ultralytics handles detection+tracking together
        
        # Actually, for pipeline integration, we need to track pre-computed detections
        # So we use the lower-level tracker interface
        from ultralytics.trackers import BYTETracker
        from ultralytics.trackers.byte_tracker import STrack
        
        if self._tracker is None:
            # Initialize BYTETracker with default args
            class Args:
                track_thresh = 0.5
                track_buffer = 30
                match_thresh = 0.8
                mot20 = False
            self._tracker = BYTETracker(Args())
        
        # Convert detections to STrack format
        det_boxes = []
        det_scores = []
        det_classes = []
        for det in detections:
            det_boxes.append(det["xyxy"])
            det_scores.append(det["conf"])
            det_classes.append(det["cls"])
        
        if len(det_boxes) == 0:
            return []
        
        det_boxes = np.array(det_boxes)
        det_scores = np.array(det_scores)
        det_classes = np.array(det_classes)
        
        # Update tracker
        online_targets = self._tracker.update(det_boxes, det_scores, det_classes, frame.shape[:2])
        
        # Build output
        tracked = []
        for target in online_targets:
            tlbr = target.tlbr  # [x1, y1, x2, y2]
            cx = float((tlbr[0] + tlbr[2]) / 2.0)
            cy = float((tlbr[1] + tlbr[3]) / 2.0)
            tracked.append({
                "xyxy": tlbr.astype(float),
                "bbox": tlbr.astype(float),
                "bbox_cxcy": (cx, cy),
                "conf": float(target.score),
                "confidence": float(target.score),
                "cls": int(target.class_id),
                "class_id": int(target.class_id),
                "cls_name": detections[0].get("cls_name", str(target.class_id)),
                "track_id": int(target.track_id),
                "confirmed": True,
            })
        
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
                tracked.append({
                    "xyxy": xyxy[i].astype(float),
                    "bbox": xyxy[i].astype(float),
                    "bbox_cxcy": (float((xyxy[i][0] + xyxy[i][2]) / 2.0),
                                  float((xyxy[i][1] + xyxy[i][3]) / 2.0)),
                    "conf": float(conf[i]),
                    "confidence": float(conf[i]),
                    "cls": int(cls[i]),
                    "class_id": int(cls[i]),
                    "cls_name": names[int(cls[i])],
                    "track_id": int(ids[i]),
                    "confirmed": True,
                })
        return tracked
