"""
VISTA-J YOLOv8 Detector Wrapper
Ultralytics YOLOv8m + optional SAHI slicing
"""

from typing import List, Dict, Any, Optional
import torch
import numpy as np
from ultralytics import YOLO


class VISTAJDetector:
    """
    Standard YOLOv8 detector (used in infer_video.py)
    """

    def __init__(
        self,
        weights: str,
        device: str = "cuda:0",
        conf_thres: float = 0.25,
        iou_thres: float = 0.5,
        imgsz: int = 640,
        classes: Optional[List[int]] = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.imgsz = imgsz
        self.classes = classes

        # Load model
        self.model = YOLO(weights)
        self.model.to(self.device)
        self.model.fuse()  # fuse Conv+BN for speed
        print(f"[DETECTOR] Loaded {weights} on {self.device}")

    def predict(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run detection on single frame (BGR numpy array).
        Returns list of dicts: {xyxy, conf, cls, cls_name}
        """
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_thres,
            iou=self.iou_thres,
            classes=self.classes,
            device=self.device,
            verbose=False,
            stream=False,
        )[0]

        detections = []
        if results.boxes is not None:
            xyxy = results.boxes.xyxy.cpu().numpy()  # (N, 4)
            conf = results.boxes.conf.cpu().numpy()  # (N,)
            cls = results.boxes.cls.cpu().numpy().astype(int)  # (N,)
            names = self.model.names

            for i in range(len(xyxy)):
                detections.append(
                    {
                        "xyxy": xyxy[i].astype(float),
                        "conf": float(conf[i]),
                        "cls": int(cls[i]),
                        "cls_name": names[int(cls[i])],
                    }
                )
        return detections

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Alias for predict() to match core.py interface."""
        return self.predict(frame)

    def __call__(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        return self.predict(frame)


class SAHIInferencer:
    """
    SAHI sliced inference for large frames (4K drone video).
    Wraps YOLOv8 + SAHI AutoDetectionModel.
    """

    def __init__(
        self,
        weights: str,
        device: str = "cuda:0",
        slice_height: int = 640,
        slice_width: int = 640,
        overlap_height_ratio: float = 0.2,
        overlap_width_ratio: float = 0.2,
        iou_threshold: float = 0.5,
        conf_threshold: float = 0.25,
        postprocess_type: str = "NMS",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.slice_height = slice_height
        self.slice_width = slice_width
        self.overlap_height_ratio = overlap_height_ratio
        self.overlap_width_ratio = overlap_width_ratio
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.postprocess_type = postprocess_type

        # Import SAHI lazily (optional dependency)
        try:
            from sahi import AutoDetectionModel
            from sahi.predict import get_sliced_prediction

            self._AutoDetectionModel = AutoDetectionModel
            self._get_sliced_prediction = get_sliced_prediction
        except ImportError:
            raise RuntimeError("SAHI not installed. Run: pip install sahi")

        # Load detection model
        self.detection_model = self._AutoDetectionModel.from_pretrained(
            model_type="yolov8",
            model_path=weights,
            confidence_threshold=conf_threshold,
            device=self.device,
            category_mapping=None,
            load_at_init=True,
        )
        print(
            f"[SAHI] Loaded {weights} on {self.device} (slice={slice_height}x{slice_width})"
        )

    def predict(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run SAHI sliced prediction on single frame (BGR numpy array).
        Returns same format as VISTAJDetector.
        """
        # SAHI expects RGB
        frame_rgb = frame[:, :, ::-1]

        result = self._get_sliced_prediction(
            frame_rgb,
            self.detection_model,
            slice_height=self.slice_height,
            slice_width=self.slice_width,
            overlap_height_ratio=self.overlap_height_ratio,
            overlap_width_ratio=self.overlap_width_ratio,
            postprocess_type=self.postprocess_type,
            postprocess_match_metric="IOU",
            postprocess_match_threshold=self.iou_threshold,
            verbose=0,
        )

        detections = []
        for obj_pred in result.object_prediction_list:
            bbox = obj_pred.bbox.to_xyxy()  # [x1, y1, x2, y2]
            conf = obj_pred.score.value
            cls_id = obj_pred.category.id
            cls_name = obj_pred.category.name

            detections.append(
                {
                    "xyxy": np.array(bbox, dtype=float),
                    "conf": float(conf),
                    "cls": int(cls_id),
                    "cls_name": cls_name,
                }
            )
        return detections

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Alias for predict() to match core.py interface."""
        return self.predict(frame)

    def __call__(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        return self.predict(frame)
 model.py contents