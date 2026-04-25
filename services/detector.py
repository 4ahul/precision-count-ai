from __future__ import annotations
import cv2
import numpy as np
from typing import List
from abc import ABC, abstractmethod

from schemas.models import Centroid, Detection
from core import config


def _bbox_centroid(x: int, y: int, w: int, h: int) -> Centroid:
    return (x + w / 2.0, y + h / 2.0)


def _nms(detections: List[Detection], iou_threshold: float = 0.45) -> List[Detection]:
    if len(detections) <= 1:
        return detections
    scores = np.ones(len(detections))
    indices = cv2.dnn.NMSBoxes(
        bboxes=[list(d[0]) for d in detections],
        scores=list(scores),
        score_threshold=0.01,
        nms_threshold=iou_threshold,
    )
    if indices is None or len(indices) == 0:
        return detections
    return [detections[i] for i in indices.flatten()]


class IDetector(ABC):
    """Abstract Interface for all Object Detectors."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> List[Detection]:
        pass


class YOLOv8Detector(IDetector):
    def __init__(
        self,
        model_path: str = config.YOLO_MODEL,
        confidence: float = config.CONFIDENCE_THRESHOLD,
        iou: float = config.IOU_THRESHOLD,
        classes: list = config.CLASSES_OF_INTEREST,
        device: str = "",
    ):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError("ultralytics is not installed.")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou = iou
        self.classes = classes if classes else None
        self.device = device

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                x, y, w, h = x1, y1, x2 - x1, y2 - y1
                cx, cy = _bbox_centroid(x, y, w, h)
                detections.append(((x, y, w, h), (cx, cy)))
        return detections


class OpenCVDetector(IDetector):
    def __init__(
        self,
        history: int = config.BG_HISTORY,
        var_threshold: int = config.BG_VAR_THRESHOLD,
        detect_shadows: bool = config.BG_DETECT_SHADOWS,
        min_area: int = config.MIN_CONTOUR_AREA,
        max_area: int = config.MAX_CONTOUR_AREA,
        morph_kernel: tuple = config.MORPH_KERNEL_SIZE,
        iou_threshold: float = config.IOU_THRESHOLD,
        warmup_frames: int = 30,
    ):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=detect_shadows
        )
        self.min_area = min_area
        self.max_area = max_area
        self.iou_threshold = iou_threshold
        self.warmup_frames = warmup_frames
        self._frame_count = 0
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel)
        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def warmup(self, frame: np.ndarray) -> None:
        self.bg_subtractor.apply(frame)
        self._frame_count += 1

    def detect(self, frame: np.ndarray) -> List[Detection]:
        self._frame_count += 1
        fg_mask = self.bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._kernel_open)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._kernel_close)
        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections: List[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = _bbox_centroid(x, y, w, h)
            detections.append(((x, y, w, h), (cx, cy)))

        if len(detections) > 1:
            detections = _nms(detections, self.iou_threshold)
        return detections


def create_detector(
    method: str = config.DETECTION_METHOD,
) -> IDetector:
    if method == "yolo":
        return YOLOv8Detector()
    elif method == "opencv":
        return OpenCVDetector()
    else:
        raise ValueError(f"Unknown detection method: {method}")
