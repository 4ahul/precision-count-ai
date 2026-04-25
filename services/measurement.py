from __future__ import annotations
import cv2
import numpy as np
import logging
from typing import List, Optional, Tuple

from schemas.models import ObjectMeasurement
from core import config

logger = logging.getLogger("VisionSystem")


class Calibration:
    def __init__(self, pixels_per_mm: float):
        if pixels_per_mm <= 0:
            raise ValueError("pixels_per_mm must be > 0")
        self.pixels_per_mm = pixels_per_mm

    @classmethod
    def from_reference_width(
        cls, real_width_mm: float, pixel_width: float
    ) -> Calibration:
        return cls(pixel_width / real_width_mm)

    @classmethod
    def auto_detect_from_frame(
        cls, frame: np.ndarray, real_width_mm: float, debug: bool = False
    ) -> Calibration:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, (0, 140, 140), (20, 255, 255))
        mask2 = cv2.inRange(hsv, (160, 140, 140), (180, 255, 255))
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        best = None
        for cnt in contours:
            if cv2.contourArea(cnt) < 500:
                continue
            x, y, cw, ch = cv2.boundingRect(cnt)
            aspect = cw / max(ch, 1)
            if 0.5 < aspect < 2.0:
                best = cnt
                break

        if best is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, thresh = cv2.threshold(
                blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
            )
            cnts, _ = cv2.findContours(
                thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cnts = [c for c in cnts if 500 < cv2.contourArea(c) < 0.3 * h * w]
            cnts = sorted(
                cnts,
                key=lambda c: abs(
                    cv2.boundingRect(c)[2] / max(cv2.boundingRect(c)[3], 1) - 1.0
                ),
            )
            best = cnts[0] if cnts else None

        if best is None:
            raise CalibrationError("Could not auto-detect calibration object.")

        x, y, cw, ch = cv2.boundingRect(best)
        pixel_width = float(cw)

        if debug:
            dbg = frame.copy()
            cv2.rectangle(dbg, (x, y), (x + cw, y + ch), config.COLOR_REF_BOX, 3)
            logger.info(
                f"Calibration Reference detected: {cw}×{ch}px  → scale = {pixel_width / real_width_mm:.3f} px/mm"
            )
        return cls.from_reference_width(real_width_mm, pixel_width)

    def px_to_mm(self, pixels: float) -> float:
        return pixels / self.pixels_per_mm

    def px2_to_mm2(self, pixels2: float) -> float:
        return pixels2 / (self.pixels_per_mm**2)


class DimensionEstimator:
    def __init__(self, calibration: Calibration, min_cavity_area_px: int = 150):
        self.cal = calibration
        self.min_cavity_area = min_cavity_area_px

    def measure(
        self,
        obj_id: int,
        bbox: Tuple[int, int, int, int],
        roi_mask: Optional[np.ndarray] = None,
    ) -> ObjectMeasurement:
        x, y, w, h = bbox
        width_mm = self.cal.px_to_mm(w)
        height_mm = self.cal.px_to_mm(h)

        cavity_px: List[float] = []
        cavity_mm2: List[float] = []
        if roi_mask is not None:
            cavity_px, cavity_mm2 = self._detect_cavities(roi_mask)

        return ObjectMeasurement(
            obj_id=obj_id,
            width_px=float(w),
            height_px=float(h),
            width_mm=round(width_mm, 2),
            height_mm=round(height_mm, 2),
            cavity_areas_px=cavity_px,
            cavity_areas_mm2=[round(a, 2) for a in cavity_mm2],
        )

    def _detect_cavities(self, mask: np.ndarray) -> Tuple[List[float], List[float]]:
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8) * 255
        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None or len(contours) == 0:
            return [], []

        hierarchy = hierarchy[0]
        cavity_px: List[float] = []
        cavity_mm2: List[float] = []

        for i, cnt in enumerate(contours):
            parent = hierarchy[i][3]
            if parent >= 0:
                area = cv2.contourArea(cnt)
                if area >= self.min_cavity_area:
                    cavity_px.append(area)
                    cavity_mm2.append(self.cal.px2_to_mm2(area))

        return cavity_px, cavity_mm2

    def extract_roi_mask(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        x, y, w, h = bbox
        fh, fw = frame.shape[:2]
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, fw), min(y + h, fh)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((h, w), dtype=np.uint8)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return mask
