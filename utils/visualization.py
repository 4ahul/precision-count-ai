import cv2
import numpy as np
from schemas.models import ObjectMeasurement
from core import config


def draw_counting_line(frame: np.ndarray, line_x: int) -> None:
    h, w = frame.shape[:2]
    cv2.line(frame, (line_x, 0), (line_x, h), config.COLOR_COUNT_LINE, 2)
    cv2.putText(
        frame,
        "COUNT LINE",
        (line_x + 6, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        config.COLOR_COUNT_LINE,
        1,
    )


def draw_bbox(
    frame: np.ndarray,
    obj_id: int,
    bbox: tuple,
    centroid: tuple,
    counted: bool,
    meas: ObjectMeasurement | None = None,
) -> None:
    x, y, w, h = bbox
    cx, cy = int(centroid[0]), int(centroid[1])
    color = config.COLOR_COUNTED if counted else config.COLOR_BBOX
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.circle(frame, (cx, cy), 4, config.COLOR_CENTROID, -1)
    cv2.putText(
        frame, f"ID {obj_id}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1
    )
    if meas is not None:
        dim_text = f"W:{meas.width_mm:.1f} H:{meas.height_mm:.1f}mm"
        cav_count = len(meas.cavity_areas_mm2)
        if cav_count:
            dim_text += f" ({cav_count} hole)"
        cv2.putText(
            frame,
            dim_text,
            (x, y + h + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            config.COLOR_DIM_OVERLAY,
            1,
        )


def draw_hud(
    frame: np.ndarray, count: int, fps: float, frame_idx: int, cal_scale: float
) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (340, 80), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(
        frame,
        f"COUNT : {count}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        config.COLOR_COUNTED,
        2,
    )
    cv2.putText(
        frame,
        f"FRAME : {frame_idx:5d}   FPS: {fps:4.1f}",
        (10, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        config.COLOR_TEXT,
        1,
    )
    cv2.putText(
        frame,
        f"SCALE : {cal_scale:.3f} px/mm",
        (10, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        config.COLOR_REF_BOX,
        1,
    )
