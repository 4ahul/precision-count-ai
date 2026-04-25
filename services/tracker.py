from __future__ import annotations
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Tuple

from schemas.models import BBox, Centroid, TrackedObject
from core import config


class CentroidTracker:
    def __init__(
        self,
        max_disappeared: int = config.MAX_DISAPPEARED,
        max_distance: float = config.MAX_CENTROID_DISTANCE,
    ):
        self.next_id: int = 0
        self.objects: Dict[int, TrackedObject] = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(
        self, detections: List[Tuple[BBox, Centroid]]
    ) -> Dict[int, TrackedObject]:
        if not detections:
            to_remove = []
            for obj in self.objects.values():
                obj.disappeared += 1
                if obj.disappeared > self.max_disappeared:
                    to_remove.append(obj.obj_id)
            for oid in to_remove:
                del self.objects[oid]
            return self.objects

        input_bboxes = [d[0] for d in detections]
        input_centroids = np.array([d[1] for d in detections], dtype=float)

        if not self.objects:
            for i in range(len(input_centroids)):
                self._register(input_centroids[i], input_bboxes[i])
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_centroids = np.array(
            [self.objects[oid].centroid for oid in obj_ids], dtype=float
        )
        D = np.linalg.norm(
            obj_centroids[:, None, :] - input_centroids[None, :, :], axis=2
        )

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows: set = set()
        used_cols: set = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            oid = obj_ids[row]
            self.objects[oid].centroid = tuple(input_centroids[col])
            self.objects[oid].bbox = input_bboxes[col]
            self.objects[oid].disappeared = 0
            self.objects[oid].age += 1
            used_rows.add(row)
            used_cols.add(col)

        unmatched_rows = set(range(len(obj_ids))) - used_rows
        to_remove = []
        for row in unmatched_rows:
            oid = obj_ids[row]
            self.objects[oid].disappeared += 1
            if self.objects[oid].disappeared > self.max_disappeared:
                to_remove.append(oid)
        for oid in to_remove:
            del self.objects[oid]

        unmatched_cols = set(range(len(input_centroids))) - used_cols
        for col in unmatched_cols:
            self._register(input_centroids[col], input_bboxes[col])

        return self.objects

    def _register(self, centroid: np.ndarray, bbox: BBox) -> None:
        self.objects[self.next_id] = TrackedObject(
            obj_id=self.next_id, centroid=tuple(centroid), bbox=bbox
        )
        self.next_id += 1


class ObjectCounter:
    def __init__(
        self,
        line_pos: int,
        direction: str = config.COUNTING_DIRECTION,
        axis: str = config.COUNTING_LINE_AXIS,
    ):
        self.line_pos = line_pos
        self.direction = direction
        self.axis = axis
        self.count = 0
        self.counted_ids: set = set()
        self._prev: Dict[int, float] = {}

    def update(self, objects: Dict[int, TrackedObject]) -> int:
        for oid, obj in objects.items():
            if oid in self.counted_ids:
                continue
            val = obj.centroid[0] if self.axis == "x" else obj.centroid[1]
            if oid in self._prev:
                prev = self._prev[oid]
                crossed = False
                if self.direction in ("left_to_right", "top_to_bottom"):
                    crossed = prev < self.line_pos <= val
                elif self.direction in ("right_to_left", "bottom_to_top"):
                    crossed = prev > self.line_pos >= val
                else:
                    crossed = (prev < self.line_pos <= val) or (
                        prev > self.line_pos >= val
                    )

                if crossed:
                    self.count += 1
                    self.counted_ids.add(oid)
            self._prev[oid] = val
        return self.count
