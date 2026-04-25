import csv
import logging
from typing import List
from schemas.models import ObjectMeasurement
from core import config

logger = logging.getLogger("VisionSystem")


class MeasurementRepository:
    def __init__(self, file_path: str = config.OUTPUT_CSV_PATH):
        self.file_path = file_path
        self._records: List[tuple] = []
        self._saved_ids = set()

    def save_measurement(self, meas: ObjectMeasurement, frame_idx: int):
        if meas.obj_id in self._saved_ids:
            return

        self._saved_ids.add(meas.obj_id)
        self._records.append(
            (
                meas.obj_id,
                round(meas.width_mm, 2),
                round(meas.height_mm, 2),
                len(meas.cavity_areas_mm2),
                round(meas.cavity_areas_mm2[0], 2) if meas.cavity_areas_mm2 else 0,
                frame_idx,
            )
        )

    def get_all_records(self) -> List[tuple]:
        return self._records

    def flush(self):
        with open(self.file_path, "w", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "object_id",
                    "width_mm",
                    "height_mm",
                    "num_cavities",
                    "largest_cavity_mm2",
                    "frame_counted",
                ]
            )
            writer.writerows(self._records)
        logger.info(f"Measurements saved → {self.file_path}")
