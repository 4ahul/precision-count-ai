from typing import List, Tuple
from pydantic import BaseModel, Field

BBox = Tuple[int, int, int, int]
Centroid = Tuple[float, float]
Detection = Tuple[BBox, Centroid]

class TrackedObject(BaseModel):
    obj_id: int
    centroid: Centroid
    bbox: BBox
    age: int = 0
    disappeared: int = 0

class ObjectMeasurement(BaseModel):
    obj_id: int
    width_px: float
    height_px: float
    width_mm: float
    height_mm: float
    cavity_areas_px: List[float] = Field(default_factory=list)
    cavity_areas_mm2: List[float] = Field(default_factory=list)
