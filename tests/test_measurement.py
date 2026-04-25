import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.measurement import Calibration, DimensionEstimator
from core.exceptions import CalibrationError

def test_calibration_px_to_mm():
    # 30mm object is 150px wide -> 5 px/mm
    cal = Calibration.from_reference_width(real_width_mm=30.0, pixel_width=150.0)
    
    assert cal.pixels_per_mm == 5.0
    assert cal.px_to_mm(50.0) == 10.0
    assert cal.px2_to_mm2(100.0) == 4.0

def test_calibration_invalid_scale():
    with pytest.raises(ValueError):
        Calibration(pixels_per_mm=-1.0)
        
def test_dimension_estimator_measure():
    cal = Calibration(pixels_per_mm=10.0)
    estimator = DimensionEstimator(calibration=cal)
    
    bbox = (0, 0, 100, 200) # 100px width, 200px height
    meas = estimator.measure(obj_id=1, bbox=bbox, roi_mask=None)
    
    assert meas.width_mm == 10.0
    assert meas.height_mm == 20.0
    assert len(meas.cavity_areas_mm2) == 0
