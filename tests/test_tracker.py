import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.tracker import CentroidTracker, ObjectCounter
from schemas.models import TrackedObject

def test_centroid_tracker_registration():
    tracker = CentroidTracker(max_disappeared=5, max_distance=50)
    
    # Frame 1: One new detection
    bbox = (10, 10, 20, 20)
    centroid = (20.0, 20.0)
    objects = tracker.update([(bbox, centroid)])
    
    assert len(objects) == 1
    assert 0 in objects
    assert objects[0].centroid == centroid

def test_centroid_tracker_movement():
    tracker = CentroidTracker(max_disappeared=5, max_distance=50)
    
    # Frame 1
    tracker.update([((10, 10, 20, 20), (20.0, 20.0))])
    
    # Frame 2: Object moves slightly
    new_centroid = (25.0, 25.0)
    objects = tracker.update([((15, 15, 20, 20), new_centroid)])
    
    assert len(objects) == 1
    assert 0 in objects
    assert objects[0].centroid == new_centroid

def test_centroid_tracker_disappearance():
    tracker = CentroidTracker(max_disappeared=2, max_distance=50)
    
    # Frame 1
    tracker.update([((10, 10, 20, 20), (20.0, 20.0))])
    
    # Frame 2 & 3: No detections
    tracker.update([])
    tracker.update([])
    assert len(tracker.objects) == 1
    
    # Frame 4: Max disappeared exceeded
    tracker.update([])
    assert len(tracker.objects) == 0

def test_object_counter_left_to_right():
    counter = ObjectCounter(line_pos=50, direction="left_to_right", axis="x")
    
    # Mocking TrackedObjects moving across x=50
    obj = TrackedObject(obj_id=0, centroid=(40.0, 100.0), bbox=(0,0,0,0))
    objects = {0: obj}
    
    # Pre-line
    count = counter.update(objects)
    assert count == 0
    
    # Post-line
    obj.centroid = (60.0, 100.0)
    count = counter.update(objects)
    assert count == 1
    assert 0 in counter.counted_ids
    
    # Ensure it isn't counted again
    obj.centroid = (70.0, 100.0)
    count = counter.update(objects)
    assert count == 1
