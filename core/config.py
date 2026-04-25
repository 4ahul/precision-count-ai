# =============================================================================
# core/config.py — Vision-Based Measurement & Counting System
# Centralised configuration for all tunable parameters.
# =============================================================================

# ── Detection ────────────────────────────────────────────────────────────────
DETECTION_METHOD = "opencv"
YOLO_MODEL = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.85
CLASSES_OF_INTEREST = []

# OpenCV detector settings
BG_HISTORY = 200
BG_VAR_THRESHOLD = 40
BG_DETECT_SHADOWS = True
MIN_CONTOUR_AREA = 800
MAX_CONTOUR_AREA = 80_000
MORPH_KERNEL_SIZE = (3, 3)

# Tracking settings
MAX_CENTROID_DISTANCE = 90
MAX_DISAPPEARED = 25

# Counting line settings
COUNTING_LINE_POSITION = 0.50
COUNTING_LINE_AXIS = "x"
COUNTING_DIRECTION = "left_to_right"

# Calibration settings
REFERENCE_REAL_WIDTH_MM = 30.0
REFERENCE_PIXEL_WIDTH = None

# Output & Colors
SAVE_OUTPUT_VIDEO = True
OUTPUT_VIDEO_PATH = "output/output_annotated.avi"
OUTPUT_CSV_PATH = "output/measurements.csv"

COLOR_BBOX = (0, 200, 0)
COLOR_CENTROID = (0, 200, 200)
COLOR_COUNT_LINE = (0, 80, 255)
COLOR_COUNTED = (0, 255, 128)
COLOR_TEXT = (255, 255, 255)
COLOR_REF_BOX = (255, 180, 0)
COLOR_DIM_OVERLAY = (200, 200, 255)
