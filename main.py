#!/usr/bin/env python3
"""
PrecisionCount-AI: High-Precision Measurement & Counting System

The system provides a robust, camera-based solution for tracking and 
measuring mechanical parts on industrial conveyor lines.
"""
import argparse
import logging
from core import config
from services.pipeline import VideoPipelineService

# Rebranded Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("PrecisionCountAI")

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PrecisionCount-AI: Professional Part Counting & Measurement"
    )
    p.add_argument("--input", required=True, help="Path to input video")
    p.add_argument("--detector", default=config.DETECTION_METHOD, choices=["opencv", "yolo"])
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--ref-mm", type=float, default=config.REFERENCE_REAL_WIDTH_MM)
    p.add_argument("--ref-px", type=int, default=config.REFERENCE_PIXEL_WIDTH)
    p.add_argument("--line", type=float, default=config.COUNTING_LINE_POSITION)
    p.add_argument("--warmup", type=int, default=30)
    return p.parse_args()

if __name__ == "__main__":
    args = _parse_args()
    logger.info("Initializing PrecisionCount-AI Engine...")
    service = VideoPipelineService(args)
    service.run()