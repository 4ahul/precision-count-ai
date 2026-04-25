# =============================================================================
# generate_test_video.py — Synthetic Conveyor Belt Test Video Generator
#
# Creates a realistic-looking conveyor belt video with:
#   • Nuts  (grey filled annuli — circles with a central bore)
#   • Bolts (dark hexagonal-ish rectangles)
#   • A calibration reference square (orange, top-left corner, stationary)
#   • Subtle conveyor belt texture + motion blur
#   • Objects travel left → right, spaced randomly
#
# Output
# ------
#   test_conveyor.avi   — input video for the pipeline
#   ground_truth.csv    — total object count ground truth
# =============================================================================

import cv2
import numpy as np
import csv
import random
from dataclasses import dataclass
from typing import List, Tuple

# ── Parameters ────────────────────────────────────────────────────────────────

WIDTH = 1280
HEIGHT = 720
FPS = 30
DURATION_SEC = 20  # total video length
N_OBJECTS = 15  # total objects to pass through

BELT_Y1 = 200  # conveyor belt top edge (pixels)
BELT_Y2 = 520  # conveyor belt bottom edge (pixels)
BELT_SPEED = 7  # pixels per frame

REF_SQUARE_PX = 75  # reference square side length in pixels
# (represents REFERENCE_REAL_WIDTH_MM mm)
REF_X = 30  # position of reference square
REF_Y = BELT_Y1 + 20

OUTPUT_PATH = "data/test_conveyor.avi"
GT_CSV_PATH = "data/ground_truth.csv"

random.seed(42)
np.random.seed(42)


# ── Object definitions ────────────────────────────────────────────────────────


@dataclass
class ConveyorObject:
    kind: str  # "nut" | "bolt"
    x: float  # current x position (centre)
    y: float  # y position (centre)
    size: int  # radius (nut) or half-width (bolt)
    color: Tuple[int, int, int]
    speed: float
    counted: bool = False
    frame_spawned: int = 0

    @property
    def cx(self):
        return int(self.x)

    @property
    def cy(self):
        return int(self.y)


def _make_nut(y: int, start_x: int, frame: int) -> ConveyorObject:
    size = random.randint(28, 50)
    shade = random.randint(130, 200)
    color = (shade, shade, shade + 10)
    speed = BELT_SPEED + random.uniform(-1.5, 1.5)
    return ConveyorObject("nut", start_x, y, size, color, speed, frame_spawned=frame)


def _make_bolt(y: int, start_x: int, frame: int) -> ConveyorObject:
    size = random.randint(22, 40)
    shade = random.randint(60, 100)
    color = (shade, shade + 5, shade + 10)
    speed = BELT_SPEED + random.uniform(-1.5, 1.5)
    return ConveyorObject("bolt", start_x, y, size, color, speed, frame_spawned=frame)


# ── Drawing functions ─────────────────────────────────────────────────────────


def draw_belt(canvas: np.ndarray, frame_idx: int) -> None:
    """Draw a moving conveyor belt with horizontal line texture."""
    # Belt surface
    cv2.rectangle(canvas, (0, BELT_Y1), (WIDTH, BELT_Y2), (45, 40, 35), -1)

    # Moving texture lines
    stripe_spacing = 60
    offset = (frame_idx * BELT_SPEED) % stripe_spacing
    for x in range(-stripe_spacing, WIDTH + stripe_spacing, stripe_spacing):
        xs = x + offset
        cv2.line(canvas, (xs, BELT_Y1), (xs, BELT_Y2), (55, 50, 45), 2)

    # Belt edges (raised edges)
    cv2.rectangle(canvas, (0, BELT_Y1 - 12), (WIDTH, BELT_Y1), (30, 28, 25), -1)
    cv2.rectangle(canvas, (0, BELT_Y2), (WIDTH, BELT_Y2 + 12), (30, 28, 25), -1)


def draw_nut(canvas: np.ndarray, obj: ConveyorObject) -> None:
    """Draw a nut as a filled circle with a central bore (cavity)."""
    cx, cy, r = obj.cx, obj.cy, obj.size

    # Shadow
    cv2.circle(canvas, (cx + 4, cy + 4), r, (25, 22, 20), -1)

    # Outer body
    cv2.circle(canvas, (cx, cy), r, obj.color, -1)

    # Highlight arc (top-left)
    highlight = tuple(min(255, c + 40) for c in obj.color)
    cv2.ellipse(
        canvas,
        (cx - r // 6, cy - r // 6),
        (r // 2, r // 2),
        130,
        200,
        340,
        highlight,
        3,
    )

    # Bore (central hole)
    bore_r = max(int(r * 0.38), 8)
    cv2.circle(canvas, (cx, cy), bore_r, (20, 18, 15), -1)
    # Bore inner highlight
    cv2.circle(canvas, (cx - 2, cy - 2), max(bore_r - 4, 3), (35, 32, 28), 1)

    # Outline
    cv2.circle(canvas, (cx, cy), r, (20, 18, 15), 2)


def draw_bolt(canvas: np.ndarray, obj: ConveyorObject) -> None:
    """Draw a bolt as a bevelled rectangle (hex-head profile)."""
    cx, cy = obj.cx, obj.cy
    hw = obj.size  # half-width
    hh = int(obj.size * 1.8)  # half-height (bolts are taller)

    # Shadow
    shadow_pts = np.array(
        [
            [cx - hw + 5, cy - hh + 5],
            [cx + hw + 5, cy - hh + 5],
            [cx + hw + 5, cy + hh + 5],
            [cx - hw + 5, cy + hh + 5],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [shadow_pts], (22, 20, 18))

    # Body
    bevel = 6
    pts = np.array(
        [
            [cx - hw + bevel, cy - hh],
            [cx + hw - bevel, cy - hh],
            [cx + hw, cy - hh + bevel],
            [cx + hw, cy + hh - bevel],
            [cx + hw - bevel, cy + hh],
            [cx - hw + bevel, cy + hh],
            [cx - hw, cy + hh - bevel],
            [cx - hw, cy - hh + bevel],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], obj.color)

    # Highlight edge
    highlight = tuple(min(255, c + 35) for c in obj.color)
    top_pts = pts[:3]
    cv2.polylines(canvas, [top_pts], False, highlight, 2)

    # Thread lines (horizontal lines on shaft)
    thread_col = tuple(max(0, c - 25) for c in obj.color)
    for dy in range(-hh + 14, hh - 10, 9):
        cv2.line(canvas, (cx - hw + 2, cy + dy), (cx + hw - 2, cy + dy), thread_col, 1)

    # Outline
    cv2.polylines(canvas, [pts], True, (18, 16, 14), 2)


def draw_reference_square(canvas: np.ndarray) -> None:
    """Draw the calibration reference square (stationary, orange)."""
    x, y, s = REF_X, REF_Y, REF_SQUARE_PX
    cv2.rectangle(canvas, (x, y), (x + s, y + s), (10, 120, 255), -1)
    cv2.rectangle(canvas, (x, y), (x + s, y + s), (0, 90, 200), 3)
    cv2.putText(
        canvas,
        f"{s}px=30mm",
        (x, y - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 200, 100),
        1,
    )


def draw_hud(canvas: np.ndarray, frame_idx: int, count: int) -> None:
    """Draw a minimal HUD overlay."""
    cv2.putText(
        canvas,
        "Synthetic Conveyor — Test Input",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (220, 220, 220),
        2,
    )
    cv2.putText(
        canvas,
        f"Frame: {frame_idx:4d}  |  Objects spawned: {count}",
        (10, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
    )


# ── Main generator ────────────────────────────────────────────────────────────


def generate(output_path: str = OUTPUT_PATH, gt_path: str = GT_CSV_PATH) -> None:
    total_frames = DURATION_SEC * FPS

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(output_path, fourcc, FPS, (WIDTH, HEIGHT))

    active_objects: List[ConveyorObject] = []
    total_spawned = 0

    # Spawn schedule: spread N_OBJECTS evenly over first 80 % of the video,
    # with some jitter so they don't arrive simultaneously.
    spawn_frames = sorted(random.sample(range(30, int(total_frames * 0.80)), N_OBJECTS))

    for f in range(total_frames):
        # ── Background ────────────────────────────────────────────────────
        canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        canvas[:] = (30, 28, 26)  # dark surround

        draw_belt(canvas, f)

        # ── Spawn new objects ─────────────────────────────────────────────
        if spawn_frames and f == spawn_frames[0]:
            spawn_frames.pop(0)
            kind = random.choice(["nut", "bolt"])
            y = random.randint(BELT_Y1 + 60, BELT_Y2 - 60)
            obj = _make_nut(y, -80, f) if kind == "nut" else _make_bolt(y, -80, f)
            active_objects.append(obj)
            total_spawned += 1

        # ── Move & draw objects ───────────────────────────────────────────
        survivors = []
        for obj in active_objects:
            obj.x += obj.speed
            if obj.x < WIDTH + 120:
                survivors.append(obj)
                if obj.kind == "nut":
                    draw_nut(canvas, obj)
                else:
                    draw_bolt(canvas, obj)
        active_objects = survivors

        # ── Reference square ──────────────────────────────────────────────
        draw_reference_square(canvas)

        # ── HUD ───────────────────────────────────────────────────────────
        draw_hud(canvas, f, total_spawned)

        writer.write(canvas)

    writer.release()
    print(
        f"[Generator] Saved: {output_path}  ({total_frames} frames, {N_OBJECTS} objects)"
    )

    with open(gt_path, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["total_objects"])
        w.writerow([N_OBJECTS])
    print(f"[Generator] Ground truth: {gt_path}  (total={N_OBJECTS})")


if __name__ == "__main__":
    generate()
