import sys
import time
import logging
import cv2

from rich.console import Console
from rich.progress import track, Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from core import config
from core.exceptions import VideoReadError, CalibrationError
from db.csv_repository import MeasurementRepository
from db.video_repository import VideoRepository
from services.detector import create_detector, IDetector, OpenCVDetector
from services.tracker import CentroidTracker, ObjectCounter
from services.measurement import Calibration, DimensionEstimator
from utils.visualization import draw_counting_line, draw_bbox, draw_hud

logger = logging.getLogger("PrecisionCountAI")
console = Console()

class VideoPipelineService:
    def __init__(self, args, detector: IDetector | None = None):
        self.args = args
        self.csv_repo = MeasurementRepository()
        self.video_repo = None
        self.measurements = {}
        # Dependency Injection
        self.detector = detector if detector else create_detector(method=self.args.detector)

    def run(self):
        cap = cv2.VideoCapture(self.args.input)
        if not cap.isOpened():
            raise VideoReadError(f"Cannot open video: {self.args.input}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        console.print(f"[bold blue]Input[/bold blue]: {self.args.input}")
        console.print(f"[bold blue]Size[/bold blue]: {frame_w}×{frame_h}  [bold blue]FPS[/bold blue]: {fps_in:.1f}  [bold blue]Frames[/bold blue]: {total_frames}")

        calibration = self._setup_calibration(cap)
        if calibration is None:
            calibration = Calibration(pixels_per_mm=1.0)
            console.print("[bold yellow]Warning:[/bold yellow] Calibration FALLBACK: 1 px/mm — place a reference object!")

        line_x = int(frame_w * self.args.line)
        tracker = CentroidTracker()
        counter = ObjectCounter(line_x, config.COUNTING_DIRECTION, axis=config.COUNTING_LINE_AXIS)
        estimator = DimensionEstimator(calibration)

        if not self.args.no_save:
            self.video_repo = VideoRepository(config.OUTPUT_VIDEO_PATH, fps_in, (frame_w, frame_h))

        frame_idx = 0
        t_prev = time.time()
        disp_fps = 0.0

        # Handle warmup for OpenCV
        if isinstance(self.detector, OpenCVDetector):
            console.print(f"[italic cyan]Warming up background model ({self.args.warmup} frames)...[/italic cyan]")
            for _ in range(self.args.warmup):
                ret, f = cap.read()
                if not ret:
                    break
                self.detector.warmup(f)
                frame_idx += 1
            console.print("[italic green]Warm-up done.[/italic green]")

        console.print("[bold magenta]Processing Industrial Video Stream...[/bold magenta] (Press Q to stop headless)")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task("[green]Analyzing Frames...", total=total_frames)
            
            # Fast forward progress bar for warmup frames
            if frame_idx > 0:
                progress.update(task, advance=frame_idx)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                progress.update(task, advance=1)

                detections = self.detector.detect(frame)
                objects = tracker.update(detections)
                current_count = counter.update(objects)

                for oid, obj in objects.items():
                    roi_mask = estimator.extract_roi_mask(frame, obj.bbox)
                    meas = estimator.measure(oid, obj.bbox, roi_mask)
                    self.measurements[oid] = meas

                    if oid in counter.counted_ids:
                        self.csv_repo.save_measurement(meas, frame_idx)

                vis = frame.copy()
                draw_counting_line(vis, line_x)

                for oid, obj in objects.items():
                    meas = self.measurements.get(oid)
                    counted = oid in counter.counted_ids
                    draw_bbox(vis, oid, obj.bbox, obj.centroid, counted, meas)

                now = time.time()
                disp_fps = 0.9 * disp_fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
                t_prev = now

                draw_hud(vis, current_count, disp_fps, frame_idx, calibration.pixels_per_mm)

                if self.video_repo:
                    self.video_repo.write_frame(vis)

                if not self.args.no_display:
                    cv2.imshow("PrecisionCount-AI System", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        cap.release()
        if self.video_repo:
            self.video_repo.release()
        cv2.destroyAllWindows()
        self.csv_repo.flush()

        self._print_summary(counter.count, calibration.pixels_per_mm)

    def _setup_calibration(self, cap):
        if self.args.ref_px is not None:
            cal = Calibration.from_reference_width(self.args.ref_mm, self.args.ref_px)
            console.print(f"[bold green]Calibration (Manual):[/bold green] {self.args.ref_px}px = {self.args.ref_mm}mm → {cal.pixels_per_mm:.3f} px/mm")
            return cal
        
        cal = None
        for _ in range(5):
            ret, frame = cap.read()
            if ret:
                try:
                    cal = Calibration.auto_detect_from_frame(
                        frame, self.args.ref_mm, debug=True
                    )
                    console.print(f"[bold green]Calibration (Auto):[/bold green] {cal.pixels_per_mm:.3f} px/mm")
                    break
                except CalibrationError as e:
                    logger.warning(f"Calibration attempt failed: {e}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return cal

    def _print_summary(self, final_count, scale):
        console.print()
        console.print("[bold]============================================================[/bold]")
        console.print(f"[bold cyan]FINAL COUNT[/bold cyan] : [bold white]{final_count} objects[/bold white]")
        console.print(f"[bold cyan]Scale      [/bold cyan] : {scale:.3f} px/mm")
        console.print("[bold]============================================================[/bold]")
        console.print()

        console.print("[bold underline]Per-object measurements:[/bold underline]")
        for row in self.csv_repo.get_all_records():
            oid, w, h, n_cav, cav_a, fi = row
            cav_str = f"  [dim]cavity={cav_a}mm²[/dim]" if n_cav else ""
            console.print(f"  [bold]ID=[/bold]{oid:3d}  W={w:6.1f}mm  H={h:6.1f}mm{cav_str}  [italic]frame={fi}[/italic]")
