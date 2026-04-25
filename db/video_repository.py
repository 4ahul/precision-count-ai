import cv2
import logging

logger = logging.getLogger("VisionSystem")


class VideoRepository:
    def __init__(self, file_path: str, fps: float, frame_size: tuple):
        self.file_path = file_path
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.writer = cv2.VideoWriter(file_path, fourcc, fps, frame_size)

    def write_frame(self, frame):
        if self.writer:
            self.writer.write(frame)

    def release(self):
        if self.writer:
            self.writer.release()
        logger.info(f"Annotated video saved → {self.file_path}")
