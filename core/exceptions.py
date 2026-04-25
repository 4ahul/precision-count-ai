class VisionSystemError(Exception):
    """Base exception for all domain-specific errors in the vision system."""
    pass

class CalibrationError(VisionSystemError):
    """Raised when the system fails to auto-detect a calibration reference."""
    pass

class VideoReadError(VisionSystemError):
    """Raised when the input video cannot be opened or read."""
    pass
