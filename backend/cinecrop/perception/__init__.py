"""Perception package for CineCrop (shot detection, detection, tracking, motion)."""

from cinecrop.perception.detector import DualStageDetector
from cinecrop.perception.motion import MotionEstimator
from cinecrop.perception.shot_detector import ShotDetector, detect_shots
from cinecrop.perception.tracker import ByteTrackMOT

__all__ = [
    "ByteTrackMOT",
    "DualStageDetector",
    "MotionEstimator",
    "ShotDetector",
    "detect_shots",
]
