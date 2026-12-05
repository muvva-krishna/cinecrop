"""Camera trajectory planners for CineCrop."""

from cinecrop.planners.base import CameraPlanner, compute_crop_dims, make_crop_rect
from cinecrop.planners.baselines import (
    CenterCropPlanner,
    KalmanDeadbandPlanner,
    RawTrackerPlanner,
)
from cinecrop.planners.l1_cinematography import L1OptimalCinematographyPlanner

PLANNER_REGISTRY: dict[str, type[CameraPlanner]] = {
    "center_crop": CenterCropPlanner,
    "raw_tracker": RawTrackerPlanner,
    "kalman_deadband": KalmanDeadbandPlanner,
    "l1_optimal": L1OptimalCinematographyPlanner,
}


def get_all_planners() -> dict[str, CameraPlanner]:
    """Instantiate all four planners keyed by planner identifier."""
    return {name: cls() for name, cls in PLANNER_REGISTRY.items()}


__all__ = [
    "CameraPlanner",
    "CenterCropPlanner",
    "KalmanDeadbandPlanner",
    "L1OptimalCinematographyPlanner",
    "PLANNER_REGISTRY",
    "RawTrackerPlanner",
    "compute_crop_dims",
    "get_all_planners",
    "make_crop_rect",
]
