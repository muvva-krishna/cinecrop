"""Shot boundary detection wrapping PySceneDetect AdaptiveDetector."""

from __future__ import annotations

from pathlib import Path

import cv2
from scenedetect import AdaptiveDetector, open_video, SceneManager

from cinecrop.schemas import ShotSegment


class ShotDetector:
    """Detect frame-accurate shot segments [start_frame, end_frame) covering 0..num_frames."""

    def __init__(
        self,
        adaptive_threshold: float = 3.0,
        min_scene_len: int = 15,
    ) -> None:
        self.adaptive_threshold = adaptive_threshold
        self.min_scene_len = min_scene_len

    def detect(self, video_path: str | Path, num_frames: int | None = None) -> list[ShotSegment]:
        """Run AdaptiveDetector and return contiguous ShotSegment list covering [0, num_frames)."""
        path_str = str(video_path)
        if num_frames is None:
            cap = cv2.VideoCapture(path_str)
            num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

        if num_frames <= 0:
            return []

        video = open_video(path_str)
        scene_manager = SceneManager()
        scene_manager.add_detector(
            AdaptiveDetector(
                adaptive_threshold=self.adaptive_threshold,
                min_scene_len=self.min_scene_len,
            )
        )
        scene_manager.detect_scenes(video=video, show_progress=False)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            return [ShotSegment(shot_id=0, start_frame=0, end_frame=num_frames)]

        segments: list[ShotSegment] = []
        cursor = 0
        for idx, (start_tc, end_tc) in enumerate(scene_list):
            s = max(cursor, int(start_tc.get_frames()))
            e = min(num_frames, int(end_tc.get_frames()))
            if idx == 0:
                s = 0
            if e <= s:
                continue
            if s > cursor and segments:
                # Close any 1-frame rounding gap by extending previous segment
                segments[-1] = ShotSegment(
                    shot_id=segments[-1].shot_id,
                    start_frame=segments[-1].start_frame,
                    end_frame=s,
                )
            segments.append(ShotSegment(shot_id=len(segments), start_frame=s, end_frame=e))
            cursor = e

        if not segments:
            return [ShotSegment(shot_id=0, start_frame=0, end_frame=num_frames)]

        if segments[-1].end_frame < num_frames:
            segments[-1] = ShotSegment(
                shot_id=segments[-1].shot_id,
                start_frame=segments[-1].start_frame,
                end_frame=num_frames,
            )

        return segments


def detect_shots(
    video_path: str | Path,
    num_frames: int | None = None,
    adaptive_threshold: float = 3.0,
    min_scene_len: int = 15,
) -> list[ShotSegment]:
    """Convenience function for AdaptiveDetector shot segmentation."""
    return ShotDetector(adaptive_threshold=adaptive_threshold, min_scene_len=min_scene_len).detect(
        video_path, num_frames=num_frames
    )
