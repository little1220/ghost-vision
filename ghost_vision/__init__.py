"""Ghost Vision: temporal motion-ghosting, trajectories and cut continuity for VLMs."""

from .continuity import (
    ContinuityReport,
    continuity_report,
    detect_cuts,
    extract_burst,
    trajectory_from_video,
)
from .core import (
    GhostCompositor,
    GhostConfig,
    GhostFrameResult,
    MotionAnalysis,
    VLM_SYSTEM_PROMPT_EN,
    VLM_SYSTEM_PROMPT_ZH,
    analyze_motion,
    compose_ghost_frame,
    compose_ghost_result,
)
from .sheets import SHEET_PROMPT_EN, SHEET_PROMPT_ZH, ShotSheets, shot_sheets
from .trajectory import (
    TRAJECTORY_PROMPT_EN,
    TRAJECTORY_PROMPT_ZH,
    CutContinuityResult,
    MotionTracking,
    ObjectTrack,
    TrackConfig,
    TrajectoryResult,
    compare_cut,
    compose_trajectory,
    track_objects,
)
from .video import VideoGhostResult, extract_ghost_frames_from_video

__all__ = [
    "GhostConfig",
    "GhostCompositor",
    "GhostFrameResult",
    "MotionAnalysis",
    "analyze_motion",
    "compose_ghost_frame",
    "compose_ghost_result",
    "extract_ghost_frames_from_video",
    "VideoGhostResult",
    "VLM_SYSTEM_PROMPT_ZH",
    "VLM_SYSTEM_PROMPT_EN",
    "TrackConfig",
    "ObjectTrack",
    "MotionTracking",
    "TrajectoryResult",
    "CutContinuityResult",
    "track_objects",
    "compose_trajectory",
    "compare_cut",
    "TRAJECTORY_PROMPT_ZH",
    "TRAJECTORY_PROMPT_EN",
    "ContinuityReport",
    "continuity_report",
    "detect_cuts",
    "extract_burst",
    "trajectory_from_video",
    "ShotSheets",
    "shot_sheets",
    "SHEET_PROMPT_ZH",
    "SHEET_PROMPT_EN",
]

__version__ = "0.3.0"
