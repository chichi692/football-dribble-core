"""足球过人动作识别包。

顶层 API:
    from dribble_analyzer import Config, process_video, confidence_of
    from dribble_analyzer.cli import main
"""
from .config import Config
from .constants import (
    VIDEO_EXTS, KP_CONF_THR, DISTAL_KPS, SKELETON, SCALE_BOX_RATIO, foot_point,
)
from .pipeline import process_video, confidence_of

__all__ = [
    "Config", "VIDEO_EXTS", "KP_CONF_THR", "DISTAL_KPS", "SKELETON",
    "SCALE_BOX_RATIO", "foot_point", "process_video", "confidence_of",
]
