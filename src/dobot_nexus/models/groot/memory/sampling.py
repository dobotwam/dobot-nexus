from __future__ import annotations

from dobot_nexus.modules.memory import sampling as _shared

DEFAULT_HISTORY_SINGLE_FRAME = _shared.DEFAULT_HISTORY_SINGLE_FRAME
SingleFrame = _shared.SingleFrame
assemble_memory = _shared.assemble_memory
select_frames = _shared.select_frames
validate_single_frame = _shared.validate_single_frame

__all__ = [
    "DEFAULT_HISTORY_SINGLE_FRAME",
    "SingleFrame",
    "assemble_memory",
    "select_frames",
    "validate_single_frame",
]
