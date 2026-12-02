from __future__ import annotations

from dobot_nexus.modules.memory import position as _shared

position_embeddings = _shared.position_embeddings
encode_relative_positions = _shared.position_embeddings

__all__ = ["encode_relative_positions", "position_embeddings"]
