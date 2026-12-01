"""Thread-safe batched action chunk queue for synchronous and asynchronous RTC execution."""

from __future__ import annotations

from threading import RLock

import numpy as np


class ActionChunkQueue:
    """Thread-safe queue managing active [B, T, A] action chunks and async delay-aligned merges."""

    def __init__(self) -> None:
        self._actions: np.ndarray | None = None
        self._cursor = 0
        self._generation = 0
        self._lock = RLock()

    @property
    def empty(self) -> bool:
        with self._lock:
            return self._actions is None or self._cursor >= self._actions.shape[1]

    @property
    def remaining_steps(self) -> int:
        with self._lock:
            if self._actions is None or self._cursor >= self._actions.shape[1]:
                return 0
            return int(self._actions.shape[1] - self._cursor)

    @property
    def cursor(self) -> int:
        with self._lock:
            return self._cursor

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def reset(self) -> None:
        with self._lock:
            self._actions = None
            self._cursor = 0
            self._generation += 1

    def get(self) -> np.ndarray | None:
        """Consume and return the next batched action [B, A], or None when empty."""
        with self._lock:
            if self._actions is None or self._cursor >= self._actions.shape[1]:
                return None
            step_action = self._actions[:, self._cursor]
            self._cursor += 1
            return np.array(step_action, dtype=np.float32, order="C", copy=True)

    def snapshot_leftover(self) -> tuple[np.ndarray | None, int, int]:
        """Return (leftover_actions [B, rem, A] | None, cursor_at_submit, generation)."""
        with self._lock:
            if self._actions is None or self._cursor >= self._actions.shape[1]:
                return None, self._cursor, self._generation
            leftover = np.array(
                self._actions[:, self._cursor :], dtype=np.float32, order="C", copy=True
            )
            leftover.setflags(write=False)
            return leftover, self._cursor, self._generation

    def replace(
        self,
        actions: np.ndarray,
        *,
        delay_steps: int = 0,
        valid_mask: np.ndarray | None = None,
    ) -> int:
        """Replace the queue with valid actions[:, delay_steps:], returning remaining length."""
        arr = _validated_chunk(actions)
        if delay_steps < 0 or delay_steps >= arr.shape[1]:
            raise ValueError(
                f"delay_steps={delay_steps} out of bounds for chunk horizon {arr.shape[1]}."
            )
        sliced = slice_valid_action_prefix(arr, valid_mask, start=delay_steps)
        if sliced.shape[1] == 0:
            raise ValueError(
                "ActionChunkQueue.replace received no valid executable action steps "
                "(valid_mask is False at execution start)."
            )
        owned = np.array(sliced, dtype=np.float32, order="C", copy=True)
        owned.setflags(write=False)
        with self._lock:
            self._actions = owned
            self._cursor = 0
            self._generation += 1
            return int(owned.shape[1])

    def merge_async(
        self,
        actions: np.ndarray,
        *,
        cursor_at_submit: int,
        generation_at_submit: int,
        valid_mask: np.ndarray | None = None,
        override_delay: int | np.integer | None = None,
    ) -> tuple[bool, int]:
        """Atomically swap in a background-computed chunk aligned by steps consumed since submit.

        Returns:
            (merged, consumed_delay): merged is False if the queue was reset, the new chunk was
            completely overtaken by execution before completion, or no valid steps remain after
            ``consumed_delay`` under ``valid_mask``.
        """
        if override_delay is not None and (
            isinstance(override_delay, bool)
            or not isinstance(override_delay, int | np.integer)
            or int(override_delay) < 0
        ):
            raise ValueError("override_delay must be a non-negative integer.")
        arr = _validated_chunk(actions)
        if valid_mask is not None:
            _validate_mask(valid_mask, arr.shape[:2])
        with self._lock:
            if self._generation != generation_at_submit:
                return False, 0
            consumed = (
                int(override_delay)
                if override_delay is not None
                else max(0, self._cursor - int(cursor_at_submit))
            )
            if consumed >= arr.shape[1]:
                return False, consumed
            sliced = slice_valid_action_prefix(arr, valid_mask, start=consumed)
            if sliced.shape[1] == 0:
                return False, consumed
            owned = np.array(sliced, dtype=np.float32, order="C", copy=True)
            owned.setflags(write=False)
            self._actions = owned
            self._cursor = 0
            self._generation += 1
            return True, consumed


def _validated_chunk(actions: np.ndarray) -> np.ndarray:
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim != 3 or not all(arr.shape) or not np.isfinite(arr).all():
        raise ValueError(
            f"ActionChunkQueue expects finite float32[B,T,A] actions, got shape={arr.shape}."
        )
    return arr


def _validate_mask(valid_mask: np.ndarray, expected_shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(valid_mask)
    if mask.shape != expected_shape or mask.dtype != np.bool_:
        raise ValueError(
            f"valid_mask must be bool{expected_shape}, got {mask.dtype}{mask.shape}."
        )
    return mask


def slice_valid_action_prefix(
    arr: np.ndarray,
    valid_mask: np.ndarray | None,
    *,
    start: int = 0,
) -> np.ndarray:
    """Return consecutive steps valid for every batch item from start onward."""
    sliced = arr[:, start:, :]
    if valid_mask is None:
        return sliced
    mask = _validate_mask(valid_mask, arr.shape[:2])
    step_valid = mask[:, start:].all(axis=0)
    invalid_at = np.flatnonzero(~step_valid)
    valid_len = int(invalid_at[0]) if invalid_at.size > 0 else int(sliced.shape[1])
    return sliced[:, :valid_len, :]
