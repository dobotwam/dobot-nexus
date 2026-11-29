"""Build dense FrameSample v1 history features for GR00T Memory training."""

from __future__ import annotations

import argparse
import shutil
import uuid
from pathlib import Path

import numpy as np

from ..data.source import build_source


def _strict_int(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
        scalar = value.item()
        if isinstance(scalar, int) and not isinstance(scalar, bool):
            return scalar
    raise ValueError(f"{name} must be an integer, got {value!r}")


def prepare_features(config, *, device: str = "cuda:0", batch_size: int = 16, processor=None):
    from dobot_nexus.data.images import convert_image
    from dobot_nexus.data.lerobot import load_info

    from ..configuration_groot import GrootConfig
    from ..data.pipeline import GrootPipeline, _integer_fps
    from .configuration import MODEL_TARGET, resolve_config
    from .feature_store import history_image_field, write_episode
    from .torch_vision import TorchFrameTokenEncoder

    if config.model.get("target") != MODEL_TARGET:
        raise ValueError("History feature preparation requires a GrootMemoryModel config.")
    config, memory = resolve_config(config, mode="train")
    data = config.data
    if not data.get("memory_features") or not data.get("memory_dataset_id"):
        raise ValueError("Set data.memory_features and data.memory_dataset_id.")
    output = Path(data.memory_features).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(
            f"Use an empty data.memory_features directory; existing caches are immutable: {output}"
        )
    data.pop("norm_stats_path", None)
    model_cfg = GrootConfig.from_config(config, mode="train")
    if memory.camera not in model_cfg.camera_names:
        raise ValueError("memory.camera is not among the configured public cameras.")
    # Preparation only reads camera frames and prompts; avoid requiring a Qwen processor
    # if checkpoint/backbone_path has not been populated yet when a stub is supplied.
    if processor is None:
        from types import SimpleNamespace

        processor = SimpleNamespace(tokenizer=SimpleNamespace(padding_side="left"))
    pipeline = GrootPipeline(config, model_cfg, processor=processor, mode="train")
    image_key = history_image_field(pipeline, memory.camera)
    fps = _integer_fps(data.get("fps"), "data.fps")
    native_fps = _integer_fps(load_info(data["path"]).get("fps"), "dataset native fps")
    if fps is not None and native_fps is not None and fps != native_fps:
        raise ValueError(
            f"data.fps={fps} must match the dataset's native fps={native_fps}"
        )
    source = build_source(
        data_path=data["path"],
        action_key=pipeline.action_key,
        language_key=pipeline.language_key,
        action_horizon=1,
        mask_episode_padding=False,
        format_version_name=data.get("format_version", "auto"),
        fps=fps,
        tolerance_s=float(data.get("tolerance_s", 1e-4)),
    )
    if not len(source):
        raise ValueError("Cannot prepare history features from an empty dataset.")
    encoder = TorchFrameTokenEncoder(
        memory.vision_checkpoint,
        device=device,
        expected_sha256=memory.vision_sha256,
        batch_size=batch_size,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.preparing.{uuid.uuid4().hex}"
    episode, features, tasks, pending = None, [], [], []
    completed, prompt_ids = set(), {}
    total_frames = 0

    def flush():
        if pending:
            features.append(encoder(pending))
            pending.clear()

    def publish():
        flush()
        write_episode(
            staging,
            episode,
            np.concatenate(features),
            tasks,
            config=memory,
            dataset_id=data.memory_dataset_id,
            image_field=image_key,
            language_field=pipeline.language_key,
            schema_version=2,
        )
        completed.add(episode)

    try:
        for index in range(len(source)):
            frame = source[index]
            current = _strict_int(frame["episode_index"], "episode_index")
            if episode is not None and current != episode:
                publish()
                features, tasks, pending = [], [], []
            if current in completed:
                raise ValueError(
                    "History source episodes must be contiguous and must not repeat."
                )
            episode = current
            if _strict_int(frame["frame_index"], "frame_index") != len(tasks):
                raise ValueError(
                    "History features require dense zero-based frame indices per episode."
                )
            prompt = pipeline._prompt(frame)
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Every history frame requires a non-empty task prompt.")
            tasks.append(prompt_ids.setdefault(prompt, len(prompt_ids)))
            pending.append(convert_image(frame[image_key]))
            total_frames += 1
            if len(pending) == batch_size:
                flush()
        publish()
        staging.replace(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return {"directory": str(output), "episodes": len(completed), "frames": total_frames}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="GR00T Memory training template or recipe.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16, help="Frozen vision encoding batch.")
    parser.add_argument(
        "--override", action="append", default=[], help="Training config key=value."
    )
    args = parser.parse_args(argv)
    from dobot_nexus.core.config import load_config

    config = load_config(args.config, args.override, expected_task="train")
    print(prepare_features(config, device=args.device, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
