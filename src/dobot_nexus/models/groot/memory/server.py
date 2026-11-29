"""Serve GR00T Memory sessions over the shared OpenPI-compatible WebSocket transport."""

from __future__ import annotations

import argparse
from collections.abc import Mapping

from dobot_nexus.modules.serving.memory_ws import MemoryConnection as _MemoryConnection
from dobot_nexus.modules.serving.memory_ws import MemoryWebsocketServer as _MemoryWebsocketServer
from dobot_nexus.modules.serving.memory_ws import configured_memory_limits
from dobot_nexus.modules.serving.openpi import OPENPI_TO_NEXUS_IMAGES

from ..configuration_groot import _bool
from .modeling_memory import GrootMemoryModel
from .runtime import MemorySession
from .torch_vision import TorchFrameTokenEncoder


def _default_camera_mapping(policy, camera_mapping: Mapping[str, str] | None):
    if camera_mapping is not None:
        return camera_mapping
    public_names = tuple(policy.spec.camera_names)
    default_wires = {public: wire for wire, public in OPENPI_TO_NEXUS_IMAGES.items()}
    if set(public_names).issubset(default_wires):
        return {default_wires[name]: name for name in public_names}
    return {name: name for name in public_names}


class MemoryConnection(_MemoryConnection):
    _session_type = MemorySession

    def __init__(self, policy, encoder, config, *, camera_mapping=None, **kwargs):
        cameras = _default_camera_mapping(policy, camera_mapping)
        super().__init__(policy, encoder, config, camera_mapping=cameras, **kwargs)


class MemoryWebsocketServer(_MemoryWebsocketServer):
    _connection_type = MemoryConnection

    def __init__(self, policy, encoder, config, *, camera_mapping=None, **kwargs):
        cameras = _default_camera_mapping(policy, camera_mapping)
        super().__init__(policy, encoder, config, camera_mapping=cameras, **kwargs)


def build_frame_encoder(policy, *, cuda_graph: bool = False, max_graphs: int = 2):
    if not isinstance(policy.model, GrootMemoryModel):
        raise ValueError("Expected a GrootMemoryModel policy.")
    memory = policy.model.memory_config
    return TorchFrameTokenEncoder(
        memory.vision_checkpoint,
        device=policy.device,
        expected_sha256=memory.vision_sha256,
        cuda_graph=cuda_graph,
        max_graphs=max_graphs,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    from dobot_nexus.core.config import load_config
    from dobot_nexus.inference.policy import load_policy

    config = load_config(args.config, expected_task="infer")
    policy = load_policy(config)
    if not isinstance(policy.model, GrootMemoryModel):
        raise ValueError("Expected a GrootMemoryModel Artifact.")
    runtime_cfg = config.get("runtime", {})
    encoder = build_frame_encoder(
        policy,
        cuda_graph=_bool(runtime_cfg.get("cuda_graph", False), "runtime.cuda_graph"),
        max_graphs=int(runtime_cfg.get("cuda_graph_max_entries", 2)),
    )
    infer_cfg = config.get("inference", {})
    server_cfg = config.get("server", {})
    server = MemoryWebsocketServer(
        policy,
        encoder,
        policy.model.memory_config,
        execute_steps=int(infer_cfg.get("execute_steps", policy.spec.action_horizon)),
        num_steps=int(infer_cfg.get("num_steps", policy.model.groot_config.num_steps)),
        host=args.host or str(server_cfg.get("host", "127.0.0.1")),
        port=args.port or int(server_cfg.get("port", 12021)),
        seed=infer_cfg.get("seed"),
        warmup=_bool(infer_cfg.get("warmup", True), "inference.warmup"),
        **configured_memory_limits(config),
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
