# GR00T-N1.7 operators

Adapted from NVIDIA Corporation's Isaac-GR00T N1.7 reference snapshot
(`gr00t/model/gr00t_n1d7`, `gr00t/model/modules`, and `gr00t/configs/model`).
Copyright © 2026 NVIDIA Corporation & Affiliates. Licensed under Apache-2.0.
See the accompanying LICENSE.

Dobot Nexus v2 uses standalone config and Artifact serialization, removes the
external registry, dm-tree and albumentations dependencies, and implements
meta-device construction and generator-aware Beta flow matching. The Qwen3-VL
rotary embedding and image split use CPU grid control flow for B300 sm_103 NVRTC
compatibility. The local DiT supports activation checkpointing, explicit math SDPA,
and optional FrameSample history modulation hooks.
