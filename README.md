# Dobot Nexus

<p align="center">
  <strong>An Open, Modular Embodied AI Infrastructure — Multi-Paradigm VLA Today · World Models (WM) in Design · World-Action Models (WAM) on the Roadmap</strong>
</p>

<p align="center">
  <a href="README_zh.md">简体中文</a> &nbsp;｜&nbsp; <strong>English</strong>
</p>

<p align="center">
  <a href="pyproject.toml"><img alt="Version" src="https://img.shields.io/badge/version-1.0.0-0A66C2.svg"></a>
  <a href="pyproject.toml"><img alt="Python" src="https://img.shields.io/badge/python-%3E%3D3.10%20(CI%203.11)-5be.svg"></a>
  <a href="pyproject.toml"><img alt="PyTorch" src="https://img.shields.io/badge/pytorch-%3E%3D2.10-EE4C2C.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-green.svg"></a>
  <a href=".github/workflows/ci.yml"><img alt="CI Workflow" src="https://img.shields.io/badge/CI-CPU%20Contracts%20%26%20Wheel-4c1.svg"></a>
  <a href="CONTRIBUTING.md"><img alt="PRs Welcome" src="https://img.shields.io/badge/PR-welcome-55EB99.svg"></a>
</p>

<p align="center">
  <a href="#-news">News</a> &nbsp;｜&nbsp;
  <a href="#-capability-matrix">Capability Matrix</a> &nbsp;｜&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;｜&nbsp;
  <a href="docs/rltoken_implementation.md">RLToken</a> &nbsp;｜&nbsp;
  <a href="docs/rtc.md">VLA RTC</a> &nbsp;｜&nbsp;
  <a href="docs/groot.md">GR00T-N1.7</a> &nbsp;｜&nbsp;
  <a href="#-documentation-hub">Documentation</a> &nbsp;｜&nbsp;
  <a href="SECURITY.md">Security</a>
</p>

<p align="center">
  <img src="docs/assets/architecture.png" alt="Dobot Nexus Platform Architecture" width="96%">
</p>

## 📖 Table of Contents
- [Introduction](#-introduction)
- [News](#-news)
- [Capability Matrix](#-capability-matrix)
- [Installation](#%EF%B8%8F-installation)
- [Quick Start](#-quick-start)
- [Architecture & Artifacts](#%EF%B8%8F-architecture--artifacts)
- [World Models (WM) & WAM](#-world-models-wm--wam)
- [Security, Precision & Verification](#-security-precision--verification)
- [Documentation Hub](#-documentation-hub)
- [Roadmap](#%EF%B8%8F-roadmap)
- [License & Provenance](#-license--provenance)

---

## 📝 Introduction

🍲 **Dobot Nexus** is a contract-driven, PyTorch-native embodied AI training, inference, and deployment framework. It supports **Vision-Language-Action (VLA)** foundation models across **Behavior Cloning (BC)**, **Long-Horizon History Memory**, **Offline RL / Advantage-Conditioned Policies (RECAP / ACP)**, **Residual & Online RL (`RLToken`)**, **Real-Time Chunking (RTC)**, and **Real-Robot Deployment**, while establishing the shared platform foundation to expand into **World Models (WM)** and **World-Action Models (WAM)**.

🍔 Instead of coupling training loops, inference servers, and robot hardware to a single monolithic model repository, Dobot Nexus strictly separates stable platform contracts (`core/`, `training/`, `inference/`, `runtime/`) and shared data utilities (`data/`) from isolated model-owned operators (`models/pi05/`, `models/pi0/`, `models/groot/`), algorithm workflows (`algorithms/recap/`, `algorithms/rltoken/`), and reusable neural/serving modules (`modules/rtc/`, `modules/memory/`, `modules/value/`, `modules/serving/`). Every policy run exports portable **Schema v2 Artifacts** so offline evaluation, HTTP/WebSocket serving, and closed-loop robot execution restore the exact model target, dimensions, data codecs, and pinned assets.

**Why Choose Dobot Nexus?**

- 🍎 **Multi-Model VLA Ecosystem**: First-class PyTorch implementations for **Pi0.5** (independent `state_dim` / `action_dim`, e.g., [34D KBD recipe](examples/recipes/pi05_kbd_pick_0916_full34.yaml)), **Pi0** (`1–32D`), and **GR00T-N1.7** (`1–132D` multi-embodiment projectors with Qwen3-VL layer truncation), extensible via zero-registry YAML `model.target` (`BaseVLAModule` + `BaseDataAdapter`).
- 🍊 **Full-Spectrum Post-Training & Online RL**: Unified support across VLA families for Flow-Matching **BC**, **FrameSample Long-Horizon Memory** (frozen SigLIP feature stores + zero-initialized history modulation), and **Offline RL (`RECAP / ACP`)**, plus **Pi0.5 `RLToken`** (Stage 1 bottleneck token reconstruction + Stage 2 `rlt_td3_residual_v1` offline prewarm & online 3-role `Env`–`Rollout`–`Learner` RL via decoupled `runtime/local` & lazy `runtime/ray` RLinf backends, accelerated by **`O(1)` `_IndexedRing` replay** and single-pass `residual_batch()` collation).
- ⚡ **End-to-End Real-Time Chunking (RTC) & Low-Latency Inference**: Model-agnostic `modules/rtc/` supporting **Training-Time Action Conditioning (TTAC)**, **$\Pi\text{GDM}$ pseudoinverse-guided denoising**, chunk soft-blending, background overlapped **`AsyncPolicySession`** with P95 adaptive latency estimation, and bounded **CUDA Graph** replay (`TorchPi05Engine`, `TorchPi0Engine`, `FrozenVisionEngine`).
- 🥥 **Distributed Training & Weight Lifecycle Optimization**: Defaults to **PyTorch FSDP2** (`local`, `DDP`, `FSDP1`, plus 3-role GPU placement under `runtime/ray`), explicit **BF16 compute + FP32 master weights**, **Schema v2 `deployment/` vs. `resume/` separation** (`resume_limit` pruning), **`SHA-256`-sealed `rltoken/features` stripping `token_decoder.*` (`-453 MB/bundle`) with POSIX hardlink deployment reuse & pointer-first `keep_last_checkpoints` / `keep_last_deployments` retention**, and CPU meta-tensor checkpoint materialization.
- 🍓 **Self-Contained Schema v2 Artifacts**: Checkpoints bundle portable weights, resolved configs, normalization statistics, tokenizers/processors, and frozen vision/RL feature bundles with `manifest.yaml` consistency checks for 100% offline deployment.
- 🤖 **Production Real-Robot Runtimes & Security**: Ready-to-run launchers for **Dobot Dual-Arm 14D** (`Pi05Model`, `Pi05ReCapModel`, `RLTokenPolicy`, `Pi05MemoryModel`), **ATOM D 18D** (closed-loop bimanual T-shirt folding), and **ATOM W 0759 18D**, backed by loopback-first HTTP/WS auth, `weights_only=True` loading, and `msgpack` + HMAC-SHA256 Robot TCP v2 transport ([`SECURITY.md`](SECURITY.md)).
- 🍉 **Unified Path Toward WM & WAM**: Architectural blueprint ([`docs/wm/`](docs/wm/README.md)) extending Nexus's config, `Experiment`, `Runtime`, and tracking stack to **Wan2.2** video generation and action-conditioned embodied dynamics.

---

## 🎉 News

- 🔥 **2026.12.01**: Landed **Native GR00T-N1.7 Full Stack (`BC` / `Memory` / `RECAP`)** on `dev`! Includes Qwen3-VL layer truncation, multi-embodiment projectors (`1–132D`), zero-initialized FrameSample DiT modulation with single-pass history KV caching, single-pass dual-condition RECAP VLM encoding, CPU meta-tensor checkpoint materialization (tied-weight deduplication & sharded `safetensors` streaming), and Blackwell B300 (`sm_103`, `head_dim=72`) cuDNN SDPA auto-probe fallback. See the [GR00T Guide](docs/groot.md) and [configs](examples/configs/train/groot.yaml).
- 🔥 **2026.12.01**: Landed **VLA-Wide Real-Time Chunking (`RTC`) for Training & Inference** on `dev`! Provides model-agnostic **Training-Time Action Conditioning (TTAC)** with global valid-token masked gradient scaling, **$\Pi\text{GDM}$ guided denoising**, universal soft-mask chunk blending, background **`AsyncPolicySession`** prefetching with P95 latency-adaptive delay estimation, and single-graph dynamic-delay **CUDA Graph** replay on `Pi0.5` & `Pi0`. See the [VLA RTC Guide](docs/rtc.md).
- 🔥 **2026.11.30**: Landed **Pi0.5 `RLToken` Residual/Online RL, Decoupled `runtime/ray` Backend, Replay Acceleration & Hardlink Weight Retention** on `dev`!
  - **Multi-Stage Residual & Online RL**: Stage 1 bottleneck token reconstruction (`Pi05RLTokenModel`), Stage 2 `rlt_td3_residual_v1` (pre-clip bounded residual Actor, Twin-Q Critics, known-success behavior anchor, offline feature caching + joint prewarm, online 3-role `Env`–`Rollout`–`Learner` loop & vectorized sim), and composed `RLTokenPolicy` serving across Offline CLI, HTTP, and Dual-Arm 14D OpenPI WebSocket.
  - **Runtime & Replay Performance Optimization**: Decoupled online RL roles into `runtime/` (`local/` in-process + lazy-loaded `ray/` RLinf backend with independent durable/weight ACK channels), upgraded replay with **`O(1)` `_IndexedRing` views** (`uniform` & `demo_joint_50`), read-only view sampling, single-pass `residual_batch()` collation, and verified LeRobot v2.1 Parquet episode bounds.
  - **Weight & Storage Retention Optimization**: Run-level `SHA-256`-sealed `rltoken/features` stripping training-only `token_decoder.*` (**-453 MB/bundle**), zero-copy POSIX **hardlink** deployment reuse across steps, Actor-only live export, and pointer-first locked retention (`train.keep_last_checkpoints` / `train.keep_last_deployments`). See [RLToken Implementation](docs/rltoken_implementation.md), [TD3 Recipe](docs/rltoken_td3_recipe.md), and [Resource Management](docs/rltoken_resource_management.md).
- 🎁 **2026.11.24**: **Shared Model-Agnostic Modules (`modules/memory`, `modules/serving`) & Output Snapshot Hardening**: Extracted reusable FrameSample memory runtime, OpenPI/Memory WebSocket serving adapters, and shared quantile/image codecs across VLA families, while hardening lock-scoped policy output snapshotting and CUDA stream synchronization.

<details><summary>More</summary>

- 🎁 **2026.11.24**: **`Pi0-Memory` & `Pi0-RECAP` (`1–32D`), Artifact Path Pinning & WM Design Drafts**: Added FrameSample history modulation and RECAP advantage conditioning for `Pi0`, pinned resolved Artifact asset paths and resume metadata checks, and published the [`docs/wm/`](docs/wm/README.md) World Model design package.
- 🎁 **2026.11.19**: **ATOM 18D & Dobot Dual-Arm 14D Real-Robot Runtimes**: Shipped `ATOM D 18D` closed-loop bimanual T-shirt folding with overlapped `replay_seed` chunk handoff and seam validation, `ATOM W 0759 18D` hardware runtime, interactive terminal control (`Enter` / `h` / `Ctrl+C`), and `Dobot Dual-Arm 14D` deployment recipes. See [ATOM D Inference](docs/robots/atom_d_inference.md).
- 🎁 **2026.11.16**: **Precision Matrix, Explicit Autocast & CUDA Graph AMP Isolation**: Added explicit `runtime.autocast` and `model.inference_parameter_precision` controls, preserved autocast across compiled operators, isolated CUDA Graph AMP weight caches, and enforced FP32 sampling noise parity ([`docs/precision.md`](docs/precision.md)).
- 🎉 **2026.11.15**: **`Dobot Nexus v1.0.0` Foundation Release**: Released contract-first `BaseVLAModule` / `BaseDataAdapter`, Schema v2 `deployment/` vs. `resume/` Artifact separation (`resume_limit` retention without redundant JAX exports), default **FSDP2** `BCTrainer` with deterministic DCP recovery, `Pi0.5` (`BC` / `Memory` / `RECAP` + `TorchPi05Engine` CUDA Graph) & `Pi0` (`BC`), reusable `Fusion` value networks (`modules/value/`), LeRobot v2.1/v3 readers, and CPU contract + wheel CI.
</details>

---

## ✨ Capability Matrix

Legend: ✅ Supported on `dev` · 🧩 Feature hooks ready · 🚧 In Design (`docs/wm/`) · 📅 Roadmap · ➖ N/A

### 1. Model × Training Paradigm Matrix

| Model Family | Public State / Action Dim | Behavior Cloning (BC) | Long-Horizon Memory | Offline RL (`RECAP / ACP`) | Residual / Online RL (`RLToken`) | Train-Time RTC (`TTAC`) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **[Pi0.5](docs/pi05_training.md)** (`Pi05Model` / `Pi05RLTokenModel`) | Configurable (default `32D`, e.g. [34D](examples/recipes/pi05_kbd_pick_0916_full34.yaml)) | [✅](examples/configs/train/pi05.yaml) | [✅](examples/configs/train/pi05_memory.yaml) | [✅](examples/configs/train/pi05_recap.yaml) | [✅ Stage 1](examples/configs/rltoken/stage1_pi05.yaml) · [✅ TD3](examples/configs/rltoken/td3_online.yaml) | [✅](examples/configs/train/pi05_rtc.yaml) | `v1.0+` (`dev`) |
| **[Pi0](docs/pi0_training.md)** (`Pi0Model`) | `1–32D` (fixed `32D` internal width) | [✅](examples/configs/train/pi0.yaml) | [✅](examples/configs/train/pi0_memory.yaml) | [✅](examples/configs/train/pi0_recap.yaml) | ➖ | [✅](examples/configs/train/pi0_rtc.yaml) | `v1.0+` (`dev`) |
| **[GR00T-N1.7](docs/groot.md)** (`GrootModel`) | `1–132D` (multi-embodiment projectors) | [✅](examples/configs/train/groot.yaml) | [✅](examples/configs/train/groot_memory.yaml) | [✅](examples/configs/train/groot_recap.yaml) | 🧩 (`encode_features`) | ➖ *(Infer `blend` ✅)* | `dev` |
| **[Fusion Value](docs/recap/README.md)** (`modules/value`) | Image + Lang + State | ➖ | ➖ | [✅](docs/recap/README.md) *(Critic & Labeling)* | ➖ | ➖ | `v1.0+` (`dev`) |
| **[Wan2.2](docs/wm/README.md)** (`TI2V-5B` / `I2V-A14B`) | Video `RGB[B,T,H,W,3]` | 🚧 *(Flow Matching)* | ➖ | ➖ | ➖ | ➖ | [In Design](docs/wm/README.md) |
| **Embodied WAM** | Video + State + Action | 📅 | 📅 | 📅 | 📅 | 📅 | Roadmap |

### 2. Training Runtime, Distributed Execution & Weight Optimization Matrix

| Training Task / Method | Single-GPU (`local`) | Multi-GPU `DDP` / `FSDP1` / `ray` | `FSDP2` (Default) | `BF16` + `FP32` Master | EMA & Deterministic Resume | Grad Checkpointing | Performance & Weight Lifecycle Optimization |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **[Behavior Cloning (`BC`)](docs/getting_started/03_training.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | [✅](docs/precision.md) | ✅ (EMA + DCP) | ✅ | ✅ (`deployment/` vs. `resume/` + `resume_limit` + GR00T CPU `meta` load) |
| **[FrameSample Memory](docs/pi05_memory.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | ✅ | ✅ (EMA + DCP) | ✅ | ✅ (Bundled frozen `vision.npz` + `SHA-256` manifest pin) |
| **[RECAP (`Fusion` + `ACP`)](docs/recap/README.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ *(ACP)* | ✅ | ✅ | ✅ *(ACP)* | ✅ (Standalone critic `.pt`, `n_step` pin & B300 `sm_103` SDPA probe) |
| **[RLToken Stage 1 (`Token`)](docs/rltoken_implementation.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | ✅ | ✅ (EMA + DCP) | ✅ | ✅ (FSDP-safe export & strip `token_decoder.*` saving `-453 MB/bundle`) |
| **[RLToken Stage 2 (`TD3` / `AC`)](docs/rltoken_td3_recipe.md)** | ✅ *(Cache / Prewarm / Local)* | [✅](docs/rltoken_resource_management.md) (`runtime/ray` RLinf 3-Role) | ➖ *(3-Role GPU)* | ✅ | ✅ *(Learner + Replay Journal)* | ➖ | ✅ (`O(1)` `_IndexedRing` replay, `SHA-256` sealed hardlink reuse & `keep_last_*`) |
| **[Train-Time RTC (`TTAC`)](docs/rtc.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | ✅ | ✅ (EMA + DCP) | ✅ | ✅ (Global valid-token masked gradient scaling across ranks/steps) |

### 3. Inference Acceleration, Real-Time Chunking (RTC) & Serving Matrix

| Policy Variant | Offline CLI | HTTP (`/predict`, `/act`) | WebSocket (`OpenPI` / `Memory`) | `torch.compile` / `CUDA Graph` | Native RTC (`prefix` / `guided` $\Pi\text{GDM}$) | Universal `blend` & `AsyncPolicySession` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pi0.5** (`BC` / `RECAP`) | [✅](examples/configs/infer/pi05.yaml) | ✅ | ✅ (`OpenPI`) | ✅ (`TorchPi05Engine`, dynamic-delay graph) | [✅](examples/configs/infer/pi05_rtc.yaml) | ✅ |
| **Pi0.5-RLToken** (`RLTokenPolicy`) | [✅](examples/configs/infer/pi05_rltoken.yaml) | ✅ | ✅ (`OpenPI`, composed) | ✅ *(Frozen Pi0.5 provider)* | ➖ | ➖ *(Fixed-chunk sync)* |
| **Pi0.5-Memory** | ➖ *(WS)* | ➖ | [✅](examples/configs/infer/pi05_memory.yaml) (`MemoryWS`) | ✅ (`TorchPi05Engine` + `FrozenVisionEngine`) | ✅ *(Sync `MemorySession`)* | ✅ *(Sync overlap)* |
| **Pi0** (`BC` / `RECAP`) | [✅](examples/configs/infer/pi0.yaml) | ✅ | ✅ (`OpenPI`) | ✅ (`TorchPi0Engine`, dynamic-delay graph) | [✅](examples/configs/infer/pi0_rtc.yaml) | ✅ |
| **Pi0-Memory** | [✅](examples/configs/infer/pi0_memory.yaml) | ➖ | ✅ (`MemoryWS`) | ✅ (`TorchPi0Engine` + `FrozenVisionEngine`) | ✅ *(Sync `MemorySession`)* | ✅ *(Sync overlap)* |
| **GR00T-N1.7** (`BC` / `RECAP`) | [✅](examples/configs/infer/groot.yaml) | ✅ | ✅ (`OpenPI`) | ➖ *(SDPA / Flash)* | ➖ | ✅ (`blend` + `AsyncPolicySession`) |
| **GR00T-Memory** | [✅](examples/configs/infer/groot_memory.yaml) | ➖ | ✅ (`MemoryWS`) | ✅ (`FrozenVisionEngine` + KV cache) | ➖ | ✅ *(Sync `blend` overlap)* |

### 4. Data Formats, Simulation & Real-Robot Embodiment Matrix

| Layer / Embodiment | Dim & Control Contract | Supported Policies | Highlights & Safety Guards | Documentation |
| :--- | :--- | :--- | :--- | :--- |
| **LeRobot Datasets & PKL Converter** | `v2.1` (Parquet JPEG/PNG or MP4), `v3` delegated video; Dobot 14D PKL → `v2.1` | All VLA (`RECAP` & `RLToken` episode splits verify `v2.1` bounds) | Verified Parquet row bounds, disabled nested media autodecode, `quantile`/`zscore` validation, RECAP tags | [`02_data.md`](docs/getting_started/02_data.md), [`data_processing/`](data_processing/README.md) |
| **Dobot Dual-Arm 14D** | 14D bimanual WS ([`start_policy_server.sh`](examples/real_robot/start_policy_server.sh)) + Robot TCP v2 | `Pi05Model`, `Pi05ReCapModel`, `RLTokenPolicy` (`OpenPI WS`); `Pi05MemoryModel` (`Memory WS`) | Target-driven WS routing, `msgpack` + mutual nonce + `HMAC-SHA256`, [XTrainer 14D recipe](examples/recipes/infer/pi05_xtrainer14.yaml) | [`dobot_dual_arm_14d`](examples/real_robot/dobot_dual_arm_14d/README.md) |
| **RLToken Rollout & Vectorized Sim** | `Env` / `Rollout` / `Learner` 3-role execution (`runtime/local` or `runtime/ray`) | `RLTokenPolicy` ([`stage2.yaml`](examples/configs/rltoken/stage2.yaml), [`td3_online.yaml`](examples/configs/rltoken/td3_online.yaml)) | External `RobotAgent` or batched [vectorized sim](examples/configs/rltoken/stage2_simulation.yaml), request-boundary weight sync | [`rltoken_implementation.md`](docs/rltoken_implementation.md), [`maniskill_evaluation_plan.md`](docs/maniskill_evaluation_plan.md) |
| **ATOM D (18D)** | 18D PC2 single-host bimanual folding | `Pi0.5` (`BC` + async prefetch) | Home-start, `replay_seed` recomputation, ≤2° 4-row transition prefix & 4° seam checks, terminal operator (`Enter`/`h`/`Ctrl+C`) | [`atom_d_inference.md`](docs/robots/atom_d_inference.md) |
| **ATOM W 0759 (18D)** | [`atom18` layout](examples/real_robot/shared/layouts/atom18.json) (`18D`) | `Pi0.5` | Digest-pinned SDK/URDF/gains, live PC1 joint limits & calibration check before control, `hold`/`policy` head mode | [`atom_w_0759`](examples/real_robot/atom_w_0759/README.md) |
| **ATOM DH (24D)** | `24D` upper-body / hand contract | Spec defined | Strict dimension isolation from 18D (no silent zero-padding or truncation) | [`atom_dh_24d.md`](docs/robots/atom_dh_24d.md) |

> **Verification scope**: All `dev` VLA rows above are covered by fast CPU unit/contract tests and wheel packaging checks in CI. Multi-GPU FSDP2 scaling, CUDA Graph speedups, live RLinf/Ray 3-role execution, B300 SDPA fallbacks, and real-robot task success rates require verification on target GPU/robot hardware. **WM (`Wan2.2`)** currently provides design specifications under [`docs/wm/`](docs/wm/README.md) with no runnable CLI yet.

---

## 🛠️ Installation

Create an isolated virtual environment for your target model family (`pi05`, `pi0`, or `groot`):

```bash
git clone https://github.com/dobotwam/dobot-nexus.git
cd dobot-nexus

# Create an isolated Pi0.5 environment (with HTTP serve + WebSocket extras)
python3.11 scripts/env/create_model_env.py --model pi05 --extra serve --extra websocket
source .venvs/pi05/bin/activate
python scripts/env/check_model_env.py --model pi05 --extra serve --extra websocket
```

Or install directly into an existing compatible environment via `pip` extras (`pi05`, `pi0`, `groot`, `accelerate`, `serve`, `websocket`, `tensorboard`, `tracking`, `legacy-data`, `dev`):

```bash
pip install -e ".[pi05,accelerate,serve,websocket]"
```

**Environment Matrix** (see [`docs/environments.md`](docs/environments.md) and [`docs/rltoken_resource_management.md`](docs/rltoken_resource_management.md) for exact pins):

| Dependency | Supported / Pin | Notes |
| :--- | :--- | :--- |
| `python` | `>=3.10` (Recommended `3.11`) | Verified in CI on Python `3.11` |
| `torch` | `>=2.10,<2.11` (`2.10` baseline; B300 CUDA `12.8` supported) | CPU contract tests + NVIDIA BF16 GPU training/inference |
| `transformers` | Model-isolated (`pi05`/`pi0`/`value`: `4.53.2`; `groot`: `4.57.3`) | Managed per venv via `scripts/env/create_model_env.py` |
| `lerobot` | `>=0.3,<0.5` | Shared `v2.1` Parquet/MP4 reader + delegated `v3` support |
| `accelerate` | `>=1.14,<2` | Multi-GPU `FSDP2` (default), `FSDP1`, and `DDP` |
| `rlinf` / `ray` *(optional)* | `ray[default]==2.56.1` + pinned RLinf (`runtime.launcher=rlinf`) | Lazy-loaded only for Stage 2 online `RLToken` 3-role execution |

---

<a id="从哪里开始"></a>
## 🚀 Quick Start

### 1. Train a VLA Policy (`BC` / `RTC` / `RLToken` / `GR00T`) & Monitor with TensorBoard

`examples/train.sh` launches a single process for 1 GPU (`runtime.launcher -> local`), `torch.distributed.run` for multi-GPU BC/Stage-1 (`runtime.launcher -> accelerate` with FSDP2), or a single driver process for `RLToken` Stage 2 (`runtime.launcher=rlinf` / `local`):

```bash
# Multi-GPU (or single-GPU via --gpus 0) Pi0.5 BC training
bash examples/train.sh \
  --config examples/configs/train/pi05.yaml \
  --gpus 0,1 \
  --run-name pi05_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# Enable Training-Time RTC (TTAC) on Pi0.5 (or switch to groot.yaml / rltoken/stage1_pi05.yaml)
bash examples/train.sh \
  --config examples/configs/train/pi05_rtc.yaml \
  --gpus 0,1 \
  --run-name pi05_rtc_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# Launch TensorBoard on 127.0.0.1:6006
dobot-nexus tensorboard --logdir runs --port 6006
```

### 2. Offline Inference, Real-Time Chunking & HTTP/WS Serving

Pass a run directory, `latest_deployment.txt` pointer, or `step_XXXXXXXX` Schema v2 Artifact directory:

```bash
# Offline action-chunk prediction (.json or .npz observation -> actions.npz)
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions.npz

# Start the loopback HTTP policy server (127.0.0.1:12021; set NEXUS_POLICY_TOKEN for non-loopback binds)
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --serve

# Direct CLI with RTC inference config (supports mode=auto/prefix/guided/blend & AsyncPolicySession)
dobot-nexus serve --config examples/configs/infer/pi05_rtc.yaml \
  model.artifact=runs/pi05_rtc_demo/checkpoints/latest_deployment.txt runtime.device=cuda
```

### 3. Deploy to a Real Robot

- **5-Step Pi0.5 Onboarding (including 18D T-shirt folding in [§3.8](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务))**: [`01_environment.md`](docs/getting_started/01_environment.md) → [`02_data.md`](docs/getting_started/02_data.md) → [`03_training.md`](docs/getting_started/03_training.md) → [`04_inference.md`](docs/getting_started/04_inference.md) → [`05_deployment.md`](docs/getting_started/05_deployment.md).
- **ATOM D 18D Closed-Loop Folding**: [`docs/robots/atom_d_inference.md`](docs/robots/atom_d_inference.md) (`./examples/real_robot/atom_d/run_atom_d.sh`, recipe: [`examples/recipes/infer/pi05_atom18.yaml`](examples/recipes/infer/pi05_atom18.yaml)).
- **Dobot Dual-Arm 14D (`BC` / `Memory` / `RECAP` / `RLToken`)**: [`examples/real_robot/dobot_dual_arm_14d/README.md`](examples/real_robot/dobot_dual_arm_14d/README.md) & [`examples/real_robot/start_policy_server.sh`](examples/real_robot/start_policy_server.sh).

---

## 🏗️ Architecture & Artifacts

### Repository Layout

```text
dobot-nexus/
├── src/dobot_nexus/
│   ├── cli/                   # Unified CLI: train / infer / serve / tensorboard
│   ├── core/                  # Config resolution, contracts, Experiment, Schema v2 Artifacts
│   ├── data/                  # Shared LeRobot readers, image conversion, observation IO, stats & cache
│   ├── training/              # BCTrainer, Local/Accelerate/FSDP2 runtime, EMA, DCP resume, tracking
│   ├── inference/             # InferencePolicy, PolicySession, AsyncPolicySession, HTTP/WS servers
│   ├── runtime/               # Execution contracts, in-process local/ & lazy-loaded RLinf ray/ backends
│   ├── algorithms/recap/      # Returns, advantages, offline Value training & dataset labeling
│   ├── algorithms/rltoken/    # Bottleneck tokens, residual TD3/AC, O(1) ring replay & online roles
│   ├── modules/               # Reusable model-agnostic modules (rtc/, memory/, value/, serving/)
│   └── models/                # BaseVLAModule/BaseDataAdapter contract + isolated models (pi05/, pi0/, groot/)
├── data_processing/           # Dobot dual-arm 14D recorder PKL -> LeRobot v2.1 converter
├── examples/                  # Train/infer/rltoken YAML configs, task recipes, Dual-Arm & ATOM runtimes
├── scripts/                   # Model venv builders/checkers and wheel packaging smoke test
├── docs/                      # Getting started, model/RTC/RLToken/GR00T/precision guides, robot & WM specs
└── tests/                     # Fast CPU contract, security, runtime isolation, packaging & unit tests
```

### Extending via `model.target` & Schema v2 Artifacts

Point `model.target` in YAML to any internal or external class implementing `BaseVLAModule` (`src/dobot_nexus/models/base.py`) to plug into `BCTrainer`, `ArtifactManager`, and `InferencePolicy` (while `algorithm.target` selects specialized trainers such as `RLTokenTrainer`):

```text
step_XXXXXXXX/
├── manifest.yaml               # model.target, specs, asset manifest, RTC/Memory/RECAP/RLToken metadata
├── config_resolved.yaml        # Fully resolved training configuration snapshot
├── deployment/
│   ├── pytorch/full_weights.pt # Portable FP32/BF16 deployment weights (or Actor weights + hardlinked features)
│   ├── memory/vision.npz       # Optional (Pi0.5-Memory / Pi0-Memory / GR00T-Memory frozen vision encoder)
│   └── assets/                 # Declared assets (norm_stats.json, tokenizer/processor, sealed rltoken/features)
└── resume/                     # Optional (governed by resume_limit / keep_last_checkpoints): DCP / replay state
```

See [`docs/nexus_architecture_and_integration_guide.md`](docs/nexus_architecture_and_integration_guide.md), [`docs/code_integration_and_change_rules.md`](docs/code_integration_and_change_rules.md), and [`AGENTS.md`](AGENTS.md) for strict module ownership rules.

---

## 🌍 World Models (WM) & WAM

Dobot Nexus is expanding toward a unified **VLA + WM / WAM** architecture. Current WM specifications live under [`docs/wm/`](docs/wm/README.md) (**status: design draft — no runnable WM CLI yet**):

1. **Layer 1 — Video World Model Foundation (`Wan2.2`, Proposed)**: Componentized multi-part Artifacts (DiT, VAE, text encoder, LoRA / dual-expert checkpoints) reusing Nexus's config, `Experiment`, `Runtime`, and tracking stack—starting with **Wan2.2 TI2V-5B** then **I2V-A14B** on physical-timestamp video clips (`RGB uint8[B,T,H,W,3]`).
2. **Layer 2 — Action-Conditioned Dynamics & WAM Direction**: Action-conditioned embodied rollout prediction $p(o_{t+1:t+H} \mid o_{\le t}, s_t, a_{t:t+H}, \text{prompt})$ with frame-interval action alignment toward unified **World-Action Models (WAM)**.

---

## 🔒 Security, Precision & Verification

- **Serving & Transport Security ([`SECURITY.md`](SECURITY.md))**: Loopback (`127.0.0.1`) bind by default; non-loopback binds require ≥32-byte `NEXUS_POLICY_TOKEN` (`Bearer` auth). HTTP `/sessions` enforces 900s TTL, max 16 sessions, and 8 MiB body limits; WebSocket caps frames at 32 MiB; Robot TCP v2 enforces `msgpack` + mutual nonce + `HMAC-SHA256` (`NEXUS_ROBOT_TOKEN`) with zero pickle fallback.
- **Safe Deserialization, Pinning & Precision ([`docs/precision.md`](docs/precision.md))**: Deployment weights and RLToken snapshots enforce restricted loading (`weights_only=True`), `SHA-256` manifest pinning, and resolved-config `extends` blocking; PyTorch DCP resume requires explicit `train.trust_resume_checkpoint=true`. Training preserves FP32 master parameters with BF16 compute and cross-rank NaN/Inf guards.
- **Fast Verification Suite**:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
python -m compileall -q src tests scripts examples/real_robot
python scripts/check_wheel.py
```

---

<a id="进阶参考"></a>
## 📚 Documentation Hub

| Category | Document | Scope |
| :--- | :--- | :--- |
| **Getting Started** | [01 Environment](docs/getting_started/01_environment.md) · [02 Data](docs/getting_started/02_data.md) · [03 Training](docs/getting_started/03_training.md) · [04 Inference](docs/getting_started/04_inference.md) · [05 Deployment](docs/getting_started/05_deployment.md) | End-to-end Pi0.5 BC walkthrough, LeRobot v2.1 checks, and [18D T-shirt folding training (§3.8)](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务) |
| **Models & Precision** | [Pi0.5 Training & Deploy](docs/pi05_training.md) · [Pi0 Training & Infer](docs/pi0_training.md) · [GR00T Training & Infer](docs/groot.md) · [Precision Matrix](docs/precision.md) · [Environments](docs/environments.md) | Data semantics, normalization, FSDP2, resume, compilation, dtype boundaries, and isolated venvs |
| **RLToken, RTC & Memory** | [RLToken Implementation](docs/rltoken_implementation.md) · [Residual TD3 Recipe](docs/rltoken_td3_recipe.md) · [RLToken Runtime & Retention](docs/rltoken_resource_management.md) · [VLA RTC Guide](docs/rtc.md) · [Pi0.5 Memory](docs/pi05_memory.md) · [RECAP / ACP](docs/recap/README.md) · [ManiSkill Eval](docs/maniskill_evaluation_plan.md) | Stage 1/2 RLToken & `runtime/ray`, sealed hardlink retention, TTAC / $\Pi\text{GDM}$ / async RTC, FrameSample memory, and RECAP labeling |
| **World Models (WM/WAM)** | [WM Overview](docs/wm/README.md) · [WM Plan](docs/wm/PLAN.md) · [Pseudocode](docs/wm/PSEUDOCODE.md) · [Sources](docs/wm/SOURCES.md) | Proposed WM/Wan2.2 architecture draft and embodied dynamics design |
| **Real-Robot & Recipes** | [Real-Robot Index](examples/real_robot/README.md) · [ATOM D 18D Inference](docs/robots/atom_d_inference.md) · [ATOM W 0759](examples/real_robot/atom_w_0759/README.md) · [ATOM DH 24D](docs/robots/atom_dh_24d.md) · [Dual-Arm 14D](examples/real_robot/dobot_dual_arm_14d/README.md) · [Data Conversion](data_processing/README.md) · [Task Recipes](examples/recipes/README.md) · [All Examples](examples/README.md) | Robot launchers, hardware contracts, PKL converter, USB/Button/KBD recipes, and XTrainer 14D / ATOM 18D deployment recipes |
| **Engineering & Governance** | [Architecture Guide](docs/nexus_architecture_and_integration_guide.md) · [RLToken Architecture](docs/rltoken_nexus_architecture.md) · [Integration Rules](docs/code_integration_and_change_rules.md) · [AGENTS.md](AGENTS.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [Tests Guide](tests/README.md) | Module boundaries, contribution workflow, security boundaries, and CPU contract tests |

---

## 🗺️ Roadmap

<p align="center">
  <img src="docs/assets/capability-map.png" alt="Dobot Nexus Capability and Evolution Roadmap" width="96%">
</p>

- **Delivered on `dev` (`v1.0+`)**: `Pi0.5`, `Pi0`, and `GR00T-N1.7` (`BC` / `Memory` / `RECAP`), `Pi0.5 RLToken` (`Stage 1` + `rlt_td3_residual_v1` + `runtime/ray` + `O(1)` ring replay + sealed hardlink weight retention), VLA-wide `RTC` (`TTAC` / $\Pi\text{GDM}$ / `AsyncPolicySession` / CUDA Graph), B300 SDPA auto-fallback, and Dual-Arm 14D & ATOM 18D real-robot runtimes.
- **Near-Term VLA & RL Enhancements**: Complete configurable `zscore`/`quantile` state-action normalization for Pi0, Learner prefetching / bounded async receive queues in `RLToken` ([`TODO.md`](TODO.md)), and formal converter support for raw 18D frame-wise collection data.
- **Next Milestone — WM & WAM**: Land core WM contracts and `Wan2.2` (`TI2V-5B` / `I2V-A14B`) training/generation pipelines, followed by action-conditioned embodied dynamics toward unified World-Action Models (WAM).

## 🏛️ License & Provenance

Dobot Nexus is licensed under the **[Apache License 2.0](LICENSE)**.

- Third-party and Dobot provenance notices are recorded in [`NOTICE`](NOTICE), [`src/dobot_nexus/algorithms/recap/NOTICE.md`](src/dobot_nexus/algorithms/recap/NOTICE.md), [`src/dobot_nexus/algorithms/rltoken/NOTICE.md`](src/dobot_nexus/algorithms/rltoken/NOTICE.md), [`src/dobot_nexus/runtime/ray/NOTICE.md`](src/dobot_nexus/runtime/ray/NOTICE.md), and [`examples/real_robot/atom_common/NOTICE.md`](examples/real_robot/atom_common/NOTICE.md).
- Model-owned Apache-2.0 operator adaptations are attributed in [`src/dobot_nexus/models/pi05/torch_core/NOTICE.md`](src/dobot_nexus/models/pi05/torch_core/NOTICE.md), [`src/dobot_nexus/models/pi0/training/vendor/rlinf_core/NOTICE.md`](src/dobot_nexus/models/pi0/training/vendor/rlinf_core/NOTICE.md), and [`src/dobot_nexus/models/groot/torch_core/NOTICE.md`](src/dobot_nexus/models/groot/torch_core/NOTICE.md).
- Downloaded pretrained weights, datasets, hardware SDKs, and external Python dependencies remain subject to their respective licenses.
