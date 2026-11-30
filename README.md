<div align="center">

# Dobot Nexus

**An Open, Modular Embodied AI Platform — VLA Available Today · World Models (WM) in Design · World-Action Models (WAM) on the Roadmap**

<p>
  <a href="pyproject.toml"><img alt="Version" src="https://img.shields.io/badge/version-1.0.0-0A66C2"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-green"></a>
  <a href="pyproject.toml"><img alt="Python" src="https://img.shields.io/badge/python-%3E%3D3.10%20(CI%203.11)-blue"></a>
  <a href="pyproject.toml"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C"></a>
  <a href=".github/workflows/ci.yml"><img alt="CI Workflow" src="https://img.shields.io/badge/CI-CPU%20Contracts%20%26%20Wheel-4c1"></a>
</p>

<p>
  <strong>English</strong> · <a href="README_zh.md">简体中文</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#world-models-wm--world-action-models-wam">WM / WAM</a> ·
  <a href="#documentation-hub">Docs</a> ·
  <a href="SECURITY.md">Security</a>
</p>

</div>

---

**Dobot Nexus** is a contract-driven, PyTorch-native embodied AI codebase supporting **Vision-Language-Action (VLA)** training, inference, and real-robot deployment today, while establishing the shared foundation to grow into **World Models (WM)** and **World-Action Models (WAM)**.

Instead of coupling training loops, inference servers, and robot hardware to a single monolithic model repository, Dobot Nexus separates stable repository contracts (`core/`, `training/`, `inference/`) and shared data utilities (`data/`) from model-owned operators (`models/`), algorithm workflows (`algorithms/`), and reusable neural components (`modules/`). Policy runs managed by `BCTrainer` export **Schema v2 Artifacts** so offline evaluation, HTTP/WebSocket serving, and closed-loop real-robot execution restore the same model target, dimensions, data mappings, and declared training assets.

<p align="center">
  <img src="docs/assets/architecture.png" alt="Dobot Nexus Platform Architecture" width="96%">
</p>

## Why Dobot Nexus?

- **Zero-Registry, Contract-First Extensibility**: Point `model.target` in YAML to any internal or external class/factory whose `from_config` returns a `BaseVLAModule` (owning a `BaseDataAdapter` defined in `src/dobot_nexus/models/base.py`). Model-owned operators stay strictly isolated with no cross-model imports.
- **Unified Policy Train → Artifact → Serve Loop**: `BCTrainer` exports Schema v2 Artifacts that separate portable deployment weights/assets (`deployment/`) from optional distributed resume states (`resume/`). Inference restores the model target, dimensions, data mappings, and declared training assets directly from the Artifact (external `model.target` implementations still require their Python package at deployment).
- **Multi-Paradigm VLA Stack**: Implemented in `v1.0` with CPU contract tests for **Behavior Cloning (BC)**, **Long-Horizon Memory (`Pi0.5-Memory` / `Pi0-Memory`)**, and **Offline RL / Advantage-Conditioned Policies (`RECAP / ACP` for both Pi0.5 and Pi0)** with shared reusable Value networks (`modules/value/`).
- **Numerical & Security Hardening**: Explicit BF16/FP32 precision contracts ([`docs/precision.md`](docs/precision.md)), cross-rank NaN/Inf update guards, `weights_only=True` deserialization, opt-in trusted DCP resume, loopback-by-default HTTP/WebSocket serving with token auth required on non-loopback binds, HTTP session isolation, Memory WS per-connection history, and HMAC-SHA256 Robot TCP v2 transport ([`SECURITY.md`](SECURITY.md)).
- **Real-Robot Integration**: Includes **Dobot Dual-Arm 14D** (3-process WS + TCP v2 bridge), **ATOM D 18D** (documented PC2 single-host closed-loop folding setup with Home-start, `replay_seed` seed-preserving recomputation, up to 4 bridge rows within 2° of the final command of the preceding chunk plus separate 4° handoff seam checks, and interactive terminal control), and **ATOM W 0759 18D** hardware runtime.
- **Architectural Path to WM & WAM**: Active design package ([`docs/wm/`](docs/wm/README.md)) proposing how to extend Nexus's shared config loader, `Experiment`, `Runtime`, and tracking to **Wan2.2** video world models and later action-conditioned embodied dynamics toward WAM.

---

## Model, Paradigm & Embodiment Matrix

Pi0.5 and Pi0 expose separate `model.state_dim` and `model.action_dim` settings. In Pi0.5, `model.model_action_dim` defaults to 32 and must cover both public dimensions. Pi0 allows 1–32D for each public dimension and uses a fixed 32D internal width. For a Pi0.5 example with 34D state, 34D actions and a 64D internal width, see the [KBD pick recipe](examples/recipes/pi05_kbd_pick_0916_full34.yaml).

| Family / Model (`model.target`) | Paradigm & Training | Inference & Serving | Robot / Environment | Status | Configs & Docs |
| --- | --- | --- | --- | --- | --- |
| VLA · **Pi0.5**<br>`Pi05Model` | Behavior cloning (BC) with local or Accelerate/FSDP2 training, EMA and DCP resume | Torch offline, HTTP and OpenPI WebSocket (WS), with optional CUDA Graph | Dual-Arm 14D, ATOM D 18D, ATOM W 0759 18D | **Implemented** (`v1.0.0`) | [Train](examples/configs/train/pi05.yaml) · [Infer](examples/configs/infer/pi05.yaml) · [Guide](docs/pi05_training.md) |
| VLA · **Pi0.5-Memory**<br>`Pi05MemoryModel` | Long-horizon BC with cached history features from a frozen SigLIP encoder | Memory WS with a separate `MemorySession` per connection | Dual-Arm 14D | **Implemented** (`v1.0.0`) | [Train](examples/configs/train/pi05_memory.yaml) · [Infer](examples/configs/infer/pi05_memory.yaml) · [Memory guide](docs/pi05_memory.md) |
| VLA · **Pi0.5-RECAP**<br>`Pi05ReCapModel` | Offline RL. Train a Fusion value model (separate `.pt` checkpoint), label advantages, then train the advantage-conditioned policy (ACP) | Conditional policy offline, over HTTP or over OpenPI WS | Dual-Arm 14D | **Implemented** (`v1.0.0`) | [Value & labels](examples/configs/recap/pi05_offline.yaml) · [Train ACP](examples/configs/train/pi05_recap.yaml) · [Infer](examples/configs/infer/pi05_recap.yaml) · [RECAP guide](docs/recap/README.md) |
| VLA · **Pi0.5 RLToken**<br>`Pi05RLTokenModel` (Stage 1 token reconstruction and VLA training)<br>`RLTokenPolicy` (composed deployment) | Online actor–critic training uses RLinf/Ray for rollouts. Residual TD3 caches frozen features and prewarms the actor and twin critics offline (`local`). | Offline, HTTP and Pi0.5 OpenPI WS | Dual-Arm 14D policy serving. Rollouts use an external `RobotAgent` or a vectorized simulator adapter. | **Implemented** (`dev`) | [Stage 1](examples/configs/rltoken/stage1_pi05.yaml) · [`rlt_ac_fixed_v1`](examples/configs/rltoken/stage2.yaml) · [`rlt_td3_residual_v1`](examples/configs/rltoken/td3_online.yaml) · [Vector simulation](examples/configs/rltoken/stage2_simulation.yaml)<br>[Infer](examples/configs/infer/pi05_rltoken.yaml) · [Implementation](docs/rltoken_implementation.md) · [TD3 recipe](docs/rltoken_td3_recipe.md) |
| VLA · **Pi0**<br>`Pi0Model` | BC with local or Accelerate/FSDP2 training, EMA and DCP resume | Offline and HTTP | — | **Implemented** (`v1.0.0`) | [Train](examples/configs/train/pi0.yaml) · [Infer](examples/configs/infer/pi0.yaml) · [Guide](docs/pi0_training.md) |
| VLA · **Pi0-Memory**<br>`Pi0MemoryModel` | Long-horizon BC with cached history features from a frozen SigLIP encoder | Offline via `pi0.memory.infer`, with `MemorySession` for successive observations | — | **Implemented** (`v1.0.0`) | [Train](examples/configs/train/pi0_memory.yaml) · [Infer](examples/configs/infer/pi0_memory.yaml) · [Memory components](src/dobot_nexus/modules/memory/README.md) |
| VLA · **Pi0-RECAP**<br>`Pi0ReCapModel` | Offline RL with the same Fusion value, advantage labeling and ACP training steps as Pi0.5-RECAP | Conditional policy offline or over HTTP | — | **Implemented** (`v1.0.0`) | [Value & labels](examples/configs/recap/pi05_offline.yaml) · [Train ACP](examples/configs/train/pi0_recap.yaml) · [Infer](examples/configs/infer/pi0_recap.yaml) · [RECAP guide](docs/recap/README.md) |
| WM · **Wan2.2** | Proposed text/image-to-video flow matching with LoRA, starting with `TI2V-5B`, then dual-expert `I2V-A14B` | Planned offline generation, then an asynchronous job service | — | **In Design** | [Design](docs/wm/README.md) · [Pseudocode](docs/wm/PSEUDOCODE.md) |
| WAM · **World-action model** | Planned robot state and action conditioning for dynamics prediction | Planned offline rollout evaluation. Planning stays external. | — | **Roadmap** | [Action-conditioned dynamics plan](docs/wm/PLAN.md#7-生成服务与世界模型扩展) |

> **Verification scope.** CI runs CPU unit and contract tests for all implemented VLA rows. GPU training, FSDP2 scaling, CUDA Graph speedups, live RLinf/Ray execution and robot task success require verification on the target hardware.

### Supported Data & Robot Contracts

| Data / Robot | Contract | Configs & Docs |
| --- | --- | --- |
| **Datasets** | The shared reader accepts one camera storage format per LeRobot v2.1 dataset (JPEG/PNG in Parquet or Parquet with MP4). It uses upstream LeRobot for v3 video. Offline RECAP requires v2.1 metadata. The 14D recorder PKL converter writes v2.1 data for BC and supports RECAP success/intervention labels and `extra_fields`. | [Data guide](docs/getting_started/02_data.md) · [PKL converter](data_processing/README.md) |
| **Dobot Dual-Arm 14D** | The Pi0.5 WS launcher selects the protocol by Artifact target. `Pi05Model`, `Pi05ReCapModel` and `RLTokenPolicy` use OpenPI WS. `Pi05MemoryModel` uses Memory WS with per-connection history. The robot bridge uses TCP v2 with `msgpack` and HMAC-SHA256. | [WS launcher](examples/real_robot/start_policy_server.sh) · [Robot setup](examples/real_robot/dobot_dual_arm_14d/README.md) · [XTrainer 14D BC deployment](examples/recipes/infer/pi05_xtrainer14.yaml) |
| **ATOM D (18D)** | Single-host PC2 closed-loop T-shirt folding with Home-start and operator controls. Asynchronous chunk handoffs use prefetch and same-seed recomputation (`replay_seed`). | [Deployment guide](docs/robots/atom_d_inference.md) |
| **ATOM W 0759 (18D)** | The `atom18` layout uses pinned SDK, URDF and gains. The runtime checks live PC1 joint limits and calibration before taking control. Head modes are `hold` and `policy`. | [Robot setup](examples/real_robot/atom_w_0759/README.md) · [18D layout](examples/real_robot/shared/layouts/atom18.json) |
| **ATOM DH (24D)** | The 24D hardware contract specifies field order, units and SDK mapping for a matching hardware adapter. | [24D field specification](docs/robots/atom_dh_24d.md) |

---

<a id="从哪里开始"></a>
## Quickstart

### 1. Clone & Create a Model Environment

Package constraints: Python `>=3.10` (Python `3.11` used in CI) and PyTorch `2.10` (`torch>=2.10,<2.11`). For the GPU training/inference recipe below, use Linux with BF16-capable NVIDIA GPUs (CPU local execution and FP32 inference are also supported; see [`docs/environments.md`](docs/environments.md) and [`docs/robots/atom_d_inference.md`](docs/robots/atom_d_inference.md) for field-specific environments).

```bash
git clone https://github.com/dobotwam/dobot-nexus.git
cd dobot-nexus

# Create an isolated Pi0.5 environment (with HTTP serve + WebSocket extras)
python3.11 scripts/env/create_model_env.py --model pi05 --extra serve --extra websocket
source .venvs/pi05/bin/activate
python scripts/env/check_model_env.py --model pi05 --extra serve --extra websocket
```

Or install directly into an existing compatible environment using recommended extras (`pi05`, `pi0`, `accelerate`, `serve`, `websocket`, `tensorboard`, `tracking`, `legacy-data`, `dev`; `openpi` is also retained as a compatibility alias for `websocket`):

```bash
pip install -e ".[pi05,accelerate,serve,websocket]"
```

### 2. Train a Pi0.5 BC Policy & Monitor with TensorBoard

The default `examples/configs/train/pi05.yaml` expects a 14D LeRobot dataset mapped to the three required camera slots (`base`, `left_wrist`, `right_wrist`); use `model.state_dim`, `model.action_dim`, and `data.field_mapping` to remap other datasets (if either public vector exceeds the default internal width of 32, also increase `model.model_action_dim`, e.g., `64` in the shipped 34D recipe). `examples/train.sh` launches a single process for 1 GPU or `torch.distributed.run` for multiple GPUs, and the template's `runtime.launcher: auto` resolves to `local` (1 process) or `accelerate` with FSDP2 (multi-process).

```bash
# Multi-GPU (or single-GPU via --gpus 0) Pi0.5 BC training
bash examples/train.sh \
  --config examples/configs/train/pi05.yaml \
  --gpus 0,1 \
  --run-name pi05_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# Or invoke the installed CLI directly (single process, matching run name)
dobot-nexus train --config examples/configs/train/pi05.yaml \
  exp.name=pi05_demo \
  data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch
```

Training templates enable TensorBoard by default. Launch the dashboard on `127.0.0.1:6006`:

```bash
dobot-nexus tensorboard --logdir runs --port 6006
```

### 3. Run Offline Inference or Start the Loopback HTTP Policy Server

For ordinary Pi0.5 BC / RECAP and Pi0 BC / RECAP policy Artifacts, pass a run directory, `latest_deployment.txt` pointer, or `step_XXXXXXXX` directory (`Pi0.5-Memory` uses its dedicated session-history WebSocket server, and `Pi0-Memory` uses `python -m dobot_nexus.models.pi0.memory.infer --config examples/configs/infer/pi0_memory.yaml --input ... --output ...` or `MemorySession`):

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
```

Equivalent direct CLI commands (add `CUDA_VISIBLE_DEVICES=0` / `runtime.device=cuda` for wrapper parity):

```bash
dobot-nexus infer --config examples/configs/infer/pi05.yaml \
  --input /path/to/observation.npz --output actions.npz \
  model.artifact=runs/pi05_demo/checkpoints/latest_deployment.txt runtime.device=cuda

dobot-nexus serve --config examples/configs/infer/pi05.yaml \
  model.artifact=runs/pi05_demo/checkpoints/latest_deployment.txt runtime.device=cuda
```

### 4. Deploy to a Real Robot

- **Step-by-step Pi0.5 onboarding (5 guides, including the 18D T-shirt folding training guide in [§3.8](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务))**: [`01_environment.md`](docs/getting_started/01_environment.md) → [`02_data.md`](docs/getting_started/02_data.md) → [`03_training.md`](docs/getting_started/03_training.md) → [`04_inference.md`](docs/getting_started/04_inference.md) → [`05_deployment.md`](docs/getting_started/05_deployment.md).
- **ATOM D 18D closed-loop folding**: [`docs/robots/atom_d_inference.md`](docs/robots/atom_d_inference.md) (`./examples/real_robot/atom_d/run_atom_d.sh`, deployment recipe: [`examples/recipes/infer/pi05_atom18.yaml`](examples/recipes/infer/pi05_atom18.yaml)).
- **Dobot Dual-Arm 14D (BC / Memory / RECAP)**: [`examples/real_robot/dobot_dual_arm_14d/README.md`](examples/real_robot/dobot_dual_arm_14d/README.md).

---

## Architecture

### Repository Layout

```text
dobot-nexus/
├── src/dobot_nexus/
│   ├── cli/                   # Unified CLI: train / infer / serve / tensorboard
│   ├── core/                  # Config resolution, contracts, Experiment, Schema v2 Artifacts
│   ├── data/                  # Shared LeRobot readers, image conversion, observation IO, stats & cache
│   ├── training/              # BCTrainer, Local/Accelerate/FSDP2 runtime, EMA, DCP resume, tracking
│   ├── inference/             # InferencePolicy, PolicySession, HTTP/WS servers, security guards
│   ├── algorithms/recap/      # Returns, advantages, offline Value training & dataset labeling
│   ├── algorithms/rltoken/    # Token, actor/critic, replay and online training
│   ├── runtime/               # Execution contracts, in-process local/ and optional RLinf ray/ backends
│   ├── modules/value/         # Reusable Fusion value networks, distributions & losses
│   └── models/                # BaseVLAModule/BaseDataAdapter contract + isolated models (pi05/, pi0/)
├── data_processing/           # Dobot dual-arm 14D recorder PKL -> LeRobot v2.1 converter
├── examples/                  # Train/infer YAML configs, task recipes, real-robot & ATOM runtimes
├── scripts/                   # Model venv builders/checkers and wheel packaging smoke test
├── docs/                      # Getting started, model/precision guides, robot contracts & WM design
└── tests/                     # Fast CPU contract, security, packaging & entrypoint unit tests
```

### Extending the Platform (`model.target`)

New VLA models implement `BaseVLAModule` (owning a `BaseDataAdapter`) from `src/dobot_nexus/models/base.py`—inside `src/dobot_nexus/models/<name>/` or in any external Python package—and plug into `BCTrainer`, `ArtifactManager`, and the generic `InferencePolicy` / HTTP server via YAML:

```yaml
model:
  target: my_pkg.modeling_custom:CustomVLAModel
  state_dim: 18
  action_dim: 18
  action_horizon: 50
  precision: bf16
```

Each policy checkpoint saved by `BCTrainer` under `runs/<exp_name>/checkpoints/step_XXXXXXXX/` uses **Schema v2 Artifact** separation (RECAP offline Value training writes its own separate `.pt` checkpoint):

```text
step_XXXXXXXX/
├── manifest.yaml               # model.target, specs, asset manifest, resume status (ready/disabled/pruned); model-supplied metadata (e.g., Pi0.5 numerical profile)
├── config_resolved.yaml        # Fully resolved training configuration snapshot
├── deployment/
│   ├── pytorch/full_weights.pt # Exported deployment weights
│   ├── nexus/full_weights.pt   # Optional (model-dependent; built-in Pi0 / Pi0.5 do not export this file)
│   ├── memory/vision.npz       # Optional (Pi0.5-Memory / Pi0-Memory frozen vision encoder only)
│   └── assets/                 # Conditional (created when a model declares assets such as norm_stats or tokenizer)
└── resume/                     # Optional (omitted if resume_limit=0 or pruned by retention): DCP shards, trainer v3, per-rank RNG
```

At inference time, `InferencePolicy` restores the target, dimensions, data mappings, declared assets (`OPENPI_TOKENIZER_PATH` can override the Pi0.5 tokenizer), and Pi0.5 numerical profile; inference compute/parameter precision and outer `autocast` are chosen at launch, and robot clients must match training camera geometry. See [`docs/nexus_architecture_and_integration_guide.md`](docs/nexus_architecture_and_integration_guide.md), [`docs/code_integration_and_change_rules.md`](docs/code_integration_and_change_rules.md), and [`AGENTS.md`](AGENTS.md) for strict module ownership rules.

---

## World Models (WM) & World-Action Models (WAM)

Dobot Nexus plans to expand beyond reactive VLA policies toward a unified **VLA + WM / WAM** platform. The design specification lives under [`docs/wm/`](docs/wm/README.md) (**status: design draft, not yet implemented — no WM CLI or runnable code yet**):

1. **Layer 1 — Video World Model Foundation (Wan2.2, Proposed)**:
   - Proposes WM contracts and componentized multi-part Artifacts (DiT, VAE, text encoder, LoRA / dual-expert checkpoints) while reusing Nexus's shared config loader, `Experiment`, `Runtime` (Local / Accelerate / FSDP), seeding, and TensorBoard/W&B tracking.
   - Recommends starting with **Wan2.2 TI2V-5B** (single DiT) followed by **I2V-A14B** (high/low-noise dual experts), beginning with offline generation before adding an asynchronous job server, built on a physical-timestamp video clip contract (`RGB uint8[B,T,H,W,3]`, true `timestamps` & `fps`, episode-level split isolation).
2. **Layer 2 — Action-Conditioned Dynamics & Longer-Term WAM Direction**:
   - Plans action-conditioned embodied future prediction $p(o_{t+1:t+H} \mid o_{\le t}, s_t, a_{t:t+H}, \text{prompt})$ with explicit frame-interval action alignment and offline rollout evaluation (explicitly keeping closed-loop planning/control outside first-release WM scope), establishing the building blocks for future **World-Action Models (WAM)**.

Explore the WM design package:
- [`docs/wm/README.md`](docs/wm/README.md) — Scope and status summary
- [`docs/wm/PLAN.md`](docs/wm/PLAN.md) — Proposed architecture, interfaces, phased delivery, and acceptance criteria
- [`docs/wm/PSEUDOCODE.md`](docs/wm/PSEUDOCODE.md) — Proposed data, training, generation, and Artifact call chains
- [`docs/wm/SOURCES.md`](docs/wm/SOURCES.md) — Reviewed upstream Wan2.2 file snapshots and SHA-256 log

---

## Security, Precision & Quality Verification

- **Deployment & Deserialization Security ([`SECURITY.md`](SECURITY.md))**:
  - HTTP and WebSocket servers bind to loopback (`127.0.0.1`) by default (on loopback, requests are allowed without a bearer token when `NEXUS_POLICY_TOKEN` is unset). Binding non-loopback interfaces requires a ≥32 UTF-8 byte `NEXUS_POLICY_TOKEN` (`Authorization: Bearer <token>`); `/healthz` is always public.
  - HTTP `/sessions` issues isolated random session capabilities (900-second / 15-minute idle TTL, up to 16 live sessions, 8 MiB request body limit, serialized model calls; explicit `/predict` `options.num_steps` overrides are bounded to `1–100`). WebSocket bounds incoming and outgoing messages to 32 MiB; Memory WS isolates per-connection history, whereas ordinary BC/RECAP WS shares one prediction handler and seed counter across connections.
  - Robot TCP v2 (`examples/real_robot/dobot_dual_arm_14d/_runtime/wire.py`) enforces `msgpack` + mutual nonce + sequence numbers + HMAC-SHA256 (`NEXUS_ROBOT_TOKEN`) with no pickle fallback. Authentication does not encrypt payloads—use an encrypted tunnel or VPN across untrusted networks.
  - Deployment `.pt` weights and training state v3 sidecars use `torch.load(..., weights_only=True)`; exact PyTorch DCP resume is opt-in via `train.trust_resume_checkpoint=true`. Treat YAML configs, `model.target` Python packages, Artifacts, DCP checkpoints, and recorder PKL files as trusted inputs.
- **Precision Contract ([`docs/precision.md`](docs/precision.md))**:
  - Pi0/Pi0.5 default to BF16 compute with FP32 master parameters and Adam states during training; inference defaults to BF16 parameters with explicit `model.inference_parameter_precision` and `runtime.autocast` (`auto` / `"off"`) controls.
- **CPU Contract Tests & Wheel Verification**:

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
python -m compileall -q src tests scripts examples/real_robot
python scripts/check_wheel.py
```

---

<a id="进阶参考"></a>
## Documentation Hub

| Category | Document | Scope |
| --- | --- | --- |
| **Getting Started** | [01 Environment](docs/getting_started/01_environment.md) · [02 Data](docs/getting_started/02_data.md) · [03 Training](docs/getting_started/03_training.md) · [04 Inference](docs/getting_started/04_inference.md) · [05 Deployment](docs/getting_started/05_deployment.md) | End-to-end Pi0.5 BC walkthrough, LeRobot v2.1 checks, and [18D T-shirt folding training (§3.8)](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务) |
| **Models & Precision** | [Pi0.5 Training & Deploy](docs/pi05_training.md) · [Pi0 Training & Infer](docs/pi0_training.md) · [Precision Matrix](docs/precision.md) · [Environments](docs/environments.md) | Data semantics, normalization, FSDP2, resume, compilation, dtype boundaries, and venvs |
| **Algorithms & Memory** | [Pi0.5 Memory](docs/pi05_memory.md) · [RECAP / ACP](docs/recap/README.md) · [Data Conversion](data_processing/README.md) | History feature store, offline Value + advantage labeling, and Dobot 14D PKL → LeRobot conversion |
| **World Models (WM/WAM)** | [WM Overview](docs/wm/README.md) · [WM Plan](docs/wm/PLAN.md) · [Pseudocode](docs/wm/PSEUDOCODE.md) · [Sources](docs/wm/SOURCES.md) | Proposed WM/Wan2.2 architecture draft and embodied dynamics design |
| **Real-Robot & Recipes** | [Real-Robot Index](examples/real_robot/README.md) · [ATOM D 18D Inference](docs/robots/atom_d_inference.md) · [ATOM W 0759](examples/real_robot/atom_w_0759/README.md) · [ATOM DH 24D](docs/robots/atom_dh_24d.md) · [Dual-Arm 14D](examples/real_robot/dobot_dual_arm_14d/README.md) · [Task Recipes](examples/recipes/README.md) · [ATOM Deployment Recipe](examples/recipes/infer/pi05_atom18.yaml) · [All Examples](examples/README.md) | Robot launchers, hardware contracts, USB/Button/KBD training recipes, and ATOM 18D deployment recipe |
| **Engineering & Governance** | [Architecture Guide](docs/nexus_architecture_and_integration_guide.md) · [Integration Rules](docs/code_integration_and_change_rules.md) · [AGENTS.md](AGENTS.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [Tests Guide](tests/README.md) | Module boundaries, contribution workflow, security boundaries, and CPU contract tests |

---

## Roadmap

<p align="center">
  <img src="docs/assets/capability-map.png" alt="Dobot Nexus Capability and Evolution Roadmap" width="96%">
</p>

- **`v1.0` (Implemented)**: Pi0.5 (BC / Memory / RECAP) and Pi0 (BC / Memory / RECAP, 1–32D) training & inference, Schema v2 Artifacts, TensorBoard/W&B tracking, security & precision hardening, CPU contract & wheel CI workflow, Dual-Arm 14D & ATOM 18D real-robot runtimes.
- **Near-Term VLA Enhancements**: Configurable `zscore`/`quantile` state-action normalization for Pi0 (tracked in [`TODO.md`](TODO.md)) and formal converter support for raw 18D frame-wise collection data.
- **Next Milestone — WM & WAM Direction**: Implement core WM contracts and proposed Wan2.2 (`TI2V-5B` / `I2V-A14B`) training & generation pipeline, add action-conditioned embodied dynamics prediction, and evolve toward unified World-Action Models (WAM).

## License & Provenance

Dobot Nexus is licensed under the **[Apache License 2.0](LICENSE)**.

- Third-party and Dobot provenance notices are recorded in [`NOTICE`](NOTICE), [`src/dobot_nexus/algorithms/recap/NOTICE.md`](src/dobot_nexus/algorithms/recap/NOTICE.md), and [`examples/real_robot/atom_common/NOTICE.md`](examples/real_robot/atom_common/NOTICE.md).
- Model-owned Apache-2.0 operator adaptations are attributed in [`src/dobot_nexus/models/pi05/torch_core/NOTICE.md`](src/dobot_nexus/models/pi05/torch_core/NOTICE.md) and [`src/dobot_nexus/models/pi0/training/vendor/rlinf_core/NOTICE.md`](src/dobot_nexus/models/pi0/training/vendor/rlinf_core/NOTICE.md).
- Downloaded pretrained weights, datasets, hardware SDKs, and external Python dependencies remain subject to their respective licenses.
