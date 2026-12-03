# Dobot Nexus

<p align="center">
  <strong>开放式模块化具身智能基础设施 —— 多范式 VLA 现已就绪 · 世界模型（WM）设计中 · 世界-动作模型（WAM）演进路线</strong>
</p>

<p align="center">
  <strong>简体中文</strong> &nbsp;｜&nbsp; <a href="README.md">English</a>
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
  <a href="#-新闻">新闻动态</a> &nbsp;｜&nbsp;
  <a href="#-能力矩阵">能力矩阵</a> &nbsp;｜&nbsp;
  <a href="#-快速开始">快速开始</a> &nbsp;｜&nbsp;
  <a href="docs/rltoken_implementation.md">RLToken</a> &nbsp;｜&nbsp;
  <a href="docs/rtc.md">VLA RTC 指南</a> &nbsp;｜&nbsp;
  <a href="docs/groot.md">GR00T-N1.7</a> &nbsp;｜&nbsp;
  <a href="#-文档中心">文档中心</a> &nbsp;｜&nbsp;
  <a href="SECURITY.md">安全边界</a>
</p>

<p align="center">
  <img src="docs/assets/architecture.png" alt="Dobot Nexus 平台架构" width="96%">
</p>

## 📖 目录
- [简介](#-简介)
- [新闻](#-新闻)
- [能力矩阵](#-能力矩阵)
- [安装](#%EF%B8%8F-安装)
- [快速开始](#-快速开始)
- [平台架构与产物协议](#%EF%B8%8F-平台架构与产物协议)
- [世界模型（WM）与 WAM](#-世界模型wm与-wam)
- [安全、精度与工程验证](#-安全精度与工程验证)
- [文档中心](#-文档中心)
- [路线图](#%EF%B8%8F-路线图)
- [许可证与来源声明](#%EF%B8%8F-许可证与来源声明)

---

## 📝 简介

🍲 **Dobot Nexus** 是一个契约驱动、原生 PyTorch 的具身智能训练、推理与真机部署框架。平台现已打通主流 **VLA（Vision-Language-Action）** 基础模型在**行为克隆（BC）**、**长时序历史记忆（Memory）**、**离线强化学习 / 优势条件策略（RECAP / ACP）**、**残差与在线强化学习（`RLToken`）**、**训推一体化实时动作分块（RTC）**以及**多本体真机闭环控制**上的全链路能力，同时正构建向 **WM（World Models）** 与 **WAM（World-Action Models）** 演进的统一底座。

🍔 区别于将训练循环、推理服务与特定硬件强耦合的单体模型仓库，Dobot Nexus 将稳定的平台公共契约（`core/`、`training/`、`inference/`、`runtime/`）与共享数据层（`data/`）同完全隔离的模型自有算子（`models/pi05/`、`models/pi0/`、`models/groot/`）、算法管线（`algorithms/recap/`、`algorithms/rltoken/`）及可复用组件（`modules/rtc/`、`modules/memory/`、`modules/value/`、`modules/serving/`）严格解耦。训练产出的检查点统一封装为自包含 **Schema v2 Artifact**，保障离线评测、HTTP/WebSocket 服务与真机闭环自动恢复一致的模型目标、公开维度、数据编解码器与锁定资产。

**为什么选择 Dobot Nexus？**

- 🍎 **多模型 VLA 生态**：原生 PyTorch 支持 **Pi0.5**（独立配置公开状态/动作维度，如 [34 维 KBD 抓取配方](examples/recipes/pi05_kbd_pick_0916_full34.yaml)）、**Pi0**（`1–32D`）与 **GR00T-N1.7**（`1–132D` 多本体投影器 + Qwen3-VL 层截断适配），基于零注册表的 YAML `model.target`（`BaseVLAModule` + `BaseDataAdapter`）支持任意仓内/仓外模型平滑接入。
- 🍊 **全谱系后训练与在线 RL 算法栈**：统一支持流匹配 **BC**、**FrameSample 长时序记忆**（冻结 SigLIP 特征库 + 零初始化历史调制）与**离线 RL（`RECAP / ACP`）**，并原生内置 **Pi0.5 `RLToken`**（第一阶段瓶颈 Token 重建 + 第二阶段 `rlt_td3_residual_v1` 离线特征缓存预热与三角色 `Env`–`Rollout`–`Learner` 在线 RL，基于解耦 `runtime/local` 与按需加载的 `runtime/ray` RLinf 后端，并通过 **`O(1)` `_IndexedRing` 环形回放池**与单遍 `residual_batch()` 拼批大幅提速）。
- ⚡ **训推一体化 RTC 与低时延推理加速**：模型无关的 `modules/rtc/` 同时提供**训练期动作前缀条件化（TTAC）**、**$\Pi\text{GDM}$ 伪逆引导去噪**、通用动作块软掩码融合、带 P95 时延自适应估计的后台异步预取会话 **`AsyncPolicySession`**，以及跨动态延迟复用的有界 **CUDA Graph** 重放（`TorchPi05Engine`、`TorchPi0Engine`、`FrozenVisionEngine`）。
- 🥥 **分布式训练与权重生命周期优化**：多卡默认启用 **PyTorch FSDP2**（兼容 `local`、`DDP`、`FSDP1` 及 `runtime/ray` 三角色物理卡放置），严格执行 **BF16 计算 + FP32 主参数**精度契约；通过 **Schema v2 `deployment/` 与 `resume/` 分离**（`resume_limit` 裁剪）、**`SHA-256` 密封 `rltoken/features` 剔除训练期 `token_decoder.*`（每份部署产物瘦身 `-453 MB`）配合 POSIX 硬链接零拷贝复用与指针优先的 `keep_last_checkpoints` / `keep_last_deployments` 安全轮转**，以及 CPU `meta` 张量按需物化加载，兼顾显存与磁盘效率。
- 🍓 **100% 自包含离线部署产物**：Schema v2 Artifact 统一打包部署权重、解析快照、归一化统计量、分词器/处理器及冻结视觉/RL 特征包，内置 `manifest.yaml` 一致性防呆校验，脱离训练环境即可离线启动。
- 🤖 **生产级真机运行时与安全边界**：内置 **Dobot 双臂 14D**（支持 `Pi05Model`、`Pi05ReCapModel`、`RLTokenPolicy` 与 `Pi05MemoryModel`）、**ATOM D 18D**（PC2 单机双臂叠衣闭环）与 **ATOM W 0759 18D** 真机部署链路；全栈默认回环绑定、非回环强制 Token 鉴权、`weights_only=True` 安全反序列化及 `msgpack` + HMAC-SHA256 Robot TCP v2 通信协议（[`SECURITY.md`](SECURITY.md)）。
- 🍉 **面向 WM 与 WAM 的演进蓝图**：提供完整世界模型设计包（[`docs/wm/`](docs/wm/README.md)），规划在复用统一配置、`Experiment`、`Runtime` 与监控底座的基础上接入 **Wan2.2** 视频生成与动作条件具身动力学预测。

---

## 🎉 新闻

- 🔥 **2026.12.01**：**原生 GR00T-N1.7 全栈适配（`BC` / `Memory` / `RECAP`）**正式合入 `dev`！支持 Qwen3-VL 层截断、多本体投影器（`1–132D`）、零初始化 FrameSample DiT 历史调制与单次历史 KV 缓存、单次图像编码双路 RECAP 条件路由、CPU `meta` 张量按需权重物化（共享词表去重与分片 `safetensors` 流式读取），以及 Blackwell B300（`sm_103`，`head_dim=72`）cuDNN SDPA 自动探测回退。详见 [GR00T 训推指南](docs/groot.md) 与 [配置模板](examples/configs/train/groot.yaml)。
- 🔥 **2026.12.01**：**VLA 通用实时动作分块（`RTC`）训推框架与双模型 CUDA Graph 加速**正式合入 `dev`！新增 `modules/rtc/` 与共享 `TorchSamplerEngine`，支持训练期动作条件化（**TTAC**，含全局有效 token 梯度等权缩放）、推理期 **$\Pi\text{GDM}$ 伪逆引导去噪**、通用动作软融合、带 P95 延迟自适应估计的后台重叠推理 **`AsyncPolicySession`**，以及 `Pi0.5` 与 `Pi0` 动态延迟单图复用 **CUDA Graph**。详见 [VLA RTC 指南](docs/rtc.md)。
- 🔥 **2026.11.30**：**Pi0.5 `RLToken` 残差/在线强化学习、解耦 `runtime/ray` 后端、Replay 性能优化与硬链接权重轮转**正式合入 `dev`！
  - **多阶段残差与在线 RL**：打通第一阶段瓶颈 Token 联合重建（`Pi05RLTokenModel`）、第二阶段 `rlt_td3_residual_v1`（Pre-clip 有界残差 Actor、双 Q Critic、已知成功行为锚定、离线特征缓存与联合预热、三角色 `Env`–`Rollout`–`Learner` 在线闭环与向量化仿真），以及组合策略 `RLTokenPolicy` 在离线 CLI、HTTP 与双臂 14D OpenPI WebSocket 上的无缝部署。
  - **Runtime 解耦与 Replay 性能优化**：将在线执行层下沉至 `runtime/`（`local/` 进程内后端 + 按需延迟加载的 `ray/` RLinf 后端，持久化与权重应用双通道 ACK 隔离）；回放池升级为 **`O(1)` 索引环形视图（`_IndexedRing`）**（支持 `uniform` 与 `demo_joint_50`）、只读视图采样、单遍 `residual_batch()` 拼批，并强化 LeRobot v2.1 Parquet 回合行边界校验。
  - **权重体积与安全轮转优化**：运行期 `SHA-256` 密封 `rltoken/features` 并剥离纯训练态 `token_decoder.*` 权重（**单份部署包减重 `-453 MB`**），跨步部署默认通过 POSIX **hardlink** 零拷贝复用特征包、仅增量导出 Actor 权重，并提供指针优先锁定的 `train.keep_last_checkpoints` / `train.keep_last_deployments` 自动清理。详见 [RLToken 实现说明](docs/rltoken_implementation.md)、[残差 TD3 配方](docs/rltoken_td3_recipe.md) 与 [资源与轮转管理](docs/rltoken_resource_management.md)。
- 🎁 **2026.11.24**：**模型无关公共模块抽离（`modules/memory`、`modules/serving`）与推理输出快照加固**：抽离跨模型复用的 FrameSample 记忆运行时、OpenPI/Memory WebSocket 服务适配器及分位数/图像共享编解码组件，并加固锁内策略输出快照与多卡 CUDA 流同步。

<details><summary>更多历史动态</summary>

- 🎁 **2026.11.24**：**`Pi0-Memory` 与 `Pi0-RECAP`（`1–32D`）、Artifact 路径锁定及 WM 设计草案上线**：为 `Pi0` 补齐长时序历史记忆与 RECAP 优势条件训练/推理支持，固化 Artifact 声明资产解析与续训元数据校验，并发布 [`docs/wm/`](docs/wm/README.md) 世界模型架构草案。
- 🎁 **2026.11.19**：**ATOM 18D 与 Dobot 双臂 14D 真机运行时合入**：发布 `ATOM D 18D` PC2 单机闭环双臂叠衣链路（支持 `replay_seed` 异步预取重叠换段与接缝校验）、`ATOM W 0759 18D` 运行时、终端交互控制（`Enter` / `h` / `Ctrl+C`）及双臂 14D 部署配方。详见 [ATOM D 推理指南](docs/robots/atom_d_inference.md)。
- 🎁 **2026.11.16**：**数值精度矩阵、显式 Autocast 与 CUDA Graph 精度隔离**：新增 `runtime.autocast` 与 `model.inference_parameter_precision` 显式控制，打通 `torch.compile` 算子精度保持、CUDA Graph AMP 权重缓存隔离及 FP32 采样噪声一致性（[`docs/precision.md`](docs/precision.md)）。
- 🎉 **2026.11.15**：**`Dobot Nexus v1.0.0` 基线版本发布**：确立 `BaseVLAModule` / `BaseDataAdapter` 契约、Schema v2 `deployment/` 与 `resume/` 产物分离（`resume_limit` 保留裁剪且无冗余 JAX 权重导出）、默认 **FSDP2** `BCTrainer` 与确定性 DCP 恢复、`Pi0.5`（`BC` / `Memory` / `RECAP` + `TorchPi05Engine` CUDA Graph）与 `Pi0`（`BC`）、通用 `Fusion` Value 组件（`modules/value/`）、LeRobot v2.1/v3 数据层及 CPU 契约 + Wheel CI。
</details>

---

## ✨ 能力矩阵

图例说明：✅ `dev` 已支持 · 🧩 扩展接口就绪 · 🚧 设计阶段（`docs/wm/`） · 📅 路线图规划 · ➖ 不适用

### 1. 模型 × 训练范式支持矩阵

| 模型家族 | 公开状态 / 动作维度 | 行为克隆（BC） | 长时序记忆（Memory） | 离线 RL（`RECAP / ACP`） | 残差 / 在线 RL（`RLToken`） | 训练期 RTC（`TTAC`） | 当前状态 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **[Pi0.5](docs/pi05_training.md)** (`Pi05Model` / `Pi05RLTokenModel`) | 独立可配（默认 `32D`，如 [34D 配方](examples/recipes/pi05_kbd_pick_0916_full34.yaml)） | [✅](examples/configs/train/pi05.yaml) | [✅](examples/configs/train/pi05_memory.yaml) | [✅](examples/configs/train/pi05_recap.yaml) | [✅ 第一阶段](examples/configs/rltoken/stage1_pi05.yaml) · [✅ TD3](examples/configs/rltoken/td3_online.yaml) | [✅](examples/configs/train/pi05_rtc.yaml) | `v1.0+` (`dev`) |
| **[Pi0](docs/pi0_training.md)** (`Pi0Model`) | `1–32D`（内部宽度固定 `32D`） | [✅](examples/configs/train/pi0.yaml) | [✅](examples/configs/train/pi0_memory.yaml) | [✅](examples/configs/train/pi0_recap.yaml) | ➖ | [✅](examples/configs/train/pi0_rtc.yaml) | `v1.0+` (`dev`) |
| **[GR00T-N1.7](docs/groot.md)** (`GrootModel`) | `1–132D`（多本体投影器） | [✅](examples/configs/train/groot.yaml) | [✅](examples/configs/train/groot_memory.yaml) | [✅](examples/configs/train/groot_recap.yaml) | 🧩 (`encode_features`) | ➖ *(推理 `blend` ✅)* | `dev` |
| **[Fusion Value](docs/recap/README.md)** (`modules/value`) | 图像 + 语言 + 状态 | ➖ | ➖ | [✅](docs/recap/README.md) *(价值评估与标注)* | ➖ | ➖ | `v1.0+` (`dev`) |
| **[Wan2.2](docs/wm/README.md)** (`TI2V-5B` / `I2V-A14B`) | 视频 `RGB[B,T,H,W,3]` | 🚧 *(流匹配生成设计)* | ➖ | ➖ | ➖ | ➖ | [设计阶段](docs/wm/README.md) |
| **Embodied WAM** | 视频 + 状态 + 动作 | 📅 | 📅 | 📅 | 📅 | 📅 | 路线图 |

### 2. 分布式训练运行时与权重优化矩阵

| 训练任务 / 方法 | 单卡（`local`） | 多卡 `DDP` / `FSDP1` / `ray` | `FSDP2`（默认） | `BF16` 计算 + `FP32` 主权重 | EMA 与确定性续训 | 梯度检查点 | 性能加速与权重生命周期优化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **[行为克隆（`BC`）](docs/getting_started/03_training.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | [✅](docs/precision.md) | ✅ (EMA + DCP) | ✅ | ✅（`deployment/` 与 `resume/` 分离 + `resume_limit` + GR00T CPU `meta` 加载） |
| **[长时序记忆（`Memory`）](docs/pi05_memory.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | ✅ | ✅ (EMA + DCP) | ✅ | ✅（内嵌冻结 `vision.npz` + `SHA-256` 清单锁定） |
| **[RECAP（`Fusion` + `ACP`）](docs/recap/README.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ *(ACP)* | ✅ | ✅ | ✅ *(ACP)* | ✅（独立 Critic `.pt`、`n_step` 强校验与 B300 `sm_103` SDPA 探测回退） |
| **[RLToken 第一阶段（`Token`）](docs/rltoken_implementation.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | ✅ | ✅ (EMA + DCP) | ✅ | ✅（FSDP 安全导出 + 剥离 `token_decoder.*` 单包减重 `-453 MB`） |
| **[RLToken 第二阶段（`TD3` / `AC`）](docs/rltoken_td3_recipe.md)** | ✅ *(缓存/预热/本地)* | [✅](docs/rltoken_resource_management.md) (`runtime/ray` RLinf 三角色) | ➖ *(三角色独立卡)* | ✅ | ✅ *(Learner + Replay 日志)* | ➖ | ✅（`O(1)` `_IndexedRing` 采样、`SHA-256` 密封硬链接复用与 `keep_last_*` 轮转） |
| **[训练期 RTC（`TTAC`）](docs/rtc.md)** | ✅ | ✅ (`DDP`/`FSDP1`) | ✅ | ✅ | ✅ (EMA + DCP) | ✅ | ✅（跨步/跨卡全局有效 token 梯度等权归一化） |

### 3. 推理加速、实时分块（RTC）与服务部署矩阵

| 策略变体 | 离线 CLI | HTTP 服务 (`/predict`, `/act`) | WebSocket (`OpenPI` / `Memory`) | `torch.compile` / `CUDA Graph` | 原生 RTC (`prefix` / `guided` $\Pi\text{GDM}$) | 通用 `blend` 软融合与异步队列 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pi0.5** (`BC` / `RECAP`) | [✅](examples/configs/infer/pi05.yaml) | ✅ | ✅ (`OpenPI`) | ✅（`TorchPi05Engine` 动态延迟单图重放） | [✅](examples/configs/infer/pi05_rtc.yaml) | ✅（含 `AsyncPolicySession`） |
| **Pi0.5-RLToken** (`RLTokenPolicy`) | [✅](examples/configs/infer/pi05_rltoken.yaml) | ✅ | ✅ (`OpenPI` 组合部署) | ✅ *(冻结 Pi0.5 特征提供者)* | ➖ | ➖ *(定长块同步执行)* |
| **Pi0.5-Memory** | ➖ *(WS)* | ➖ | [✅](examples/configs/infer/pi05_memory.yaml) (`MemoryWS`) | ✅（`TorchPi05Engine` + `FrozenVisionEngine`） | ✅ *(同步 `MemorySession`)* | ✅ *(同步重叠)* |
| **Pi0** (`BC` / `RECAP`) | [✅](examples/configs/infer/pi0.yaml) | ✅ | ✅ (`OpenPI`) | ✅（`TorchPi0Engine` 动态延迟单图重放） | [✅](examples/configs/infer/pi0_rtc.yaml) | ✅（含 `AsyncPolicySession`） |
| **Pi0-Memory** | [✅](examples/configs/infer/pi0_memory.yaml) | ➖ | ✅ (`MemoryWS`) | ✅（`TorchPi0Engine` + `FrozenVisionEngine`） | ✅ *(同步 `MemorySession`)* | ✅ *(同步重叠)* |
| **GR00T-N1.7** (`BC` / `RECAP`) | [✅](examples/configs/infer/groot.yaml) | ✅ | ✅ (`OpenPI`) | ➖ *(SDPA / Flash)* | ➖ | ✅（`blend` + `AsyncPolicySession`） |
| **GR00T-Memory** | [✅](examples/configs/infer/groot_memory.yaml) | ➖ | ✅ (`MemoryWS`) | ✅（`FrozenVisionEngine` + 历史 KV 缓存） | ➖ | ✅ *(同步 `blend` 重叠)* |

### 4. 数据格式、仿真与真机本体支持矩阵

| 层级 / 本体 | 维度与通信协议 | 已适配策略 | 核心特性与安全防呆 | 参考文档 |
| :--- | :--- | :--- | :--- | :--- |
| **LeRobot 数据集与转换器** | `v2.1`（Parquet 内嵌图像或 MP4）、`v3` 委托视频读取；Dobot 14D PKL → `v2.1` | 全部 VLA（离线 `RECAP` 与 `RLToken` 回合切分校验 `v2.1`） | Parquet 行边界强校验、禁用嵌套媒体自动解码、`quantile`/`zscore` 统计校验、RECAP 成败与干预标签 | [`02_data.md`](docs/getting_started/02_data.md)、[`data_processing/`](data_processing/README.md) |
| **Dobot 双臂 14D** | 14D 双臂 WS（[`start_policy_server.sh`](examples/real_robot/start_policy_server.sh)）+ Robot TCP v2 | `Pi05Model`、`Pi05ReCapModel`、`RLTokenPolicy`（`OpenPI WS`）；`Pi05MemoryModel`（`Memory WS`） | 按 Artifact 目标自动路由 WS 协议、`msgpack` + 双向 nonce + `HMAC-SHA256`、[XTrainer 14D 配方](examples/recipes/infer/pi05_xtrainer14.yaml) | [`dobot_dual_arm_14d`](examples/real_robot/dobot_dual_arm_14d/README.md) |
| **RLToken 在线采集与向量仿真** | `Env` / `Rollout` / `Learner` 三角色执行（`runtime/local` 或 `runtime/ray`） | `RLTokenPolicy`（[`stage2.yaml`](examples/configs/rltoken/stage2.yaml)、[`td3_online.yaml`](examples/configs/rltoken/td3_online.yaml)） | 支持外部真机 `RobotAgent` 或合批[向量化仿真适配器](examples/configs/rltoken/stage2_simulation.yaml)，请求边界安全切换 Actor 快照 | [`rltoken_implementation.md`](docs/rltoken_implementation.md)、[`maniskill_evaluation_plan.md`](docs/maniskill_evaluation_plan.md) |
| **ATOM D（18D）** | 18D PC2 单机闭环双臂叠衣 | `Pi0.5`（`BC` + 异步预取） | Home-start、`replay_seed` 同种子重算、≤2° 过渡前缀（最多 4 行）与 4° 换段接缝检查、终端交互控制 | [`atom_d_inference.md`](docs/robots/atom_d_inference.md) |
| **ATOM W 0759（18D）** | [`atom18` 布局契约](examples/real_robot/shared/layouts/atom18.json)（`18D`） | `Pi0.5` | 哈希锁定 SDK/URDF/增益表、接管前实时核对 PC1 关节限位与标定、支持 `hold`/`policy` 头部模式 | [`atom_w_0759`](examples/real_robot/atom_w_0759/README.md) |
| **ATOM DH（24D）** | `24D` 上肢/灵巧手字段规范 | 协议规范已定义 | 与 18D 严格隔离（禁止静默补零或截断） | [`atom_dh_24d.md`](docs/robots/atom_dh_24d.md) |

> **验证范围说明**：上表标为 ✅ 的 `dev` 分支能力均由 CI 快速 CPU 单元/契约测试与 Wheel 隔离打包测试覆盖；多卡 FSDP2 扩展效率、CUDA Graph 加速比、RLinf/Ray 三角色实机调度、B300 SDPA 自动回退与真机任务成功率需在目标 GPU / 机器人硬件上验证。**WM（`Wan2.2`）** 当前为 [`docs/wm/`](docs/wm/README.md) 下的架构与伪代码设计草案，尚未包含可运行 CLI。

---

## 🛠️ 安装

推荐按模型家族（`pi05`、`pi0` 或 `groot`）创建隔离虚拟环境，避免不同模型间的 `transformers` 版本冲突：

```bash
git clone https://github.com/dobotwam/dobot-nexus.git
cd dobot-nexus

# 创建独立的 Pi0.5 虚拟环境（同时安装 HTTP serve 与 WebSocket 服务依赖）
python3.11 scripts/env/create_model_env.py --model pi05 --extra serve --extra websocket
source .venvs/pi05/bin/activate
python scripts/env/check_model_env.py --model pi05 --extra serve --extra websocket
```

也可在已有兼容环境中通过 `pip` extras 按需安装（`pi05`、`pi0`、`groot`、`accelerate`、`serve`、`websocket`、`tensorboard`、`tracking`、`legacy-data`、`dev`）：

```bash
pip install -e ".[pi05,accelerate,serve,websocket]"
```

**运行环境要求**（各模型精确版本约束见 [`docs/environments.md`](docs/environments.md) 与 [`docs/rltoken_resource_management.md`](docs/rltoken_resource_management.md)）：

| 依赖项 | 版本范围 / 锁定要求 | 说明 |
| :--- | :--- | :--- |
| `python` | `>=3.10`（推荐 `3.11`） | CI 基于 Python `3.11` 验证 |
| `torch` | `>=2.10,<2.11`（基线 `2.10`；兼容 B300 CUDA `12.8`） | 支持 CPU 契约测试与 NVIDIA BF16 GPU 训推 |
| `transformers` | 按模型环境隔离（`pi05`/`pi0`/`value`: `4.53.2`；`groot`: `4.57.3`） | 由 `scripts/env/create_model_env.py` 自动管理 |
| `lerobot` | `>=0.3,<0.5` | 共享 `v2.1` Parquet/MP4 读取器，并委托支持 `v3` 视频 |
| `accelerate` | `>=1.14,<2` | 多卡 `FSDP2`（默认）、`FSDP1` 与 `DDP` 训练 |
| `rlinf` / `ray` *(可选)* | `ray[default]==2.56.1` + 固定版本 RLinf（`runtime.launcher=rlinf`） | 仅在第二阶段在线 `RLToken` 三角色分布式执行时按需延迟加载 |

---

<a id="从哪里开始"></a>
## 🚀 快速开始

### 1. 启动 VLA 策略训练（`BC` / `RTC` / `RLToken` / `GR00T`）与 TensorBoard 监控

`examples/train.sh` 会根据任务与 `--gpus` 自动选择单进程（`runtime.launcher -> local`）、`torch.distributed.run` 多卡训练（`runtime.launcher -> accelerate` + FSDP2）或 `RLToken` 第二阶段单进程 Driver（`runtime.launcher=rlinf` / `local`）：

```bash
# 多卡（或 --gpus 0 单卡）Pi0.5 BC 训练
bash examples/train.sh \
  --config examples/configs/train/pi05.yaml \
  --gpus 0,1 \
  --run-name pi05_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# 开启训练期 RTC（TTAC），或切换为 groot.yaml / rltoken/stage1_pi05.yaml
bash examples/train.sh \
  --config examples/configs/train/pi05_rtc.yaml \
  --gpus 0,1 \
  --run-name pi05_rtc_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# 在 127.0.0.1:6006 启动 TensorBoard 看板
dobot-nexus tensorboard --logdir runs --port 6006
```

### 2. 离线推理、实时动作分块（RTC）与 HTTP/WS 策略服务

传入实验目录、`latest_deployment.txt` 指针文件或具体的 `step_XXXXXXXX` Schema v2 Artifact 目录即可启动：

```bash
# 离线动作块推理（支持 .json / .npz 观测输入，输出 actions.npz）
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions.npz

# 启动本机回环 HTTP 策略服务（默认 127.0.0.1:12021；绑定非回环地址须设置 NEXUS_POLICY_TOKEN）
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --serve

# 使用 RTC 推理配置启动服务（支持 mode=auto/prefix/guided/blend 与 AsyncPolicySession）
dobot-nexus serve --config examples/configs/infer/pi05_rtc.yaml \
  model.artifact=runs/pi05_rtc_demo/checkpoints/latest_deployment.txt runtime.device=cuda
```

### 3. 真机闭环部署

- **Pi0.5 新手五步路线（含 [§3.8 18 维双臂叠衣训练指南](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务)）**：[`01_environment.md`](docs/getting_started/01_environment.md) → [`02_data.md`](docs/getting_started/02_data.md) → [`03_training.md`](docs/getting_started/03_training.md) → [`04_inference.md`](docs/getting_started/04_inference.md) → [`05_deployment.md`](docs/getting_started/05_deployment.md)。
- **ATOM D 18D 双臂叠衣闭环**：[`docs/robots/atom_d_inference.md`](docs/robots/atom_d_inference.md)（`./examples/real_robot/atom_d/run_atom_d.sh`，部署配方：[`examples/recipes/infer/pi05_atom18.yaml`](examples/recipes/infer/pi05_atom18.yaml)）。
- **Dobot 双臂 14D（`BC` / `Memory` / `RECAP` / `RLToken`）**：[`examples/real_robot/dobot_dual_arm_14d/README.md`](examples/real_robot/dobot_dual_arm_14d/README.md) 与 [`examples/real_robot/start_policy_server.sh`](examples/real_robot/start_policy_server.sh)。

---

## 🏗️ 平台架构与产物协议

### 仓库目录结构

```text
dobot-nexus/
├── src/dobot_nexus/
│   ├── cli/                   # 统一 CLI：train / infer / serve / tensorboard
│   ├── core/                  # 配置解析、公共协议、Experiment 与 Schema v2 Artifact
│   ├── data/                  # 共享 LeRobot 读取、图像转换、观测 IO、统计与缓存
│   ├── training/              # BCTrainer、Local/Accelerate/FSDP2 runtime、EMA、DCP 续训、指标记录
│   ├── inference/             # InferencePolicy、PolicySession、AsyncPolicySession、HTTP/WS 服务
│   ├── runtime/               # 分布式执行协议、进程内 local/ 与延迟加载 RLinf ray/ 后端
│   ├── algorithms/recap/      # 回报/优势计算、离线 Value 训练与数据集标注
│   ├── algorithms/rltoken/    # 瓶颈 Token、残差 TD3/AC、O(1) 环形 Replay 与在线三角色状态
│   ├── modules/               # 模型无关可复用组件（rtc/、memory/、value/、serving/）
│   └── models/                # BaseVLAModule/BaseDataAdapter 契约与独立模型实现（pi05/、pi0/、groot/）
├── data_processing/           # Dobot 双臂 14D 采集 PKL → LeRobot v2.1 转换工具
├── examples/                  # 训练/推理/RLToken 配置模板、任务配方、双臂与 ATOM 真机运行时
├── scripts/                   # 模型环境创建/检查脚本与 wheel 隔离安装自检
├── docs/                      # 新手路线、模型/RTC/RLToken/GR00T/精度指南、硬件契约与 WM 设计文档
└── tests/                     # 快速 CPU 契约、安全、Runtime 隔离、打包与入口单元测试
```

### 模型扩展（`model.target`）与 Schema v2 Artifact

在 YAML 中将 `model.target` 指向任意实现 `BaseVLAModule`（`src/dobot_nexus/models/base.py`）的类即可接入 `BCTrainer`、`ArtifactManager` 与 `InferencePolicy`（同时支持通过 `algorithm.target` 选择 `RLTokenTrainer` 等专用算法管线）：

```text
step_XXXXXXXX/
├── manifest.yaml               # model.target、维度规格、资产清单、RTC/Memory/RECAP/RLToken 元数据
├── config_resolved.yaml        # 完整解析后的训练配置快照
├── deployment/
│   ├── pytorch/full_weights.pt # 可移植 FP32/BF16 部署权重（或 Actor 权重 + 硬链接复用的特征包）
│   ├── memory/vision.npz       # 可选（Pi0.5-Memory / Pi0-Memory / GR00T-Memory 冻结视觉编码器）
│   └── assets/                 # 模型声明资产（norm_stats.json、tokenizer/processor、密封 rltoken/features 等）
└── resume/                     # 可选（受 resume_limit / keep_last_checkpoints 控制）：DCP 分片或 Replay 状态
```

详细模块职责与接入规范见 [`docs/nexus_architecture_and_integration_guide.md`](docs/nexus_architecture_and_integration_guide.md)、[`docs/code_integration_and_change_rules.md`](docs/code_integration_and_change_rules.md) 与 [`AGENTS.md`](AGENTS.md)。

---

## 🌍 世界模型（WM）与 WAM

Dobot Nexus 正从反应式 VLA 策略平台向统一的 **VLA + WM / WAM** 架构演进。当前 WM 设计规范位于 [`docs/wm/`](docs/wm/README.md)（**状态：设计草案 —— 暂无可运行 WM CLI**）：

1. **第一层 —— 视频世界模型基础能力（`Wan2.2`，规划中）**：定义组件化多部件 Artifact（DiT、VAE、文本编码器、LoRA / 高低噪双专家权重），复用现有配置、`Experiment`、`Runtime` 与监控底座，按 **Wan2.2 TI2V-5B → I2V-A14B** 顺序支持带物理时间戳的视频片段（`RGB uint8[B,T,H,W,3]`）训推。
2. **第二层 —— 动作条件具身动力学与 WAM 方向**：引入状态与帧间动作序列条件学习 $p(o_{t+1:t+H} \mid o_{\le t}, s_t, a_{t:t+H}, \text{prompt})$ 并开展离线推演评估，为统一**世界-动作模型（WAM）**奠定基础。

---

## 🔒 安全、精度与工程验证

- **服务与传输安全（[`SECURITY.md`](SECURITY.md)）**：HTTP 与 WebSocket 默认仅绑定 `127.0.0.1`；绑定非回环网卡强制要求 ≥32 字节 `NEXUS_POLICY_TOKEN`（`Bearer` 认证）。HTTP `/sessions` 实施 900 秒空闲过期、最多 16 并发会话与 8 MiB 请求体上限；WebSocket 限制单帧 32 MiB；Robot TCP v2 强制 `msgpack` + 双向 nonce + `HMAC-SHA256`（`NEXUS_ROBOT_TOKEN`），无 pickle 回退。
- **安全反序列化、快照锁定与精度契约（[`docs/precision.md`](docs/precision.md)）**：部署权重与 RLToken 快照统一执行受限加载（`weights_only=True`）、`SHA-256` 清单哈希锁定与 `config_resolved.yaml` 二次 `extends` 阻断；DCP 续训需显式开启 `train.trust_resume_checkpoint=true`。训练默认保持 FP32 主参数 + BF16 计算与跨卡 NaN/Inf 更新熔断。
- **本地契约测试与打包自检**：

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -v
python -m compileall -q src tests scripts examples/real_robot
python scripts/check_wheel.py
```

---

<a id="进阶参考"></a>
## 📚 文档中心

| 分类 | 文档入口 | 内容覆盖 |
| :--- | :--- | :--- |
| **新手路线** | [01 环境与权重](docs/getting_started/01_environment.md) · [02 数据与格式](docs/getting_started/02_data.md) · [03 训练与续训](docs/getting_started/03_training.md) · [04 离线推理](docs/getting_started/04_inference.md) · [05 真机部署](docs/getting_started/05_deployment.md) | 端到端 Pi0.5 BC 上手流程、LeRobot v2.1 检查与 [18 维双臂叠衣训练（§3.8）](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务) |
| **模型与精度** | [Pi0.5 训练与部署](docs/pi05_training.md) · [Pi0 训练与推理](docs/pi0_training.md) · [GR00T 训练与推理](docs/groot.md) · [精度参数表](docs/precision.md) · [环境参数参考](docs/environments.md) | 数据语义、归一化、FSDP2、续训、编译、精度边界与隔离虚拟环境管理 |
| **RLToken、RTC 与记忆** | [RLToken 实现说明](docs/rltoken_implementation.md) · [残差 TD3 配方](docs/rltoken_td3_recipe.md) · [RLToken 资源与轮转](docs/rltoken_resource_management.md) · [VLA RTC 指南](docs/rtc.md) · [Pi0.5 Memory](docs/pi05_memory.md) · [RECAP / ACP](docs/recap/README.md) · [ManiSkill 评测协议](docs/maniskill_evaluation_plan.md) | 第一/二阶段 RLToken 与 `runtime/ray`、密封硬链接轮转、TTAC / $\Pi\text{GDM}$ / 异步 RTC、历史特征与 RECAP 标注 |
| **世界模型（WM/WAM）** | [WM 总览](docs/wm/README.md) · [架构与计划](docs/wm/PLAN.md) · [调用链伪代码](docs/wm/PSEUDOCODE.md) · [来源核对](docs/wm/SOURCES.md) | 拟议 WM / Wan2.2 接入设计草案与具身动力学规划 |
| **真机与任务配方** | [真机部署总览](examples/real_robot/README.md) · [ATOM D 18D 叠衣推理](docs/robots/atom_d_inference.md) · [ATOM W 0759 部署](examples/real_robot/atom_w_0759/README.md) · [ATOM DH 24D 契约](docs/robots/atom_dh_24d.md) · [双臂 14D 启动器](examples/real_robot/dobot_dual_arm_14d/README.md) · [数据转换](data_processing/README.md) · [任务配方](examples/recipes/README.md) · [全部样例](examples/README.md) | 真机部署脚本、硬件字段协议、PKL 转换器、USB/按钮/KBD 训练配方及 XTrainer 14D / ATOM 18D 部署配方 |
| **工程规范与治理** | [架构与模型接入](docs/nexus_architecture_and_integration_guide.md) · [RLToken 架构说明](docs/rltoken_nexus_architecture.md) · [代码接入规则](docs/code_integration_and_change_rules.md) · [贡献约束 (AGENTS)](AGENTS.md) · [开发指南](CONTRIBUTING.md) · [安全边界](SECURITY.md) · [测试指南](tests/README.md) | 模块职责边界、代码贡献规范、安全模型与 CPU 契约测试体系 |

---

## 🗺️ 路线图

<p align="center">
  <img src="docs/assets/capability-map.png" alt="Dobot Nexus 能力与演进路线图" width="96%">
</p>

- **`dev` 已交付能力（`v1.0+`）**：`Pi0.5`、`Pi0` 与 `GR00T-N1.7`（`BC` / `Memory` / `RECAP`）全栈训推、`Pi0.5 RLToken`（第一阶段 Token + `rlt_td3_residual_v1` + `runtime/ray` + `O(1)` 环形 Replay + 密封硬链接权重轮转）、VLA 通用 `RTC`（`TTAC` / $\Pi\text{GDM}$ / `AsyncPolicySession` / CUDA Graph）、B300 SDPA 自动回退，以及双臂 14D 与 ATOM 18D 真机运行时。
- **近期 VLA 与 RL 完善项**：为 Pi0 补齐可配置的 `zscore`/`quantile` 状态-动作归一化，推进 `RLToken` Learner 预取与有界异步接收队列（[`TODO.md`](TODO.md)），以及 18 维原始逐帧采集数据的正式转换入口。
- **下一里程碑 —— WM 与 WAM**：落地 WM 公共契约与 `Wan2.2`（`TI2V-5B` / `I2V-A14B`）训推管线，接入动作条件具身动力学预测，迈向统一**世界-动作模型（WAM）**平台。

## 🏛️ 许可证与来源声明

Dobot Nexus 采用 **[Apache-2.0](LICENSE)** 许可证发布。

- Dobot 与第三方来源说明见 [`NOTICE`](NOTICE)、[`src/dobot_nexus/algorithms/recap/NOTICE.md`](src/dobot_nexus/algorithms/recap/NOTICE.md)、[`src/dobot_nexus/algorithms/rltoken/NOTICE.md`](src/dobot_nexus/algorithms/rltoken/NOTICE.md)、[`src/dobot_nexus/runtime/ray/NOTICE.md`](src/dobot_nexus/runtime/ray/NOTICE.md) 与 [`examples/real_robot/atom_common/NOTICE.md`](examples/real_robot/atom_common/NOTICE.md)。
- 模型自有 Apache-2.0 算子来源与本地适配见 [`src/dobot_nexus/models/pi05/torch_core/NOTICE.md`](src/dobot_nexus/models/pi05/torch_core/NOTICE.md)、[`src/dobot_nexus/models/pi0/training/vendor/rlinf_core/NOTICE.md`](src/dobot_nexus/models/pi0/training/vendor/rlinf_core/NOTICE.md) 与 [`src/dobot_nexus/models/groot/torch_core/NOTICE.md`](src/dobot_nexus/models/groot/torch_core/NOTICE.md)。
- 下载的预训练权重、数据集、硬件 SDK 及第三方 Python 依赖均遵循其各自条款。
