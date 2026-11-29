# GR00T-N1.7 训练与推理指南

本文说明如何在 Dobot Nexus v2 中使用原生自包含的 **GR00T-N1.7** 策略家族完成 **行为克隆（`GrootModel`）**、**长时序历史记忆（`GrootMemoryModel`）** 与 **离线优势条件策略 RECAP / ACP（`GrootReCapModel`）** 的训练、Schema v2 Artifact 导出、离线评测与在线 HTTP / WebSocket 服务部署。

## 1. 架构与能力边界

`src/dobot_nexus/models/groot/` 采用与 `models/pi05/` 一致的自包含设计：

- **模型自有算子（`models/groot/torch_core/`）**：内置 Apache-2.0 许可的 `Qwen3Backbone`（兼容 `Cosmos-Reason2-2B` 与 `Qwen3-VL` 系列底座，内置 NVIDIA B300 `sm_103` NVRTC 旋转位置编码兼容补丁）、`AlternateVLDiT` / `DiT` 交叉注意力扩散变换器与多本体 `CategorySpecificMLP` / `MultiEmbodimentActionEncoder`，不依赖外部仓库路径或重型视觉增强库。
- **公共数据与归一化管线（`models/groot/data/pipeline.py`）**：直接复用 `dobot_nexus.data` 读取 LeRobot v2.1 / v3 数据集，自动计算并缓存 `quantile` 或 `zscore` 归一化参数（`norm_stats.json`），支持 `absolute` 与 `delta` 动作变换，并将机器人公开维度（`state_dim` / `action_dim`）零填充至内部 `max_state_dim` / `max_action_dim`（通过 `action_mask` 精确屏蔽填充维度损失）。
- **混合精度与分布式契约**：训练期默认保留 **FP32 主参数与优化器状态**（`model.parameter_precision: fp32`），算子前向/反向采用 BF16 混合精度（`model.precision: bf16`），支持单卡 `LocalRuntime` 与多卡 `Accelerate` FSDP2。
- **100% 自包含 Schema v2 Artifact**：每次保存检查点均导出 `deployment/pytorch/full_weights.pt`、`deployment/groot_config.json`、`deployment/backbone_config.json`、`deployment/processor/`、`deployment/assets/norm_stats.json` 与 `config_resolved.yaml`。推理部署时仅需 Artifact 目录即可离线启动，不再依赖训练机器上的预训练底座目录。

---

## 2. 独立环境准备

GR00T 依赖支持 `Qwen3-VL` 的 `transformers==4.57.3`、`tokenizers==0.22.2` 与 `diffusers`，必须与 Pi0.5 / Pi0 环境隔离安装：

```bash
python3.11 scripts/env/create_model_env.py --model groot --extra serve --extra websocket
source .venvs/groot/bin/activate
python scripts/env/check_model_env.py --model groot --extra serve --extra websocket
```

详情参见 [模型环境与安装入口](environments.md)。

---

## 3. 权重准备与初始化模式

`GrootModel` 支持两种明确的训练初始化方式（默认严格校验全部权重，拒绝静默缺省）：

1. **标准完整 GR00T-N1.7 预训练权重（默认，`model.init_from_backbone_only: false`）**
   - **完整权重目录（含 `backbone.*` 与 `action_head.*`）**：`model.checkpoint` 指向包含 `config.json`（`model_type: "Gr00tN1d7"`）与完整 `.safetensors` 权重的 GR00T-N1.7 目录；若该目录未内置 `Qwen3VLConfig` 与 `Qwen3VLProcessor` 分词器资产（如 `tokenizer.json`、`preprocessor_config.json`），将 `model.backbone_path` 指向本地 `Cosmos-Reason2-2B`（或兼容 `Qwen3-VL`）目录以提供底座结构配置与处理器文件。
   - **仅动作头分发的检查点（仅含 `action_head.*` safetensors）**：`model.checkpoint` 提供动作头配置与权重，`model.backbone_path` 同时提供底座配置、处理器及 `backbone.*` 预训练权重。
   - **基于 Nexus 导出 Artifact 继续微调**：将 `model.checkpoint` 指向已导出的 Artifact 目录（或其 `deployment/pytorch/full_weights.pt`，必须包含完整模型权重），框架会自动继承其 `config_resolved.yaml` 中的本体槽位与预处理配置，并解析 `deployment/` 下的模型结构与处理器资产。
2. **仅从 VLM 底座初始化新动作头（显式开启 `model.init_from_backbone_only: true`）**
   - 当使用本地 `Cosmos-Reason2-2B` 或 `Qwen3-VL` 预训练目录从头训练 `Gr00tN1d7ActionHead` 时，显式设置 `model.init_from_backbone_only: true` 并将 `model.checkpoint`（或 `model.backbone_path`）指向该 VLM 目录。此时模型会自动对齐 `backbone_embedding_dim` 与底座隐藏层维度，严格加载前 `select_layer` 层视觉-语言权重并初始化动作头参数。

---

## 4. 启动 BC 训练

通用模板位于 [`examples/configs/train/groot.yaml`](../examples/configs/train/groot.yaml)。通过 `examples/train.sh` 可自动根据 `--gpus` 数量切换单卡 `local` 或多卡 `accelerate` + FSDP2：

```bash
# 单卡训练
bash examples/train.sh \
  --python .venvs/groot/bin/python \
  --config examples/configs/train/groot.yaml \
  --gpus 0 \
  --run-name groot_bc_demo \
  -- \
  data.path=/path/to/lerobot_dataset \
  model.checkpoint=/path/to/groot_n1d7_base \
  model.backbone_path=/path/to/cosmos_reason2_2b

# 多卡 FSDP2 训练
bash examples/train.sh \
  --python .venvs/groot/bin/python \
  --config examples/configs/train/groot.yaml \
  --gpus 0,1,2,3 \
  --run-name groot_bc_fsdp \
  -- \
  data.path=/path/to/lerobot_dataset \
  model.checkpoint=/path/to/groot_n1d7_base \
  model.backbone_path=/path/to/cosmos_reason2_2b
```

### 常用模型与数据参数

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `model.checkpoint` | 必填（训练） | GR00T-N1.7 预训练目录或权重路径 |
| `model.backbone_path` | `null` | 可选 Cosmos-Reason2 / Qwen3-VL 底座与 Processor 目录 |
| `model.init_from_backbone_only` | `false` | 显式设为 `true` 时允许仅加载 VLM 底座并随机初始化动作头 |
| `model.embodiment_tag` | `"new_embodiment"` | 本体标签（自动映射至 `embodiment_id`，新机器人默认槽位 `10`） |
| `model.state_dim` / `model.action_dim` | `14` / `14` | 数据集与公开推理接口的真实状态/动作维度 |
| `model.max_state_dim` / `model.max_action_dim` | `132` / `132` | 内部多本体 MLP 的填充宽度，须不小于公开维度 |
| `model.action_horizon` | `40` | 动作块预测步长 $H$ |
| `model.select_layer` | `12` | 截取 VLM 语言层数以提取视觉-语言特征 |
| `model.tune_llm` / `model.tune_visual` | `false` / `false` | 是否全量微调 VLM 语言层或视觉编码器 |
| `model.tune_top_llm_layers` | `0` | 仅解冻顶部若干层 VLM 语言层 |
| `model.tune_projector` / `model.tune_diffusion_model` | `true` / `true` | 是否微调多本体投影器与 `AlternateVLDiT` 扩散头 |
| `data.field_mapping.images` | 三相机示例 | 公开相机名到 LeRobot 图像特征列的有序映射 |

---

## 5. 离线推理与 HTTP 策略服务

推理配置模板位于 [`examples/configs/infer/groot.yaml`](../examples/configs/infer/groot.yaml)，支持直接传入训练产出的实验目录、`latest_deployment.txt` 或具体的 `step_XXXXXXXX` 目录：

```bash
# 离线单次观测推理（输出 float32[B, H, action_dim] 到 actions.npz）
bash examples/infer.sh \
  --python .venvs/groot/bin/python \
  --model groot \
  --artifact runs/groot_bc_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions.npz

# 启动本机回环 HTTP 策略服务（默认 127.0.0.1:12021）
bash examples/infer.sh \
  --python .venvs/groot/bin/python \
  --model groot \
  --artifact runs/groot_bc_demo/checkpoints/latest_deployment.txt \
  --serve
```

Python 代码中也可直接通过统一的 `load_policy` 与 `PolicySession` 调用：

```python
from dobot_nexus.core.config import load_config
from dobot_nexus.inference import SessionOptions, load_policy

cfg = load_config(
    "examples/configs/infer/groot.yaml",
    ["model.artifact=runs/groot_bc_demo/checkpoints/latest_deployment.txt"],
    expected_task="infer",
)
policy = load_policy(cfg)
session = policy.create_session(SessionOptions(execute_steps=8))
```

---

## 6. GR00T-Memory 长时序历史记忆（FrameSample v1）

`GrootMemoryModel`（`dobot_nexus.models.groot.memory.modeling_memory:GrootMemoryModel`）在 `AlternateVLDiT` / `DiT` 每个变换器块的 `norm3` 前注入零初始化门控交叉注意力调制层（`GrootMemoryModulation`）：

- **Step-0 零扰动恒等初始化**：`model.memory_initialization: base` 允许直接从预训练 GR00T BC 检查点启动，第 0 步输出与基础 BC 模型逐位一致；微调已有 Memory Artifact 时设为 `trained`。
- **单请求 KV 缓存**：推理采样阶段对历史视觉记忆仅做一次 $(K_{\text{rope}}, V)$ 投影并在多步扩散去噪间复用。
- **自包含冻结视觉编码器**：Artifact 自动打包 `deployment/memory/vision.npz` 并校验 SHA-256 指纹，支持可选 CUDA Graph 加速。

```bash
# 1) 离线构建逐帧 SigLIP FrameSample v1 历史特征库
.venvs/groot/bin/python -m dobot_nexus.models.groot.memory.prepare \
  --config examples/configs/train/groot_memory.yaml \
  --device cuda:0 \
  --override data.path=/path/to/lerobot_dataset \
  --override data.memory_features=/path/to/memory_features \
  --override data.memory_dataset_id=dataset_v1 \
  --override model.memory.vision_checkpoint=/path/to/frozen_vision.npz

# 2) 单卡或多卡 FSDP2 训练 GR00T-Memory
bash examples/train.sh \
  --python .venvs/groot/bin/python \
  --config examples/configs/train/groot_memory.yaml \
  --gpus 0,1 \
  --run-name groot_memory_demo \
  -- \
  data.path=/path/to/lerobot_dataset \
  data.memory_features=/path/to/memory_features \
  data.memory_dataset_id=dataset_v1 \
  model.checkpoint=/path/to/groot_n1d7_base \
  model.backbone_path=/path/to/cosmos_reason2_2b \
  model.memory.vision_checkpoint=/path/to/frozen_vision.npz

# 3) 离线会话推理（自动加载 Artifact 内置 deployment/memory/vision.npz）
.venvs/groot/bin/python -m dobot_nexus.models.groot.memory.infer \
  --config examples/configs/infer/groot_memory.yaml \
  --input /path/to/observation.npz \
  --output actions.npz \
  model.artifact=runs/groot_memory_demo/checkpoints/latest_deployment.txt

# 4) 启动按连接隔离历史状态的 WebSocket 策略服务（默认 127.0.0.1:12021）
MEMORY_ARTIFACT=runs/groot_memory_demo/checkpoints/latest_deployment.txt \
.venvs/groot/bin/python -m dobot_nexus.models.groot.memory.server \
  examples/configs/infer/groot_memory.yaml \
  --host 127.0.0.1 \
  --port 12021
```

---

## 7. GR00T-RECAP 离线优势条件策略（ACP）

`GrootReCapModel`（`dobot_nexus.models.groot.modeling_recap:GrootReCapModel`）复用平台公共 `dobot_nexus.algorithms.recap` 与 `modules/value/` 离线标注管线（GR00T 默认 `n_step: 40` 对应 `action_horizon: 40`，模板见 [`examples/configs/recap/groot_offline.yaml`](../examples/configs/recap/groot_offline.yaml)）：

- **单次图像编码 + 左对齐双路提示词路由**：训练 batch 内 `Qwen3VLProcessor` 仅对相机图像编码一次，复用 `image_grid_thw` 展开条件提示词（追加 `\nAdvantage: positive` 或 `\nAdvantage: negative`），左填充对齐后按 `model.recap.unconditional_prob` 随机路由，不重复拷贝 `pixel_values`。
- **严格保留词与归一化契约**：强制 `data.normalization: quantile`，并在 `formalize_language` 标点清理前拦截任务文本中的保留前缀 `Advantage:`。

```bash
# 1) 训练 GR00T-RECAP 条件策略（需提供 BC norm_stats.json 与离线优势标注目录）
bash examples/train.sh \
  --python .venvs/groot/bin/python \
  --config examples/configs/train/groot_recap.yaml \
  --gpus 0,1 \
  --run-name groot_recap_demo \
  -- \
  data.path=/path/to/lerobot_v21_dataset \
  data.norm_stats_path=/path/to/bc/deployment/assets/norm_stats.json \
  data.recap.annotations=/path/to/recap_annotations \
  model.checkpoint=/path/to/groot_bc_artifact_or_base

# 2) 条件策略推理（通过 inference.recap.condition 切换 base / positive / negative）
bash examples/infer.sh \
  --python .venvs/groot/bin/python \
  --model groot \
  --config examples/configs/infer/groot_recap.yaml \
  --artifact runs/groot_recap_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions_positive.npz \
  -- \
  inference.recap.condition=positive
```

---

## 8. 后续 RLToken 扩展预留

`GrootModel.encode_features()` 与 `Gr00tN1d7ActionHead.sample_actions_with_features()` 已暴露标准化的 `backbone_features`、`state_features` 与可选历史记忆编码输出，供后续 `GrootRLTokenModel` 接入隐空间瓶颈 Token 编码器与残差强化学习策略。
