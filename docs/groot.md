# GR00T-N1.7 训练与推理指南

本文说明如何在 Dobot Nexus v2 中使用原生自包含的 **GR00T-N1.7 (`GrootModel`)** 策略完成行为克隆（BC）训练、Schema v2 Artifact 导出、离线评测与在线 HTTP 服务部署，并概述后续 `Memory`、`RECAP`、`RLToken` 扩展接口。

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

## 6. 多算法扩展接口（Memory / RECAP / RLToken）

`GrootModel` 与 `Gr00tN1d7Core` 已按 `Pi05Model` 同构方式预留内部扩展点：

- **`_configure_core()` / `_load_core_checkpoint()` / `_build_adapter()`**：供后续 `GrootMemoryModel` 挂载历史视觉帧压缩记忆交叉注意力层与 `MemoryDataAdapter`。
- **双路提示词条件路由**：供后续 `GrootReCapModel` 复用 `dobot_nexus.algorithms.recap` 与 `modules/value`，在 `training_step()` 中按优势标签切换基础提示词与 `Advantage: positive/negative` 条件输入。
- **`encode_features()` / `sample_actions_with_features()`**：直接导出 `backbone_features` 与 `state_features`，供后续 `GrootRLTokenModel` 接入隐空间瓶颈 Token 编码器与残差 TD3 策略。
