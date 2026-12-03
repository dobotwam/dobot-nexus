# VLA Real-Time Chunking (RTC) 训推一体化指南

本文说明 Dobot Nexus 面向全栈 VLA（Vision-Language-Action）策略的 **Real-Time Chunking（RTC，训推一体化实时动作分块）** 设计、运行模式、配置参数与服务接入方式。

## 1. 核心能力与模式矩阵

Dobot Nexus 在公共契约层（`core/contracts.py`）、共享计算模块（`modules/rtc/`）、推理会话与协议层（`inference/`、`modules/serving/`）以及各模型自有算子层（`models/pi05/`、`models/pi0/` 等）提供四级协同的训推 RTC 支持：

| 模式 (`mode`) | 是否需要重训 | 适用模型范围 | 机制说明 | 推理加速兼容性 |
| --- | --- | --- | --- | --- |
| **`prefix`（训练期 RTC / TTAC）** | 是（开启 `model.rtc.enabled: true`） | 流匹配 VLA（`Pi05Model`、`Pi05ReCapModel`、`Pi05MemoryModel`、`Pi0Model`） | 训练期按延迟分布采样 $d$，前缀 $[0, d)$ 输入干净动作并置流时间步 $t=0$，损失仅计算后缀 $[d, H)$；推理期直接注入已承诺前缀动作，零反向传播开销 | 支持 `torch.inference_mode()`、`torch.compile` 与 Pi0.5 / Pi0 **共享全采样器 CUDA Graph**（动态延迟单图复用） |
| **`guided`（推理期 $\Pi\text{GDM}$ 引导）** | **否（零样本兼容已有权重）** | 任意流匹配 VLA Checkpoint | 冻结推理参数、每块预计算一次固定形状调度张量（`target` / `weights` / `betas`），并在每步去噪中通过 $\hat{x}_0 = x_t - t v_t$ 计算仅对输入 $x_t$ 的局部 VJP 修正项，仅约束有效动作维度 `[:action_dim]` | 接入共享 `TorchSamplerEngine`：**Eager SigLIP + 编译 PaliGemma 预填充 + AOTAutograd 编译后缀 VJP + 缓存 AdaRMS 调制 + 单图全采样器 CUDA Graph**（不同 `delay` / `horizon` / `schedule` 复用同一张图） |
| **`blend`（通用动作块软融合）** | **否** | **允许 RTC 的 `BaseVLAModule`**（含非流匹配/黑盒策略） | 在公共解码动作空间 `[B, H, A]` 按 `exp` / `linear` / `ones` / `zeros` 权重平滑融合旧块剩余前缀与新预测动作块 | 完全兼容模型任意推理后端 |
| **`auto`（默认自动路由）** | 自动识别 | **允许 RTC 的 VLA 策略** | 若加载的 Artifact 由训练期 RTC 产出则自动选用 `prefix`；否则若模型支持流引导则选用 `guided`；其他通用 `BaseVLAModule` 自动回退 `blend` | 自动匹配最优路径 |

### 动作变换边界一致性
公共契约 `RTCGuidanceOptions.prefix_actions` 始终采用解码后的机器人动作空间 `float32[B, L, A]`。当策略配置了 `delta` 动作变换（相对当前状态增量）与 `zscore` / `quantile` 归一化时，模型的 `DataAdapter` 会基于**当前最新观测的 `state`** 将上一块未执行完的目标轨迹重新编码至当前模型内部坐标系，避免跨块状态漂移导致的偏差。

---

## 2. 训练期 RTC（Training-Time Action Conditioning）

训练模板位于 [`examples/configs/train/pi05_rtc.yaml`](../examples/configs/train/pi05_rtc.yaml) 与 [`examples/configs/train/pi0_rtc.yaml`](../examples/configs/train/pi0_rtc.yaml)，核心配置位于 `model.rtc`：

```yaml
model:
  rtc:
    enabled: true
    max_delay: 10              # 最大模拟推理延迟步数 d_max (< action_horizon)
    delay_distribution: exp    # 延迟分布：exp | uniform | constant
    exp_decay: 0.35            # exp 分布衰减系数 P(d=k) ∝ exp(-exp_decay * k)
    zero_delay_prob: 0.2       # 显式保留 d=0 无前缀冷启动采样的概率，保障回合首步性能
```

启动命令与标准 BC 完全一致（新增零模型参数，可直接从标准预训练权重微调，导出的 Schema v2 Artifact 自动记录 `model.rtc` 元数据并参与 `resume_fingerprint` 校验）：

```bash
bash examples/train.sh \
  --config examples/configs/train/pi05_rtc.yaml \
  --gpus 0,1 \
  --run-name pi05_rtc_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base
```

在 RECAP 条件策略或 Memory 策略中，同样只需在对应训练 YAML 中加入 `model.rtc.enabled=true` 即可联合训练。

---

## 3. 推理期 RTC 与异步无停顿会话（`AsyncPolicySession`）

推理模板位于 [`examples/configs/infer/pi05_rtc.yaml`](../examples/configs/infer/pi05_rtc.yaml) 与 [`examples/configs/infer/pi0_rtc.yaml`](../examples/configs/infer/pi0_rtc.yaml)：

```yaml
inference:
  num_steps: 10
  execute_steps: 25
  seed: 42
  warmup: true
  rtc:
    enabled: true
    mode: auto                 # auto | prefix | guided | blend | off
    inference_delay: null      # null 时按实测 P95 延迟 × control_hz + margin 自动估计整数步延迟
    execution_horizon: 16      # 软掩码过渡窗口上限（guided / blend 模式生效）
    prefix_schedule: exp       # exp | linear | ones | zeros
    max_guidance_weight: 10.0  # PiGDM 最大引导权重裁剪阈值
    control_hz: 20.0           # 机器人控制频率（用于自适应折算延迟步数）
    delay_percentile: 0.95
    delay_margin_steps: 1
    async_execution: true      # true 时 policy.create_session() 返回后台重叠推理的 AsyncPolicySession
```

### 3.1 Python API：同步与异步实时控制循环

```python
from dobot_nexus.core.config import load_config
from dobot_nexus.inference import load_policy

config = load_config(
    "examples/configs/infer/pi05_rtc.yaml",
    ["model.artifact=runs/pi05_rtc_demo/checkpoints/latest_deployment.txt"],
    expected_task="infer",
)
policy = load_policy(config)

# async_execution=true 时返回 AsyncPolicySession：
# 当队列剩余步数降至 action_horizon - execute_steps 时，后台线程自动携带剩余前缀异步推理下一块；
# 主控制线程 act(obs) 持续零阻塞输出当前已承诺动作，并在新块就绪时按实际消耗步数原子对齐切换。
with policy.create_session() as session:
    for obs in robot_observation_stream():
        action = session.act(obs)
        send_to_robot(action)
```

### 3.2 单次显式前缀推理（HTTP `/predict` 与 OpenPI WebSocket）

对于自行维护伺服队列的客户端（如双臂真机桥接进程），可在每次请求中显式传入上一块未消费的剩余动作 `prefix_actions` 与延迟步数 `inference_delay`：

- **Python `InferencePolicy.predict_chunk`**：
  ```python
  from dobot_nexus.core.contracts import RTCGuidanceOptions, SamplingOptions

  output = policy.predict_chunk(
      observation,
      SamplingOptions(
          seed=42,
          num_steps=10,
          rtc=RTCGuidanceOptions(
              mode="auto",
              prefix_actions=leftover_actions,  # float32[L, A] 或 float32[B, L, A]
              inference_delay=4,
              execution_horizon=16,
          ),
      ),
  )
  ```
- **HTTP `POST /predict`**：在 `options.rtc` 中传入 `{ "mode": "auto", "prefix_actions": [...], "inference_delay": 4, "execution_horizon": 16 }`。
- **OpenPI WebSocket（`NexusOpenPiPolicy`）**：握手元数据包含 `"supports_rtc": true`；推理载荷中可附带 `"rtc": {"mode": "auto", "prefix_actions": leftover_np, "inference_delay": 4}`。

### 3.3 推理期 `guided`（$\Pi\text{GDM}$）加速机制

`Pi05Model` 与 `Pi0Model` 在 `mode="infer"` 下会自动冻结 `core_model` 参数，并通过共享的 `TorchSamplerEngine` 对 `mode="guided"` 进行全链路加速：
- **每块一次预计算调度**：`prepare_guided_schedule` 在进入采样器前一次性生成固定形状的 `rtc_guided_target` / `rtc_guided_weights` / `rtc_guided_betas` 张量，使不同 `inference_delay`、`execution_horizon`、`prefix_schedule` 与 `max_guidance_weight` 共享**单次 CUDA Graph 捕获**（零重复捕获）。
- **分层编译边界（精度与吞吐平衡）**：`guided` 路径保留 SigLIP 视觉编码 eager 以避免 10 步 VJP 放大视觉 BF16 融合舍入误差，仅编译 PaliGemma 前缀预填充（`_llm_fn`）与后缀 AOTAutograd 输入专属 VJP（`run_suffix`），并复现缓存的 AdaRMS 时间步调制；非引导路径（`prefix` / `off`）及 `legacy` / `openpi` 算子档位保持原样。
- **B300 单卡参考性能（Pi0.5，`compile_mode="default"` + CUDA Graph，10 步去噪）**：`guided` 中位数延迟由基线 eager `1,624.6 ms/chunk` 降至 **`49.6 ms/chunk`（`32.7×` 加速）**，在 `d=2/4/6`、`exp`/`linear` 全部用例保持 N1 等效精度（`max_rmse = 0.001685`、`cosine ≥ 0.999976`），同时 `prefix` 保持 **`30.1 ms/chunk`** 与 N0 逐位一致。

---

## 4. 新 VLA 模型接入说明

任何实现 `BaseVLAModule` 的新模型：
1. **零代码默认支持**：无需修改模型即可直接通过 `InferencePolicy`、`PolicySession` 与 `AsyncPolicySession` 获得后台异步重叠推理与 `mode="blend"` 公共空间软掩码平滑切换。
2. **原生流匹配/前缀接入**：模型只需覆盖 `rtc_modes` 属性（例如返回 `("prefix", "guided", "blend")`），并在 `training_step` 与 `predict_action_chunk` 中调用 `dobot_nexus.modules.rtc` 提供的模型无关函数（`sample_inference_delays`、`masked_rtc_loss`、`guided_denoise_step`），无需跨模型导入任何算子。
3. **固定动作块策略**声明 `rtc_modes = ("off",)`。部署的 `RLTokenPolicy` 使用同步会话，要求 `execute_steps == chunk_size`，并在动作块边界读取 `rlt_switch_flags`。
