# `dobot_nexus.modules.rtc`

模型无关的 **Real-Time Chunking（RTC，训推一体化实时动作分块）** 共享计算与队列模块。

## 职责边界

- **本模块负责**：
  - `configuration.py`：训练期动作前缀条件配置（`TrainRTCConfig`）与推理期引导/会话配置（`InferRTCConfig`）。
  - `training.py`：训练期延迟分布采样（`exp` / `uniform` / `constant` + `zero_delay_prob`）、流匹配前缀插值与逐 Token 时间步构造（`prepare_rtc_flow_targets`）、后缀掩码损失（`masked_rtc_loss`）。
  - `guidance.py`：软掩码权重调度（`get_prefix_weights`）、$\Pi\text{GDM}$ 伪逆 VJP 速度场引导步（`guided_denoise_step`）、训练期 RTC 前缀固定辅助函数（`pin_prefix_actions`、`build_prefix_timesteps`）以及适用于任意 VLA 的公共动作空间软掩码分块融合（`blend_action_chunks`）。
  - `latency.py` & `queue.py`：滑动窗口推理延迟统计与控制步数折算（`LatencyTracker`）、支持后台异步延迟对齐替换的线程安全动作队列（`ActionChunkQueue`）。
- **模型与服务层负责**：
  - 具体 VLA 模型（如 `models/pi05/`、`models/pi0/`）负责将公共动作前缀编码到自身归一化/Delta 空间，并在各自算子中接入逐 Token 时间步与去噪循环。
  - `inference/` 与 `modules/serving/` 负责加载 Artifact 元数据、路由 `mode="auto"` 以及驱动同步/异步会话与在线推理服务。
  - 本模块不导入任何 `dobot_nexus.models`、`algorithms`、`training` 或 `inference` 代码。
