"""Small CPU fixtures shared by the GR00T policy variants."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from dobot_nexus.core.config import load_config
from dobot_nexus.models.groot.torch_core.groot_n1d7 import Gr00tN1d7Core

ROOT = Path(__file__).resolve().parents[3]


class StubBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(64, 8)

    def forward(self, inputs):
        return {
            "backbone_features": self.embed(inputs["input_ids"]),
            "backbone_attention_mask": inputs["attention_mask"].bool(),
            "image_mask": inputs["input_ids"] == 1,
        }

    def backbone_config_dict(self):
        return {"model_type": "test", "text_config": {"hidden_size": 8}}


class StubDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, hidden_states, encoder_hidden_states, encoder_attention_mask=None, **kwargs):
        weights = encoder_attention_mask.unsqueeze(-1).to(encoder_hidden_states)
        context = (encoder_hidden_states * weights).sum(1, keepdim=True) / weights.sum(
            1, keepdim=True
        )
        # Amplify prompt differences so they remain observable after BF16 inference.
        return 50 * self.proj(hidden_states + context)


class StubProcessor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(padding_side="right")

    def apply_chat_template(self, conversation, **kwargs):
        return conversation[0]["content"][-1]["text"]

    def __call__(self, text, images, **kwargs):
        words = [prompt.split() for prompt in text]
        length = max(map(len, words))
        ids = torch.tensor(
            [[0] * (length - len(row)) + [1, 2] + [3] * (len(row) - 1) for row in words]
        )
        return dict(
            input_ids=ids,
            attention_mask=(ids != 0).long(),
            pixel_values=torch.zeros(len(images), 8),
            image_grid_thw=torch.ones(len(images), 3, dtype=torch.long),
        )

    def save_pretrained(self, root):
        (root / "processor_config.json").write_text("{}")


def stub_core(config, **kwargs):
    return Gr00tN1d7Core(config, backbone=StubBackbone(), denoiser=StubDenoiser())


def tiny_config(root, template="groot"):
    cfg = load_config(ROOT / f"examples/configs/train/{template}.yaml")
    cfg.model.update(
        state_dim=2,
        action_dim=2,
        action_horizon=2,
        image_size=[8, 8],
        max_state_dim=4,
        max_action_dim=4,
        hidden_size=8,
        input_embedding_dim=8,
        backbone_embedding_dim=8,
        max_num_embodiments=3,
        embodiment_tag="libero_sim",
        precision="fp32",
        parameter_precision="fp32",
        checkpoint=None,
    )
    cfg.runtime.update(device="cpu", launcher="local", precision="fp32")
    cfg.runtime.fsdp.enabled = False
    cfg.train.update(gradient_checkpointing=False, max_steps=2, save_every=2, resume_limit=0)
    cfg.scheduler.name = "constant"
    cfg.optim.lr = 0.01
    cfg.exp.output_dir = str(root / "runs")
    cfg.tracking.tensorboard.enabled = False
    cfg.data.update(
        path=str(root / "dataset"),
        num_workers=0,
        batch_size=1,
        norm_stats_path=str(root / "stats.json"),
    )
    cfg.data.field_mapping.images = {"wrist": "rgb"}
    stats = dict(mean=[1, 2], std=[2, 4], q01=[-1, -2], q99=[3, 6])
    Path(cfg.data.norm_stats_path).write_text(
        json.dumps({"norm_stats": {"state": stats, "actions": stats}})
    )
    return cfg


def frame(index=0):
    return {
        "episode_index": 0,
        "frame_index": index,
        "observation.state": np.array([1.0, 2.0]),
        "rgb": np.full((8, 8, 3), index, dtype=np.uint8),
        "action": np.array([[1.0, 3.0], [2.0, 3.0]]),
        "task": "Move",
    }
