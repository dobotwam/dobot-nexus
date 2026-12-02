"""GR00T action validity masks for shared LeRobot image and video readers."""

import numpy as np
from torch.utils.data import Dataset

from dobot_nexus.data.lerobot.source import build_source as build_lerobot_source

from ..configuration_groot import _bool


class GrootLeRobotSource(Dataset):
    def __init__(self, source, action_key, action_horizon):
        self.source = source
        self.action_pad_key = f"{action_key}_is_pad"
        self.offsets = np.arange(action_horizon)
        dataset = getattr(source, "dataset", source)
        self.ends = getattr(dataset, "ends", None)
        if self.ends is None:
            self.ends = {ep: end for ep, (_, end) in getattr(dataset, "episode_bounds", {}).items()}

    @property
    def dataset_root(self):
        return self.source.dataset_root

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        item = self.source[index]
        if self.action_pad_key in item or not self.ends:
            return item
        end = self.ends[int(item["episode_index"])]
        return {**item, self.action_pad_key: int(index) + self.offsets >= end}


def build_source(*, action_key, action_horizon, mask_episode_padding=True, **kwargs):
    mask = _bool(mask_episode_padding, "data.mask_episode_padding")
    source = build_lerobot_source(action_key=action_key, action_horizon=action_horizon, **kwargs)
    return GrootLeRobotSource(source, action_key, action_horizon) if mask else source
