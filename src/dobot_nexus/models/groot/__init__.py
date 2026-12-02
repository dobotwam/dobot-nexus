"""Native GR00T-N1.7 integration."""

from .templates import train_template_path

__all__ = [
    "GrootConfig",
    "GrootMemoryModel",
    "GrootModel",
    "GrootReCapModel",
    "train_template_path",
]


def __getattr__(name):
    if name == "GrootConfig":
        from .configuration_groot import GrootConfig

        return GrootConfig
    if name == "GrootModel":
        from .modeling_groot import GrootModel

        return GrootModel
    if name == "GrootMemoryModel":
        from .memory.modeling_memory import GrootMemoryModel

        return GrootMemoryModel
    if name == "GrootReCapModel":
        from .modeling_recap import GrootReCapModel

        return GrootReCapModel
    raise AttributeError(name)
