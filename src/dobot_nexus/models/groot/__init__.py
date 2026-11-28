"""Native GR00T-N1.7 integration."""

from .templates import train_template_path

__all__ = ["GrootConfig", "GrootModel", "train_template_path"]


def __getattr__(name):
    if name == "GrootConfig":
        from .configuration_groot import GrootConfig

        return GrootConfig
    if name == "GrootModel":
        from .modeling_groot import GrootModel

        return GrootModel
    raise AttributeError(name)
