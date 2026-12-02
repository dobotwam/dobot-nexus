"""Packaged GR00T training templates."""

from pathlib import Path


def train_template_path() -> Path:
    """Return the installed GR00T behavior-cloning training template."""
    return Path(__file__).resolve().with_name("train.yaml")
