"""Shared configuration loading and path resolution helpers."""

from pathlib import Path
from typing import Any

import yaml


def get_project_root(start_path: Path | None = None) -> Path:
    """Resolve the repository root directory by locating config/config.yaml."""
    current = (start_path or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        if (candidate / "config" / "config.yaml").is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate project root containing 'config/config.yaml'."
    )


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in YAML file: {config_path}")
    return loaded


def load_project_config(project_root: Path | None = None) -> dict[str, Any]:
    """Load the main project configuration from config/config.yaml."""
    root = get_project_root(project_root)
    return load_yaml_config(root / "config" / "config.yaml")


def resolve_project_path(relative_or_absolute: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    path = Path(relative_or_absolute)
    if path.is_absolute():
        return path
    return get_project_root(project_root) / path
