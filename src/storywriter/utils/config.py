"""Loads config/config.yaml and resolves all relative paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the project configuration from a YAML file.

    Parameters
    ----------
    config_path : str or Path, optional
        Explicit path to ``config.yaml``. When *None* the function walks up the
        directory tree from the caller's location until it finds a file named
        ``config/config.yaml`` (standard project layout).

    Returns
    -------
    dict
        Parsed configuration dictionary.

    Examples
    --------
    >>> cfg = load_config()
    >>> cfg["generator"]["lora"]["r"]
    32
    """
    if config_path is None:
        # Auto-discover: walk up until we find config/config.yaml
        here = Path(__file__).resolve()
        for parent in [here, *here.parents]:
            candidate = parent / "config" / "config.yaml"
            if candidate.exists():
                config_path = candidate
                break
        if config_path is None:
            raise FileNotFoundError(
                "Could not find config/config.yaml. "
                "Pass an explicit path or run from the project root."
            )

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    # Resolve relative paths relative to project root
    project_root = Path(config_path).parent.parent
    _resolve_paths(cfg.get("paths", {}), project_root)

    return cfg


def _resolve_paths(paths_section: dict, project_root: Path) -> None:
    """Mutates the 'paths' config section so all values are absolute paths."""
    for key, value in paths_section.items():
        if isinstance(value, dict):
            _resolve_paths(value, project_root)
        elif isinstance(value, str) and value not in (".", ""):
            paths_section[key] = str((project_root / value).resolve())
