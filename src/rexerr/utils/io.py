"""Locate the project root and read or write YAML and JSON."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Directory that contains ``pyproject.toml`` and ``configs/``."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise FileNotFoundError("Could not find the project root from " + str(here))


def load_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML mapping. A missing file or a non-mapping document is an error."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return document


def config_path(name: str, root: Path | None = None) -> Path:
    """``configs/<name>.yaml`` under the project root."""
    filename = name if name.endswith(".yaml") else f"{name}.yaml"
    return (root or project_root()) / "configs" / filename


def canonical_hash(payload: dict[str, Any]) -> str:
    """Stable SHA-256 of a JSON-ready mapping, used as the config id on each run."""
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a run record. Parent directories are created when missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
