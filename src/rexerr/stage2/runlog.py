"""Run records for stage 2.

Fix for stage 1: every result JSON had ``git_commit: null`` because the project
is not a git repository. A record now carries a *code fingerprint*: a SHA-256
over every ``.py`` file under ``src/rexerr`` and every YAML file under
``configs``. Two runs with the same fingerprint ran the same code and config.
The git commit is still recorded when one is available.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rexerr.utils.io import write_json

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "sklearn",
    "lightgbm",
    "tokenizers",
    "rapidfuzz",
    "matplotlib",
)


def _tracked_files(root: Path) -> list[Path]:
    code = sorted((root / "src" / "rexerr").rglob("*.py"))
    configs = sorted((root / "configs").glob("*.yaml"))
    return [path for path in code + configs if "__pycache__" not in path.parts]


def code_fingerprint(root: Path) -> str:
    """SHA-256 over the relative path and bytes of each tracked file.

    The digest changes when any source or config file changes, is added,
    or is removed. File modification times do not affect it.
    """
    digest = hashlib.sha256()
    for path in _tracked_files(root):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit(root: Path) -> str | None:
    """Current commit hash, or ``None`` outside a git repository."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def environment_report() -> dict[str, Any]:
    """Python, platform, CPU count, and the versions of the tracked packages."""
    versions: dict[str, str | None] = {}
    for name in TRACKED_PACKAGES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            versions[name] = None
            continue
        versions[name] = str(getattr(module, "__version__", "unknown"))
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": versions,
    }


@dataclass
class RunRecorder:
    """Collects one step's settings and results and writes them as JSON.

    Records go to ``results/<family>/<step>/<timestamp>-<id>.json`` and the
    latest record of a step is also written to ``summary.json`` beside it.
    ``family`` is ``stage2`` for real runs and ``stage2_quick`` for QUICK runs,
    so a quick check never overwrites or mixes with full-run results.
    """

    root: Path
    step: str
    settings: dict[str, Any] = field(default_factory=dict)
    family: str = "stage2"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    started: float = field(default_factory=time.perf_counter)

    @property
    def directory(self) -> Path:
        return self.root / "results" / self.family / self.step

    def record(self, results: dict[str, Any]) -> dict[str, Any]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return {
            "step": self.step,
            "run_id": self.run_id,
            "created_utc": stamp,
            "code_fingerprint": code_fingerprint(self.root),
            "git_commit": git_commit(self.root),
            "environment": environment_report(),
            "elapsed_seconds": round(time.perf_counter() - self.started, 3),
            "settings": self.settings,
            "results": results,
        }

    def save(self, results: dict[str, Any]) -> Path:
        """Write the record and update ``summary.json``. Returns the record path."""
        payload = self.record(results)
        path = self.directory / f"{payload['created_utc']}-{self.run_id}.json"
        write_json(path, payload)
        write_json(self.directory / "summary.json", payload)
        return path


def load_summary(root: Path, step: str, family: str = "stage2") -> dict[str, Any] | None:
    """Latest saved record of a step, or ``None`` when the step has not run."""
    path = root / "results" / family / step / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def timed(label: str):
    """Print how long the enclosed block took, e.g. ``[fit views] 212s``."""
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        shown = f"{elapsed / 60:.1f} min" if elapsed >= 120 else f"{elapsed:.0f}s"
        print(f"[{label}] {shown}")
