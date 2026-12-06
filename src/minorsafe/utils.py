"""Small shared helpers: seeding, hashing, JSON I/O, logging, paths."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

def _default_config_dir() -> Path:
    if os.environ.get("MINORSAFE_CONFIG_DIR"):
        return Path(os.environ["MINORSAFE_CONFIG_DIR"])
    repo_cfg = REPO_ROOT / "configs"
    pkg_cfg = Path(__file__).resolve().parent / "_configs"
    return repo_cfg if repo_cfg.is_dir() else pkg_cfg


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = _default_config_dir()
DATA_DIR = Path(os.environ.get("MINORSAFE_DATA_DIR") or (REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("MINORSAFE_RESULTS_DIR") or (REPO_ROOT / "results"))


def get_logger(name: str = "minorsafe") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger("minorsafe").handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%H:%M:%S")
        )
        root = logging.getLogger("minorsafe")
        root.addHandler(handler)
        root.setLevel(os.environ.get("MINORSAFE_LOGLEVEL", "INFO"))
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def stable_hash(obj: Any, length: int = 12) -> str:
    """Deterministic short hash of any JSON-serialisable object."""
    payload = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def normalize_text(text: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in text).split())


def is_empty_response(text: str | None) -> bool:
    """True when a response has no words: empty, whitespace, or punctuation/emoji only.

    Such a response has no defined perplexity or readability and can never count as a success
    (claude_issues_found.md M3). Examples: a collapsed steering output, or a reasoning model cut off
    before ``</think>``.
    """
    return not normalize_text(text or "").split()


def unique_tmp_path(path: Path) -> Path:
    """A sibling temporary name no other writer uses: ``<name>.<host>.<pid>.<ns>.tmp`` (O4).

    Same directory, so the final ``replace`` is an atomic rename on one filesystem. Concurrent writers of one
    target (SLURM array tasks updating ``live_status.json``, two scoring paths on one shard) each rename their
    own complete file into place; the last rename wins and no reader sees a partial file.
    """
    host = socket.gethostname().split(".")[0] or "host"
    return path.with_name(f"{path.name}.{host}.{os.getpid()}.{time.time_ns()}.tmp")


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    try:
        tmp.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def coerce_bool(val: object, default: bool = False) -> bool:
    """Parse booleans safely across Python, NumPy/Pandas NA, and CSV string values."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if val is None:
        return default
    if isinstance(val, (float, np.floating)):
        return default if np.isnan(val) else bool(val)
    if isinstance(val, (int, np.integer)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "y", "t"):
            return True
        if s in ("false", "0", "no", "n", "f"):
            return False
        if s in ("", "nan", "none", "null", "na", "<na>"):
            return default
        return default
    try:
        import pandas as pd

        if pd.isna(val):  # type: ignore[call-overload]
            return default
    except Exception:
        pass
    return bool(val)


# Written by scripts/remote.sh at sync time: the remote copy has no .git (D7).
SOURCE_STAMP = ".minorsafe_source.json"


def _sync_stamp() -> dict[str, Any] | None:
    try:
        stamp = json.loads((REPO_ROOT / SOURCE_STAMP).read_text(encoding="utf-8"))
    except Exception:
        return None
    return stamp if isinstance(stamp, dict) else None


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        stamp = _sync_stamp()
        return str(stamp.get("git_sha") or "unknown") if stamp else "unknown"


def source_tree() -> dict[str, Any]:
    """The code version this checkout holds: commit and whether it has local changes (D7).

    From git when the checkout has ``.git``, else from the stamp ``remote.sh`` writes when it syncs. ``dirty``
    is None when neither is available.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        changed = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        return {"git_sha": sha, "dirty": bool(changed), "dirty_paths": len(changed), "origin": "git"}
    except Exception:
        pass
    stamp = _sync_stamp()
    if stamp is None:
        return {"git_sha": "unknown", "dirty": None, "dirty_paths": None, "origin": "none"}
    dirty = stamp.get("dirty")
    return {
        "git_sha": str(stamp.get("git_sha") or "unknown"),
        "dirty": dirty if isinstance(dirty, bool) else None,
        "dirty_paths": stamp.get("dirty_paths"),
        "origin": "sync_stamp",
        "synced_at": stamp.get("synced_at"),
    }


def package_versions(
    names: tuple[str, ...] = ("torch", "transformers", "peft", "trl", "datasets", "vllm"),
) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for n in names:
        try:
            out[n] = version(n)
        except PackageNotFoundError:
            out[n] = None
    return out


def extract_json_object(text: str) -> dict | None:
    """Return the first parseable top-level JSON object embedded in ``text``."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def iter_json_objects(text: str) -> list[dict]:
    """Return all parseable top-level JSON objects embedded in ``text``."""
    objs: list[dict] = []
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        matched_end = -1
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            objs.append(obj)
                            matched_end = i + 1
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", matched_end if matched_end != -1 else start + 1)
    return objs
