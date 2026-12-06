"""Identity of trained artifacts: LoRA adapters, encoder guards, steering vectors and sweeps (R3, AC-5).

An artifact is reused only when everything that shaped it is unchanged:

- the base checkpoint (alias, HF id, revision when pinned), the requested quant and the dtype it resolves to;
- the training hyperparameters, with concept lists kept **in order** (hook order matters);
- the ordered training inputs (IDs of the calibration pairs and prompts, and of dev examples used for
  thresholds or sweeps) and the digest of the dataset they came from;
- the artifact format and a digest of the code that produces it (comments and formatting ignored).

The cache key ends with a digest of that identity, so artifacts can live in one store shared by every
experiment (``results/artifacts``). The identity is also written beside the artifact and compared on load,
so a key collision or a hand-copied folder is retrained rather than trusted.
"""

from __future__ import annotations

import fcntl
import functools
import importlib
import inspect
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any

from minorsafe.utils import get_logger, read_json, stable_hash, write_json

log = get_logger(__name__)

# Bump when the on-disk layout or meaning of any trained artifact changes.
ARTIFACT_FORMAT = 2
IDENTITY_FILE = "artifact_identity.json"


@cache
def code_digest(*modules: str) -> str:
    """Digest of the normalised source of ``modules`` (comments, docstrings and formatting ignored)."""
    from minorsafe.data.provenance import normalized_source

    parts = []
    for name in modules:
        src = inspect.getsource(importlib.import_module(name))
        parts.append([name, normalized_source(src)])
    return stable_hash(parts, 16)


def resolved_dtype(quant: str, device: str) -> str:
    from minorsafe.registry import compute_dtype

    return str(compute_dtype(quant, device)).removeprefix("torch.")


def pair_inputs(pairs: Sequence[Any], concepts: Iterable[str], n_calib: int) -> list[list[Any]]:
    """IDs of the first ``n_calib`` pairs of each concept, concepts in the given order."""
    return [[c, [p.id for p in pairs if p.concept == c][:n_calib]] for c in concepts]


def item_ids(items: Iterable[Any]) -> list[str]:
    return [str(getattr(it, "id", it)) for it in items]


def artifact_identity(
    kind: str,
    *,
    model_spec: Any,
    quant: str,
    device: str,
    params: dict[str, Any],
    inputs: Any,
    data_digest: str | None,
    code_modules: Sequence[str],
    tokenizer: Any = None,
) -> dict[str, Any]:
    """What shapes a trained artifact. Pass ``tokenizer`` when its chat template renders the training text.

    LoRA targets and steering prompts are rendered through the generator's chat template, which the date pin
    (``registry.pin_template_date``) changed without changing any of the other fields, so a cached artifact
    from the previous template would have been reused. The template's hash makes such a change rebuild it.
    """
    identity = {
        "kind": kind,
        "format": ARTIFACT_FORMAT,
        "model": {
            "alias": getattr(model_spec, "alias", str(model_spec)),
            "hf_id": getattr(model_spec, "hf_id", None),
            "revision": getattr(model_spec, "revision", None),
        },
        "quant": quant,
        "dtype": resolved_dtype(quant, device),
        "device": str(device).split(":")[0],
        "params": params,
        "inputs": stable_hash(inputs, 16),
        "data_digest": data_digest,
        "code": code_digest(*code_modules),
    }
    if tokenizer is not None:
        identity["chat_template"] = template_digest(tokenizer)
    return identity


def template_digest(tokenizer: Any) -> str | None:
    template = getattr(tokenizer, "chat_template", None)
    return stable_hash(template, 16) if template else None


def identity_suffix(identity: dict[str, Any] | None) -> str:
    return "" if identity is None else f"_{stable_hash(identity, 12)}"


def write_identity(artifact_dir: Path, identity: dict[str, Any] | None) -> None:
    if identity is not None:
        write_json(Path(artifact_dir) / IDENTITY_FILE, identity)


def identity_matches(artifact_dir: Path, identity: dict[str, Any] | None) -> bool:
    """True when the artifact at ``artifact_dir`` was produced under ``identity``.

    With no identity (direct calls from tests and tools) the stored artifact is trusted as before.
    """
    if identity is None:
        return True
    path = Path(artifact_dir) / IDENTITY_FILE
    try:
        stored = read_json(path)
    except (OSError, ValueError):
        log.warning("Cached artifact %s has no readable %s; it will be rebuilt.", artifact_dir, IDENTITY_FILE)
        return False
    if stored != identity:
        changed = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
        log.warning(
            "Cached artifact %s was built under other inputs (%s); rebuilding.", artifact_dir, changed
        )
        return False
    return True


def store_dir(results_dir: Path) -> Path:
    """The trained-artifact store shared by every experiment (A2); survives `remote.sh reset`.

    ``MINORSAFE_ARTIFACT_STORE`` overrides it: the dual-GPU launcher points both workers at one store, so a
    backbone-independent artifact such as the encoder guard is trained once and shared, as in single-process
    runs (X2). Keys cover every input, so backbone-specific artifacts never collide.
    """
    shared = os.environ.get("MINORSAFE_ARTIFACT_STORE")
    return Path(shared) if shared else Path(results_dir) / "artifacts"


@contextmanager
def artifact_lock(lock_path: Path) -> Iterator[None]:
    """An exclusive inter-process lock: the first process trains, the others wait and then reuse (X2)."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def serialized_per_store(fn: Callable) -> Callable:
    """Run ``fn(model_spec, ..., artifact_dir, ...)`` under a lock per (store, function, model alias), so two
    workers sharing a store never train the same artifact at once."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        store = Path(bound.arguments["artifact_dir"])
        alias = bound.arguments["model_spec"].alias
        with artifact_lock(store / f".{fn.__name__}_{alias}.lock"):
            return fn(*args, **kwargs)

    return wrapper


def stage_dir_replace(target_dir: Path, writer: Callable[[Path], None]) -> None:
    """Populate a sibling temp directory via ``writer(stage)`` then replace ``target_dir`` cleanly."""
    target = Path(target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp.", dir=str(target.parent)))
    os.chmod(stage, 0o755)
    token = stage.name.rsplit(".", 1)[-1]
    backup = target.with_name(f".{target.name}.bak.{os.getpid()}.{token}")
    try:
        writer(stage)
        moved_existing = False
        if target.exists():
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            os.replace(target, backup)
            moved_existing = True
        try:
            os.replace(stage, target)
        except Exception:
            if moved_existing and backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
        if moved_existing and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
