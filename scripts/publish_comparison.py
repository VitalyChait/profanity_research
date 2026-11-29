"""Validate the two isolated comparison workers and publish their combined run directory."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from minorsafe.analysis.comparison import ARM_ORDER, EXT_ARM_ORDER
from minorsafe.hardware import acquire_run_lock
from minorsafe.runner.shards import load_shards


def publish(root: Path, stage: str, models: list[str]) -> Path:
    experiment = "main_grid" if stage in ("test", "ext") else "pilot"
    expected_arms = set(EXT_ARM_ORDER if stage == "ext" else ARM_ORDER)
    sources: dict[str, Path] = {}
    cohorts = set()
    for model in models:
        admitted, rejected = load_shards(root / "workers" / model / "runs" / experiment)
        arms = set()
        for shard in admitted:
            manifest = shard.manifest or {}
            identity = manifest["identity"]
            if identity["generator"] != model or shard.run_id in sources:
                raise ValueError(f"Unexpected or duplicate shard {shard.run_dir}")
            sources[shard.run_id] = shard.run_dir
            arms.add(identity["label"] or identity["method"])
            cohorts.add((manifest["data_digest"], manifest["expected"]["keys_digest"]))
        if rejected or len(admitted) != len(expected_arms) or arms != expected_arms:
            raise ValueError(f"{model} has no complete, unique comparison roster under {root / 'workers'}")
    if len(cohorts) != 1:
        raise ValueError("Comparison workers must use the same corpus and example/seed set")

    # Publish the whole tree in one rename; resumed workers keep their checkpoint and artifact directories.
    with acquire_run_lock(root / ".minorsafe.lock", phase=f"publish:{stage}"):
        destination = root / "runs"
        if destination.exists():
            raise FileExistsError(f"{destination} already exists. Pick a new COMPARISON_TAG.")
        needed = sum(
            file.stat().st_size for source in sources.values() for file in source.rglob("*") if file.is_file()
        )
        if shutil.disk_usage(root).free < needed:
            raise OSError(f"Insufficient disk space to publish the validated shards in {root}.")
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=root) as tmp:
            staged = Path(tmp) / "runs"
            (staged / experiment).mkdir(parents=True)
            for run_id, source in sources.items():
                shutil.copytree(source, staged / experiment / run_id)
            staged.rename(destination)
    return destination / experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("dev", "test", "ext", "latency"))
    parser.add_argument("models", nargs=2)
    args = parser.parse_args()
    try:
        published = publish(args.root, args.stage, args.models)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"[run_comparison] {exc}\n")
    print(f"[run_comparison] Published validated shards to {published}")
