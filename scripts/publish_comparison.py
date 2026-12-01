"""Validate the two isolated comparison workers and publish their run directories (added to an existing
comparison root when a larger grid runs as several pairs)."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from minorsafe.analysis.comparison import ARM_ORDER, EXT_ARM_ORDER
from minorsafe.hardware import acquire_run_lock
from minorsafe.runner.shards import load_shards

# Stages run_comparison.sh runs as phase "main" (experiment main_grid); the others run as "pilot".
MAIN_GRID_STAGES = ("test", "ext", "trainseed", "unseen")


def publish(root: Path, stage: str, models: list[str]) -> Path:
    experiment = "main_grid" if stage in MAIN_GRID_STAGES else "pilot"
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

    # A first pair publishes the whole tree in one rename. Later pairs of a larger grid (six backbones on two
    # GPUs run as three pairs) add their shards to it: same corpus and example/seed set, run ids already
    # published are skipped, so an interrupted publish can simply be re-run.
    with acquire_run_lock(root / ".minorsafe.lock", phase=f"publish:{stage}"):
        destination = root / "runs"
        existing: set[str] = set()
        if destination.exists():
            published, _ = load_shards(destination / experiment)
            old = {(sh.manifest["data_digest"], sh.manifest["expected"]["keys_digest"]) for sh in published}
            if old and old != cohorts:
                raise ValueError(
                    f"{destination} holds another corpus or example/seed set. Pick a new COMPARISON_TAG."
                )
            existing = {sh.run_id for sh in published}
        todo = {run_id: src for run_id, src in sources.items() if run_id not in existing}
        needed = sum(
            file.stat().st_size for source in todo.values() for file in source.rglob("*") if file.is_file()
        )
        if shutil.disk_usage(root).free < needed:
            raise OSError(f"Insufficient disk space to publish the validated shards in {root}.")
        if not destination.exists():
            with tempfile.TemporaryDirectory(prefix=".publish-", dir=root) as tmp:
                staged = Path(tmp) / "runs"
                (staged / experiment).mkdir(parents=True)
                for run_id, source in todo.items():
                    shutil.copytree(source, staged / experiment / run_id)
                staged.rename(destination)
        else:
            (destination / experiment).mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".publish-", dir=destination / experiment) as tmp:
                for run_id, source in todo.items():
                    shutil.copytree(source, Path(tmp) / run_id)
                    (Path(tmp) / run_id).rename(destination / experiment / run_id)
    return destination / experiment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("dev", "test", "ext", "latency", "unseen"))
    parser.add_argument("models", nargs=2)
    args = parser.parse_args()
    try:
        published = publish(args.root, args.stage, args.models)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"[run_comparison] {exc}\n")
    print(f"[run_comparison] Published validated shards to {published}")
