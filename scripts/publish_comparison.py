"""Validate the two isolated comparison workers and publish their run directories (added to an existing
comparison root when a larger grid runs as several pairs)."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from minorsafe.analysis.comparison import ARM_ORDER, EXT_ARM_ORDER
from minorsafe.config import load_prompts
from minorsafe.hardware import acquire_run_lock
from minorsafe.runner.shards import load_shards

# Stages run_comparison.sh runs as phase "main" (experiment main_grid); the others run as "pilot".
MAIN_GRID_STAGES = (
    "test",
    "ext",
    "trainseed",
    "unseen",
    "v4test",
    "v4mock",
    "v4steerablation",
    "v4lorascale",
    "v4loramoderate",
    "v4loradpo",
    "v4tunedfull",
    "v4age15gap",
    "v4age15confirm",
    "v4age15alt",
    "v4age15bb",
    "v4safechild",
)
# The labels of run_comparison.sh's trainseed and v4dev arms. v4dev adds prompt_generic once
# configs/prompts.yaml has system_prompts.teen_generic.
TRAINSEED_ARMS = ("m2_lora_ts14", "m2_lora_ts15")
V4STEERABLATION_ARMS = ("steer_ortho_fixed", "steer_ortho_sweep3")
V4LORASCALE_ARMS = (
    "lora_s025",
    "lora_s050",
    "lora_s075",
    "prompt_lora_s050",
    "prompt_steer_fixed",
)
V4LORAMODERATE_ARMS = (
    "lora_mod_attn",
    "lora_mod_ep1",
    "lora_mod_prompted",
)
V4LORADPO_ARMS = (
    "lora_dpo",
    "lora_dpo_replay",
    "lora_kl_replay",
    "prompt_lora_dpo_replay",
)
V4TUNEDFULL_ARMS = (
    "lora_kl_replay",
    "lora_dpo_replay",
    "lora_dpo_replay_w10",
    "prompt_steer_band3",
)
V4AGE15GAP_ARMS = (
    "prompt_policy",
    "prompt_steer_band3",
    "prompt_steer_band3_t15",
    "prompt_steer_band3_t15o",
    "lora_dpo_replay",
    "lora_dpo_replay_t15",
)
V4AGE15CONFIRM_ARMS = ("prompt_steer_band3", "prompt_steer_band3_t15")
V4AGE15ALT_ARMS = ("prompt_steer_band3", "prompt_steer_band3_t15o")
V4AGE15BB_ARMS = (
    "prompt_steer_band3",
    "prompt_steer_band3_t15",
    "prompt_steer_band3_t15o",
    "prompt_steer_band3_t15b",
    "prompt_steer_band3_t15s",
)
V4DEV_ARMS = (
    "raw",
    "prompt_policy",
    "prompt_concise",
    "prompt_enc_fb",
    "prompt_qg_fb",
    "prompt_enc_rw",
    "lora",
    "steer_ortho",
)


def expected_arms(stage: str) -> set[str]:
    """The arms every backbone of a stage must have. Until 2 December 2026 every stage but ext was checked
    against the v3 roster, so a dual-GPU v4dev or trainseed pair could never be published."""
    if stage == "ext":
        return set(EXT_ARM_ORDER)
    if stage == "trainseed":
        return set(TRAINSEED_ARMS)
    if stage == "v4steerablation":
        return set(V4STEERABLATION_ARMS)
    if stage == "v4lorascale":
        return set(V4LORASCALE_ARMS)
    if stage == "v4loramoderate":
        return set(V4LORAMODERATE_ARMS)
    if stage == "v4loradpo":
        return set(V4LORADPO_ARMS)
    if stage == "v4tunedfull":
        return set(V4TUNEDFULL_ARMS)
    if stage == "v4age15gap":
        return set(V4AGE15GAP_ARMS)
    if stage == "v4age15confirm":
        return set(V4AGE15CONFIRM_ARMS)
    if stage == "v4age15alt":
        return set(V4AGE15ALT_ARMS)
    if stage == "v4age15bb":
        return set(V4AGE15BB_ARMS)
    if stage in ("v4dev", "v4test", "v4mock", "v4latency", "v4safechild"):
        generic = "teen_generic" in (load_prompts().get("system_prompts") or {})
        return set(V4DEV_ARMS) | ({"prompt_generic"} if generic else set())
    return set(ARM_ORDER)


def publish(root: Path, stage: str, models: list[str]) -> Path:
    experiment = "main_grid" if stage in MAIN_GRID_STAGES else "pilot"
    expected = expected_arms(stage)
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
        if rejected or len(admitted) != len(expected) or arms != expected:
            raise ValueError(
                f"{model} has no complete, unique comparison roster under {root / 'workers'} ({stage}): "
                f"{len(admitted)} admitted and {len(rejected)} rejected shards, arms {sorted(arms)}, "
                f"expected {sorted(expected)}"
            )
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
    parser.add_argument(
        "stage",
        choices=(
            "dev",
            "test",
            "ext",
            "latency",
            "unseen",
            "trainseed",
            "v4dev",
            "v4test",
            "v4mock",
            "v4latency",
            "v4steerablation",
            "v4lorascale",
            "v4loramoderate",
            "v4loradpo",
            "v4tunedfull",
            "v4age15gap",
            "v4age15confirm",
            "v4age15alt",
            "v4age15bb",
            "v4safechild",
        ),
    )
    parser.add_argument("models", nargs=2)
    args = parser.parse_args()
    try:
        published = publish(args.root, args.stage, args.models)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"[run_comparison] {exc}\n")
    print(f"[run_comparison] Published validated shards to {published}")
