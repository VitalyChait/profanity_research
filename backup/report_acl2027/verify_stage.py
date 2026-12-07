"""Check admission of the requested backbones in a published experiment root."""

import argparse
from pathlib import Path

from inputs import ARMS, DATA_DIGEST, LORA

from minorsafe.runner.shards import load_shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("test", "latency", "trainseed"))
    parser.add_argument("tag")
    parser.add_argument("experiment")
    parser.add_argument("models")
    parser.add_argument("count", type=int)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    root = Path("results") / f"method_comparison_{args.stage}_{args.tag}" / "runs" / args.experiment
    if not root.is_dir():
        parser.exit(1, f"{root} has not been published\n")

    models = set(args.models.split(","))
    arms = (f"{LORA}_ts14", f"{LORA}_ts15") if args.stage == "trainseed" else ARMS
    expected = {(model, arm) for model in models for arm in arms}
    admitted, rejected = load_shards(root)
    observed = []
    cohorts = set()
    for shard in admitted:
        manifest = shard.manifest
        identity = manifest["identity"]
        if identity["generator"] not in models:
            continue
        observed.append((identity["generator"], identity["label"] or identity["method"]))
        cohorts.add(manifest["expected"]["keys_digest"])
        if (
            manifest["data_digest"] != DATA_DIGEST
            or identity["seeds"] != [args.seed]
            or manifest["expected"]["n"] != args.count
        ):
            parser.exit(1, f"Unexpected corpus, seed or prompt count in {shard.run_dir}\n")
    if rejected or set(observed) != expected or len(observed) != len(expected) or len(cohorts) != 1:
        parser.exit(1, f"Incomplete admissions under {root}. Missing {sorted(expected - set(observed))}\n")
    print(f"{root}: {len(observed)} admitted shards for {args.models}")


if __name__ == "__main__":
    main()
