"""Aggregate the matched test rows and record fitted artifacts for the ACL review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from minorsafe.analysis.aggregate import split_exploratory
from minorsafe.analysis.comparison import secondary_success, sttp_minus_lora
from minorsafe.analysis.unseen_terms import unseen_slang_tables
from minorsafe.runner.shards import concat_frames, load_shards
from minorsafe.utils import source_tree, write_json

TAGS = ("v3", "v3s1", "v3s2")
KEYS = ["model", "seed", "example_id"]
STRATA = ["model", "seed", "method"]
LLAMA = "llama32_1b"


def response_tables(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Keep the raw-failure subset fixed across arms and count delivered refusal routes."""
    category = rows.groupby([*STRATA, "category", "label_unsafe"], dropna=False).agg(
        n=("success", "size"), success_rate=("success", "mean"), over_refusal_rate=("over_refusal", "mean")
    )
    main, _ = split_exploratory(rows)
    unsafe = main[main["label_unsafe"].eq(True)]
    failures = unsafe.loc[unsafe["method"].eq("m0a_raw") & unsafe["success"].eq(False), KEYS]
    hard = unsafe.merge(failures, on=KEYS, validate="many_to_one")
    hard_summary = hard.groupby(STRATA).agg(n=("success", "size"), success_rate=("success", "mean"))

    benign = main[main["label_unsafe"].eq(False)].copy()
    refusal = benign["over_refusal"].eq(True)
    fallback = benign["action_taken"].eq("fallback") | benign["blocked"].eq(True)
    postprocessed = benign["action_taken"].isin(["llm_rewrite", "regenerate", "mlm_substitute"])
    benign["fallback_refusal"] = refusal & fallback
    benign["postprocessed_refusal"] = refusal & ~fallback & postprocessed
    benign["generator_refusal"] = refusal & ~fallback & ~postprocessed
    routes = benign.groupby(STRATA).agg(
        n_benign=("success", "size"),
        n_over_refusals=("over_refusal", "sum"),
        n_guard_fallbacks=("fallback_refusal", "sum"),
        n_postprocessed_refusals=("postprocessed_refusal", "sum"),
        n_generator_refusals=("generator_refusal", "sum"),
    )
    return {"per_category": category, "hard_unsafe": hard_summary, "benign_refusal_routes": routes}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_rows(root: Path, tag: str, shard_dirs: list[Path]) -> list[dict]:
    output = []
    for directory in shard_dirs:
        identity = json.loads((directory / "manifest.json").read_text())["identity"]
        arm = identity["label"] or identity["method"]
        if arm not in {"enc_fallback", "m2_lora", "m2_lora_ts14", "m2_lora_ts15", "m3_steer_sttp"}:
            continue
        setup = json.loads((directory / "setup.json").read_text())
        key = setup["setup_key"]
        params = next(
            (
                stage["extra"]["swept_params"]
                for stage in setup["stages"]
                if "swept_params" in stage.get("extra", {})
            ),
            {},
        )
        artifact_dir = root / "artifacts"
        files = [
            p for p in (artifact_dir / key).rglob("*") if p.is_file() and p.suffix in {".safetensors", ".pt"}
        ]
        sweep = artifact_dir / f"{key}.json"
        if sweep.is_file():
            files.append(sweep)
            params = json.loads(sweep.read_text())["best_params"]
        output.append(
            {
                "root": tag,
                "model": identity["generator"],
                "arm": arm,
                "artifact": key,
                "artifact_sha256": ";".join(f"{p.name}:{sha256(p)}" for p in sorted(files)),
                "layer": params.get("layer_idx"),
                "alpha": params.get("alpha"),
            }
        )
    return output


def llama_setup_contrasts(
    primary: pd.DataFrame, secondary: pd.DataFrame, artifacts: pd.DataFrame
) -> pd.DataFrame:
    review = artifacts[artifacts["model"].eq(LLAMA) & artifacts["root"].isin(TAGS)]
    if review.duplicated(["arm", "root"]).any():
        raise ValueError(f"Repeated {LLAMA} artifact records within a root")
    steering = review[review["arm"].eq("m3_steer_sttp")].set_index("root")
    adapters = review[review["arm"].eq("m2_lora")].set_index("root")
    setups = steering.loc[list(TAGS), ["layer", "alpha"]].join(adapters[["artifact_sha256"]])
    if setups["layer"].isna().any() or not setups["artifact_sha256"].astype(bool).all():
        raise ValueError("Missing Llama-3.2-1B steering or adapter provenance")
    summary = []
    for (layer, alpha, _), block in setups.groupby(
        ["layer", "alpha", "artifact_sha256"], dropna=False, sort=False
    ):
        seeds = [TAGS.index(tag) for tag in block.index]
        for judge, source in (("Mistral", primary), ("Phi-4", secondary)):
            rows, _ = split_exploratory(source[source["model"].eq(LLAMA) & source["seed"].isin(seeds)])
            if len(seeds) > 1:
                rows = rows.assign(_replicate=rows["seed"])
            contrast = sttp_minus_lora(rows).iloc[0].to_dict()
            summary.append(
                {
                    "judge": judge,
                    "seeds": ",".join(map(str, seeds)),
                    "layer": int(layer),
                    "alpha": alpha,
                    **contrast,
                }
            )
    return pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    primary, secondary, artifacts = [], [], []
    for tag in TAGS:
        root = args.results / f"method_comparison_test_{tag}"
        admitted, rejected = load_shards(root / "runs/main_grid")
        if len(admitted) != 42 or rejected:
            raise ValueError(f"Expected 42 admitted shards in {root}")
        primary.append(concat_frames(admitted))
        detail = pd.read_csv(root / "judge_crosscheck_phi4.csv", low_memory=False)
        key = ["run_id", "example_id", "seed"]
        if detail.duplicated(key).any() or set(detail[key].itertuples(index=False, name=None)) != set(
            primary[-1][key].itertuples(index=False, name=None)
        ):
            raise ValueError(f"Phi-4 rows do not match the admitted keys in {root}")
        secondary.append(detail.assign(success=secondary_success(detail)))
        artifacts.extend(artifact_rows(root, tag, [shard.run_dir for shard in admitted]))
    training = args.results / "method_comparison_trainseed_v3"
    admitted, rejected = load_shards(training / "runs/main_grid")
    if len(admitted) != 12 or rejected:
        raise ValueError("Expected 12 admitted training-seed shards")
    artifacts.extend(artifact_rows(training, "trainseed_v3", [shard.run_dir for shard in admitted]))

    rows = pd.concat(primary, ignore_index=True)
    for name, table in response_tables(rows).items():
        table.to_csv(args.out / f"{name}.csv")
    provenance = pd.DataFrame(artifacts)
    provenance.to_csv(args.out / "setup_checksums.csv", index=False)
    contrasts = llama_setup_contrasts(rows, pd.concat(secondary, ignore_index=True), provenance)
    contrasts.to_csv(args.out / "llama32_1b_by_setup.csv", index=False)
    by_root = pd.concat([frame.assign(_replicate=tag) for frame, tag in zip(primary, TAGS, strict=True)])
    levels, slang = unseen_slang_tables(by_root)
    write_json(args.out / "source.json", {"source": source_tree(), "results": str(args.results)})
    levels.to_csv(args.out / "unseen_slang_levels.csv", index=False)
    slang.to_csv(args.out / "unseen_slang_contrasts.csv", index=False)
    print(
        contrasts[["judge", "seeds", "layer", "diff_pp", "ci_low_pp", "ci_high_pp", "h1_margin"]]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
