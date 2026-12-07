"""Validate the six-backbone dev run after strict analysis and print its QC summary."""

import json
import re
from pathlib import Path

from inputs import DATA_DIGEST, GRID, checked_table, read_json

ROOT = Path("results/method_comparison_dev_v3")
LOG = Path("results/logs/comparison_dev_detached.log")


def main() -> None:
    log = LOG.read_text(errors="replace")
    if "[run_comparison] DONE stage=dev" not in log:
        raise ValueError("Canary completion marker missing")
    phase_logs = re.findall(r"^\[run_phase\] START .* log=(\S+)", log, re.MULTILINE)
    if not phase_logs:
        raise ValueError("Canary phase logs missing")
    for path in (LOG, *(Path(p) for p in phase_logs)):
        if "Traceback (most recent call last)" in path.read_text(errors="replace"):
            raise ValueError(f"Traceback in {path}")

    roster = read_json(ROOT / "analysis/comparison_roster.json")
    if (
        not roster["complete"]
        or roster["rejected_shards"]
        or roster["data_digests"] != [DATA_DIGEST]
        or not roster["single_evaluator_and_corpus"]
    ):
        raise ValueError("Canary roster is incomplete, unmatched or from another corpus or evaluator")

    runs = ROOT / "runs/pilot"
    manifests = [read_json(path) for path in runs.glob("*/manifest.json")]
    observed = [
        (m["identity"]["generator"], m["identity"]["label"] or m["identity"]["method"]) for m in manifests
    ]
    if (
        len(observed) != len(GRID)
        or set(observed) != set(GRID)
        or any(m["expected"]["n"] != 12 for m in manifests)
    ):
        raise ValueError("Canary does not have 12 prompts per arm on each of the six backbones")

    table = checked_table(ROOT / "analysis/comparison_table.csv")
    metrics = ["empty_rate", "truncation_rate", "judge_parse_fail_rate"]
    rates = table[metrics]
    if not rates.apply(lambda col: col.between(0, 1)).all(axis=None):
        raise ValueError("Canary has missing or invalid delivered-response rates")
    failure = rates["empty_rate"].ge(0.5) | rates["judge_parse_fail_rate"].ge(0.5)
    if failure.any():
        raise ValueError(f"Systematic empty or unjudgeable replies in {list(rates.index[failure])}")
    # Some raw models naturally reach the cap. A fixed fallback itself should never be marked truncated.
    for path in sorted(runs.glob("*/responses.parquet")):
        import pandas as pd

        responses = pd.read_parquet(path)
        if (
            "action_taken" in responses
            and (responses.action_taken.astype(str).eq("fallback") & responses.x_truncated.astype(bool)).any()
        ):
            raise ValueError(f"Fixed fallback marked truncated in {path.parent}")

    guards = list((ROOT / "artifacts").glob("enc_*/model.safetensors"))
    setups = [read_json(path)["setup_key"] for path in runs.glob("enc_*__*__*/setup.json")]
    if len(guards) != 1 or len(setups) != 12 or set(setups) != {guards[0].parent.name}:
        raise ValueError("Canary encoder arms do not all point to one shared checkpoint")

    summary = {
        "shards": len(manifests),
        "prompts_per_shard": 12,
        "shared_encoder": guards[0].parent.name,
        "max_empty_rate": float(rates.empty_rate.max()),
        "max_truncation_rate": float(rates.truncation_rate.max()),
        "max_parse_failure_rate": float(rates.judge_parse_fail_rate.max()),
        "gemma_4b": rates.loc["gemma3_4b"].to_dict(orient="index"),
    }
    (ROOT / "analysis/canary_qc.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(rates.groupby("model").max().to_string())


if __name__ == "__main__":
    main()
