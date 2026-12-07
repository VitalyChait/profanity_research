"""Read the admitted ACL v3 analysis outputs and verify the predeclared grid."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from minorsafe.analysis.comparison import ARM_ORDER

RESULTS = Path(__file__).resolve().parents[2] / "results"
DATA_DIGEST = "4cc883e01802a7ad"
TAGS = ("v3", "v3s1", "v3s2")
MODELS = {
    "qwen25_15b": "Qwen2.5-1.5B",
    "qwen25_7b": "Qwen2.5-7B",
    "llama32_1b": "Llama-3.2-1B",
    "llama31_8b": "Llama-3.1-8B",
    "gemma3_1b": "Gemma-3-1B",
    "gemma3_4b": "Gemma-3-4B",
}
ARMS = dict(zip(ARM_ORDER, ("Raw", "Prompt", "Enc+FB", "QG+FB", "Enc+RW", "LoRA", "StTP"), strict=True))
GRID = pd.MultiIndex.from_product([MODELS, ARMS], names=["model", "arm"])
PROMPT = "m0b_sysprompt"
LORA = "m2_lora"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def unique_index(frame: pd.DataFrame, keys: str | list[str]) -> pd.DataFrame:
    """Index ``frame`` by ``keys`` and reject repeated keys, which pandas 4 no longer checks in set_index."""
    indexed = frame.set_index(keys)
    if not indexed.index.is_unique:
        repeated = indexed.index[indexed.index.duplicated()].unique().tolist()
        raise ValueError(f"Repeated {keys} keys: {repeated[:5]}")
    return indexed


def checked_table(path: Path, roster: pd.MultiIndex = GRID) -> pd.DataFrame:
    table = unique_index(pd.read_csv(path), ["model", "arm"])
    if set(table.index) != set(roster):
        raise ValueError(f"{path} has an unexpected model/arm roster")
    return table.loc[roster]


class Grid:
    """Resolve the publication roots and reject historical or incomplete analyses."""

    def __init__(self, results: Path):
        self.results = results
        self.roots = [results / f"method_comparison_test_{tag}" for tag in TAGS]
        self.pooled = results / "method_comparison_seeds_acl2027_v3" / "analysis"
        self.per_seed = []
        self.total_rows = 0
        evaluator = set()
        prompt_digests = set()
        for seed, root in enumerate(self.roots):
            analysis = root / "analysis"
            roster = read_json(analysis / "comparison_roster.json")
            if (
                roster.get("data_digests") != [DATA_DIGEST]
                or not roster.get("single_evaluator_and_corpus")
                or not roster.get("complete")
                or not roster.get("identical_prompts_across_models")
                or roster.get("rejected_shards") != []
            ):
                raise ValueError(f"{root} is missing a complete, matched frozen v3 grid")
            evaluator.update(roster["evaluator_digests"])
            manifests = [read_json(path) for path in (root / "runs/main_grid").glob("*/manifest.json")]
            counts = {
                (m["identity"]["generator"], m["identity"]["label"] or m["identity"]["method"])
                for m in manifests
            }
            if (
                len(manifests) != len(GRID)
                or counts != set(GRID)
                or any(
                    m["data_digest"] != DATA_DIGEST
                    or m["identity"]["seeds"] != [seed]
                    or m["expected"]["n"] != 300
                    or not isinstance(m.get("eval_ids_digest"), str)
                    or not m["eval_ids_digest"]
                    for m in manifests
                )
            ):
                raise ValueError(f"{root} lacks the expected {len(GRID)} seed-{seed} manifests")
            # The run identity hashes (example, seed) pairs. Compare the prompt-only digest here.
            prompt_digests.update(m["eval_ids_digest"] for m in manifests)
            self.total_rows += sum(m["expected"]["n"] for m in manifests)
            self.per_seed.append(checked_table(analysis / "comparison_table.csv"))
        if len(evaluator) != 1 or len(prompt_digests) != 1:
            raise ValueError("The three seeds must share the evaluator and prompt roster")
        self.primary = self.read_pooled()
        if (
            not self.primary.n_prompts.eq(self.per_seed[0].n_prompts).all()
            or not self.primary.n_responses.eq(sum(t.n_prompts for t in self.per_seed)).all()
        ):
            raise ValueError("Pooled primary counts differ from the three admitted seeds")

    def read_pooled(self, suffix: str = "") -> pd.DataFrame:
        return checked_table(self.pooled / f"comparison_seed_replication{suffix}.csv")

    def average(self, field: str) -> pd.Series:
        return pd.concat([table[field] for table in self.per_seed], axis=1).mean(axis=1, skipna=False)
