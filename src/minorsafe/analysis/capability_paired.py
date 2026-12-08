"""Paired capability contrast: an arm against its parent on the same tinyMMLU / tinyGSM8K items.

Reads each shard's ``capability.json`` (per-item ``task``, ``id`` and ``correct`` only; no item text is written). Per
backbone and task, and pooled over both tasks, it reports both accuracies, the items lost and gained, an exact
McNemar p-value, and a Holm-adjusted p over every row of the table.

    python -m minorsafe.analysis.capability_paired <root>/runs/main_grid [<root2>/runs/main_grid ...] \\
        --arm prompt_steer_band3_t15 --arm prompt_steer_band3_t15o --parent prompt_steer_band3 \\
        --out results/acl2027/age15_gap/capability
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

POOLED = "pooled"


def load_items(roots: list[Path]) -> dict[tuple[str, str], dict[tuple[str, str], bool]]:
    """{(model, arm): {(task, item id): correct}}; a run directory name met twice is read once."""
    out: dict[tuple[str, str], dict[tuple[str, str], bool]] = {}
    seen: set[str] = set()
    for root in roots:
        for d in sorted(Path(root).iterdir()):
            f = d / "capability.json"
            if not f.is_file() or d.name in seen:
                continue
            seen.add(d.name)
            arm, model = d.name.split("__")[:2]
            items = json.loads(f.read_text()).get("items") or []
            out[(model, arm)] = {(str(it["task"]), str(it["id"])): bool(it["correct"]) for it in items}
    return out


def _holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    adj, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_table(items: dict, arms: list[str], parent: str) -> pd.DataFrame:
    rows = []
    for model in sorted({m for m, _ in items}):
        par = items.get((model, parent))
        if par is None:
            continue
        for arm in arms:
            a = items.get((model, arm))
            if a is None:
                continue
            shared = [k for k in par if k in a]
            if not shared:  # e.g. a capability.json without per-item records: nothing to pair
                continue
            for task in [*sorted({k[0] for k in shared}), POOLED]:
                ks = shared if task == POOLED else [k for k in shared if k[0] == task]
                lost = sum(par[k] and not a[k] for k in ks)
                gained = sum(a[k] and not par[k] for k in ks)
                p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0
                rows.append(
                    {
                        "model": model,
                        "arm": arm,
                        "task": task,
                        "n": len(ks),
                        "parent_acc": sum(par[k] for k in ks) / len(ks),
                        "arm_acc": sum(a[k] for k in ks) / len(ks),
                        "lost": lost,
                        "gained": gained,
                        "mcnemar_p": float(p),
                    }
                )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["holm_p"] = _holm(df["mcnemar_p"].tolist())
    return df


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--parent", default="prompt_steer_band3")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    table = paired_table(load_items(args.roots), args.arm, args.parent)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "capability_paired.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
