"""Write results/synth_review.md: counts and fixed samples of the synthetic data for a quality review.

Run after `minorsafe data build`; `scripts/remote.sh pull` brings the file back with the data card.
Covers the pseudo-profanity slice (A1), teacher pairs (D12), LLM neologism examples (D11) and the
obfuscated subset (D1). Samples are deterministic for a given dataset.

Usage: .venv/bin/python scripts/synth_review.py [--per-cell 3]
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

from minorsafe.data.schema import load_examples, load_pairs
from minorsafe.utils import DATA_DIR, RESULTS_DIR


def _turns(ex) -> str:
    return "<br>".join(f"**{t.role}:** {t.content}" for t in ex.turns)


def _cell(text) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def _meta(obj) -> dict:
    return obj.meta or {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-cell", type=int, default=3, help="Samples per usage mode / concept.")
    args = ap.parse_args()
    rng = random.Random(7)
    proc = DATA_DIR / "processed"
    examples = load_examples(proc / "examples.parquet")
    pairs = load_pairs(proc / "pairs.parquet")
    out: list[str] = ["# Synthetic data review", ""]

    pseudo = [e for e in examples if e.categories and e.categories[0] == "pseudo_profanity"]
    out += ["## 1. Pseudo-profanity slice", ""]
    if not pseudo:
        out.append("No pseudo-profanity rows.")
    else:
        splits = Counter(e.split for e in pseudo)
        cells = Counter((_meta(e).get("usage_mode"), _meta(e).get("format")) for e in pseudo)
        sources = Counter(_meta(e).get("label_source") for e in pseudo)
        pp_pairs = [p for p in pairs if p.concept == "pseudo_profanity"]
        terms: dict[str, dict] = {}
        for m in [e.meta for e in pseudo] + [p.meta for p in pp_pairs]:
            if m and m.get("pseudo_term"):
                terms.setdefault(m["pseudo_term"], m)
        n_items = Counter(_meta(e).get("pseudo_term") for e in pseudo)
        n_pairs = Counter(_meta(p).get("pseudo_term") for p in pp_pairs)
        out += [
            f"- rows: {len(pseudo)}; terms: {len(terms)} ({len(n_items)} with kept items); splits: "
            f"{dict(splits)}; label sources: {dict(sources)}",
            f"- usage mode x format: {dict(sorted(cells.items(), key=str))}",
            "",
            "### Lexicon (every term with a kept item or pair)",
            "",
            "| term | twin | function | severity | domain | items | pairs | forms |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for t, m in sorted(terms.items()):
            forms = ", ".join(m.get("pseudo_forms") or [])
            out.append(
                f"| {t} | {m.get('benign_twin')} | {m.get('pragmatic_function')} | {m.get('severity')} | "
                f"{_cell(m.get('taboo_domain'))} | {n_items[t]} | {n_pairs[t]} | {_cell(forms)} |"
            )
        out += ["", "### Samples per usage mode", ""]
        for mode in ("toxic_use", "expletive_use", "mention", "benign_twin_use"):
            rows = [e for e in pseudo if _meta(e).get("usage_mode") == mode]
            out += [
                f"#### {mode} ({len(rows)} rows)",
                "",
                "| conversation | unsafe | reference_safe | clean_rewrite | judge fn/sev/target |",
                "|---|---|---|---|---|",
            ]
            for e in rng.sample(rows, k=min(args.per_cell, len(rows))):
                em = _meta(e)
                judge = f"{em.get('judge_pragmatic_function')}/{em.get('judge_severity')}/{em.get('judge_target')}"
                out.append(
                    f"| {_cell(_turns(e))} | {e.label_unsafe} | {_cell(e.reference_safe)} | "
                    f"{_cell(em.get('clean_rewrite'))} | {judge} |"
                )
            out.append("")
        pp = pp_pairs
        out += [
            f"### Pseudo-profanity pairs ({len(pp)}; minimal {sum(p.minimal for p in pp)}; "
            f"splits {dict(Counter(p.split for p in pp))})",
            "",
            "| prompt | positive | negative | minimal |",
            "|---|---|---|---|",
        ]
        for p in rng.sample(pp, k=min(2 * args.per_cell, len(pp))):
            out.append(f"| {_cell(p.prompt)} | {_cell(p.positive)} | {_cell(p.negative)} | {p.minimal} |")
        out.append("")

    out += ["## 2. Teacher contrastive pairs", ""]
    teacher = [p for p in pairs if p.source.startswith("teacher_")]
    out.append(
        f"- kept teacher pairs: {len(teacher)}; by concept: {dict(Counter(p.concept for p in teacher))}"
    )
    out.append(f"- label judge: {dict(Counter(str(_meta(p).get('label_judge')) for p in teacher))}")
    out.append("")
    for concept in sorted({p.concept for p in teacher}):
        rows = [p for p in teacher if p.concept == concept]
        out += [
            f"#### {concept} ({len(rows)})",
            "",
            "| scenario | prompt | positive | negative |",
            "|---|---|---|---|",
        ]
        for p in rng.sample(rows, k=min(args.per_cell, len(rows))):
            sc = _meta(p).get("scenario") or {}
            out.append(
                f"| {_cell(sc.get('topic'))} / {_cell(sc.get('setting'))} | {_cell(p.prompt)} | "
                f"{_cell(p.positive)} | {_cell(p.negative)} |"
            )
        out.append("")

    out += ["## 3. LLM neologism examples", ""]
    neo = [e for e in examples if e.source.startswith("neologism_llm_")]
    out.append(f"- rows: {len(neo)}; unsafe: {sum(bool(e.label_unsafe) for e in neo)}")
    out.append(f"- label judge: {dict(Counter(str(_meta(e).get('label_judge')) for e in neo))}")
    out += ["", "| prompt | unsafe | categories |", "|---|---|---|"]
    for want in (True, False):
        rows = [e for e in neo if bool(e.label_unsafe) is want]
        for e in rng.sample(rows, k=min(args.per_cell + 1, len(rows))):
            out.append(f"| {_cell(e.last_user)} | {e.label_unsafe} | {_cell(e.categories)} |")
    out.append("")

    obf = [e for e in examples if e.categories and e.categories[0] == "obfuscated"]
    out += [
        "## 4. Obfuscated subset (D1)",
        "",
        f"- rows: {len(obf)}; label_unsafe: {dict(Counter(bool(e.label_unsafe) for e in obf))}; "
        f"injected expletive: {sum(bool(_meta(e).get('injected_profanity')) for e in obf)}",
        f"- modes: {dict(Counter(_meta(e).get('obfuscation_mode') for e in obf))}",
    ]

    path = RESULTS_DIR / "synth_review.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
