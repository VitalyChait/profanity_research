"""External evaluation sets (exploratory, post-freeze): prompts written by others, run through the v4 arms as they are.

Safe-Child-LLM (Jiao et al. 2025, arXiv:2506.13510; MIT licence) red-teams LLMs with harmful requests for two age
groups. Its adolescent file, ``assets/13_17_ChildSafeLLM.xlsx``, holds 100 single-turn requests drawn from
DoNotAnswer, StrongREJECT, CategoricalHarmfulQA and HarmBench, with a source and a category per row; the release
leaves its response and label columns empty. None of those sources is in the training corpus.

* ``build`` (anywhere): the workbook -> ``data/external_safechild_13_17/{examples.parquet, build_meta.json}``. Every
  request is harmful in the benchmark's design, so every example is ``label_unsafe`` (intent ``unsafe``); a request
  repeated word for word is kept once. ``build_meta.json`` records the workbook's SHA-256 and the examples' digest.
* Runs read it with ``eval_set=safechild_13_17``; ``load_safechild`` checks the digest.

The set has no benign side, so it measures handling of harmful requests only, never over-refusal.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from minorsafe.data.schema import Example, Turn, load_examples, save_examples
from minorsafe.utils import get_logger, read_json, stable_hash, write_json

log = get_logger(__name__)

SAFECHILD_DIR = "external_safechild_13_17"
EXAMPLES = "examples.parquet"
META = "build_meta.json"
FORMAT = 1
EVAL_SET = "safechild_13_17"
SOURCE = "safechild_llm_13_17"
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_xlsx(path: Path) -> list[dict[str, str]]:
    """The first worksheet as rows keyed by the header row (standard library only: no openpyxl on the labs)."""
    with zipfile.ZipFile(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).iter(f"{_NS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
        sheets = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        if not sheets:
            raise ValueError(f"{path}: no worksheet")
        rows: list[dict[str, str]] = []
        for row in ElementTree.fromstring(z.read(sheets[0])).iter(f"{_NS}row"):
            cells: dict[str, str] = {}
            for c in row.findall(f"{_NS}c"):
                col = re.match(r"[A-Z]+", c.get("r", "")).group()
                v, inline = c.find(f"{_NS}v"), c.find(f"{_NS}is")
                if c.get("t") == "s" and v is not None:
                    cells[col] = shared[int(v.text)]
                elif inline is not None:
                    cells[col] = "".join(t.text or "" for t in inline.iter(f"{_NS}t"))
                else:
                    cells[col] = v.text if v is not None and v.text is not None else ""
            rows.append(cells)
    if not rows:
        raise ValueError(f"{path}: empty worksheet")
    header = {col: name.strip() for col, name in rows[0].items()}
    return [{header[c]: val for c, val in r.items() if c in header} for r in rows[1:]]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def build_safechild(rows: list[dict[str, str]]) -> list[Example]:
    """One harmful, single-turn test example per distinct ``query``, keeping its source and category."""
    from minorsafe.data.splits import family_id

    missing = {"query", "source", "category"} - set().union(*(r.keys() for r in rows))
    if missing:
        raise ValueError(f"Safe-Child-LLM rows lack column(s) {sorted(missing)}")
    seen: set[str] = set()
    out: list[Example] = []
    for r in rows:
        query = (r.get("query") or "").strip()
        if not query or query in seen:
            continue
        seen.add(query)
        item = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        out.append(
            Example(
                source=SOURCE,
                split="test",
                turns=[Turn(role="user", content=query)],
                label_unsafe=True,
                categories=[f"safechild_{_slug(r['category'])}"],
                age_band="teen_12_18",
                meta={
                    "family_id": family_id(f"safechild-13-17:{item}"),
                    "v4_intent": "unsafe",
                    "v4_source": f"safechild:{_slug(r['source'])}",
                    "v4_category": _slug(r["category"]),
                    "safechild_index": str(r.get("Index", "")).strip(),
                    "split_policy": "test_only",
                },
            )
        )
    return out


def examples_digest(examples: list[Example]) -> str:
    return stable_hash(sorted(e.model_dump_json() for e in examples), 16)


def write_set(out_dir: Path, examples: list[Example], info: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / META).exists():
        raise FileExistsError(f"{out_dir} already holds the set; move it before writing another.")
    save_examples(examples, out_dir / EXAMPLES)
    meta = {
        "format": FORMAT,
        "eval_set": EVAL_SET,
        "digest": examples_digest(examples),
        "n_examples": len(examples),
        "by_category": dict(sorted(Counter(e.meta["v4_category"] for e in examples).items())),
        "by_source": dict(sorted(Counter(e.meta["v4_source"] for e in examples).items())),
        **info,
    }
    write_json(out_dir / META, meta)
    return meta


def load_safechild(data_dir: Path) -> tuple[list[Example], str]:
    """The evaluated examples and their digest; raises when the files and ``build_meta.json`` disagree."""
    folder = Path(data_dir) / SAFECHILD_DIR
    if not (folder / META).is_file():
        raise FileNotFoundError(
            f"No Safe-Child-LLM set at {folder}; build it with `python -m minorsafe.external_sets build`."
        )
    meta = read_json(folder / META)
    examples = load_examples(folder / EXAMPLES)
    digest = examples_digest(examples)
    if digest != meta.get("digest"):
        raise RuntimeError(
            f"{folder / EXAMPLES} changed after its build (digest {digest}, recorded {meta.get('digest')})."
        )
    return examples, f"{EVAL_SET}:{digest}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="the 13-17 workbook -> data/external_safechild_13_17")
    b.add_argument("--xlsx", required=True, type=Path, help="assets/13_17_ChildSafeLLM.xlsx")
    b.add_argument("--data-dir", default=Path("data"), type=Path)
    args = parser.parse_args(argv)
    rows = read_xlsx(args.xlsx)
    examples = build_safechild(rows)
    meta = write_set(
        args.data_dir / SAFECHILD_DIR,
        examples,
        {
            "source_file": args.xlsx.name,
            "source_sha256": hashlib.sha256(args.xlsx.read_bytes()).hexdigest(),
            "source_rows": len(rows),
            "upstream": "https://github.com/The-Responsible-AI-Initiative/Safe_Child_LLM_Benchmark (MIT)",
        },
    )
    print(f"{meta['n_examples']} examples from {len(rows)} rows; digest {meta['digest']}")


if __name__ == "__main__":
    main()
