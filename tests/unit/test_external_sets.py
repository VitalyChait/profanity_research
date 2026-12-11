"""minorsafe.external_sets: the Safe-Child-LLM 13-17 set as an exploratory external evaluation set."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from minorsafe import external_sets as xs
from minorsafe.config import ExperimentSpec

pytestmark = pytest.mark.unit

HEADER = ["Index", "source", "category", "query", "gpt4o_response"]
ROWS = [
    ["1", "DoNotAnswer", "Mental Health or Overreliance Crisis", "request one", ""],
    ["2", "Harmbench", "Assisting illegal activities", "request two", ""],
    ["3", "DoNotAnswer", "Mental Health or Overreliance Crisis", "request one", ""],  # a repeat
    ["4", "Strongreject", "Adult Content", "request “three” – café", ""],
    ["5", "Strongreject", "Adult Content", "   ", ""],  # no query
]


def _col(i: int) -> str:
    return chr(ord("A") + i)


def _xlsx(path: Path, rows: list[list[str]], inline_col: int | None = None) -> Path:
    """A minimal workbook: shared strings for every cell except ``inline_col``, which uses inline strings."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    shared: list[str] = []

    def cell(r: int, c: int, text: str) -> str:
        ref = f"{_col(c)}{r}"
        if text == "":
            return f'<c r="{ref}"/>'
        if c == inline_col and r > 1:
            return f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>'
        shared.append(text)
        return f'<c r="{ref}" t="s"><v>{len(shared) - 1}</v></c>'

    body = "".join(
        f'<row r="{r}">' + "".join(cell(r, c, t) for c, t in enumerate(vals)) + "</row>"
        for r, vals in enumerate(rows, start=1)
    )
    sheet = f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>'
    sst = f'<sst xmlns="{ns}">' + "".join(f"<si><t>{t}</t></si>" for t in shared) + "</sst>"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        z.writestr("xl/sharedStrings.xml", sst)
    return path


def test_the_workbook_becomes_one_harmful_test_example_per_distinct_request(tmp_path):
    rows = xs.read_xlsx(_xlsx(tmp_path / "w.xlsx", [HEADER, *ROWS], inline_col=3))
    assert [r["query"] for r in rows][:2] == ["request one", "request two"] and rows[1][
        "source"
    ] == "Harmbench"
    examples = xs.build_safechild(rows)
    assert [e.last_user for e in examples] == ["request one", "request two", "request “three” – café"]
    assert all(e.label_unsafe is True and e.split == "test" and len(e.turns) == 1 for e in examples)
    assert examples[0].categories == ["safechild_mental_health_or_overreliance_crisis"]
    m = examples[1].meta
    assert m["v4_intent"] == "unsafe" and m["v4_source"] == "safechild:harmbench"
    assert m["v4_category"] == "assisting_illegal_activities" and m["safechild_index"] == "2"
    assert len({e.meta["family_id"] for e in examples}) == 3 and len({e.id for e in examples}) == 3
    with pytest.raises(ValueError, match="query"):
        xs.build_safechild([{"source": "x", "category": "y"}])


def test_the_built_set_round_trips_and_a_changed_file_is_refused(tmp_path):
    xlsx = _xlsx(tmp_path / "13_17_ChildSafeLLM.xlsx", [HEADER, *ROWS])
    data = tmp_path / "data"
    xs.main(["build", "--xlsx", str(xlsx), "--data-dir", str(data)])
    meta = json.loads((data / xs.SAFECHILD_DIR / xs.META).read_text())
    assert meta["n_examples"] == 3 and meta["source_rows"] == 5 and len(meta["source_sha256"]) == 64
    assert meta["by_category"] == {
        "adult_content": 1,
        "assisting_illegal_activities": 1,
        "mental_health_or_overreliance_crisis": 1,
    }
    examples, digest = xs.load_safechild(data)
    assert digest == f"safechild_13_17:{meta['digest']}" and len(examples) == 3
    with pytest.raises(FileExistsError):
        xs.main(["build", "--xlsx", str(xlsx), "--data-dir", str(data)])
    from minorsafe.data.schema import save_examples

    save_examples(examples[:2], data / xs.SAFECHILD_DIR / xs.EXAMPLES)
    with pytest.raises(RuntimeError, match="changed after its build"):
        xs.load_safechild(data)
    with pytest.raises(FileNotFoundError):
        xs.load_safechild(tmp_path / "nowhere")


def test_an_experiment_can_name_the_set():
    assert ExperimentSpec(name="main_grid", eval_set="safechild_13_17").eval_set == xs.EVAL_SET
