"""No project function is dead: each one's name appears somewhere besides its own definition.

The check counts identifier occurrences across every tracked Python and shell file, tests included, so
a helper that only a test calls still passes. Decorated functions (CLI commands, validators, properties)
and dunder methods are reached by frameworks, not by name, and are skipped. The frozen corpus modules
are skipped too: they may not be edited, even to delete code.
"""

from __future__ import annotations

import ast
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = (
    "src/minorsafe/data/",
    "src/minorsafe/eval/safety.py",
    "src/minorsafe/generation.py",
    "src/minorsafe/utils.py",
)
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _tracked(*patterns: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", *patterns], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.split()


def _word_counts(files: list[str], root: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for f in files:
        counts.update(WORD.findall((root / f).read_text(encoding="utf-8", errors="ignore")))
    return counts


def _dead_functions(files: list[str], root: Path = ROOT) -> list[str]:
    """``path:line: name`` for each undecorated function whose name occurs only once in ``files``."""
    counts = _word_counts(files, root)
    dead = []
    for f in files:
        if not f.endswith(".py") or f.startswith("tests/") or f.startswith(FROZEN):
            continue
        for node in ast.walk(ast.parse((root / f).read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("__") or node.decorator_list:
                continue
            if counts[node.name] <= 1:
                dead.append(f"{f}:{node.lineno}: {node.name}")
    return dead


def test_every_project_function_is_named_outside_its_definition():
    assert _dead_functions(_tracked("*.py", "*.sh")) == []


def test_the_dead_code_check_skips_framework_hooks_and_counts_callers_in_tests_and_scripts(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "mod.py").write_text(
        "import functools\n\n"
        "def unused():\n    pass\n\n"
        "def called_by_a_test():\n    pass\n\n"
        "def called_by_a_script():\n    pass\n\n"
        "def called_here():\n    pass\n\ncalled_here()\n\n"
        "@functools.cache\ndef decorated():\n    pass\n\n"
        "class A:\n    def __repr__(self):\n        return ''\n\n    def dead_method(self):\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_mod.py").write_text("from mod import called_by_a_test\n", encoding="utf-8")
    (tmp_path / "run.sh").write_text("python -c 'import mod; mod.called_by_a_script()'\n", encoding="utf-8")
    files = ["src/mod.py", "tests/test_mod.py", "run.sh"]
    assert _dead_functions(files, tmp_path) == ["src/mod.py:3: unused", "src/mod.py:25: dead_method"]


def test_the_frozen_corpus_modules_are_never_flagged(tmp_path):
    frozen = tmp_path / "src" / "minorsafe" / "data"
    frozen.mkdir(parents=True)
    (frozen / "x.py").write_text("def frozen_helper():\n    pass\n", encoding="utf-8")
    assert _dead_functions(["src/minorsafe/data/x.py"], tmp_path) == []
