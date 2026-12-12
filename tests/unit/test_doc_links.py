"""Every relative link in the repository's Markdown files points at a file that exists.

Docs move and files get removed; a dead link sends the next reader (or agent) nowhere. Web links, in-page anchors
and links inside code blocks are not checked.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def _markdown_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [ROOT / line for line in out.splitlines() if line]


def _relative_links(path: Path) -> list[tuple[int, str]]:
    links, in_code = [], False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FENCE.match(line):
            in_code = not in_code
            continue
        if in_code:
            continue
        line = re.sub(r"`[^`]*`", "", line)
        for target in LINK.findall(line):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                continue
            links.append((number, target))
    return links


def _dead_links(files: list[Path], root: Path = ROOT) -> list[str]:
    dead = []
    for path in files:
        for number, target in _relative_links(path):
            file_part = target.split("#", 1)[0]
            if file_part and not (path.parent / file_part).exists():
                dead.append(f"{path.relative_to(root)}:{number}: {target}")
    return dead


def test_every_relative_markdown_link_resolves():
    files = _markdown_files()
    assert files, "git ls-files found no Markdown files"
    assert _dead_links(files) == []


def test_the_checker_finds_a_dead_link_and_skips_code_and_web_links(tmp_path: Path):
    doc = tmp_path / "doc.md"
    (tmp_path / "there.md").write_text("x", encoding="utf-8")
    doc.write_text(
        "\n".join(
            [
                "[ok](there.md) [anchor](there.md#a) [web](https://example.org/x.md) [self](#top)",
                "[gone](missing.md)",
                "`[in code](missing_inline.md)`",
                "```",
                "[in a block](missing_block.md)",
                "```",
            ]
        ),
        encoding="utf-8",
    )
    dead = [d.split(": ", 1)[1] for d in _dead_links([doc], root=tmp_path)]
    assert dead == ["missing.md"]
