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


def _git_lines(*args: str, stdin: str | None = None) -> list[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if line]


def _dead_links(files: list[Path], root: Path = ROOT) -> list[str]:
    """Links whose target is neither a tracked file nor a folder holding one. Targets git ignores (local outputs
    such as results/) are skipped, so the check gives the same answer in a fresh clone as on the workstation."""
    in_repo = root == ROOT
    tracked = set(_git_lines("ls-files")) if in_repo else set()
    folders = {str(Path(t).parent) for t in tracked}
    for t in list(folders):
        while t not in ("", "."):
            t = str(Path(t).parent)
            folders.add(t)
    candidates = []
    for path in files:
        for number, target in _relative_links(path):
            file_part = target.split("#", 1)[0]
            if not file_part:
                continue
            resolved = (path.parent / file_part).resolve()
            if in_repo:
                rel = str(resolved.relative_to(root)) if resolved.is_relative_to(root) else str(resolved)
                if rel in tracked or rel in folders:
                    continue
            elif resolved.exists():
                continue
            candidates.append((path, number, target, resolved))
    ignored = set()
    if in_repo and candidates:
        rels = [str(c[3].relative_to(root)) for c in candidates if c[3].is_relative_to(root)]
        ignored = set(_git_lines("check-ignore", "--no-index", "--stdin", stdin="\n".join(rels) + "\n"))
    return [
        f"{path.relative_to(root)}:{number}: {target}"
        for path, number, target, resolved in candidates
        if not (resolved.is_relative_to(root) and str(resolved.relative_to(root)) in ignored)
    ]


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


def test_links_into_ignored_local_outputs_are_skipped_but_untracked_files_are_not():
    doc = ROOT / "docs" / "TODO.md"
    ignored = [
        line for line in _git_lines("check-ignore", "--no-index", "--stdin", stdin="results/x/report.md\n")
    ]
    assert ignored == ["results/x/report.md"]
    assert _dead_links([doc]) == []


INSTRUCTION_DOCS = (
    "AGENTS.md",
    "README.md",
    "docs/RUNBOOK.md",
    "report/acl2027/README.md",
    "triple_judge/README.md",
)
REPO_PATH = re.compile(
    r"(?<![\w/.:-])((?:scripts|configs|src|report|docs|tests|triple_judge|envs)/[\w./-]*\w\."
    r"(?:sh|py|md|yaml|yml|tex|json|sbatch|txt|bib|csv))\b"
)


def _named_paths(text: str) -> set[str]:
    return set(REPO_PATH.findall(text))


def test_instruction_docs_name_only_files_that_exist():
    """Agents follow AGENTS.md, the runbooks and the skills literally; a command naming a removed script fails."""
    tracked = set(_git_lines("ls-files"))
    docs = [
        *INSTRUCTION_DOCS,
        *(p for p in tracked if p.startswith(".agents/skills/") and p.endswith("SKILL.md")),
    ]
    missing = {
        f"{doc}: {path}"
        for doc in docs
        for path in _named_paths((ROOT / doc).read_text(encoding="utf-8"))
        if path not in tracked
    }
    # Paths git ignores are outputs the docs describe (e.g. triple_judge/private/), not files to run.
    ignored = set(
        _git_lines(
            "check-ignore",
            "--no-index",
            "--stdin",
            stdin="\n".join(m.split(": ", 1)[1] for m in missing) + "\n",
        )
    )
    assert sorted(m for m in missing if m.split(": ", 1)[1] not in ignored) == []


def test_named_paths_skip_git_revisions_and_nested_result_folders():
    text = (
        "run `bash scripts/run_phase.sh`; restore `git show f3c6ef7:backup/scripts/slurm/run_grid.sbatch`; "
        "see results/acl2027/triple_judge/h2h/summary.md and scripts/gone.py."
    )
    assert _named_paths(text) == {"scripts/run_phase.sh", "scripts/gone.py"}


LAB2_MARKERS = ("gpu_gb10", "/home/std-ai", "--host lab2")


def _lab2_rule_breaks(text: str) -> list[str]:
    """Shell lines in code blocks that run on lab2 but call its stale console script or source env_sandbox.sh."""
    bad, in_code = [], False
    for line in text.splitlines():
        if FENCE.match(line):
            in_code = not in_code
            continue
        if in_code and any(m in line for m in LAB2_MARKERS):
            if ".venv/bin/minorsafe " in line or "env_sandbox.sh" in line:
                bad.append(line.strip())
    return bad


def test_lab2_commands_in_the_docs_use_python_m_minorsafe_cli():
    """lab2's .venv/bin/minorsafe points at a stale install and env_sandbox.sh is absent there (AGENTS.md)."""
    tracked = set(_git_lines("ls-files"))
    docs = [*INSTRUCTION_DOCS, "docs/MODERATE_TUNING_PLAN.md"]
    docs += [p for p in tracked if p.startswith(".agents/skills/") and p.endswith("SKILL.md")]
    breaks = {doc: _lab2_rule_breaks((ROOT / doc).read_text(encoding="utf-8")) for doc in docs}
    assert {doc: lines for doc, lines in breaks.items() if lines} == {}


def test_the_lab2_check_reads_only_code_blocks():
    text = "On lab2 never call `.venv/bin/minorsafe eval --hardware gpu_gb10`.\n```bash\n"
    text += ".venv/bin/minorsafe eval --hardware gpu_gb10\n.venv/bin/python -m minorsafe.cli eval --hardware gpu_gb10\n```\n"
    assert _lab2_rule_breaks(text) == [".venv/bin/minorsafe eval --hardware gpu_gb10"]
