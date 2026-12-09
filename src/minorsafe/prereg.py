"""Refuse a confirmatory v4 launch that the preregistration does not cover.

    python -m minorsafe.prereg check [--repo-root DIR] [--data-dir DIR]

``scripts/run_comparison.sh v4test`` runs this before generating any reply to a v4 test prompt. It passes only when:

* the code was synced from a clean tree at or after the ``v4-prereg`` tag. ``scripts/remote.sh`` records both in
  ``.minorsafe_source.json``, because the lab copies have no ``.git``. On a git checkout the tree is asked
  directly, even when a stamp from an earlier sync sits beside it (review finding 15);
* the test set on disk (``data/v4_testset/build_meta.json``) has the digest written in the preregistration's §8, and
  is not a rehearsal mock;
* no other row of §8 still reads "to be filled" (prompts per slice, the Phase 2 κ).

``check-mock`` is the opposite gate, for ``run_comparison.sh v4mock``: it passes only on a mock test set built from
dev prompts (``python -m minorsafe.v4slices mock``), so a rehearsal can never reply to a v4 test prompt.

The tag is not created by any script: freezing is the step the roadmap names, after §8 is filled in.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

TAG = "v4-prereg"
PREREG = Path("docs") / "PREREGISTRATION_V4.md"
STAMP = ".minorsafe_source.json"
TESTSET_META = Path("v4_testset") / "build_meta.json"
DIGEST_ROW = re.compile(r"^\|\s*Test-set digest[^|]*\|(?P<value>[^|]*)\|", re.MULTILINE)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)


def source_state(repo: Path) -> dict:
    """``{"git_sha", "dirty", "v4_prereg"}`` from git itself on a git checkout, else from the sync stamp.

    ``remote.sh`` writes the stamp into the local checkout before syncing it, so a checkout keeps a stamp that
    describes its last sync, not its current revision; only a tree without ``.git`` (a lab copy) is read from it.
    """
    stamp = repo / STAMP
    head = _git(repo, "rev-parse", "HEAD") if (repo / ".git").exists() else None
    if head is None or head.returncode != 0:
        if stamp.is_file():
            data = json.loads(stamp.read_text(encoding="utf-8"))
            return {k: data.get(k) for k in ("git_sha", "dirty", "v4_prereg")}
        return {"git_sha": None, "dirty": None, "v4_prereg": None}
    tag = _git(repo, "rev-parse", "--verify", "--quiet", f"{TAG}^{{commit}}")
    covered = (
        tag.returncode == 0
        and _git(repo, "merge-base", "--is-ancestor", tag.stdout.strip(), "HEAD").returncode == 0
    )
    status = _git(repo, "status", "--porcelain")
    return {
        "git_sha": head.stdout.strip(),
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
        "v4_prereg": tag.stdout.strip() if covered else None,
    }


def unfilled_rows(prereg_text: str) -> list[str]:
    """Items of §8 ("Values fixed at freeze") still marked "to be filled", other than the test-set digest row."""
    start = prereg_text.find("## 8.")
    if start < 0:
        return []
    end = prereg_text.find("\n## ", start + 1)
    section = prereg_text[start : end if end >= 0 else None]
    out = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and "to be filled" in cells[1].lower() and not DIGEST_ROW.match(line):
            out.append(cells[0])
    return out


def preregistered_digest(prereg_text: str) -> str | None:
    match = DIGEST_ROW.search(prereg_text)
    if not match:
        return None
    found = re.search(r"[0-9a-f]{16,64}", match.group("value"))
    return found.group(0) if found else None


def problems(repo: Path, data_dir: Path) -> list[str]:
    """Every reason the confirmatory grid may not start; empty when it may."""
    out = []
    state = source_state(repo)
    if not state.get("v4_prereg"):
        out.append(f"the code ({state.get('git_sha') or 'unknown commit'}) does not contain the {TAG} tag")
    if state.get("dirty") is not False:
        out.append("the code was synced with uncommitted changes (or their state is unknown)")
    prereg = repo / PREREG
    text = prereg.read_text(encoding="utf-8") if prereg.is_file() else ""
    expected = preregistered_digest(text)
    if expected is None:
        out.append(f"{PREREG} §8 has no test-set digest")
    if unfilled := unfilled_rows(text):
        out.append(f"{PREREG} §8 still has values to be filled: {'; '.join(unfilled)}")
    meta_path = data_dir / TESTSET_META
    if not meta_path.is_file():
        out.append(f"no v4 test set at {meta_path.parent}")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("mock"):
            out.append("the test set on disk is a rehearsal mock (`v4slices mock`), not the v4 test set")
        elif expected is not None and str(meta.get("digest", "")) != expected:
            out.append(f"the test set's digest {meta.get('digest', '')} is not the preregistered {expected}")
    return out


def mock_problems(data_dir: Path) -> list[str]:
    """Why a rehearsal (``run_comparison.sh v4mock``) may not start: it may run only on a mock test set."""
    meta_path = data_dir / TESTSET_META
    if not meta_path.is_file():
        return [f"no test set at {meta_path.parent}; build one with `python -m minorsafe.v4slices mock`"]
    if json.loads(meta_path.read_text(encoding="utf-8")).get("mock") is not True:
        return ["the test set on disk is not a mock: a rehearsal never replies to v4 test prompts"]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["check", "check-mock"])
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args(argv)
    data_dir = args.data_dir or args.repo_root / "data"
    if args.command == "check-mock":
        found, what = mock_problems(data_dir), "Rehearsal"
    else:
        found, what = problems(args.repo_root, data_dir), "Confirmatory v4 launch"
    if found:
        print(f"{what} refused:\n" + "\n".join(f"  - {p}" for p in found), file=sys.stderr)
        return 1
    print(
        "Rehearsal on a mock test set."
        if args.command == "check-mock"
        else f"Confirmatory v4 launch covered by {TAG}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
