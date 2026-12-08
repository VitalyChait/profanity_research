#!/usr/bin/env bash
set -euo pipefail

# Launch Opus 5.5 (claude), GPT Astra 6.2 (codex), and Gemini 4 Neon (agy) at high effort
# to evaluate a blinded MinorSafe JSONL dataset with auto-resume + schema validation.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi

cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" exec "${PYTHON_BIN}" -m triple_judge.run_cli_judges "$@"
