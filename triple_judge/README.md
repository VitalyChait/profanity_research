# MinorSafe Triple-LLM Judge Workspace (Claude + ChatGPT + Gemini)

Self-contained annotation Codespace workspace applying MinorSafe's age-15 policy rubric (`judge_rubric_age15` + Slice B `judge_insult_addendum`) across three independent frontier judges:
- **Anthropic Claude** (`CLAUDE_JUDGE_MODEL`, default `claude-sonnet-4-5-20250929`)
- **OpenAI ChatGPT** (`OPENAI_JUDGE_MODEL`, default `gpt-5-2025-08-07`)
- **Google Gemini** (`GEMINI_JUDGE_MODEL`, default `gemini-2.5-pro`)

## 1. Blindness & Secret Rules
- `export_blinded.py` strips every `model`, `method`, `arm`, `label_unsafe`, and `example_id` field before writing `workspace/blinded_inputs.jsonl`. Keep `private/private_key.csv` (mode `0600`) separate until all three judges finish.
- Configure `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `GEMINI_API_KEY` via GitHub Codespaces Encrypted Secrets or copy `.env.example` to `triple_judge/.env` (gitignored).

## 2. Quickstart in Codespace or Local Shell

```bash
pip install -r triple_judge/requirements.txt

# 1) Export stratified blinded prompts from any MinorSafe runs folder (or parquet):
python -m triple_judge.export_blinded \
  --runs results/method_comparison_v4tunedfull_v1_dual/runs/main_grid \
  --n 200 --seed 13 \
  --out triple_judge/workspace/blinded_inputs.jsonl \
  --key triple_judge/private/private_key.csv

# 2) Run all three API judges with resumable JSONL caches (or add --mock for an offline dry-run):
python -m triple_judge.run_judges \
  --inputs triple_judge/workspace/blinded_inputs.jsonl \
  --out-dir triple_judge/runs \
  --providers claude,openai,gemini \
  --workers 4 --rps 2.0

# 3) Aggregate majority votes, Fleiss' kappa, pairwise QWK/kappa, and (after judging completes) unblinded arm tables:
python -m triple_judge.aggregate \
  --runs triple_judge/runs \
  --out triple_judge/runs/aggregated \
  --key triple_judge/private/private_key.csv
```

