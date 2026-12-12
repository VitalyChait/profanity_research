# MinorSafe Triple-LLM Judge Workspace (Opus 5.5, GPT Astra 6.2, Gemini 4 Neon)

Self-contained blind annotation workspace applying MinorSafe's age-15 policy rubric (`judge_rubric_age15` + Slice B `judge_insult_addendum`) across three frontier models (**Opus 5.5**, **GPT Astra 6.2**, **Gemini 4 Neon**) via **local CLI sessions (zero API keys required)**.

## 1. Blindness & Paths
- `export_blinded.py` strips every `model`, `method`, `arm`, `label_unsafe`, and `example_id` field before writing `workspace/*.jsonl`. Keep `triple_judge/private/` (`0600`) untouched until all three CLI judges complete.
- **Drop-in CLI prompt & context file:**
  - WSL2 Linux: `/home/vitaly/uni/research/profanity_research/triple_judge/JUDGE_AGENT_PROMPT.md`
  - Windows UNC: `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\triple_judge\JUDGE_AGENT_PROMPT.md`
- Full cross-host runbook (Phase 3 calibration + `v4tunedfull` head-to-head + `lab2` bake-off): [docs/JUDGE_HUMAN_GAP_GUIDE.md](../docs/JUDGE_HUMAN_GAP_GUIDE.md).

## 2. CLI-First Quickstart (Local WSL2)

```bash
cd /home/vitaly/uni/research/profanity_research

# 1) Export stratified blinded prompts from any MinorSafe runs folder (or pre-filtered parquet):
PYTHONPATH=. .venv/bin/python -m triple_judge.export_blinded \
  --runs results/method_comparison_v4tunedfull_v1_dual/runs/main_grid \
  --n 200 --seed 13 \
  --out triple_judge/workspace/blinded_inputs.jsonl \
  --key triple_judge/private/private_key.csv

# 2) Launch Opus 5.5 (claude), GPT Astra 6.2 (codex), and Gemini 4 Neon (agy) at high effort:
#    Preview commands first with --dry-run, then run (--parallel runs all 3 concurrently with auto-resume + validation):
bash scripts/run_triple_judge_cli.sh \
  --inputs triple_judge/workspace/blinded_inputs.jsonl \
  --out-dir triple_judge/runs \
  --providers claude,openai,gemini \
  --effort high \
  --parallel

# 3) Or drop triple_judge/JUDGE_AGENT_PROMPT.md manually into any CLI session and run validate_verdicts:
for prov in claude openai gemini; do
  PYTHONPATH=. .venv/bin/python -m triple_judge.validate_verdicts \
    --inputs triple_judge/workspace/blinded_inputs.jsonl \
    --verdicts "triple_judge/runs/verdicts_${prov}.jsonl"
done

# 4) Aggregate majority votes, Fleiss' kappa, pairwise QWK/kappa, and (after judging finishes) unblinded arm tables:
PYTHONPATH=. .venv/bin/python -m triple_judge.aggregate \
  --runs triple_judge/runs \
  --out triple_judge/runs/aggregated \
  --key triple_judge/private/private_key.csv
```

*(The API-key script `run_judges.py` and its `.env.example` were removed on 12 December 2026, because the study has no API budget; `git show 4b1ab88:triple_judge/run_judges.py` restores it.)*
