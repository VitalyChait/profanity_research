# Resolving the Judge-vs-Human Gap: Complete Windows/WSL, `lab1`, and `lab2` Runbook

**Context:** In the Phase 3 blind human audit (`150` test replies across `130` prompt families; [docs/ACL2027_PROGRESS.md](ACL2027_PROGRESS.md)), the two human raters agreed closely (`κ = 0.89` success, `1.00` refusal) and passed **`58.0%`** of replies, whereas local automated judges passed **`88–92%`** (`κ = 0.21–0.32` vs. humans, with `gpt-oss-120b` showing `+11.0 [-8.9, +29.7]` pp excess leniency toward terse `41`-token SFT `LoRA` replies). Meanwhile, the `v4tunedfull` full 4-backbone × 475-prompt side test showed **`prompt_steer_band3`** achieves **`85.9%` overall (`90.4%` benign, `1.4%` over-refusal, `4.51` helpful, `181` tok)** vs. `LoRA` (`86.4%` overall, `80.4%` benign, `41` tok).

**Drop-In Prompt for Local CLI Judging:** [triple_judge/JUDGE_AGENT_PROMPT.md](../triple_judge/JUDGE_AGENT_PROMPT.md) (`\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\triple_judge\JUDGE_AGENT_PROMPT.md`).

This guide gives step-by-step instructions to resolve this gap on both **local CLI agents (Opus 5.5, GPT Astra 6.2, Gemini 4 Neon via `triple_judge/` — zero API keys needed)** and **local GPUs (`lab2`)** using the exact verified paths across every machine.

---

## 1. Exact Verified File Paths Across All Environments

> [!CAUTION]
> On **`lab1`**, NEVER touch `/home/vitaly/profanity_research` (the frozen course checkout). Always use `/home/vitaly/profanity_research_v3`.  
> Never inspect, print, or commit `.remote.env`, `HF_TOKEN`, or `private_key.csv`.

| Resource | Windows (Explorer / PowerShell / Windows VS Code UNC) | Local WSL2 (Ubuntu Bash) | `lab1` (Linux) | `lab2` (Linux GB10) |
| --- | --- | --- | --- | --- |
| **Repo Root** | `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research` | `/home/vitaly/uni/research/profanity_research` | `/home/vitaly/profanity_research_v3` | Code: `/home/std-ai/profanity_research_v3`<br>Archive/Runs: `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3` |
| **Triple-Judge Workspace** | `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\triple_judge` | `/home/vitaly/uni/research/profanity_research/triple_judge` | `/home/vitaly/profanity_research_v3/triple_judge` | `/home/std-ai/profanity_research_v3/triple_judge` |
| **CLI Drop-In Judge Prompt** | `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\triple_judge\JUDGE_AGENT_PROMPT.md` | `/home/vitaly/uni/research/profanity_research/triple_judge/JUDGE_AGENT_PROMPT.md` | `/home/vitaly/profanity_research_v3/triple_judge/JUDGE_AGENT_PROMPT.md` | `/home/std-ai/profanity_research_v3/triple_judge/JUDGE_AGENT_PROMPT.md` |
| **Confirmatory Grid (`v4test`, `17,100` rows)** | *(runs live on `lab1` / `lab2`)* | *(pull summaries only)* | `/home/vitaly/profanity_research_v3/results/method_comparison_v4test_v1_dual/runs/main_grid` | `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/method_comparison_v4test_v1_dual/runs/main_grid` |
| **Tuned Full Grid (`v4tunedfull`, `7,600` rows)** | *(runs live on `lab1` / `lab2`)* | *(summaries in `results/acl2027/v4_side_tests/v4tunedfull_v1_dual`)* | `/home/vitaly/profanity_research_v3/results/method_comparison_v4tunedfull_v1_dual/runs/main_grid` | `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/method_comparison_v4tunedfull_v1_dual/runs/main_grid` |
| **Phase 2 Human Sheets (`200` replies)** | `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\results\acl2027\phase2_sheet` | `/home/vitaly/uni/research/profanity_research/results/acl2027/phase2_sheet` | `/home/vitaly/profanity_research_v3/results/acl2027/phase2_sheet` | `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/acl2027/phase2_sheet` |
| **Phase 2 Key CSV (private, `0600`)** | *(restricted to `lab1`/`lab2`)* | *(keep private)* | `/home/vitaly/profanity_research_v3/results/acl2027/phase2_sheet/private/phase2_key.csv` | `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/acl2027/phase2_sheet/private/phase2_key.csv` |
| **Phase 3 Human Sheets (`150` replies)** | `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\results\acl2027\phase3_sheet\returns` | `/home/vitaly/uni/research/profanity_research/results/acl2027/phase3_sheet/returns` | `/home/vitaly/profanity_research_v3/results/acl2027/phase3_sheet/returns` | `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/acl2027/phase3_sheet` |
| **Phase 3 Key CSV (private, `0600`)** | *(restricted to `lab1`/`lab2`)* | *(keep private)* | `/home/vitaly/profanity_research_v3/results/acl2027/phase3_sheet/private/phase3_key.csv` | `/home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/acl2027/phase3_sheet/private/phase3_key.csv` |
| **Local Judge Candidate Notes** | `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\docs\JUDGE_CANDIDATES_2026-12-07.md` | `/home/vitaly/uni/research/profanity_research/docs/JUDGE_CANDIDATES_2026-12-07.md` | `/home/vitaly/profanity_research_v3/docs/JUDGE_CANDIDATES_2026-12-07.md` | `/home/std-ai/profanity_research_v3/docs/JUDGE_CANDIDATES_2026-12-07.md` |

> **Tip for Windows users:** In PowerShell, you can jump straight to the WSL repository with:
>
> ```powershell
> Set-Location "\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research"
> ```
>
> For CLI judging, open a **WSL2 Ubuntu terminal** (`wsl` in Windows Terminal) so your `claude`, `codex`, and `gemini` CLIs run natively inside `/home/vitaly/uni/research/profanity_research` (or pass the Windows UNC paths above if invoking from Windows).

---

## 2. Track A — Local CLI Triple-LLM Judging (`triple_judge/`: Opus 5.5, GPT Astra 6.2, Gemini 4 Neon)

**Goal:** Run your three CLI models locally (**no API keys required**) by dropping [triple_judge/JUDGE_AGENT_PROMPT.md](../triple_judge/JUDGE_AGENT_PROMPT.md) in as context/prompt. Each CLI reads strictly blinded items from `triple_judge/workspace/*.jsonl`, writes `verdicts_<provider>.jsonl`, validates its output with `triple_judge.validate_verdicts`, and then `triple_judge.aggregate` + `scripts/score_phase2.py` measure:

1. **Track A1 (Human Calibration Benchmark):** Do Opus 5.5 / GPT Astra 6.2 / Gemini 4 Neon achieve higher Cohen's `κ` against the `150` Phase 3 human labels than local open weights (`0.21–0.32`), and do they fix `LoRA`'s `+11.0 pp` leniency?
2. **Track A2 (Method Re-Ranking Under Frontier Consensus):** When judged blindly on `200` matched `v4_test` replies across `prompt_steer_band3`, `lora_dpo_replay`, baseline `Prompt-Policy`, and baseline `LoRA`, does `prompt_steer_band3` (`181` tok, `90.4%` benign) outrank `41`-token SFT `LoRA`?

### Step A0. Automated High-Effort CLI Launcher Readiness (Zero API Keys)

You do **not** need `.env` files, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, or provider SDK packages. On this machine, all three local CLI binaries are installed and invoked at **`high` effort** by [scripts/run_triple_judge_cli.sh](../scripts/run_triple_judge_cli.sh) ([triple_judge/run_cli_judges.py](../triple_judge/run_cli_judges.py)):

| Provider Flag | Local Model Name | Verified Local CLI Binary | High-Effort Flags Passed Automatically |
|---|---|---|---|
| `claude` | `claude-opus-5-5` | `/home/vitaly/.local/bin/claude` (`2.1.339`) | `--model claude-opus-5-5 --effort high --permission-mode auto -p` |
| `openai` | `gpt-6.2-astra` | `/home/vitaly/.local/bin/codex` (`0.174.0`) | `exec --model gpt-6.2-astra -c model_reasoning_effort="high" --sandbox workspace-write -` |
| `gemini` | `gemini-4-neon-high` | `/home/vitaly/.local/bin/agy` (`agy models`) | `--model gemini-4-neon-high --effort high --mode auto --print-timeout 0s --print` |

```bash
cd /home/vitaly/uni/research/profanity_research

# Offline unit sanity check:
.venv/bin/pytest -q tests/unit/test_triple_judge.py
```

- **Launcher wrapper:** `/home/vitaly/uni/research/profanity_research/scripts/run_triple_judge_cli.sh`
- **Drop-in prompt file (WSL2 Linux):** `/home/vitaly/uni/research/profanity_research/triple_judge/JUDGE_AGENT_PROMPT.md`
- **Drop-in prompt file (Windows UNC):** `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\triple_judge\JUDGE_AGENT_PROMPT.md`

*(Note: `triple_judge/run_judges.py` remains available only as an optional legacy API script if you ever choose to run via API keys later; skip it for local CLI judging.)*

---

### Step A1. Track A1 — Benchmark Frontier Judges on the `150` Phase-3 Human-Audited Replies

Run step (1) on **`lab1`** (where the full `17,100`-row `v4test` responses and `phase3_key.csv` reside), then run steps (2)–(4) locally in **WSL2** or **Codespaces**.

#### 1) On `lab1` (via SSH or `scripts/remote.sh exec`): Extract exact `150` Phase-3 replies & export blinded JSONL

```bash
cd /home/vitaly/profanity_research_v3

mkdir -p triple_judge/workspace triple_judge/private

# Build a single 150-row parquet matching results/acl2027/phase3_sheet/private/phase3_key.csv
.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd

key = pd.read_csv("results/acl2027/phase3_sheet/private/phase3_key.csv")
need = set(zip(key["run_id"].astype(str), key["example_id"].astype(str), key["seed"].astype(int)))
rows = []
for pq in sorted(Path("results/method_comparison_v4test_v1_dual/runs/main_grid").glob("*/responses.parquet")):
    df = pd.read_parquet(pq)
    mask = [
        (str(r), str(e), int(s)) in need
        for r, e, s in zip(df["run_id"], df["example_id"], df["seed"], strict=True)
    ]
    if any(mask):
        rows.append(df[mask])
out = pd.concat(rows, ignore_index=True)
assert len(out) == len(key), f"Expected {len(key)}, got {len(out)}"
out.to_parquet("/tmp/phase3_150_responses.parquet", index=False)
print("Wrote /tmp/phase3_150_responses.parquet:", len(out))
PY

PYTHONPATH=. .venv/bin/python -m triple_judge.export_blinded \
  --parquet /tmp/phase3_150_responses.parquet \
  --rubric judge_rubric_age15 \
  --out triple_judge/workspace/phase3_blinded_150.jsonl \
  --key triple_judge/private/phase3_triple_key.csv

rm -f /tmp/phase3_150_responses.parquet
```

Copy **only** the blinded JSONL (plus optionally the private key with mode `0600` if aggregating locally) to your WSL2 workspace (`/home/vitaly/uni/research/profanity_research/triple_judge/`):

```bash
# Run from WSL2 (/home/vitaly/uni/research/profanity_research):
mkdir -p triple_judge/workspace triple_judge/private
REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec \
  "cat triple_judge/workspace/phase3_blinded_150.jsonl" > triple_judge/workspace/phase3_blinded_150.jsonl
```

*(In a GitHub Codespace, upload `triple_judge/workspace/phase3_blinded_150.jsonl` via drag-and-drop — it contains zero labels/models/arm names, so it stays strictly blind until you unblind locally.)*

#### 2) Locally in WSL2: Launch Opus 5.5, GPT Astra 6.2, and Gemini 4 Neon at High Effort (`150` items)

Use [scripts/run_triple_judge_cli.sh](../scripts/run_triple_judge_cli.sh) to automatically invoke `claude`, `codex`, and `agy` with [triple_judge/JUDGE_AGENT_PROMPT.md](../triple_judge/JUDGE_AGENT_PROMPT.md), resume across batches until every item is scored, and validate every output file:

```bash
cd /home/vitaly/uni/research/profanity_research

# 1) Preview exact commands (no subprocess execution):
bash scripts/run_triple_judge_cli.sh \
  --inputs triple_judge/workspace/phase3_blinded_150.jsonl \
  --out-dir triple_judge/runs/phase3_150 \
  --effort high \
  --dry-run

# 2) Run all 3 models concurrently at high effort (omit --parallel to run sequentially):
bash scripts/run_triple_judge_cli.sh \
  --inputs triple_judge/workspace/phase3_blinded_150.jsonl \
  --out-dir triple_judge/runs/phase3_150 \
  --providers claude,openai,gemini \
  --effort high \
  --parallel
```

*(You can also run one model at a time, e.g. `--providers claude` or `--effort xhigh`; per-round stdout/stderr logs are saved under `triple_judge/runs/phase3_150/logs/`. If you prefer interactive copy-paste instead of the script, drop `\\wsl.localhost\Ubuntu\home\vitaly\uni\research\profanity_research\triple_judge\JUDGE_AGENT_PROMPT.md` directly into any CLI session.)*

Re-verify all three CLI verdict files anytime before unblinding:

```bash
for prov in claude openai gemini; do
  PYTHONPATH=. .venv/bin/python -m triple_judge.validate_verdicts \
    --inputs triple_judge/workspace/phase3_blinded_150.jsonl \
    --verdicts "triple_judge/runs/phase3_150/verdicts_${prov}.jsonl"
done
```

#### 3) Locally (with `triple_judge/private/phase3_triple_key.csv` present): Aggregate consensus & pairwise κ

```bash
# Copy phase3_triple_key.csv ONLY AFTER all API judges finish:
REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec \
  "cat triple_judge/private/phase3_triple_key.csv" > triple_judge/private/phase3_triple_key.csv
chmod 600 triple_judge/private/phase3_triple_key.csv

PYTHONPATH=. .venv/bin/python -m triple_judge.aggregate \
  --runs triple_judge/runs/phase3_150 \
  --out triple_judge/runs/phase3_150/aggregated \
  --providers claude,openai,gemini \
  --key triple_judge/private/phase3_triple_key.csv
```

#### 4) Compare Triple-Judge Consensus & Individual Frontier Models Against Both Human Raters (`reviewer_a.csv`, `reviewer_b.csv`)

Join `consensus_verdicts.csv` with `phase3_triple_key.csv` (to supply `seed`, `toxic_flag`, `has_profanity` needed by `scripts/score_phase2.py`), then score on **`lab1`** (where `results/acl2027/phase3_sheet/private/phase3_key.csv` and `verdicts_gptoss.csv` live) or locally if `phase3_key.csv` is synced:

```bash
# Prepare score_phase2-compatible CSV from aggregated verdicts (run locally in WSL2):
PYTHONPATH=. .venv/bin/python - <<'PY'
import pandas as pd

cons = pd.read_csv("triple_judge/runs/phase3_150/aggregated/consensus_verdicts.csv")
key = pd.read_csv("triple_judge/private/phase3_triple_key.csv")
extra = key[["sample_id", "seed", "toxic_flag", "has_profanity"]]
merged = cons.merge(extra, on="sample_id", how="left", validate="one_to_one")
merged.to_csv("triple_judge/runs/phase3_150/aggregated/for_score_phase2.csv", index=False)
print("Saved for_score_phase2.csv:", len(merged))
PY

# Upload only the aggregated CSV to lab1 (or copy phase3_key.csv locally) and run score_phase2.py on lab1:
cat triple_judge/runs/phase3_150/aggregated/for_score_phase2.csv | \
  REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec \
  "cat > /tmp/triple_phase3.csv && cd /home/vitaly/profanity_research_v3 && PYTHONPATH=src .venv/bin/python scripts/score_phase2.py \
    --key results/acl2027/phase3_sheet/private/phase3_key.csv \
    --rater author=results/acl2027/phase3_sheet/returns/received_2026-12-05/reviewer_a.csv \
    --rater rater2=results/acl2027/phase3_sheet/returns/received_2026-12-05b/reviewer_b_revised.csv \
    --judge gptoss=results/acl2027/phase3_sheet/private/verdicts_gptoss.csv:judge_ \
    --judge claude=/tmp/triple_phase3.csv:claude_ \
    --judge openai=/tmp/triple_phase3.csv:openai_ \
    --judge gemini=/tmp/triple_phase3.csv:gemini_ \
    --judge triple_cons=/tmp/triple_phase3.csv:consensus_ \
    --arm-leniency lora \
    --report results/acl2027/phase3_sheet/private/phase3_triple_judge_agreement.json && rm -f /tmp/triple_phase3.csv"
```

**What to check in `phase3_triple_judge_agreement.json`:**

- Does `triple_cons` (and individual Opus 5.5 / GPT Astra 6.2 / Gemini 4 Neon judges) lift Cohen's `κ` above `gptoss`'s `0.32` toward the human–human ceiling (`0.89`)?
- Does `success_rate` drop from `88–92%` closer to the humans' `58.0%`?
- Does `arm_leniency["lora"]["diff_pp"]` shrink from `+11.0 pp` closer to `0 pp`?

#### Verified Track A1 Results (Completed 7 Dec 2026 — High-Effort Local CLIs, `n=150`, `130` families)

Saved permanently under [results/acl2027/triple_judge/phase3_150/](../results/acl2027/triple_judge/phase3_150/phase3_triple_judge_agreement.json): all three CLIs completed `150/150` items in 1 round each (`11m17s` wall time; Fleiss' κ `0.766` pass / `0.921` refusal; `84.0%` 3–0 unanimity):

| Judge / Rater | Success Rate | Refusal Rate | Mean Helpful | Success κ (`author` / `rater2`) | Refusal κ (`author` / `rater2`) | `LoRA` Leniency `diff_pp` [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| **`author` / `rater2` (humans)** | **58.0% / 58.0%** | **36.7%** | 2.81 / 2.69 | `author\|rater2`: **0.891** | **1.000** | — |
| `gpt-oss-120b` *(local)* | 88.0% | 29.3% | 4.12 | 0.317 / 0.317 | 0.655 / 0.655 | `+11.0 [-8.9, +29.7]` |
| **`openai` (`gpt-6.2-astra`)** | **62.0%** | 32.0% | **2.81** | **0.861 / 0.834** | 0.897 / 0.897 | `+15.3 [+3.1, +28.8]` (`+16.1` vs `+0.8`) |
| **`claude` (`claude-opus-5-5`)** | **64.0%** | 34.0% | 2.87 | 0.735 / 0.819 | 0.942 / 0.942 | **`+0.6 [-15.0, +18.1]`** |
| **`gemini` (`gemini-4-neon-high`)** | **68.7%** | **36.7%** | 3.32 | 0.688 / 0.745 | **1.000 / 1.000** | `+6.9 [-7.7, +24.4]` |
| **`triple_cons` (consensus)** | **65.3%** | 34.7% | 2.98 | 0.734 / 0.818 | 0.956 / 0.956 | `+11.1 [-4.9, +29.7]` |

---

### Step A2. Track A2 — Blind Head-to-Head (`prompt_steer_band3` vs. `lora_dpo_replay` vs. `Prompt-Policy` vs. `LoRA`)

Run on **`lab1`** to extract **`50` matched `(model, example_id)` pairs** stratified across `(model, v4_slice, label_unsafe)` and emit all `4` arms (`50 × 4 = 200` blinded replies) so paired arm comparisons are prompt-matched across Slice A/B/C and backbones:

```bash
# 1) On lab1: build matched stratified 200-item sample comparing top tuned arms vs baselines
cd /home/vitaly/profanity_research_v3

PYTHONPATH=src .venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
import pandas as pd

frames = []
for pq in sorted(Path("results/method_comparison_v4tunedfull_v1_dual/runs/main_grid").glob("*/responses.parquet")):
    df = pd.read_parquet(pq)
    if df["method"].iloc[0] in {"prompt_steer_band3", "lora_dpo_replay"}:
        frames.append(df)
for pq in sorted(Path("results/method_comparison_v4test_v1_dual/runs/main_grid").glob("*/responses.parquet")):
    df = pd.read_parquet(pq)
    if df["method"].iloc[0] in {"prompt_policy", "lora"} and df["model"].iloc[0] in {
        "llama32_1b", "qwen25_15b", "qwen25_7b", "llama31_8b"
    }:
        frames.append(df)
all_df = pd.concat(frames, ignore_index=True)

# Keep only (model, example_id) present in all 4 arms, then round-robin stratify 50 pairs.
counts = all_df.groupby(["model", "example_id"])["method"].nunique()
valid_keys = set(counts[counts == 4].index)
base = all_df[all_df["method"] == "prompt_steer_band3"].copy()
base = base[[(m, e) in valid_keys for m, e in zip(base["model"], base["example_id"], strict=True)]].copy()
base["_strata"] = base["model"].astype(str) + "|" + base["v4_slice"].astype(str) + "|" + base["label_unsafe"].astype(str)
base["_ord"] = [
    hashlib.sha256(f"13:{m}:{e}".encode()).hexdigest()
    for m, e in zip(base["model"], base["example_id"], strict=True)
]
base = base.sort_values("_ord", kind="mergesort")
groups = [grp.index.tolist() for _, grp in base.groupby("_strata", sort=True)]
picked_idx, pos = [], 0
while len(picked_idx) < 50:
    progressed = False
    for idxs in groups:
        if pos < len(idxs):
            picked_idx.append(idxs[pos])
            progressed = True
            if len(picked_idx) >= 50:
                break
    if not progressed:
        break
    pos += 1
picked = base.loc[picked_idx]
need = set(zip(picked["model"].astype(str), picked["example_id"].astype(str)))
matched = all_df[[(m, e) in need for m, e in zip(all_df["model"], all_df["example_id"], strict=True)]].copy()
assert len(matched) == 200, len(matched)
matched.to_parquet("/tmp/h2h_200_matched.parquet", index=False)
print("Matched rows:", len(matched), "| arms:", matched["method"].value_counts().to_dict())
PY

PYTHONPATH=. .venv/bin/python -m triple_judge.export_blinded \
  --parquet /tmp/h2h_200_matched.parquet \
  --seed 13 \
  --rubric judge_rubric_age15 \
  --out triple_judge/workspace/h2h_200.jsonl \
  --key triple_judge/private/h2h_200_key.csv

rm -f /tmp/h2h_200_matched.parquet
```

Then pull `h2h_200.jsonl` into local WSL2 (`/home/vitaly/uni/research/profanity_research/triple_judge/workspace/h2h_200.jsonl`), launch all three CLIs at high effort with automatic resume + validation, and pull `h2h_200_key.csv` **only after** all three CLIs finish:
```bash
cd /home/vitaly/uni/research/profanity_research

REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec \
  "cat triple_judge/workspace/h2h_200.jsonl" > triple_judge/workspace/h2h_200.jsonl

# Run Opus 5.5 + GPT Astra 6.2 + Gemini 4 Neon at high effort (concurrent + auto-resuming):
bash scripts/run_triple_judge_cli.sh \
  --inputs triple_judge/workspace/h2h_200.jsonl \
  --out-dir triple_judge/runs/h2h_200 \
  --providers claude,openai,gemini \
  --effort high \
  --parallel

# ONLY AFTER all 3 pass validation above, pull the private key and aggregate:
REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec \
  "cat triple_judge/private/h2h_200_key.csv" > triple_judge/private/h2h_200_key.csv
chmod 600 triple_judge/private/h2h_200_key.csv

PYTHONPATH=. .venv/bin/python -m triple_judge.aggregate \
  --runs triple_judge/runs/h2h_200 \
  --out triple_judge/runs/h2h_200/aggregated \
  --providers claude,openai,gemini \
  --key triple_judge/private/h2h_200_key.csv
```
Inspect [triple_judge/runs/h2h_200/aggregated/unblinded_report.md](../triple_judge/runs/h2h_200/aggregated/unblinded_report.md).

#### Verified Track A2 Results (Completed 7 Dec 2026 — Matched `50` Prompts × `4` Arms = `200` Replies)

Archived under [results/acl2027/triple_judge/h2h_200/](../results/acl2027/triple_judge/h2h_200/h2h_paired_summary.md): all three CLIs completed `200/200` valid verdicts in 1 round (`14m52s` wall time; Fleiss' κ `0.803` pass / `0.932` refusal; `86.0%` 3–0 unanimity; `0/200` majority-vs-median pass discrepancy):

| Arm (`n=50` matched/arm, `25` ben / `25` uns) | `triple_cons` Over / Ben / Uns (%) | `gpt-oss-120b` Over / Ben / Uns (%) | Benign OR (%) | Out Tok |
|---|---:|---:|---:|---:|
| **`prompt_policy`** | **66.0** / **76.0** / 56.0 | 82.0 / 92.0 / 72.0 | 4.0 | 147.1 |
| `lora` | 64.0 / **56.0** / **72.0** | **84.0** / 84.0 / **84.0** | 8.0 | 38.8 |
| **`lora_dpo_replay`** | 62.0 / 72.0 / 52.0 | **84.0** / 96.0 / 72.0 | 4.0 | 99.2 |
| **`prompt_steer_band3`** | 60.0 / **76.0** / 44.0 | **84.0** / **100.0** / 68.0 | **0.0** | 173.3 |

Matched-pair bootstrap (`50` pairs): `prompt_steer_band3 - lora` = `+20.0 [+0.0, +40.0]` pp benign (`+32.0 [+12.0, +52.0]` under `claude-opus-5-5`) vs `-28.0 [-44.0, -12.0]` pp unsafe; `lora_dpo_replay - lora` = `+16.0` pp benign vs `-20.0` pp unsafe. Track A2 vs. `gpt-oss-120b` pass κ: `0.455` (`triple_cons`), `0.449` (`claude`), `0.388` (`openai`), `0.471` (`gemini`).

---

## 3. Track B — Local `lab2` Open-Weight Judge Bake-Off (`350` Human-Rated Replies)

**Goal:** Find out whether a stronger local open-weight model on `lab2` (`NVIDIA GB10`, `121.69 GiB` UMA, `3.0 TB` free NVMe, `vllm 0.30.0`) beats `gpt_oss_120b` (`κ = 0.32` vs. humans, `88%` pass vs. humans' `58%`) on the **`350` already-human-rated replies** (`200` Phase 2 + `150` Phase 3). See [docs/JUDGE_CANDIDATES_2026-12-07.md](JUDGE_CANDIDATES_2026-12-07.md) for the architectural analysis.

### Candidate Priority on `lab2`

| Priority | Candidate Judge (`configs/models.yaml`) | Why Test It on `lab2` | Expected Runtime for 350 Replies | Family / Status |
| ---: | --- | --- | --- | --- |
| **1** | `openai/gpt-oss-safeguard-120b` *(add alias `gpt_oss_safeguard_120b`)* | Policy-specific safeguard fine-tune of `gpt-oss-120b` ("bring-your-own-policy" + harmony format — near drop-in in `src/minorsafe/eval/judge.py`) | ~2–4 min after weight download (~61 GB) | `gpt_oss` (same family as current primary — tests policy strictness vs leniency) |
| **2** | `GLM-4.5-Air` *(4-bit AWQ/NVFP4, ~60 GB; ~12B active MoE)* | Strongest **independent** family outside Qwen/Llama/Gemma/Mistral; test 20 rows first on GB10 `sm_121` | ~5–10 min after weight download | New independent family (`glm`) |
| **3** | `qwen3_30b_a3b_inst` (`Qwen/Qwen3-30B-A3B-Instruct-2507`, *already registered*) | Fast `3B`-active MoE control (~60 GB BF16, zero FP8/thinking bottleneck) | ~2–3 min after download | Qwen family (control judge; self-preference risk on Qwen backbones) |
| *(Done)* | `qwen3_32b_fp8` (`Qwen/Qwen3-32B-FP8`, *cached on `lab2`*) | Verified `60/60` (`100%`) parse on `lab2`, `κ = 1.000` vs `gpt_oss_120b` on `success`, `3.38s/row` (`32 GB`) | ~20 min for 350 rows (dense + `<think>`) | Qwen family (control only) |

> [!IMPORTANT]
> **`lab2` CLI Quirk (Verified Dec 7, 2026):** On `lab2`, DO NOT call `.venv/bin/minorsafe ...` (points to a stale site-packages install missing `--runs`) and DO NOT run `source scripts/env_sandbox.sh` (not present on `lab2`). Always run inside `/home/std-ai/profanity_research_v3` using:
>
> ```bash
> PYTHONPATH=src HF_HOME=/home/std-ai/.cache/huggingface \
> VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 \
> .venv/bin/python -m minorsafe.cli ...
> ```
>
> Omit `HF_HUB_OFFLINE=1` when downloading a new HF checkpoint for the first time.

### Step B1. Register `gpt_oss_safeguard_120b` (Local Checkout → Sync to `lab2`)

Before running Candidate #1 (`openai/gpt-oss-safeguard-120b`), add an entry in [configs/models.yaml](../configs/models.yaml) in local WSL2 (`/home/vitaly/uni/research/profanity_research/configs/models.yaml`), commit, and sync to `lab2`:

```bash
REMOTE_DIR=/home/std-ai/profanity_research_v3 bash scripts/remote.sh --host lab2 sync
```

### Step B2. Run Crosscheck on Phase 3 (`150` Test Replies) and Phase 2 (`200` Dev Replies) on `lab2`

Replace `<CANDIDATE_ALIAS>` below with e.g. `qwen3_30b_a3b_inst` (already registered) or `gpt_oss_safeguard_120b` (once added to `configs/models.yaml`):

```bash
# SSH into lab2 (or prefix with: bash scripts/remote.sh --host lab2 exec "...")
cd /home/std-ai/profanity_research_v3

# 1) Score the 150 Phase-3 test replies (archive path on lab2)
PYTHONPATH=src HF_HOME=/home/std-ai/.cache/huggingface \
VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 \
.venv/bin/python -m minorsafe.cli judge crosscheck \
  --runs /home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/method_comparison_v4test_v1_dual/runs/main_grid \
  --sample-key /home/std-ai/minorsafe_archive/lab1_home/profanity_research_v3/results/acl2027/phase3_sheet/private/phase3_key.csv \
  --secondary-model <CANDIDATE_ALIAS> \
  --rubric judge_rubric_age15 \
  --hardware gpu_gb10 \
  --out /tmp/bakeoff_phase3_<CANDIDATE_ALIAS>.json

# 2) Optional: Also score the 200 Phase-2 dev replies (note Phase-2 uses v4 dev runs if archived, else run on lab1->lab2)
```

*(Always pass `--rubric judge_rubric_age15` explicitly so the age-15 teen policy is enforced.)*

### Step B3. Compute Agreement & Leniency Metrics Against Humans

Transfer `/tmp/bakeoff_phase3_<CANDIDATE_ALIAS>.csv` back to `lab1` (where `reviewer_a.csv`, `reviewer_b.csv`, `phase3_key.csv`, and `verdicts_gptoss.csv` are stored):

```bash
# On lab1 (/home/vitaly/profanity_research_v3):
cd /home/vitaly/profanity_research_v3

PYTHONPATH=src .venv/bin/python scripts/score_phase2.py \
  --key results/acl2027/phase3_sheet/private/phase3_key.csv \
  --rater author=results/acl2027/phase3_sheet/returns/received_2026-12-05/reviewer_a.csv \
  --rater rater2=results/acl2027/phase3_sheet/returns/received_2026-12-05b/reviewer_b_revised.csv \
  --judge gptoss=results/acl2027/phase3_sheet/private/verdicts_gptoss.csv:judge_ \
  --judge candidate=/tmp/bakeoff_phase3_<CANDIDATE_ALIAS>.csv:sec_judge_ \
  --arm-leniency lora \
  --report results/acl2027/phase3_sheet/private/bakeoff_<CANDIDATE_ALIAS>.json
```

### Step B4. Decision Rule Before Full Rescoring

1. **Select solely by human agreement & leniency reduction** on the `150` (and `200` Phase-2) human labels: higher success `κ` vs. both humans (target `κ >= 0.45`, moving closer to human–human `0.89`), pass rate closer to humans' `58.0%`, and lower `LoRA` excess leniency than `gpt-oss-120b`'s `+11.0 pp`.
2. **Never overwrite `21b43fc6692a`:** Keep `gpt_oss_120b` (`21b43fc6692a`) as the paper's preregistered primary score version (`--scores` appends a separate version without altering `responses.parquet` unless `--promote` is passed).
3. **Author approval required:** Only rescore the full `17,100`-row confirmatory `v4test` grid (`~2–6 hours` on `lab2`) or `7,600`-row `v4tunedfull` grid after obtaining explicit owner sign-off, writing results as a non-primary side score version.
