---
name: remote-gpu-run
description: >-
  Run, check and troubleshoot MinorSafe v4 jobs on the lab GPU servers (lab1 generates, lab2 judges) over the
  University VPN. Use when syncing code, launching a comparison stage, scoring shards, copying results between hosts
  or regenerating the paper's tables.
---

# Running MinorSafe v4 on the lab servers

Read `AGENTS.md` first: its rules override anything here. `docs/RUNBOOK.md` has the full commands, and the header of
`scripts/remote.sh` lists every subcommand and comparison stage. This skill lists what is most often got wrong.

## Hosts

- **lab1** (two GPUs; generation). Use only `REMOTE_DIR=/home/vitaly/profanity_research_v3`. Never touch
  `/home/vitaly/profanity_research`, the course checkout. GPU 1 is shared with other lab users: respect a "busy"
  refusal. The disk is about 90% full, so delete your own scratch outputs.
- **lab2** (GB10; judging). Always invoke the CLI as
  `PYTHONPATH=src HF_HOME=/home/std-ai/.cache/huggingface VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 .venv/bin/python -m minorsafe.cli ...`.
  Do not use `.venv/bin/minorsafe` or `source scripts/env_sandbox.sh` there. To score a grid copied from lab1 (the
  `gpu_gb10` profile's judge is gpt-oss; the scores land as a separate score version, which the analysis selects
  with `--scores <evaluator digest>`):

  ```bash
  PYTHONPATH=src HF_HOME=/home/std-ai/.cache/huggingface VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 .venv/bin/python -m minorsafe.cli eval -e main_grid --runs <copy>/runs --hardware gpu_gb10
  ```

## Commands

```bash
bash scripts/remote.sh check                                   # VPN, other users, GPU idle
REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh status
REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh sync     # never while a grid runs
REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh exec '<command>'
COMPARISON_GPUS=0,1 bash scripts/remote.sh run comparison_<stage> gpu_lab1 --detach   # stages: remote.sh header
bash scripts/remote.sh lab1-to-lab2 <path under the lab1 home>                 # checksum-verified copy
bash scripts/remote.sh --host lab2 exec '<command>'
```

- Send a multi-line script through `exec` as `echo <base64> | base64 -d | bash`, so quoting survives.
- `pgrep -f` inside `exec` matches its own shell; use a `[p]attern` bracket.
- When jobs are active in the checkout, use `run --no-sync`.

## Before launching

- Ask the author before full grids, multi-hour GPU jobs, v3r seeds 1–2, the unseen-term grid or the Phase 3
  confirmatory grid.
- One evaluator per grid: while a grid stage runs, change no code it uses and do not run `sync`. Put post-hoc
  measurements in new files or new result roots.
- Never resume a completed v3 root with `minorsafe run`, and never rebuild corpus v3.
- Every v4 instrument classifies as if the user is about 15 (`judge_rubric_age15`). Keep the default `judge_rubric`
  text unchanged.

## After a run

- Paper tables and macros come from `report/acl2027/make_v4_tables.py`, run on lab1 where the results live; the
  command and every input are in `report/acl2027/README.md`. Numbers in the paper come only from generated files.
- Build the PDF with `bash report/acl2027/build_pdf.sh`, and only when the author asks.

## Removed

The v1–v2 autopilot, the MSBA runner and the SLURM array template were removed with `backup/` on 11 December 2026.
`git show f3c6ef7:backup/<path>` restores any of them.
