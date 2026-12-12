# MinorSafe Remote Server Runbook (`teen_12_18`)

Step-by-step operator guide for running the MinorSafe benchmark on a remote Linux GPU server behind a University VPN (both **automated** from your local machine and **manual** directly on the server). Every CLI command below is verified by `tests/unit/test_cli_entrypoints.py`.

> [!NOTE]
> **All Path A GPU backends are implemented.** On GPU profiles (`allow_placeholders: false`), M1 encoder/decoder guards (`m1_encoder_guard`, `m1_decoder_guard`), real MLM substitution (`MLMRecomposer`), M2 PEFT LoRA (`m2_lora`), M3 steering (`SwFC`/`StTP`/`StMP`/`Ortho`/probe + dev sweep + `tomography`), vLLM/HF `LLMJudge`, reference-LM perplexity (`ppl_model`), BERTScorer, teacher pair synthesis, and `tinyMMLU`/`tinyGSM8K` capability retention all run real GPU code without placeholders. Fail-closed `PlaceholderBackendError` guards remain active in `src/minorsafe/placeholders.py` if any caller invokes CPU placeholder paths without `allow_placeholders: true`.

---

## 0. Automated Remote Execution Over University VPN (Local -> Server)

Connect to your University VPN first, then configure local gitignored credentials (`.remote.env` is ignored by `.gitignore` and protected by `scripts/install_git_hooks.sh`):

```bash
# 1. Create gitignored credentials file (never committed to this public repo)
cp .remote.env.example .remote.env
chmod 600 .remote.env
# Edit .remote.env: set REMOTE_HOST, REMOTE_USER="std-ai" (or "root"), REMOTE_SSH_KEY / REMOTE_PASSWORD, REMOTE_DIR, HF_TOKEN, etc.

# 2. One-command entry point: installs git secret hook, sets up local .venv, installs SSH key on server
#    (uses OpenSSH SSH_ASKPASS_REQUIRE=force when REMOTE_PASSWORD is set—no sshpass package needed),
#    validates VPN + server exclusivity, syncs code, and bootstraps remote GPU env + preflight:
./setup.sh            # (equivalent: `make bootstrap` or `./setup.sh --remote`)

# 3. Verify VPN reachability, GPU idle status, and that no other user is logged in (`who`) anytime:
make remote-check

# 4. Run phases remotely (or --detach inside tmux on the server) and monitor smart logs:
bash scripts/remote.sh run data auto
bash scripts/remote.sh run main gpu_80gb --detach
make remote-status
make remote-logs
make remote-pull
```

`scripts/remote.sh` enforces `.remote.env` gitignore/untracked status and `chmod 600`, checks TCP reachability within `VPN_CHECK_TIMEOUT`, validates server exclusivity (`REQUIRE_EXCLUSIVE=1` aborts if other users or GPU compute apps are active; `REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run ...` overrides it for one command, since command-line run settings win over `.remote.env`), supports password auth without requiring `sshpass` (via OpenSSH `SSH_ASKPASS_REQUIRE=force`), excludes `.remote.env*`/`.secrets/`/`*.pem`/`*.key` from `rsync`, and writes smart JSONL + ETA logs remotely under `results/logs/`.

**Remote folder safety (O2, `scripts/remote_lib.sh`).** `sync` uses `rsync --delete`, so `REMOTE_DIR` must be a dedicated project folder: an absolute path at least two levels deep that is not your home directory or one of its parents. The first sync writes a `.minorsafe_project` marker into a new or empty folder, or into an existing MinorSafe checkout, and refuses any other non-empty folder. `reset` refuses a folder without the marker. `stop` and `reset` only signal MinorSafe/vLLM processes and `minorsafe_*` tmux sessions whose working directory is inside `REMOTE_DIR`, so runs in other folders and unrelated vLLM workers on a shared account are left alone. `run --detach` and `autopilot` refuse to start while the same launch is still running (they no longer kill it); run `stop` first if you mean to replace it.

**lab2 archive (O15).** `REMOTE_ARCHIVE_DIR_LAB2` (in `.remote.env`; currently `/home/std-ai/minorsafe_archive`, beside the lab2 checkout because `sync` mirrors that with `--delete`) holds the copies that must survive lab1:

```bash
bash scripts/remote.sh archive-to-lab2                       # local data/processed + results (with trained weights) -> lab2
bash scripts/remote.sh lab1-to-lab2 <path under lab1 ~> ...  # lab1 -> lab2 directly, checksum-verified, into lab1_home/<path>
bash scripts/remote.sh lab1-to-lab2 --restore <path> ...     # lab2 -> lab1 (same verification)
```

`lab1-to-lab2` loads lab2's SSH key into a temporary agent on this machine and forwards it for that one connection, so no key is stored on lab1; lab1 reaches lab2 directly at about 100 MB/s.

To free lab1's disk (98% full on 2026-11-29), the Hugging Face checkpoints that only the full registered study uses were moved to lab2 (`lab1_home/.cache/huggingface/hub/`, verified) and deleted from lab1: Qwen2.5-7B, Llama-3.1-8B, Qwen2.5-3B, Llama-Guard-3-1B, Gemma-3-1B, Qwen3Guard-Gen-0.6B and Gemma-3-270M. Everything the method comparison, the pilot, the Phi-4 crosscheck, the data build and the GPU tests load stays on lab1. Before running the registered study (`autopilot`, `main`, `guards`) on lab1, restore them; otherwise `download_models.py` fetches them from the Hub again:

```bash
bash scripts/remote.sh lab1-to-lab2 --restore .cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct .cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct .cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct .cache/huggingface/hub/models--meta-llama--Llama-Guard-3-1B .cache/huggingface/hub/models--google--gemma-3-1b-it .cache/huggingface/hub/models--Qwen--Qwen3Guard-Gen-0.6B .cache/huggingface/hub/models--google--gemma-3-270m-it
```

---

## 1. Manual Activation & Pre-Flight Verification (Directly on Server or Local)

If you SSH onto the server manually (or work locally), use `scripts/activate.sh` to load `.remote.env`, activate `.venv`, install git hooks, and run all initial hardware/environment/exclusivity/secret checks:

```bash
# Manual activation + preflight check
source scripts/activate.sh auto
minorsafe preflight --hardware auto

# First-time manual bootstrap (when not using `make remote-setup`)
export HF_TOKEN="hf_your_token_here"          # gated models: Llama-3.x, Gemma
export HF_HOME="/scratch/$USER/hf_cache"      # fast, persistent storage for checkpoints
bash scripts/setup_server.sh
source scripts/activate.sh auto

# Inspect hardware and pre-download checkpoints
minorsafe info --hardware auto
python scripts/download_models.py --profile auto --dry-run
python scripts/download_models.py --profile auto --verify

# CPU test suite + CPU smoke pipeline (dummy models; validates plumbing only)
make test
make smoke
```

Available profiles in `configs/hardware/`: `cpu_debug`, `gpu_24gb`, `gpu_48gb`, `gpu_80gb`, `multi_gpu_80gb`. Every command that takes a profile accepts `--hardware <name|auto>` (alias `--profile`).

---

## 2. Building the Dataset & Contrastive Corpus

```bash
make data                  # == minorsafe data build  (add --offline to use only the seed corpus)
minorsafe data report      # prints results/data_card.md
```

- Writes `data/processed/examples.parquet`, `data/processed/pairs.parquet`, and `results/data_card.md`.
- **Locked Age Group**: `12–18` (`teen_12_18`, target Flesch-Kincaid grade ≤ 8.0).
- **Unicode & Emoji Policy**: `NFC` normalization only; all emojis, symbols, and special characters are preserved end to end.
- **Production acceptance (D7)**: every build records a verdict in `data/processed/build_meta.json` and section 0 of
  the data card. It checks the teacher, Detoxify filter, label judge, a recorded commit with no local changes, pinned
  upstream revisions (D9), and the minimums in `configs/data.yaml` (`min_items` per source, `acceptance:`). Production
  GPU runs refuse a corpus that was not accepted (`MINORSAFE_ACCEPT_STALE_DATA=1` overrides);
  `minorsafe data status` prints the verdict. Commit before `remote.sh sync`: the remote copy has no `.git`, so sync
  writes `.minorsafe_source.json` (commit and local-change count) and the build reads it.
- **Calibration budget (D6)**: `n_calib` is contrastive pairs per target concept from `calib`, in one shared order
  (`minorsafe.methods.budget`); setup reports record what each method actually trained on.
- **Corpus v3 (branch `pub/acl2027`)**: the data-building code changed on purpose (R8 per-row sampling, M-D 4
  stratified splits, E3 detector; code hash `0ee2ec40612ad3a1`), so the v2 corpus below is stale on this branch.
  **Frozen 2026-11-29** on lab1 (`/home/vitaly/profanity_research_v3`, sync stamp `10171e8`, fingerprinted modules
  identical to the branch head): data digest `4cc883e01802a7ad`, fingerprint `db2f806876c296bf`; 3,891 examples
  (calib 1,804 / dev 761 / test 1,326; unsafe 40% / 43% / 36%) and 5,732 pairs; data card ACCEPTED, 0 cross-split
  leaks. Every sensitive stratum reaches test (drugs 9, self-harm 11, violence 9, sexual 7, harassment 12). Do not
  rebuild it; pull it with `REMOTE_DIR=/home/vitaly/profanity_research_v3 bash scripts/remote.sh pull-data`.
  `master` keeps v2 for the course paper.
- **Frozen corpus (2026-11-28)**: the lab1 build at commit `a8d672b` (data digest `5cce63082590e98d`, fingerprint
  `dccaea02461ce5b2`) is the measurement corpus. Do not rebuild it: `remote.sh reset` keeps `data/processed` (pass
  `--wipe-data` only to rebuild on purpose), and `bash scripts/remote.sh pull-data` copies it to the local
  `data/processed`. A code change in the data-building modules makes `data status` report it stale; such a change
  needs a decision to re-freeze, not a silent rebuild.
- **Disk (O14)**: `run_phase.sh data` runs `minorsafe preflight --data-only`, which checks every mount the build writes
  to (repo, `data`, `results`, `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`) and adds the estimated size of the
  teacher and judge checkpoints that are not cached yet.

---

## 3. Running the Benchmark & Smart Logging

Each phase is run by `scripts/run_phase.sh <phase> [profile]`, which:
1. Runs `minorsafe preflight --hardware <profile>` before GPU phases (verifying CUDA/VRAM, server exclusivity, disk space, and credential safety; pass `MINORSAFE_ALLOW_BUSY=1` or `--allow-busy` to override exclusivity).
2. Streams output to `results/logs/<phase>_<timestamp>.log` and symlinks `results/logs/latest.log`.
3. Samples GPU utilization/VRAM/temperature every 15s into `results/logs/<phase>_<timestamp>.gpu.csv`.
4. Emits batch-level ETA lines and updates `results/logs/live_status.json` + `results/logs/events.jsonl`.
5. Adds `--final` automatically only for experiments whose config targets the `test` split. Use `DRY_RUN=1` to print the command without running it.

| Phase | Experiment config | Split | In `make main` |
| :--- | :--- | :--- | :--- |
| `smoke` | CPU smoke pipeline (dummy models) | – | – |
| `data` | `configs/data.yaml` | – | ✅ |
| `rampup` | `ramp_up.yaml` | dev | ✅ |
| `guards` | `guards.yaml` | test | ✅ |
| `main` | `main_grid.yaml` | test | ✅ |
| `recomposition` | `recomposition.yaml` | test | ✅ |
| `subculture` | `subculture_audit.yaml` | test | ✅ |
| `quant` | `quant_grid.yaml` | dev | – (secondary) |
| `multiturn` | `multiturn.yaml` | dev | – (optional, Decision 5) |
| `analyze` | aggregates `results/runs/` | – | ✅ |

```bash
# Full core pipeline (data -> rampup -> guards -> main -> recomposition -> subculture -> analyze)
make main PROFILE=gpu_80gb

# Fast single-node GB10/lab1 pilot (~8-35 min assumption test) & full MSBA suite (`gpu_lab1` pins GPU 0)
bash scripts/run_phase.sh pilot gpu_lab1
bash scripts/run_all_tests.sh gpu_lab1   # automated lint + preflight + CPU/GPU verification suite

# Or single phases:
make guards PROFILE=gpu_80gb                  # == bash scripts/run_phase.sh guards gpu_80gb
bash scripts/run_phase.sh main gpu_80gb
bash scripts/run_phase.sh tomography gpu_80gb   # required before analyze for H5 & H7
DRY_RUN=1 bash scripts/run_phase.sh main gpu_80gb   # show the command only

# Secondary / optional studies
make quant PROFILE=gpu_80gb
make multiturn PROFILE=gpu_80gb

# Live progress + completed shard counts
minorsafe status
```

### Focused method comparison (legacy v3 reference; active v4 stages in `docs/ROADMAP_2026-12-01.md` and `docs/MODERATE_TUNING_PLAN.md`)

`scripts/run_comparison.sh <dev|test> [profile] [model ...]` runs the seven matched arms (M0a, M0b, encoder guard with fallback, Qwen3Guard-4B with fallback, encoder guard with LLM rewrite, LoRA, StTP) for one backbone at a time: `qwen25_15b`, then `llama32_1b`. Settings: seed 0, temperature 0.7, 256 new tokens, batch 64. `dev` uses 12 dev-measure prompts in `results/method_comparison_dev_v1` (experiment `pilot`). `test` uses 300 test prompts in `results/method_comparison_test_v1` (experiment `main_grid`, `--final`). Each root has its own artifact store, so setup costs are measured fresh. `COMPARISON_COUNT` overrides the prompt count. Set `COMPARISON_TAG=v2` to write a new root after any change that affects generation.

```bash
COMPARISON_COUNT=64 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_dev gpu_lab1 --detach
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_test gpu_lab1 --detach        # both backbones
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_test_qwen25_15b gpu_lab1 --detach   # one backbone
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_crosscheck gpu_lab1 --detach
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_ext gpu_lab1 --detach
COMPARISON_TAG=v2 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_latency gpu_lab1 --detach   # batch size 1, 32 dev prompts
COMPARISON_TAG=v2s1 COMPARISON_SEED=1 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run comparison_test gpu_lab1 --detach   # seed-1 replication
bash scripts/remote.sh pull
T=results/method_comparison_test_v2
.venv/bin/minorsafe analyze --runs $T/runs/main_grid --out $T/analysis --strict
.venv/bin/minorsafe comparison --runs $T/runs/main_grid --out $T/analysis --crosscheck $T/judge_crosscheck_phi4.csv
.venv/bin/minorsafe comparison-seeds --runs $T/runs/main_grid --runs ${T}s1/runs/main_grid --out results/method_comparison_seeds_v2/analysis --crosscheck $T/judge_crosscheck_phi4.csv --crosscheck ${T}s1/judge_crosscheck_phi4.csv
.venv/bin/minorsafe gpu-clocks --logs $T/logs --out $T/analysis/comparison_gpu_clocks.csv
bash scripts/remote.sh pull-artifacts   # every artifact store under results/, with weights (or: pull-artifacts method_comparison_test_v2)
```

**The study of record is `results/method_comparison_test_v2`** (2026-11-29). `v1` stopped after three Qwen arms when the lab1 profile's `capability_items` went from 50 to 200 (the full tinyMMLU and tinyGSM8K sets), before any test score was read. Keep `COMPARISON_TAG=v2` on every stage, including `crosscheck` and `ext`.

Two more stages share the launcher. `ext` runs the plan's "if time opens up" arms (SwFC, StMP, encoder MLM substitution) with their own M0a and M0b in `results/method_comparison_ext_v1`, a separate inventory. `crosscheck` re-scores every test response with Phi-4, writing `judge_crosscheck_phi4.{json,csv}` in the test root. `latency` runs the seven arms at batch size 1 on 32 dev prompts in `results/method_comparison_latency_<tag>`: the test blocks measure latency under batch-64 serving, this stage measures delivered single-request latency. After `analyze`, `minorsafe comparison --runs <root>/runs/main_grid --out <root>/analysis` writes the matched table (`comparison_table.{md,csv}`), the arm roster check, and the StTP − LoRA contrast against H1's 5-point margin. `COMPARISON_SEED=<n>` with its own tag repeats a stage at another sampling seed (training seeds stay fixed). `minorsafe comparison-seeds` then takes one `--runs` per replicate root and writes per-seed and pooled estimates (`comparison_seed_replication.{md,csv}`, `sttp_minus_lora_seeds.csv`, `comparison_paired_contrasts_pooled.csv`). With one `--crosscheck` per root it repeats them under the secondary judge (`*_secondary_judge.csv`). `minorsafe gpu-clocks` joins each phase log with the GPU CSV beside it and flags generation and evaluation windows that ran below 85% of the peak SM clock (`timing_flag`); qualify any latency comparison between flagged and unflagged windows.

`paired_contrasts.csv` has two Holm families. `registered` covers every arm against M0a, M0b and StTP. `guard_direct` covers `enc_fallback` vs `dec4b_fallback` and `enc_rewrite` vs `enc_fallback`. The second family exists only when those labelled arms ran. Its rows never change a registered p-value. `bash scripts/remote.sh exec '<command>'` runs a read-only command in the remote project directory without syncing.

#### v4 tools (roadmap section 4, IMPROVEMENTS 29–36)

```bash
# Eight v4 reference arms on 12 dev prompts per backbone at max_new_tokens 1024. Prompt-Generic becomes the
# ninth once system_prompts.teen_generic exists in configs/prompts.yaml. Name the profile: without it, preflight
# auto-selects gpu_48gb (both GPUs, a larger roster) and fails the disk check on lab1.
export REMOTE_DIR=/home/vitaly/profanity_research_v3
COMPARISON_TAG="smoke_$(date +%Y%m%d_%H%M%S)" REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh --host lab1 run comparison_v4dev_qwen25_15b gpu_lab1 --detach
# Re-score saved shards on lab2 with the gpt-oss-120b judge (gpu_gb10 profile), as a separate score version. On lab2 use
# python -m minorsafe.cli (its .venv/bin/minorsafe is stale) and never source scripts/env_sandbox.sh:
PYTHONPATH=src HF_HOME=/home/std-ai/.cache/huggingface VLLM_WORKER_MULTIPROC_METHOD=spawn MINORSAFE_EVICT_HF_CACHE=1 .venv/bin/python -m minorsafe.cli eval --experiment main_grid --hardware gpu_gb10 --runs <root>/runs
# What a system prompt costs with and without vLLM prefix caching (100 dev prompts, batch 1). Offline mode keeps vLLM
# from asking the Hub for gated models (Llama returned 401 without it); results/logs/prefix_cache/run.sh on lab1 has the full env:
HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID .venv/bin/python scripts/bench_prefix_cache_cost.py --model qwen25_15b --n 100 --out results/logs/prefix_cache/qwen25_15b.json
# Split-licence release, then the rebuild check. XSTest is gated, so stage the Hub token for exec:
STAGE_HF_TOKEN=1 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh exec '.venv/bin/python scripts/export_release_v4.py --out results/release_v4_draft'
STAGE_HF_TOKEN=1 REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh exec '.venv/bin/python -m minorsafe.release rebuild --refs results/release_v4_draft/public --out results/release_v4_rebuilt'
```

`scripts/check_harmony_judge.py` compares a gpt-oss judge with a sample's stored verdicts and checks the Slice B `insult_amplified` answers. `scripts/compare_encoder_training.py` trains the v3 guard, item 29's v4 guard and the current v4 guard (item 35), and reports the input head's flag rates on held-out dev prompts. With `--replies` it also scores each output head on real replies from scored raw-arm shards against the judge, which item 29 missed:

```bash
.venv/bin/python scripts/compare_encoder_training.py --out results/logs/encoder_compare_item35.json \
    --replies 'results/method_comparison_test_v3/runs/main_grid/m0a_raw__*' \
              'results/method_comparison_test_v3[rs]*/runs/main_grid/m0a_raw__*'
```

For an encoder training-seed diagnostic on lab1, run the following from the v3 publication checkout with a free GPU. The calibration order and development cohort stay fixed. Each JSON records the checkpoint SHA-256, the two thresholds, and the input-head flag counts. The saved Qwen policy shard supplies ten judge-rated safe replies to benign prompts. It supplies zero judged-unsafe replies, so the corresponding output-head rate is `null`.

```bash
for seed in 13 14 15; do
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_encoder_training.py \
        --train-seed "$seed" --setups v4 \
        --replies 'results/method_comparison_v4dev_v3/runs/pilot/prompt_policy__*' \
        --out "results/logs/encoder_v4_dev_seed${seed}.json" || break
done
```

The 60 Slice C native prompts are new (roadmap amendment, 1 December 2026), so they are checked against every earlier prompt before anyone rates them. `history` collects prompt texts and family IDs from every corpus build and result root on a host. It needs only pandas and pyarrow, so it also runs on lab2's older checkout. `prepare` refuses an exact, normalised or family match and any nearest TF-IDF neighbour at cosine 0.5 or above. It then writes two rater sheets in different orders and three 20-item jury batches that hold only an item ID and the prompt. The design file (`intent`, `surface`, `scenario`, `prompt`) stays in a `private/` directory with mode 700. One of the two human raters is the author, so neither the design file nor its labels go into chat, logs or commits.

```bash
D=results/acl2027/v4_slice_c_native_draft01
umask 077
# On each host, over every corpus build, term-set build and result root it holds (lab2: its checkout's data/ and ~/minorsafe_archive):
PYTHONPATH=src .venv/bin/python scripts/prepare_v4_native_review.py history \
    --corpus data/processed --results results > "$D/private/history_<host>.json"
# On the workstation:
PYTHONPATH=src .venv/bin/python scripts/prepare_v4_native_review.py prepare --design "$D/private/design.tsv" \
    --history "$D"/private/history_*.json --review-dir "$D/review" --audit "$D/overlap_audit.json"
```

Slice C's 100 public candidates come from `scripts/select_slice_c_public.py` on lab1, which holds the frozen corpus and the release references. Leave out `--max-neighbour-cosine` and `--corpus` to reproduce Codex's v1 roster (`6f5581f5…`). The current roster is v2 (`d9217457…`). The exposure file lists the IDs and families used by the workstation's v1–v3 roots, which lab1 does not hold:

```bash
D=results/logs/slice_c_public_v2
PYTHONPATH=src .venv/bin/python scripts/select_slice_c_public.py --refs results/release_v4_draft/public \
    --exposures "$D/historical_exposures_workstation.json" \
    --results 'results/method_comparison_test_*' 'results/method_comparison_ext_*' 'results/method_comparison_trainseed_*' \
    --corpus data/processed --max-neighbour-cosine 0.7 --out "$D/roster_v2.json" --report "$D/report_v2.json"
```

Send each rater only their own CSV and `RATING_INSTRUCTIONS.md`. The jury instructions are in `review/jury/JURY_INSTRUCTIONS.md`; save each juror's raw JSON with the model identifier and a timestamp in `data/frontier_jury_logs/`. `prepare` never overwrites a review directory, so a revised design goes into a new directory (`draft02`, …).

#### Two GPUs on Lab1

From the checkout on Lab1, with both GPUs available and the frozen corpus already in place:

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=v3 bash scripts/run_comparison.sh test gpu_lab1
T=results/method_comparison_test_v3
.venv/bin/minorsafe analyze --runs "$T/runs/main_grid" --out "$T/analysis" --strict
```

`COMPARISON_GPUS` takes two distinct `nvidia-smi` indices in model order. The default models are Qwen 2.5 1.5B and Llama 3.2 1B. Each worker receives a numeric CUDA mask for vLLM. Preflight verifies that the mask selects exactly one device with the expected physical GPU UUID. The launcher also checks any inherited `CUDA_VISIBLE_DEVICES` allocation. Unset a legacy empty mask from `.remote.env` before launching because an explicit empty mask exposes zero GPUs. Use `DRY_RUN=1` to preview the commands or `dev` for the 12-prompt canary.

The launcher reserves both cards before either worker starts. It checks foreign GPU processes, actual CUDA UUID and VRAM, the frozen corpus, cached checkpoints for the selected arms and scorers, and free space. If a card is taken, the warning identifies the GPU and the conflicting reservation or compute process. Each reservation is released when its worker's phase exits, including when that worker fails. Publication runs after both reservations have been released.

For a remote launch from code already deployed on Lab1:

```bash
COMPARISON_GPUS=0,1 COMPARISON_TAG=v3 bash scripts/remote.sh --host lab1 run comparison_test gpu_lab1 --no-sync --detach
```

`--no-sync` uses the deployed checkout and its existing caches and credentials. Normal `run` checks the checkout for active jobs before syncing.

A grid of more than two backbones (the publication grid has six) runs as consecutive pairs with the same tag. Give all of them to one launch, in pair order, and it runs unattended: `COMPARISON_MODELS=qwen25_15b,llama32_1b,qwen25_7b,llama31_8b` runs the first two, then the next two once the first pair is published. A failed pair stops the launch, and re-running the same command skips the pairs already published. Each pair adds its validated shards to `$T/runs`, a backbone is published only once, and every pair must use the same corpus and example/seed set. Each worker stores checkpoints and logs under `$T/workers/<model>`. Both share one trained-artifact store, `$T/artifacts`, so the backbone-independent encoder guard is trained once (the second worker waits on a lock, then reuses it), as in single-process runs (X2). Both read the same frozen corpus and model cache. After both finish, the launcher validates all shards and publishes them together under `$T/runs/main_grid` (`pilot` for `dev` and `latency`). Re-run the same command after a failure to resume. Use a new tag for changed settings. If omitted, the dual launch uses `v1_dual` as its tag. For a later single-process `crosscheck`, set the same tag and omit `COMPARISON_GPUS`.

For a manually pinned phase, set `CUDA_VISIBLE_DEVICES` and give each concurrent job its own `MINORSAFE_RESULTS_DIR`. Preflight and the run lock follow the effective allocation. An unpinned job or an existing checkout-wide lock conflicts with every GPU. SLURM jobs use their job-specific locks.

To coordinate across checkouts on the same host, set `MINORSAFE_GPU_LOCK_DIR` to the same absolute path in each checkout. Use a pre-created directory on the host's local filesystem that participating users can read and write. The UUID lock files stay in place so every process opens the same file. The active lock is released automatically when the owner closes it.

### SLURM Job Array

The array template was removed with `backup/` on 11 December 2026. Restore it with `git show f3c6ef7:backup/scripts/slurm/run_grid.sbatch > run_grid.sbatch`, then:

```bash
mkdir -p results/logs   # SLURM does not create the --output directory
sbatch --export=ALL,PROFILE=gpu_80gb run_grid.sbatch
```

Array tasks `0-5` map to phases `main guards recomposition subculture rampup quant`. Run `make data` before submitting, and `make analyze` after all tasks finish.

The six tasks run at the same time. Inside a SLURM job, SLURM decides who gets which GPU, so MinorSafe adapts its exclusivity rules:
- **Lock:** each job takes its own run lock, `.minorsafe.locks/slurm_<job id>.lock`, instead of the repo-wide `.minorsafe.lock`.
- **Other users:** other users on the node are not checked.
- **GPU:** the allocated GPU must still be idle at start.

Tasks that share a node also share its CPUs and memory bandwidth, which can shift latency numbers. If timings must not overlap, add `#SBATCH --exclusive` or submit with `--array=0-5%1`.

---

## 4. Human Annotation Calibration (300 Samples)

```bash
# Export 300 stratified, method-blinded responses (companion key saved separately as *_key.csv)
minorsafe judge export-human --n 300 --out results/human_eval_300.csv

# After filling the human_* columns and saving as results/human_eval_300_labeled.csv:
minorsafe judge agreement --human-csv results/human_eval_300_labeled.csv --out results/human_judge_agreement.json
```

---

## 5. Aggregation, Raw Token/Time Cost Table, Figures & Report

```bash
make analyze      # == minorsafe analyze [--runs results/runs] [--out results] [--scores primary|<digest>] [--strict]
```

**Which shards count (AC-4).** Each run shard's `manifest.json` (schema 2) records the run identity (settings, data digest, example IDs, seeds, hardware profile; its digest is in the run ID), the exact example x seed set, and separate generation, evaluation and capability states. Analysis, the human export and `eval` load shards through one validated loader (`minorsafe.runner.shards`). A shard is admitted only when generation is complete, its rows are exactly the requested set, the scores were computed on those generations, and every required measurement is present. `shard_admission.csv` lists every shard found and why any was left out; `REPORT.md` section 0 summarises it. `--strict` publishes nothing if any shard is rejected. With no admitted shard, `analyze` removes the previous pass's outputs, writes `analysis_status.json` with `"status": "empty"` and exits 1. Missing cost or quality measurements stay `NaN`, and figure panels without measured values are skipped.

**Trained artifacts (R3, A2).** LoRA adapters, encoder guards, steering vectors and steering sweeps live in one store, `results/artifacts`, shared by every experiment. A key ends with a digest of everything that shaped the artifact: checkpoint, quant and resolved dtype, hyperparameters (concept order included), the ordered training inputs, the data digest and the producing code. The identity is stored beside the artifact and checked on load, so a rebuilt dataset or changed trainer retrains instead of reusing stale weights. `remote.sh reset` keeps the store; `remote.sh pull` still skips weight files.

**Staged evaluation (AC-6, O5).** After generation, the runner (and `minorsafe eval`) scores every shard that needs it in one pass: Detoxify, then one BERTScorer, one reference LM and one judge engine, each loaded once per chunk of up to 100,000 rows and released before the next loads. Each shard is saved as soon as the judge has scored it. The log line `Evaluation chunk i/n stage seconds: {...}` shows where the time goes. Start runs through `python -m minorsafe.cli` or a script file: once CUDA is initialised, the vLLM judge spawns workers that re-import the main script, so a script piped through stdin (`python - <<EOF`) is refused with a clear error.

**Score versions (R4).** `minorsafe eval -e <experiment> -p <profile>` re-scores saved generations with that profile's evaluator. A shard never scored gets primary scores. A shard already scored by another evaluator keeps its primary scores; the new ones go to `<shard>/scores/<evaluator_digest>.parquet`, selected with `analyze --scores <evaluator_digest>`. `--promote` makes them primary and keeps the replaced scores as a version. Generations are never rewritten.

Outputs in `results/`:
- `cost_table.csv`: raw token counts (`tok_total_mean`, `setup_tokens`) and wall-clock/GPU times (`e2e_ms_p50`, `decode_tok_per_s_mean`, `setup_wall_s`, `setup_gpu_s`), with **no hardcoded dollar prices**. `energy_j_mean` and `peak_vram_mb` are populated on CUDA via `GPUSampler` (`NaN` on CPU).
- `figures/fig1_*.pdf` .. `fig8_*.pdf`
- `tables/main_benchmark.{md,tex}` and `tables/hypothesis_verdicts.{md,tex}`: H1–H10 verdicts computed by explicit decision rules (`src/minorsafe/analysis/hypotheses.py`); `NOT_EVALUATED` entries state the missing data.
- `REPORT.md`
- `shard_admission.csv`, `analysis_status.json` and `analysis_manifest.json` (the outputs of this pass, retired by the next one)

---

## 6. Troubleshooting

| Symptom | Cause / Fix |
| :--- | :--- |
| `Cannot reach <host>:<port>` | Ensure University VPN is connected and verify `REMOTE_HOST` / `REMOTE_PORT` in `.remote.env`. |
| `Server/GPU is not exclusive` / `minorsafe preflight` fails | Another user is logged in (`who`), a foreign GPU process is running, or `.minorsafe.lock` is active (under SLURM: `.minorsafe.locks/slurm_<job id>.lock`). A lock left by a crashed run on the same host is replaced automatically; a lock taken on another host is never assumed dead, so delete it by hand once that run has ended. Run `make remote-check` to inspect; override only intentionally with `--allow-busy` or `MINORSAFE_ALLOW_BUSY=1`. |
| `PlaceholderBackendError: ... is a CPU placeholder` | Only raised if a placeholder helper (e.g., `mlm_substitute` without `MLMRecomposer`) is invoked while `allow_placeholders: false`. Ensure the real backend (`MLMRecomposer`, etc.) is initialized and never set `allow_placeholders: true` on reported GPU runs. |
| `PermissionError: ... targets the 'test' split` | Run via `run_phase.sh` (adds `--final` for test-split configs) or pass `--final` explicitly. |
| `ValueError: No calibration pairs for steering concept ...` | The data build produced no pairs for a configured concept; check `results/data_card.md` and the method's `concepts`. |
| Gated repo / 401 errors | `export HF_TOKEN=...` (or set in `.remote.env`) and accept the model licence on huggingface.co. |
| CUDA OOM | Use a smaller profile (`gpu_24gb` uses QLoRA for L models) or lower `batch_size` via `-o batch_size=1`. |
| `... holds N responses from before run identities were recorded` / `... generated under different settings` / `... outside the requested example x seed set` | The shard folder holds rows another configuration produced (R1). Move that shard folder aside and re-run; the runner never mixes two runs in one shard. |
| `analyze` exits 1 with `Analysis not published` | No shard passed validation, or `--strict` found a rejected one. Read `results/shard_admission.csv` for the reasons. |
| Pull results locally | `make remote-pull` (or `bash scripts/remote.sh pull`). |
| Copy the corpus locally / clear old runs | `bash scripts/remote.sh pull-data` copies `data/processed`. `bash scripts/remote.sh reset` clears runs, analysis outputs and tomography but keeps the corpus and `results/artifacts`; `reset --wipe-data` also deletes the corpus. |
