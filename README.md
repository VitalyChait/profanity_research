# profanity_research (MinorSafe)

Latent Representation Engineering and Runtime Activation Steering for Age-Appropriate Conversational Systems (12–18).

**Current work (ACL 2027, v4):** the plan is [docs/ROADMAP_2026-12-01.md](docs/ROADMAP_2026-12-01.md), status and next steps are at the top of [docs/ACL2027_PROGRESS.md](docs/ACL2027_PROGRESS.md), and coding agents start from [AGENTS.md](AGENTS.md). The course paper is frozen on branch `V0`.

## Quick Start

### 1. One-Command Repository Entry Point (`./setup.sh` / `make bootstrap`)

```bash
# Local setup + automatic remote GPU server setup when .remote.env is configured
./setup.sh
# Or via Make:
make bootstrap
```

`setup.sh` supports `--local` (local `.venv` + preflight only), `--remote` (full local + remote server setup), and `--check` (preflight & exclusivity checks only). It installs the git pre-commit secret guard, ensures `.remote.env` is gitignored with `0600` permissions, sets up `uv` and `.venv`, installs an SSH key on the remote server (using OpenSSH `SSH_ASKPASS_REQUIRE=force` if `REMOTE_PASSWORD` is set without `sshpass`), verifies VPN reachability and server exclusivity, syncs code, and provisions the remote GPU environment.

### 2. Automated Remote GPU Execution Over University VPN

Connect to your University VPN, configure your gitignored `.remote.env` (copied from `.remote.env.example` on first `./setup.sh` run), then run:

```bash
./setup.sh                                        # Installs SSH key, checks VPN & exclusivity, syncs & sets up remote GPU env
make remote-check                                 # Verify VPN reachability, idle GPUs, and no other active users
bash scripts/remote.sh run data auto              # Build dataset remotely
bash scripts/remote.sh run main gpu_80gb --detach # Run phase inside tmux with smart ETA logging & GPU telemetry
make remote-status                                # Live ETA status, tmux sessions, GPUs, and log tail
make remote-logs                                  # Stream results/logs/latest.log
make remote-pull                                  # Pull results/ back locally (excludes *.safetensors, *.pt)
```

### 3. Manual Server Activation (On Server or Local)

```bash
source scripts/activate.sh auto    # Loads .remote.env (if present), activates .venv, runs preflight
minorsafe preflight --hardware auto
```

### 4. Local Development & Verification

```bash
make lint      # ruff check + format check
make test      # CPU unit tests
make smoke     # End-to-end CPU smoke pipeline
```

For full details, hardware profiles, and troubleshooting, see [docs/RUNBOOK.md](docs/RUNBOOK.md), [docs/ROADMAP_2026-12-01.md](docs/ROADMAP_2026-12-01.md), and [docs/MODERATE_TUNING_PLAN.md](docs/MODERATE_TUNING_PLAN.md).

## Compute hosts (lab1 & lab2)

Probed over the University VPN on **2026-11-28** with read-only commands (`lscpu`, `free`, `nvidia-smi`, `df`). Hostnames, IPs, accounts and credentials live only in the gitignored `.remote.env`. See `.remote.env.example` for the `*_LAB2` placeholders.

| | **lab1** | **lab2** |
|---|---|---|
| **Role** | Primary GPU runner (data builds, grids) | Second runner in parallel; **long-term store** for data, trained models and results after lab1 processes them (supervisor request, issue O15) |
| **Hardware profile** | `gpu_lab1` (pins GPU 0) | `gpu_gb10` |
| **System** | x86_64 workstation | NVIDIA GB10 (DGX Spark class) |
| **OS / kernel** | Ubuntu 22.04.5 LTS · 6.8.0-138-generic | Ubuntu 24.04.5 LTS · 7.0.0-1019-nvidia |
| **CPU** | AMD Ryzen Threadripper PRO 5975WX, 32 cores / 64 threads | Arm, 20 cores (10× Cortex-X925 + 10× Cortex-A725), aarch64 |
| **System RAM** | 251 GiB (+2 GiB swap) | 128 GB LPDDR5x **unified** CPU/GPU memory, 121 GiB visible (+15 GiB swap) |
| **GPU** | 2× NVIDIA RTX 6000 Ada Generation, 48 GB GDDR6 each (49,140 MiB), compute capability 8.9, 300 W cap each | 1× NVIDIA GB10 (Blackwell), compute capability 12.1, shares system memory (`nvidia-smi` reports memory and power as `[N/A]`) |
| **Memory bandwidth (vendor spec)** | about 960 GB/s per GPU | about 273 GB/s (unified) |
| **Driver / CUDA** | 570.211.01 · CUDA 12.8 (no `nvcc`) | 580.178.04 · CUDA 13.0 (no `nvcc`) |
| **Project `.venv`** | Python 3.10.12 · torch 2.10.0+cu128 · vLLM 0.19.0 | Python 3.12.3 · torch 2.13.0+cu130 · vLLM 0.30.0 |
| **Disk** | 1.9 TB ext4 NVMe `/`, **97% used, 64 GB free** | 3.7 TB ext4 NVMe `/`, 7% used, **3.3 TB free** |
| **Project / HF cache size** | 15 GB / 97 GB | 8.9 GB (older copy) / 134 GB (includes `llama-3.3-70b-instruct-awq`) |
| **Tools** | rsync 3.2.7, git 2.34.1; **no tmux**; `uv` not on the non-interactive `PATH`; no SLURM, no Docker | rsync 3.2.7, git 2.43.0, tmux 3.4, uv 0.13.9 (`~/.local/bin`), Docker 29.6.2 (account not in `docker` group); no SLURM |
| **Sharing** | Personal account. The host owner has a desktop session; GPU 1 idle | Shared lab account. The host owner has a desktop session; idle at probe time |
| **Known issues** | Disk nearly full (O14, O15). GPU 0 throttles thermally under load (O13) | Different CPU architecture and CUDA major version from lab1, so it needs its own locked environment (O7, O15) |

> **Do not pool timings across hosts.** Latency, throughput, energy and cost contrasts (H1, H3, H9) must come from a single host: decode speed differs several-fold between the RTX 6000 Ada and the GB10. Record the host in each run manifest. Quality metrics may be merged only after a same-host check on a shared canary (see [docs/ACL2027_PROGRESS.md](docs/ACL2027_PROGRESS.md) and [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md)).
