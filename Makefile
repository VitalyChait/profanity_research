.PHONY: bootstrap setup setup-gpu lint format test test-integration smoke data preflight main rampup guards \
	main-grid recomposition subculture quant multiturn tomography data-check analyze remote-check remote-setup \
	remote-sync remote-run remote-status remote-logs remote-pull

UV ?= uv
# Hardware profile for GPU phases: a name in configs/hardware/ or "auto" (detect via nvidia-smi).
PROFILE ?= auto
PHASE ?= smoke

bootstrap:
	bash setup.sh

setup:
	$(UV) sync --extra cpu --extra dev

setup-gpu:
	$(UV) sync --extra gpu --extra vllm --extra dev

lint:
	$(UV) run ruff check src tests scripts report/comparison
	$(UV) run ruff format --check src tests scripts report/comparison

format:
	$(UV) run ruff check --fix src tests scripts report/comparison
	$(UV) run ruff format src tests scripts report/comparison

test:
	$(UV) run pytest -m "unit"

test-integration:
	$(UV) run pytest -m "integration"

smoke:
	$(UV) run minorsafe smoke --hardware cpu_debug

data:
	$(UV) run minorsafe data build --hardware $(PROFILE)

# O10: phases check the frozen corpus instead of rebuilding it; exit 3 means data/processed is stale and
# `make data` must be run on purpose.
data-check:
	$(UV) run minorsafe data status --hardware $(PROFILE)

preflight:
	$(UV) run minorsafe preflight --hardware $(PROFILE)

# Core single-turn benchmark (multiturn and quant are excluded by design; see plan.md Decision 5).
main: data-check rampup guards main-grid recomposition subculture tomography analyze

rampup:
	bash scripts/run_phase.sh rampup $(PROFILE)

guards:
	bash scripts/run_phase.sh guards $(PROFILE)

main-grid:
	bash scripts/run_phase.sh main $(PROFILE)

recomposition:
	bash scripts/run_phase.sh recomposition $(PROFILE)

subculture:
	bash scripts/run_phase.sh subculture $(PROFILE)

quant:
	bash scripts/run_phase.sh quant $(PROFILE)

multiturn:
	bash scripts/run_phase.sh multiturn $(PROFILE)

# H5/H7 read the tomography summary; `main` runs it before `analyze` (O10).
tomography:
	bash scripts/run_phase.sh tomography $(PROFILE)

analyze:
	$(UV) run minorsafe analyze

# Automated remote server orchestration over University VPN (reads gitignored .remote.env)
remote-check:
	bash scripts/remote.sh check

remote-sync:
	bash scripts/remote.sh sync

remote-setup:
	bash scripts/remote.sh setup

remote-run:
	bash scripts/remote.sh run $(PHASE) $(PROFILE)

remote-status:
	bash scripts/remote.sh status

remote-logs:
	bash scripts/remote.sh logs

remote-pull:
	bash scripts/remote.sh pull
