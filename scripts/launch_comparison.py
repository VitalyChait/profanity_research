"""Coordinate Lab1 admission and release each device when its model block exits."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from publish_comparison import publish

from minorsafe.config import load_experiment, load_hardware, load_models
from minorsafe.data.build import ensure_dataset
from minorsafe.hardware import (
    check_credential_safety,
    check_server_exclusivity,
    disk_requirements,
    reserve_gpu_runs,
)
from minorsafe.registry import checkpoint_id
from minorsafe.runner.grid import expand_experiment_grid
from minorsafe.runner.shards import load_shards
from minorsafe.utils import DATA_DIR, REPO_ROOT


@dataclass
class Worker:
    model: str
    index: int
    uuid: str
    arm_override: str


def _cached_weights(repo_id: str, revision: str | None) -> None:
    """Verify the local snapshot, including every file named in its weight index."""
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(repo_id, revision=revision, local_files_only=True))
    if not (snapshot / "config.json").is_file():
        raise ValueError("missing config.json")
    for weight in ("model.safetensors", "pytorch_model.bin"):
        if (snapshot / weight).is_file():
            if (snapshot / weight).stat().st_size == 0:
                raise ValueError(f"empty checkpoint {weight}")
            return
        index = snapshot / f"{weight}.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all(
                (snapshot / name).is_file() and (snapshot / name).stat().st_size > 0 for name in shards
            ):
                return
            raise ValueError(f"incomplete checkpoint indexed by {index.name}")
    raise ValueError("missing or incomplete model weights")


def _verify_inputs(args: argparse.Namespace, workers: list[Worker]) -> str:
    hw = load_hardware(args.profile)
    models = load_models()
    experiment = "main_grid" if args.phase == "main" else args.phase
    required = set()
    for worker in workers:
        exp = load_experiment(experiment, overrides=[worker.arm_override, *args.override])
        specs = expand_experiment_grid(exp, hw, models)
        if not specs or {spec.generator_alias for spec in specs} != {worker.model}:
            raise ValueError(f"No comparison arms resolved for {worker.model}.")
        for spec in specs:
            generator = models[spec.generator_alias]
            required.add((checkpoint_id(generator, spec.quant), generator.revision))
            params = spec.method_spec.params
            if guard_alias := params.get("guard_model"):
                guard = models[guard_alias]
                required.add(
                    (
                        checkpoint_id(guard, spec.quant) if guard.arch == "decoder" else guard.hf_id,
                        guard.revision,
                    )
                )
            if params.get("action") == "mlm_substitute":
                mlm_alias = params.get("mlm_model", "auto")
                mlm = models[hw.encoder_mlms[0] if mlm_alias == "auto" else mlm_alias]
                required.add((mlm.hf_id, mlm.revision))
    if hw.eval.judge_model:
        judge = models[hw.eval.judge_model]
        required.add((judge.hf_id, judge.revision))
    for repo_id in (hw.eval.bertscore_model, hw.eval.ppl_model):
        if repo_id:
            required.add((repo_id, None))

    errors = list(check_credential_safety()["errors"])
    for repo_id, revision in sorted(required, key=lambda item: (item[0], item[1] or "")):
        try:
            _cached_weights(repo_id, revision)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(f"{repo_id}: {exc}")
    if hw.eval.toxicity_backend == "detoxify":
        import torch
        from detoxify.detoxify import MODEL_URLS

        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / MODEL_URLS["original"].rsplit("/", 1)[-1]
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            errors.append(f"Missing Detoxify checkpoint at {checkpoint}.")
    for volume in disk_requirements(REPO_ROOT, min_free_gb=20, download_gb=0):
        if volume["free_gb"] < volume["need_gb"]:
            errors.append(f"Low disk space for {volume['paths']}: {volume['free_gb']} GB free.")
    if errors:
        raise RuntimeError("Comparison prerequisites failed:\n" + "\n".join(errors))

    corpus = ensure_dataset(DATA_DIR, strict=True)
    if not corpus.data_digest or not corpus.fresh or not corpus.accepted:
        raise RuntimeError("Dual comparison requires a fresh, accepted frozen corpus.")
    return corpus.data_digest


_CUDA_PROBE = """
import sys
import torch

uuid, min_mb = sys.argv[1:]
count = torch.cuda.device_count()
if count != 1:
    raise SystemExit(f"expected one visible CUDA device, found {count}")
props = torch.cuda.get_device_properties(0)
actual = str(getattr(props, "uuid", "")).lower().removeprefix("gpu-")
if actual != uuid.lower().removeprefix("gpu-"):
    raise SystemExit(f"CUDA reported GPU UUID {actual or 'unavailable'}, expected {uuid}")
if props.total_memory < float(min_mb) * 2**20 or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA device does not meet the Lab1 VRAM and BF16 requirements")
"""


def _cuda_env(worker: Worker) -> dict[str, str]:
    # vLLM's NVML lookup parses the mask as an integer. The CUDA probe checks that this
    # same numeric mask actually selects the expected nvidia-smi UUID before launch.
    return {
        **os.environ,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(worker.index),
    }


def _verify_gpus(workers: list[Worker], profile: str) -> None:
    hw = load_hardware(profile)
    for worker in workers:
        report = check_server_exclusivity(
            gpu_indices={worker.index}, shared_host=True, max_idle_mem_mb=1024, require_gpu_monitor=True
        )
        if not report.exclusive:
            raise RuntimeError(
                f"GPU {worker.index} ({worker.uuid}) is unavailable: {'; '.join(report.reasons)}"
            )
    for worker in workers:
        try:
            result = subprocess.run(
                [sys.executable, "-c", _CUDA_PROBE, worker.uuid, str(hw.min_vram_gb * 1024)],
                env=_cuda_env(worker),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"GPU {worker.index} ({worker.uuid}) CUDA preflight timed out.") from exc
        if result.returncode:
            raise RuntimeError(
                f"GPU {worker.index} ({worker.uuid}) failed CUDA preflight: {result.stderr.strip()}"
            )


def _signal_group(process: subprocess.Popen, sig: int) -> None:
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, sig)


def _phase_exited(process: subprocess.Popen) -> bool:
    # Keep the leader's PID reserved until after we signal the group. Popen.poll() reaps it.
    return (
        process.returncode is not None
        or os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    )


def _run_workers(args, workers, leases, digest: str) -> bool:
    running = {}
    succeeded = True
    try:
        for worker, lease in zip(workers, leases, strict=True):
            out = args.out / "workers" / worker.model
            env = {
                **_cuda_env(worker),
                "MINORSAFE_EXPECTED_DATA_DIGEST": digest,
                "MINORSAFE_GPU_RESERVATION_PID": str(os.getpid()),
                "MINORSAFE_PHASE_LOG_DIR": str(out / "logs"),
                "MINORSAFE_RESULTS_DIR": str(out),
                # One artifact store for both workers: the encoder guard is trained once, not per backbone (X2).
                "MINORSAFE_ARTIFACT_STORE": str(args.out / "artifacts"),
                # The supervisor completed preflight while holding both reservations.
                "SKIP_PREFLIGHT": "1",
            }
            overrides = [arg for value in (worker.arm_override, *args.override) for arg in ("-o", value)]
            process = subprocess.Popen(
                ["bash", "scripts/run_phase.sh", args.phase, args.profile, *overrides],
                env=env,
                start_new_session=True,
            )
            running[worker.index] = worker, process, lease

        while running:
            for index, (worker, process, lease) in list(running.items()):
                if not _phase_exited(process):
                    continue
                # The phase has exited. Any remaining processes are stragglers in its private group.
                _signal_group(process, signal.SIGKILL)
                status = process.wait()
                lease.close()
                del running[index]
                if status:
                    succeeded = False
                    print(
                        f"[run_comparison] WARNING: Worker {worker.model} failed with exit {status}.",
                        file=sys.stderr,
                    )
                print(f"[run_comparison] GPU {index} reservation released for {worker.model}.", flush=True)
            if running:
                time.sleep(0.1)
    finally:
        for _, process, _ in running.values():
            _signal_group(process, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and any(
            not _phase_exited(process) for _, process, _ in running.values()
        ):
            time.sleep(0.1)
        for _, process, lease in running.values():
            _signal_group(process, signal.SIGKILL)
            process.wait()
            lease.close()
    return succeeded


def _check_not_published(args: argparse.Namespace, workers: list[Worker]) -> bool:
    """A root may grow pair by pair (six backbones on two GPUs), but a backbone is published only once.

    Returns True when ``--skip-published`` is set and both backbones of the pair are already published, so a
    multi-pair launch that is re-run resumes at its first unpublished pair."""
    experiment = "main_grid" if args.phase == "main" else args.phase  # as _verify_inputs resolves it
    published_dir = args.out / "runs" / experiment
    if not published_dir.exists():
        return False
    admitted, _ = load_shards(published_dir)
    done = {str((sh.manifest or {}).get("identity", {}).get("generator")) for sh in admitted}
    models = {w.model for w in workers}
    if getattr(args, "skip_published", False) and models <= done:
        return True
    clash = sorted(done & models)
    if clash:
        raise RuntimeError(f"{clash} already published under {published_dir}. Pick a new COMPARISON_TAG.")
    return False


def launch(args: argparse.Namespace) -> None:
    workers = [Worker(model, int(index), uuid, arms) for model, index, uuid, arms in args.worker]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".dual-launch.lock").open("a") as launch_lock:
        try:
            fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another comparison is launching in {args.out}.") from exc
        if _check_not_published(args, workers):
            print(f"[run_comparison] {[w.model for w in workers]} already published; skipped.")
            return
        (args.out / "workers").mkdir(exist_ok=True)
        with reserve_gpu_runs([{w.index} for w in workers], phase=f"comparison:{args.stage}") as leases:
            _verify_gpus(workers, args.profile)
            digest = _verify_inputs(args, workers)
            succeeded = _run_workers(args, workers, leases, digest)
        if not succeeded:
            raise RuntimeError(
                "Both workers must succeed before publishing. Re-run the same command to resume."
            )
        destination = publish(args.out, args.stage, [worker.model for worker in workers])
        print(f"[run_comparison] Published validated shards to {destination}")


def _interrupt(signum, _frame):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("stage")
    parser.add_argument("phase")
    parser.add_argument("profile")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--worker", action="append", nargs=4, required=True)
    parser.add_argument(
        "--skip-published",
        action="store_true",
        help="return without running when both backbones are already published (multi-pair resume)",
    )
    args = parser.parse_args()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _interrupt)
    try:
        launch(args)
    except (OSError, RuntimeError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"[run_comparison] WARNING: {exc}\n")


if __name__ == "__main__":
    main()
