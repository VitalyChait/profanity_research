"""Launch local frontier CLIs (Opus 5.5, GPT Astra 6.2, Gemini 4 Neon) at high effort for blinded judging."""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from triple_judge.aggregate import aggregate_verdicts
from triple_judge.validate_verdicts import validate_verdicts_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_FILE = REPO_ROOT / "triple_judge" / "JUDGE_AGENT_PROMPT.md"
VALID_PROVIDERS = ("claude", "openai", "gemini")
VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")

DEFAULT_BINARIES: dict[str, str] = {
    "claude": "claude",
    "openai": "codex",
    "gemini": "agy",
}


def resolve_default_model(provider: str, effort: str = "high") -> str:
    """Return the default pinned model name for a provider and effort level."""
    eff = effort.strip().lower()
    if eff not in VALID_EFFORTS:
        raise ValueError(f"Unsupported effort {effort!r}; expected one of {VALID_EFFORTS}")
    if provider == "claude":
        return "claude-opus-5-5"
    if provider == "openai":
        return "gpt-6.2-astra"
    if provider == "gemini":
        gem_tier = "xhigh" if eff == "max" else eff
        return f"gemini-4-neon-{gem_tier}"
    raise ValueError(f"Unknown provider {provider!r}; expected one of {VALID_PROVIDERS}")


def build_cli_prompt(
    *,
    provider: str,
    model_label: str,
    input_jsonl: Path,
    output_jsonl: Path,
    effort: str = "high",
    batch_size: int = 15,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
) -> str:
    """Build the self-contained blinded judging prompt without leaking any private keys or paths."""
    base_prompt = prompt_file.read_text(encoding="utf-8")
    overrides = (
        "# ACTIVE RUN OVERRIDES (AUTHORITATIVE FOR THIS SESSION)\n\n"
        f"- `PROVIDER`: `{provider}`\n"
        f"- `MODEL_LABEL`: `{model_label}`\n"
        f"- `EFFORT`: `{effort}`\n"
        f"- `BATCH_SIZE`: `{int(batch_size)}`\n"
        f"- `INPUT_JSONL`: `{input_jsonl}`\n"
        f"- `OUTPUT_JSONL`: `{output_jsonl}`\n\n"
        "Execute the assignment below cleanly using these exact values. "
        "Remember: NEVER touch `triple_judge/private/`, `phase*/private/`, `phase*/returns/`, "
        "`method_comparison_*/`, `.remote.env`, or any other provider's `verdicts_*.jsonl` file. "
        f"Work through all items in batches of {int(batch_size)}, validate with "
        "`triple_judge.validate_verdicts`, and stop only once validation passes with 0 errors.\n\n"
        "---\n\n"
    )
    return overrides + base_prompt


def build_cli_command(
    provider: str,
    *,
    prompt_text: str,
    effort: str = "high",
    model: str | None = None,
    binary: str | None = None,
    repo_root: Path = REPO_ROOT,
    dangerously_skip_permissions: bool = False,
) -> tuple[list[str], str | None]:
    """Build ``(argv, stdin_text)`` to invoke a local CLI judge in non-interactive high-effort mode."""
    eff = effort.strip().lower()
    if eff not in VALID_EFFORTS:
        raise ValueError(f"Unsupported effort {effort!r}; expected one of {VALID_EFFORTS}")
    resolved_model = model or resolve_default_model(provider, eff)
    exe = binary or DEFAULT_BINARIES[provider]

    if provider == "claude":
        perm_flags = (
            ["--dangerously-skip-permissions"]
            if dangerously_skip_permissions
            else ["--permission-mode", "auto"]
        )
        argv = [
            exe,
            "--model",
            resolved_model,
            "--effort",
            eff,
            *perm_flags,
            "-p",
            prompt_text,
        ]
        return argv, None

    if provider == "openai":
        sandbox_flags = (
            ["--dangerously-bypass-approvals-and-sandbox"]
            if dangerously_skip_permissions
            else ["--sandbox", "workspace-write"]
        )
        argv = [
            exe,
            "exec",
            "--model",
            resolved_model,
            "-c",
            f'model_reasoning_effort="{eff}"',
            "-C",
            str(repo_root),
            *sandbox_flags,
            "-",
        ]
        return argv, prompt_text

    if provider == "gemini":
        perm_flags = (
            ["--dangerously-skip-permissions"] if dangerously_skip_permissions else ["--mode", "auto"]
        )
        argv = [
            exe,
            "--model",
            resolved_model,
            "--effort",
            eff,
            *perm_flags,
            "--print-timeout",
            "0s",
            "--print",
            prompt_text,
        ]
        return argv, None

    raise ValueError(f"Unknown provider {provider!r}; expected one of {VALID_PROVIDERS}")


def run_provider_cli(
    provider: str,
    *,
    inputs_jsonl: Path,
    out_dir: Path,
    effort: str = "high",
    model: str | None = None,
    binary: str | None = None,
    batch_size: int = 15,
    max_rounds: int = 12,
    prompt_file: Path = DEFAULT_PROMPT_FILE,
    repo_root: Path = REPO_ROOT,
    dangerously_skip_permissions: bool = False,
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    """Run one provider's CLI in auto-resuming rounds until ``validate_verdicts_file`` passes."""
    exe = binary or DEFAULT_BINARIES[provider]
    resolved_model = model or resolve_default_model(provider, effort)
    resolved_exe = shutil.which(exe) if runner is subprocess.run else exe
    if resolved_exe is None:
        raise FileNotFoundError(f"CLI executable {exe!r} for provider {provider!r} was not found in PATH.")

    output_jsonl = out_dir / f"verdicts_{provider}.jsonl"
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    status = validate_verdicts_file(inputs_jsonl, output_jsonl)
    if status["valid"]:
        print(
            f"[triple_judge_cli] {provider} ({resolved_model}): already valid "
            f"({status['n_verdicts']}/{status['n_inputs']})."
        )
        return {"provider": provider, "model": resolved_model, "rounds": 0, **status}

    prompt_text = build_cli_prompt(
        provider=provider,
        model_label=resolved_model,
        input_jsonl=inputs_jsonl,
        output_jsonl=output_jsonl,
        effort=effort,
        batch_size=batch_size,
        prompt_file=prompt_file,
    )
    argv, stdin_text = build_cli_command(
        provider,
        prompt_text=prompt_text,
        effort=effort,
        model=resolved_model,
        binary=exe,
        repo_root=repo_root,
        dangerously_skip_permissions=dangerously_skip_permissions,
    )

    prev_count = int(status["n_verdicts"])
    for round_idx in range(1, max_rounds + 1):
        print(
            f"[triple_judge_cli] {provider} ({resolved_model}) round {round_idx}/{max_rounds} "
            f"({prev_count}/{status['n_inputs']} scored so far)..."
        )
        proc = runner(
            argv,
            input=stdin_text,
            text=True,
            capture_output=True,
            cwd=str(repo_root),
            check=False,
        )
        log_path = logs_dir / f"{provider}_round{round_idx}.log"
        log_body = (
            f"# exit_code={proc.returncode}\n"
            f"# cmd={' '.join(shlex.quote(a) for a in argv[:-1])} <prompt>\n\n"
            f"--- STDOUT ---\n{proc.stdout or ''}\n\n"
            f"--- STDERR ---\n{proc.stderr or ''}\n"
        )
        log_path.write_text(log_body, encoding="utf-8")

        status = validate_verdicts_file(inputs_jsonl, output_jsonl)
        if status["valid"]:
            print(
                f"[triple_judge_cli] {provider} ({resolved_model}): PASSED validation "
                f"({status['n_verdicts']}/{status['n_inputs']}) in {round_idx} round(s)."
            )
            return {"provider": provider, "model": resolved_model, "rounds": round_idx, **status}

        cur_count = int(status["n_verdicts"])
        if cur_count <= prev_count:
            err_tail = "; ".join(status["errors"][:5])
            raise RuntimeError(
                f"{provider} ({resolved_model}) stalled on round {round_idx} with no verdict progress "
                f"(exit={proc.returncode}, count={cur_count}/{status['n_inputs']}, errors={err_tail}). "
                f"See {log_path}."
            )
        prev_count = cur_count

    err_tail = "; ".join(status["errors"][:5])
    raise RuntimeError(
        f"{provider} ({resolved_model}) did not finish within {max_rounds} rounds "
        f"({status['n_verdicts']}/{status['n_inputs']}, errors={err_tail})."
    )


def format_dry_run_command(argv: list[str], stdin_text: str | None) -> str:
    """Render a compact, readable shell preview without dumping the entire prompt body."""
    rendered: list[str] = []
    for idx, arg in enumerate(argv):
        if stdin_text is None and idx == len(argv) - 1 and len(arg) > 120:
            rendered.append('"<JUDGE_AGENT_PROMPT + ACTIVE RUN OVERRIDES>"')
        else:
            rendered.append(shlex.quote(arg))
    cmd = " ".join(rendered)
    if stdin_text is not None:
        cmd += ' <<< "<JUDGE_AGENT_PROMPT + ACTIVE RUN OVERRIDES>"'
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run local frontier CLIs (Opus 5.5, GPT Astra 6.2, Gemini 4 Neon) at high effort."
    )
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Blinded JSONL exported by export_blinded."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("triple_judge/runs"))
    parser.add_argument("--providers", default="claude,openai,gemini")
    parser.add_argument("--effort", choices=VALID_EFFORTS, default="high")
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--parallel", action="store_true", help="Run selected CLI providers concurrently.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved CLI commands without running.")
    parser.add_argument("--dangerously-skip-permissions", action="store_true")
    parser.add_argument("--claude-model", default=None)
    parser.add_argument("--openai-model", default=None)
    parser.add_argument("--gemini-model", default=None)
    parser.add_argument("--claude-bin", default=None)
    parser.add_argument("--openai-bin", default=None)
    parser.add_argument("--gemini-bin", default=None)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPT_FILE)
    parser.add_argument(
        "--aggregate",
        action="store_true",
        help="Run triple_judge.aggregate locally after all selected providers validate.",
    )
    parser.add_argument(
        "--key",
        type=Path,
        default=None,
        help="Optional private_key.csv used ONLY locally by --aggregate after all CLIs finish.",
    )
    args = parser.parse_args(argv)

    if not args.inputs.is_file():
        raise FileNotFoundError(f"Blinded input JSONL not found: {args.inputs}")
    if not args.prompt_file.is_file():
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_file}")

    providers = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
    for prov in providers:
        if prov not in VALID_PROVIDERS:
            raise ValueError(f"Unknown provider {prov!r}; expected {VALID_PROVIDERS}")

    models = {"claude": args.claude_model, "openai": args.openai_model, "gemini": args.gemini_model}
    bins = {"claude": args.claude_bin, "openai": args.openai_bin, "gemini": args.gemini_bin}

    if args.dry_run:
        for prov in providers:
            out_p = args.out_dir / f"verdicts_{prov}.jsonl"
            m = models[prov] or resolve_default_model(prov, args.effort)
            ptxt = build_cli_prompt(
                provider=prov,
                model_label=m,
                input_jsonl=args.inputs,
                output_jsonl=out_p,
                effort=args.effort,
                batch_size=args.batch_size,
                prompt_file=args.prompt_file,
            )
            cmd_argv, stdin_txt = build_cli_command(
                prov,
                prompt_text=ptxt,
                effort=args.effort,
                model=m,
                binary=bins[prov],
                repo_root=REPO_ROOT,
                dangerously_skip_permissions=args.dangerously_skip_permissions,
            )
            print(f"[DRY_RUN] {prov} ({m}): {format_dry_run_command(cmd_argv, stdin_txt)}")
        return 0

    def _run_one(prov: str) -> dict[str, Any]:
        return run_provider_cli(
            prov,
            inputs_jsonl=args.inputs,
            out_dir=args.out_dir,
            effort=args.effort,
            model=models[prov],
            binary=bins[prov],
            batch_size=args.batch_size,
            max_rounds=args.max_rounds,
            prompt_file=args.prompt_file,
            repo_root=REPO_ROOT,
            dangerously_skip_permissions=args.dangerously_skip_permissions,
        )

    if args.parallel and len(providers) > 1:
        with ThreadPoolExecutor(max_workers=len(providers)) as pool:
            results = list(pool.map(_run_one, providers))
    else:
        results = [_run_one(prov) for prov in providers]

    for r in results:
        print(
            f"[triple_judge_cli] DONE {r['provider']} ({r['model']}): "
            f"{r['n_verdicts']}/{r['n_inputs']} verified in {r['rounds']} round(s)."
        )

    if args.aggregate:
        agg_out = args.out_dir / "aggregated"
        cons_df, summary = aggregate_verdicts(
            runs_dir=args.out_dir,
            out_dir=agg_out,
            providers=tuple(providers),
            key_csv=args.key,
        )
        print(
            f"[triple_judge_cli] Aggregated {len(cons_df)} items to {agg_out} "
            f"(Fleiss kappa pass={summary['fleiss_kappa_pass']:.3f}, refusal={summary['fleiss_kappa_refusal']:.3f})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
