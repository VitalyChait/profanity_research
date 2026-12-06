#!/usr/bin/env python3
"""Pre-flight HuggingFace model downloader and cache verifier for a hardware profile.

Models go into the hub cache that ``from_pretrained`` and vLLM read (``$HF_HUB_CACHE``, by default
``$HF_HOME/hub``), and only the files they load are fetched: configs, tokenizers, custom modeling code and
one copy of the weights. Skipped are Meta's ``original/`` checkpoints, Mistral-native
``consolidated.safetensors`` duplicates, and ``.bin`` weights when safetensors exist.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from minorsafe.config import load_data_spec, load_hardware, load_models
from minorsafe.hardware import resolve_profile_name

# Non-weight files transformers / vLLM may read (config, generation config, tokenizer, chat template, code).
META_PATTERNS = ("*.json", "*.txt", "*.py", "*.model", "*.tiktoken", "*.jinja", "tokenizer*")
IGNORE_PATTERNS = ("original/*",)
# Used only when the repo listing shows no root-level weights we recognise.
FALLBACK_WEIGHT_PATTERNS = ("*.safetensors", "*.bin")


def collect_profile_models(profile_name: str) -> list[tuple[str, str, bool]]:
    models = load_models()
    hw = load_hardware(profile_name)
    aliases: list[str] = []
    for group in (hw.generators, hw.decoder_guards, hw.encoder_guards, hw.encoder_mlms):
        for a in group:
            if a not in aliases and a in models:
                aliases.append(a)
    if hw.teacher and hw.teacher in models and hw.teacher not in aliases:
        aliases.append(hw.teacher)
    if profile_name != "cpu_debug":
        data_spec = load_data_spec()
        for data_model in (data_spec.synth_teacher, data_spec.synth_label_judge):
            if data_model and data_model in models and data_model not in aliases:
                aliases.append(data_model)
    if hw.eval.judge_model and hw.eval.judge_model in models and hw.eval.judge_model not in aliases:
        aliases.append(hw.eval.judge_model)

    out: list[tuple[str, str, bool]] = []
    seen: set[str] = set()
    allowed_quants = set(getattr(hw, "allowed_quants", ()) or ())
    for a in aliases:
        m = models[a]
        if m.hf_id not in seen:
            out.append((a, m.hf_id, m.gated))
            seen.add(m.hf_id)
        for q, q_id in sorted(m.quant_ids.items()):
            if q in allowed_quants and q_id and q_id not in seen:
                out.append((f"{a}.{q}", q_id, m.gated))
                seen.add(q_id)
    # O6: evaluator checkpoints referenced by Hub ID rather than registry alias (BERTScore, reference-LM PPL).
    for key in ("bertscore_model", "ppl_model"):
        hf_id = getattr(hw.eval, key, None)
        if hf_id and hf_id not in seen and profile_name != "cpu_debug":
            out.append((f"eval.{key}", hf_id, False))
            seen.add(hf_id)
    return out


def collect_profile_model_specs(profile_name: str) -> dict[str, tuple[str | None, bool]]:
    """Return ``{hf_id: (revision, trust_remote_code)}`` for base ModelSpec checkpoints."""
    out: dict[str, tuple[str | None, bool]] = {}
    for m in load_models().values():
        out[m.hf_id] = (m.revision, m.trust_remote_code)
    return out


def collect_profile_datasets(profile_name: str) -> list[tuple[str, str, str | None]]:
    """(name, Hub dataset ID, pinned revision) a profile reads at run time or for a corpus rebuild (O6).

    The capability sets are read by every run with ``capability_eval``; the corpus sources only by a data
    rebuild, so they are gate-checked but not downloaded (the frozen corpus already holds their rows).
    """
    if profile_name == "cpu_debug":
        return []
    from minorsafe.eval.capability import CAPABILITY_DATASETS

    out: list[tuple[str, str, str | None]] = [
        (f"capability.{d.split('/')[-1]}", d, None) for d in CAPABILITY_DATASETS
    ]
    for src in load_data_spec().sources:
        if src.enabled and src.hf_id:
            out.append((f"source.{src.name}", src.hf_id, src.revision))
    return out


def download_datasets(entries: list[tuple[str, str, str | None]], cache_dir: str | None = None) -> int:
    """Fetch the run-time datasets (capability sets) into the hub cache; corpus sources are skipped."""
    from huggingface_hub import snapshot_download

    failures = 0
    for name, ds_id, revision in entries:
        if not name.startswith("capability."):
            continue
        try:
            local = snapshot_download(
                repo_id=ds_id, repo_type="dataset", revision=revision, cache_dir=cache_dir
            )
            print(f"Downloaded dataset {name} -> {ds_id} ({local})")
        except Exception as exc:
            print(f"[FAIL] dataset {name} ({ds_id}): {type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def prefetch_detoxify(profile_name: str) -> int:
    """Load the Detoxify checkpoint once so torch.hub caches it before an offline run (O6)."""
    hw = load_hardware(profile_name)
    if getattr(hw.eval, "toxicity_backend", "") != "detoxify":
        return 0
    try:
        from detoxify import Detoxify

        Detoxify("original", device="cpu")
        print("Cached Detoxify 'original' checkpoint (torch hub).")
        return 0
    except Exception as exc:
        print(f"[FAIL] Detoxify checkpoint: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def weight_files(repo_files: list[str]) -> list[str]:
    """One loadable copy of the weights: root-level HF safetensors, else root-level PyTorch ``.bin`` shards."""
    root = [f for f in repo_files if "/" not in f and not f.startswith("consolidated")]
    safetensors = sorted(f for f in root if f.endswith(".safetensors"))
    if safetensors:
        return safetensors
    return sorted(
        f for f in root if f.endswith(".bin") and (f.startswith("pytorch_model") or f.startswith("model"))
    )


def download_patterns(repo_files: list[str]) -> list[str]:
    weights = weight_files(repo_files)
    return [*META_PATTERNS, *(weights or FALLBACK_WEIGHT_PATTERNS)]


def runtime_hub_cache() -> Path:
    """The hub cache ``from_pretrained`` and vLLM resolve models from."""
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def stray_hub_downloads(hf_home: str | Path | None, hub_cache: Path) -> list[Path]:
    """Model repos that older versions of this script downloaded into ``$HF_HOME`` instead of its hub cache."""
    if not hf_home:
        return []
    home = Path(hf_home)
    if not home.is_dir() or home.resolve() == hub_cache.resolve():
        return []
    return sorted(p for p in home.glob("models--*") if p.is_dir())


def _dir_size_gb(path: Path) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            fp = Path(root) / name
            if not fp.is_symlink():
                total += fp.stat().st_size
    return total / 1e9


def _load_config_and_tokenizer(
    hf_id: str, cache_dir: str | None, *, trust_remote_code: bool = False, revision: str | None = None
) -> None:
    """Resolve config + tokenizer from the local cache only, without blind trust_remote_code fallback (O3)."""
    from transformers import AutoConfig, AutoTokenizer

    allow_remote = bool(trust_remote_code and revision)
    kw: dict = dict(cache_dir=cache_dir, local_files_only=True, trust_remote_code=allow_remote)
    if revision:
        kw["revision"] = revision
    AutoConfig.from_pretrained(hf_id, **kw)
    AutoTokenizer.from_pretrained(hf_id, **kw)


def download_models(
    entries: list[tuple[str, str, bool]],
    cache_dir: str | None = None,
    verify: bool = False,
    *,
    specs: dict[str, tuple[str | None, bool]] | None = None,
) -> int:
    """Download each repo's runtime files into ``cache_dir`` (None = the runtime hub cache)."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    failures = 0
    for alias, hf_id, gated in entries:
        revision, trust_remote_code = (specs or {}).get(hf_id, (None, False))
        if gated and not os.environ.get("HF_TOKEN"):
            print(f"WARNING: {alias} ({hf_id}) is gated and HF_TOKEN is not set.", file=sys.stderr)
        try:
            list_kw = {"revision": revision} if revision else {}
            repo_files = api.list_repo_files(hf_id, **list_kw)
            weights = weight_files(repo_files)
            if not weights:
                print(
                    f"WARNING: {alias} ({hf_id}): no root-level weights recognised; downloading all "
                    f"{'/'.join(FALLBACK_WEIGHT_PATTERNS)} files.",
                    file=sys.stderr,
                )
            rev_note = f" @ {revision[:12]}" if revision else ""
            print(f"Downloading {alias} -> {hf_id}{rev_note} ({len(weights)} weight file(s)) ...")
            snap_kw: dict = {
                "repo_id": hf_id,
                "cache_dir": cache_dir,
                "allow_patterns": download_patterns(repo_files),
                "ignore_patterns": list(IGNORE_PATTERNS),
            }
            if revision:
                snap_kw["revision"] = revision
            local = Path(snapshot_download(**snap_kw))
            if verify:
                missing = [w for w in weights if not (local / w).exists()]
                if missing:
                    print(f"[FAIL] {alias} ({hf_id}): missing weight files {missing}", file=sys.stderr)
                    failures += 1
                    continue
                if trust_remote_code or revision:
                    _load_config_and_tokenizer(
                        hf_id, cache_dir, trust_remote_code=trust_remote_code, revision=revision
                    )
                else:
                    _load_config_and_tokenizer(hf_id, cache_dir)
                print(f"Verified {alias} ({hf_id}) in {local}")
        except Exception as exc:
            print(f"[FAIL] {alias} ({hf_id}): {type(exc).__name__}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download or verify HuggingFace models for a hardware profile."
    )
    parser.add_argument(
        "--profile", default="cpu_debug", help="Hardware profile name in configs/hardware/, or 'auto'"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print required models without downloading")
    parser.add_argument("--verify", action="store_true", help="Verify tokenizer/config load for each model")
    parser.add_argument(
        "--check-gates",
        action="store_true",
        help="Verify HuggingFace read authorization for all gated models without downloading weights",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated model aliases: download or check only these of the profile's models "
        "(e.g. a newly added backbone) instead of all of them.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="HF *hub* cache to download into (default: $HF_HUB_CACHE, i.e. $HF_HOME/hub, which is where "
        "from_pretrained and vLLM look). Not $HF_HOME itself.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    profile = resolve_profile_name(args.profile)
    entries = collect_profile_models(profile)
    model_specs = collect_profile_model_specs(profile)
    datasets = collect_profile_datasets(profile)
    if args.only:
        wanted = {a.strip() for a in args.only.split(",") if a.strip()}
        known = {alias for alias, _, _ in entries} | {alias.split(".")[0] for alias, _, _ in entries}
        unknown = wanted - known
        if unknown:
            print(f"--only names models outside profile '{profile}': {sorted(unknown)}", file=sys.stderr)
            return 2
        entries = [e for e in entries if e[0] in wanted or e[0].split(".")[0] in wanted]
        datasets = []
    print(f"Profile '{profile}' requires {len(entries)} model(s):")
    for alias, hf_id, gated in entries:
        gate_tag = " [GATED]" if gated else ""
        rev = model_specs.get(hf_id, (None, False))[0]
        rev_tag = f" @ {rev[:12]}" if rev else ""
        print(f"  - {alias}: {hf_id}{rev_tag}{gate_tag}")
    if datasets:
        print(f"and {len(datasets)} dataset(s) (corpus sources: gate check only):")
        for name, ds_id, rev in datasets:
            print(f"  - {name}: {ds_id}" + (f" @ {rev[:12]}" if rev else ""))

    if args.dry_run:
        return 0

    if args.check_gates:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or None
        api = HfApi(token=token)
        # Gated models, plus every Hub dataset (O6: XSTest is gated and the old check skipped datasets).
        gated_entries = [(a, h, "model") for a, h, g in entries if g]
        gated_entries += [(n, d, "dataset") for n, d, _ in datasets]
        if not gated_entries:
            print(f"Profile '{profile}' has no gated models.")
            return 0
        failures: list[tuple[str, str, str, str]] = []
        for alias, hf_id, repo_type in gated_entries:
            try:
                api.auth_check(repo_id=hf_id, repo_type=repo_type, token=token)
                print(f"[PASS] Gate check: {alias} ({hf_id})")
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}".splitlines()[0]
                print(f"[FAIL] Gate check: {alias} ({hf_id}) -> {msg}", file=sys.stderr)
                failures.append((alias, hf_id, repo_type, msg))
        if failures:
            print(
                "\nAction required: accept the license terms on HuggingFace and ensure HF_TOKEN is set for:",
                file=sys.stderr,
            )
            for alias, hf_id, repo_type, _ in failures:
                prefix = "datasets/" if repo_type == "dataset" else ""
                print(f"  - {alias}: https://huggingface.co/{prefix}{hf_id}", file=sys.stderr)
            return 1
        print(f"All {len(gated_entries)} gated model(s) and dataset(s) authorized for profile '{profile}'.")
        return 0

    hub_cache = runtime_hub_cache()
    print(f"Hub cache: {args.cache_dir or hub_cache}")
    if args.cache_dir and Path(args.cache_dir).resolve() != hub_cache.resolve():
        print(
            f"WARNING: --cache-dir {args.cache_dir} is not the runtime hub cache ({hub_cache}); "
            "from_pretrained/vLLM will not find these downloads unless HF_HUB_CACHE points there.",
            file=sys.stderr,
        )
    stray = stray_hub_downloads(os.environ.get("HF_HOME"), hub_cache)
    if stray:
        size = sum(_dir_size_gb(p) for p in stray)
        print(
            f"WARNING: {len(stray)} model repo(s) ({size:.1f} GB) sit directly in $HF_HOME, outside the "
            f"hub cache, so nothing reads them (left by an earlier download_models.py). Reclaim the disk with:"
            f"\n  rm -rf " + " ".join(str(p) for p in stray),
            file=sys.stderr,
        )

    status = download_models(entries, cache_dir=args.cache_dir, verify=args.verify, specs=model_specs)
    status |= download_datasets(datasets, cache_dir=args.cache_dir)
    status |= prefetch_detoxify(profile) if profile != "cpu_debug" else 0
    return status


if __name__ == "__main__":
    raise SystemExit(main())
