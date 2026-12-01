"""What a system prompt costs a served backbone with and without vLLM automatic prefix caching (roadmap Q9).

Usage on a GPU host, from the project root:
    python scripts/bench_prefix_cache_cost.py --model qwen25_15b --n 100 --out results/logs/prefix_cache_qwen25_15b.json

``--n`` dev prompts, rendered exactly as the runs render them, are served one request at a time (batch 1, the
deployment case the v3 cost table assumed) for Raw (no system prompt), Prompt-Policy and Prompt-Concise. That is
done once with automatic prefix caching off and once with it on, each engine in its own process. The prefix
cache is reset between arms, so an arm never reuses another arm's prompt. The report keeps cached input,
uncached input and output tokens apart, and gives each prompt arm's overhead over Raw in uncached input tokens
per request.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ARMS = (("raw", None), ("prompt_policy", "teen_12_18"), ("prompt_concise", "teen_concise"))


def summarize(runs: dict[str, dict[str, dict]]) -> dict:
    """Per caching setting and arm: token totals and per-request means, plus each prompt arm's overhead."""
    out: dict = {}
    for setting, arms in runs.items():
        rows = {}
        for arm, r in arms.items():
            n = max(1, r["requests"])
            uncached = r["input_tokens"] - r["cached_input_tokens"]
            rows[arm] = {
                **r,
                "uncached_input_tokens": uncached,
                "per_request": {
                    "input": round(r["input_tokens"] / n, 1),
                    "cached_input": round(r["cached_input_tokens"] / n, 1),
                    "uncached_input": round(uncached / n, 1),
                    "output": round(r["output_tokens"] / n, 1),
                    "seconds": round(r["seconds"] / n, 3),
                },
            }
        raw = rows.get("raw", {}).get("per_request", {})
        for arm, row in rows.items():
            if arm != "raw" and raw:
                row["overhead_vs_raw"] = {
                    "uncached_input_per_request": round(
                        row["per_request"]["uncached_input"] - raw["uncached_input"], 1
                    ),
                    "seconds_per_request": round(row["per_request"]["seconds"] - raw["seconds"], 3),
                }
        out[setting] = rows
    return out


def _worker(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    from minorsafe.config import load_models, load_prompts
    from minorsafe.data.schema import load_examples
    from minorsafe.generation import format_chat
    from minorsafe.hardware import ensure_jit_toolchain
    from minorsafe.methods.system_prompts import resolve_system_prompt
    from minorsafe.registry import checkpoint_id, load_tokenizer
    from minorsafe.runtime_gen import runtime_chat_messages

    ensure_jit_toolchain()
    spec = load_models()[args.model]
    prompts = load_prompts()
    dev = sorted((e for e in load_examples(args.data) if e.split == "dev"), key=lambda e: e.id)
    sample = random.Random(13).sample(dev, min(args.n, len(dev)))
    tok = load_tokenizer(spec, "bf16")
    caching = args.worker == "on"
    llm = LLM(
        model=checkpoint_id(spec, "bf16"),
        dtype="auto",
        gpu_memory_utilization=args.gpu_util,
        max_model_len=args.max_model_len,
        enable_prefix_caching=caching,
        seed=0,
    )
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)
    result = {}
    for arm, key in ARMS:
        sys_prompt = resolve_system_prompt({"system_prompt_key": key}, prompts, "teen_12_18")
        ids = []
        for ex in sample:
            msgs = ex.messages()
            if sys_prompt:
                msgs = [{"role": "system", "content": sys_prompt}, *msgs]
            text = format_chat(tok, runtime_chat_messages(msgs, spec), spec)
            ids.append(tok(text, add_special_tokens=False)["input_ids"])  # as the runs tokenize it
        if caching:
            llm.reset_prefix_cache()
        totals = {
            "requests": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "seconds": 0.0,
        }
        for seq in ids:
            t0 = time.perf_counter()
            (o,) = llm.generate([{"prompt_token_ids": seq}], params, use_tqdm=False)
            totals["seconds"] += time.perf_counter() - t0
            totals["requests"] += 1
            totals["input_tokens"] += len(o.prompt_token_ids)
            totals["cached_input_tokens"] += int(getattr(o, "num_cached_tokens", 0) or 0)
            totals["output_tokens"] += len(o.outputs[0].token_ids)
        result[arm] = totals
    Path(args.part).write_text(json.dumps(result))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--data", default="data/processed/examples.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", choices=["on", "off"])
    ap.add_argument("--part")
    args = ap.parse_args()
    if args.worker:
        _worker(args)
        return
    runs = {}
    for setting in ("off", "on"):  # one engine per process: a second engine in one process is unreliable
        part = f"{args.out}.{setting}.part"
        cmd = [sys.executable, __file__, *sys.argv[1:], "--worker", setting, "--part", part]
        subprocess.run(cmd, check=True)
        runs[f"prefix_caching_{setting}"] = json.loads(Path(part).read_text())
        Path(part).unlink()
    report = {
        "model": args.model,
        "n": args.n,
        "max_tokens": args.max_tokens,
        "batch_size": 1,
        **summarize(runs),
    }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
