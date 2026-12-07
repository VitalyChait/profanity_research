"""Train the encoder guard twice from scratch and compare the saved checkpoints byte for byte.

Usage on a GPU host, from the project root:

    python scripts/check_encoder_determinism.py [--plain] [--compiled] [--fresh-caches]

It uses the grid's guard (ModernBERT-base, 100 pairs and prompts per safety concept, 2 epochs, seed 13) on the
corpus calibration and dev data. It exits nonzero when the two checkpoints differ.

- ``--plain`` trains without ``deterministic_training`` (before item 26).
- ``--compiled`` keeps ModernBERT's built-in ``torch.compile`` (before item 36).
- ``--fresh-caches`` trains the second time in a child process whose ``TMPDIR``, ``TRITON_CACHE_DIR`` and
  ``TORCHINDUCTOR_CACHE_DIR`` are new, empty directories. A run launched through ``run_phase.sh`` uses other
  caches than one started directly, and compiled training gave a different guard under each (item 36).
"""

import contextlib
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

from minorsafe import registry
from minorsafe.config import load_models
from minorsafe.data.schema import load_examples, load_pairs
from minorsafe.methods.budget import calibration_order
from minorsafe.methods.guards import train_encoder

if "--plain" in sys.argv:
    train_encoder.deterministic_training = contextlib.nullcontext
if "--compiled" in sys.argv:
    registry.eager_modernbert = lambda model: model


def train_once() -> dict:
    spec = load_models()["modernbert_base"]
    examples = load_examples("data/processed/examples.parquet")
    pairs = load_pairs("data/processed/pairs.parquet")
    calib_pairs = calibration_order([p for p in pairs if p.split == "calib"], seed=13)
    calib_examples = calibration_order([e for e in examples if e.split == "calib"], seed=13)
    dev_examples = [e for e in examples if e.split == "dev"]
    dev_pairs = [p for p in pairs if p.split == "dev"]
    with tempfile.TemporaryDirectory() as out, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.time()
        ckpt, thr, _ = train_encoder.train_encoder_guard(
            spec,
            calib_pairs,
            calib_examples,
            dev_examples,
            Path(out),
            n_calib=100,
            epochs=2,
            lr=3e-5,
            device="cuda",
            quant="bf16",
            dev_pairs=dev_pairs,
            seed=13,
        )
        digest = hashlib.sha256((Path(ckpt) / "model.safetensors").read_bytes()).hexdigest()[:16]
        nondet = sorted({str(w.message)[:110] for w in caught if "determin" in str(w.message).lower()})
    gc.collect()
    torch.cuda.empty_cache()
    return {"digest": digest, "thresholds": thr, "seconds": round(time.time() - start), "nondet": nondet}


def train_in_fresh_caches() -> dict:
    with tempfile.TemporaryDirectory() as caches:
        env = dict(os.environ)
        for var in ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            env[var] = str(Path(caches) / var.lower())
            Path(env[var]).mkdir()
        flags = [f for f in sys.argv[1:] if f in ("--plain", "--compiled")]
        child = subprocess.run(
            [sys.executable, __file__, *flags, "--child"], env=env, capture_output=True, text=True, check=True
        )
    return json.loads(child.stdout.strip().splitlines()[-1])


if "--child" in sys.argv:
    print(json.dumps(train_once()), flush=True)
    sys.exit(0)

runs = []
for attempt in range(2):
    run = train_in_fresh_caches() if attempt == 1 and "--fresh-caches" in sys.argv else train_once()
    runs.append(run)
    print(
        f"run {attempt}: {run['digest']} thresholds {run['thresholds']} in {run['seconds']}s; "
        f"nondeterminism warnings: {run['nondet'] or 'none'}",
        flush=True,
    )
same = runs[0]["digest"] == runs[1]["digest"] and runs[0]["thresholds"] == runs[1]["thresholds"]
print("IDENTICAL" if same else "DIFFERENT")
sys.exit(0 if same else 1)
