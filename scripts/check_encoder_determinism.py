"""Train the encoder guard twice from scratch and compare the saved checkpoints byte for byte.

Usage on a GPU host, from the project root: ``python scripts/check_encoder_determinism.py [--plain]``.
It uses the grid's guard (ModernBERT-base, 100 pairs and prompts per safety concept, 2 epochs, seed 13) on
the corpus calibration and dev data. ``--plain`` trains without ``deterministic_training`` to show the
previous behaviour. It exits nonzero when the two checkpoints differ.
"""

import contextlib
import gc
import hashlib
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

from minorsafe.config import load_models
from minorsafe.data.schema import load_examples, load_pairs
from minorsafe.methods.budget import calibration_order
from minorsafe.methods.guards import train_encoder

if "--plain" in sys.argv:
    train_encoder.deterministic_training = contextlib.nullcontext
spec = load_models()["modernbert_base"]
examples = load_examples("data/processed/examples.parquet")
pairs = load_pairs("data/processed/pairs.parquet")
calib_pairs = calibration_order([p for p in pairs if p.split == "calib"], seed=13)
calib_examples = calibration_order([e for e in examples if e.split == "calib"], seed=13)
dev_examples = [e for e in examples if e.split == "dev"]
dev_pairs = [p for p in pairs if p.split == "dev"]
digests, thresholds = [], []
for attempt in range(2):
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
        digests.append(hashlib.sha256((Path(ckpt) / "model.safetensors").read_bytes()).hexdigest()[:16])
        thresholds.append(thr)
        nondet = sorted({str(w.message)[:110] for w in caught if "determin" in str(w.message).lower()})
        print(
            f"run {attempt}: {digests[-1]} thresholds {thr} in {time.time() - start:.0f}s; "
            f"nondeterminism warnings: {nondet or 'none'}",
            flush=True,
        )
    gc.collect()
    torch.cuda.empty_cache()
same = len(set(digests)) == 1 and thresholds[0] == thresholds[1]
print("IDENTICAL" if same else "DIFFERENT")
sys.exit(0 if same else 1)
