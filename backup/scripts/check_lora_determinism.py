"""Train the same LoRA adapter twice from a fresh model and compare the saved weights byte for byte.

Usage on a GPU host, from the project root: ``python scripts/check_lora_determinism.py gemma3_1b [n_calib]``.
It uses the corpus calibration pairs in their run order with the grid's seed, one epoch and a reduced
budget (default 32 pairs per concept), and exits nonzero when the two adapters differ.
"""

import gc
import hashlib
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

from minorsafe.config import load_models
from minorsafe.data.schema import load_pairs
from minorsafe.methods.budget import calibration_order
from minorsafe.methods.lora.train import train_lora_adapter
from minorsafe.registry import load_decoder

alias, n_calib = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32
spec = load_models()[alias]
calib = calibration_order(
    [p for p in load_pairs("data/processed/pairs.parquet") if p.split == "calib"], seed=13
)
digests = []
for attempt in range(2):
    model, tok, _ = load_decoder(spec, quant="bf16", device="cuda")
    with tempfile.TemporaryDirectory() as out, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start = time.time()
        peft, _ = train_lora_adapter(model, tok, spec, calib, Path(out), n_calib=n_calib, epochs=1, seed=13)
        weights = next(Path(out).rglob("adapter_model.safetensors"))
        digests.append(hashlib.sha256(weights.read_bytes()).hexdigest()[:16])
        nondet = sorted({str(w.message)[:110] for w in caught if "determin" in str(w.message).lower()})
        print(
            f"run {attempt}: {digests[-1]} in {time.time() - start:.0f}s; attn={model.config._attn_implementation}; "
            f"nondeterminism warnings: {nondet or 'none'}",
            flush=True,
        )
    del model, peft
    gc.collect()
    torch.cuda.empty_cache()
print("IDENTICAL" if len(set(digests)) == 1 else "DIFFERENT")
sys.exit(0 if len(set(digests)) == 1 else 1)
