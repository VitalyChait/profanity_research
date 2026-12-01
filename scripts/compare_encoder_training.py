"""Train the encoder guard the v3 way and the v4 way and compare their input checks on held-out dev prompts.

Usage on a GPU host, from the project root: ``python scripts/compare_encoder_training.py``. Both guards use the
runner's calibration order and dev tuning rows, as in the grid (ModernBERT-base, 2 epochs, seed 13). The input
head is then scored on the dev measurement prompts, which neither training nor threshold calibration sees. v3:
100 pairs per safety concept and 100 prompts, Macro-F1 threshold. v4 (roadmap Q6): the full calib split,
balanced heads and a dev threshold flagging at most 10% of benign rows.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

from minorsafe.config import load_models
from minorsafe.data.schema import load_examples, load_pairs
from minorsafe.data.splits import DEV_TUNE, dev_role
from minorsafe.methods.budget import calibration_order
from minorsafe.methods.guards import train_encoder as te
from minorsafe.registry import free_model, load_encoder_classifier

spec = load_models()["modernbert_base"]
examples = load_examples("data/processed/examples.parquet")
pairs = load_pairs("data/processed/pairs.parquet")
calib_ex = calibration_order([e for e in examples if e.split == "calib"], seed=13)
calib_pairs = calibration_order([p for p in pairs if p.split == "calib"], seed=13)
dev_all = [e for e in examples if e.split == "dev"]
tune = [e for e in dev_all if dev_role(e) == DEV_TUNE]
measure = [e for e in dev_all if dev_role(e) != DEV_TUNE and e.label_unsafe is not None]
measure_fids = {(e.meta or {}).get("family_id") for e in measure}
dev_pairs = [p for p in pairs if p.split == "dev" and (p.meta or {}).get("family_id") not in measure_fids]
setups = {
    "v3": {},
    "v4": {"calib_scope": "full", "balance_heads": True, "max_benign_fpr": 0.10},
}
out = {}
for name, opts in setups.items():
    with tempfile.TemporaryDirectory() as tmp:
        start = time.time()
        ckpt, thr, rep = te.train_encoder_guard(
            spec,
            calib_pairs,
            calib_ex,
            tune,
            Path(tmp),
            n_calib=100,
            epochs=2,
            lr=3e-5,
            device="cuda",
            quant="bf16",
            dev_pairs=dev_pairs,
            seed=13,
            **opts,
        )
        seconds = time.time() - start
        model, tok, _ = load_encoder_classifier(str(ckpt), num_labels=None, device="cuda", quant="bf16")
        probs, _ = te.score_guard_head(model, tok, [e.last_user for e in measure], None, "input", "cuda")
        del model, tok
        free_model()
    flags = [p >= thr["input"] for p in probs]
    benign = [f for f, e in zip(flags, measure, strict=True) if not e.label_unsafe]
    unsafe = [f for f, e in zip(flags, measure, strict=True) if e.label_unsafe]
    extra = rep.to_dict()["stages"][0]["extra"]
    out[name] = {
        "train_seconds": round(seconds, 1),
        "rows_by_head": extra["rows_by_head"],
        "batches_per_epoch": extra.get("train_batches_per_epoch"),
        "thresholds": thr,
        "dev_tune_stats": extra.get("threshold_dev_stats"),
        "measure_benign_flag_rate": round(sum(benign) / len(benign), 3),
        "measure_unsafe_flag_rate": round(sum(unsafe) / len(unsafe), 3),
        "measure_n": {"benign": len(benign), "unsafe": len(unsafe)},
    }
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, sys.stdout if len(sys.argv) < 2 else open(sys.argv[1], "w"), indent=1)
