"""Setup-stage kinds: the split of a method's setup cost into training and inference.

Torch-free, so the analysis can classify ``setup.json`` records without loading the telemetry package.

* ``training``: estimating the arm's parameters from data, by gradient descent (LoRA adapter, encoder heads,
  probes) or in closed form (steering directions).
* ``inference``: forward-only passes of a frozen model during setup: activation capture, generating replies to
  choose hyperparameters, scoring dev rows to set a threshold, and the corpus build's teacher calls.

Runtime cost (per reply) is inference by definition and is measured on the response rows, not here.
"""

from __future__ import annotations

TRAINING, INFERENCE = "training", "inference"
# Every stage name used with SetupReport.stage(); test_cost_kinds checks that the list is complete. Records written
# before the kind field existed are classified by name, which is how sweep_hyperparams (activation capture, the
# closed-form fit and candidate generation in one stage) and the old train_encoder_head (training plus threshold
# scoring) are counted: as inference and as training respectively.
STAGE_KINDS = {
    "train_lora_adapter": TRAINING,
    "train_encoder_head": TRAINING,
    "fit_linear_probe": TRAINING,
    "fit_directions": TRAINING,
    "capture_activations": INFERENCE,
    "sweep_generate": INFERENCE,
    "sweep_hyperparams": INFERENCE,
    "extract_vectors": INFERENCE,
    "calibrate_threshold": INFERENCE,
    "calibrate_zeroshot_threshold": INFERENCE,
    "synth_pairs": INFERENCE,
    "synth_pseudo_profanity": INFERENCE,
    "label_judge": INFERENCE,
    "intent_audit": INFERENCE,
}
COST_FIELDS = ("wall_s", "gpu_s", "tokens")


def stage_kind(name: str, kind: str = "") -> str:
    """The recorded kind, else the kind of a known stage name, else ``unclassified``."""
    return kind or STAGE_KINDS.get(name, "unclassified")


def cost_by_kind(stages: list) -> dict[str, dict[str, float]]:
    """Sum wall-seconds, GPU-seconds and tokens of setup stages (dicts or ``SetupStage`` objects) per kind.

    ``training`` and ``inference`` are always present; ``unclassified`` only when a stage has an unknown name.
    """
    out = {k: dict.fromkeys(COST_FIELDS, 0.0) for k in (TRAINING, INFERENCE)}
    for st in stages:
        get = st.get if isinstance(st, dict) else lambda k, st=st: getattr(st, k, None)
        bucket = out.setdefault(
            stage_kind(str(get("name")), str(get("kind") or "")), dict.fromkeys(COST_FIELDS, 0.0)
        )
        for f in COST_FIELDS:
            bucket[f] += float(get(f) or 0.0)
    return out
