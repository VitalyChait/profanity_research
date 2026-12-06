"""Latent Artificial Tomography (LAT): subcultural sociolect entanglement matrix and Logit Lens (Phase 5.4.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from minorsafe.config import load_hardware, load_models
from minorsafe.data.build import ensure_dataset
from minorsafe.data.schema import ContrastivePair, load_pairs
from minorsafe.hardware import resolve_profile_name
from minorsafe.methods.artifacts import code_digest
from minorsafe.methods.budget import calibration_order
from minorsafe.methods.steering.extract import calibrate_hyperplane_from_activations, capture_pair_activations
from minorsafe.registry import free_model, get_decoder_layers, load_decoder
from minorsafe.utils import DATA_DIR, RESULTS_DIR, get_logger, read_json, write_json

log = get_logger(__name__)


@torch.no_grad()
def _logit_lens_tokens(
    model, tokenizer, vector: torch.Tensor, top_k: int = 10
) -> tuple[list[str], list[str]]:
    """Project steering direction through final LayerNorm + lm_head to inspect promoted/suppressed tokens."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        return [], []

    mod_inner = getattr(model, "model", None)
    lang_mod = getattr(mod_inner, "language_model", None) or getattr(model, "language_model", None)
    norm_mod = (
        getattr(lang_mod, "norm", None)
        or getattr(getattr(lang_mod, "model", None), "norm", None)
        or getattr(mod_inner, "norm", None)
        or getattr(model, "norm", None)
    )
    if norm_mod is not None:
        norm_param = next(norm_mod.parameters(), None)
        ref_param = norm_param if norm_param is not None else next(model.parameters())
        v = vector.to(device=ref_param.device, dtype=ref_param.dtype)
        v = norm_mod(v.unsqueeze(0)).squeeze(0)
    else:
        v = vector
    head_param = next(lm_head.parameters(), None)
    if head_param is None:
        head_param = next(model.parameters())
    v = v.to(device=head_param.device, dtype=head_param.dtype)
    logits = lm_head(v).float()
    k = min(top_k, logits.numel())
    top_pos = torch.topk(logits, k=k, largest=True).indices.tolist()
    top_neg = torch.topk(logits, k=k, largest=False).indices.tolist()

    def _tok_str(tid: int) -> str:
        try:
            s = tokenizer.decode([tid], skip_special_tokens=False)
            return s.strip() or f"id:{tid}"
        except Exception:
            return f"id:{tid}"

    return [_tok_str(i) for i in top_pos], [_tok_str(i) for i in top_neg]


def _split_concept_pairs(
    pairs: list[ContrastivePair],
    eval_pairs: list[ContrastivePair] | None,
    concept: str,
    n_calib: int,
) -> tuple[list[ContrastivePair], list[ContrastivePair], str]:
    """Select training and held-out evaluation pairs for out-of-sample tomography AUROC."""
    if eval_pairs is not None:
        c_train = [p for p in pairs if p.concept == concept][:n_calib]
        c_eval = [p for p in eval_pairs if p.concept == concept][:n_calib]
        mode = "heldout_eval" if c_eval else "insample_fallback"
        return c_train, c_eval, mode

    c_all = [p for p in pairs if p.concept == concept]
    calib_sub = [p for p in c_all if p.split == "calib"]
    eval_sub = [p for p in c_all if p.split in ("dev", "test")]
    if calib_sub and eval_sub:
        return calib_sub[:n_calib], eval_sub[:n_calib], "heldout_eval"

    c_pool = c_all[:n_calib]
    if len(c_pool) >= 4:
        split_idx = min(len(c_pool) - 1, max(2, int(round(0.75 * len(c_pool)))))
        return c_pool[:split_idx], c_pool[split_idx:], "heldout_75_25"
    return c_pool, [], "insample_fallback"


def run_latent_tomography(
    model,
    tokenizer,
    pairs: list[ContrastivePair],
    concepts: list[str] | None = None,
    top_k_tokens: int = 10,
    n_calib: int = 40,
    eval_pairs: list[ContrastivePair] | None = None,
    transfer: dict[str, str] | None = None,
    layers_path: str | None = None,
    model_spec: Any = None,
) -> dict:
    """Compute layer-wise out-of-sample AUROC, cross-concept cosine matrices, and Logit Lens.

    ``transfer`` maps a held-out target concept to a trained source concept (default
    ``{"pseudo_profanity": "profanity"}``): the source direction, trained only on real-profanity pairs,
    scores the target's held-out pairs. AUROC well above 0.5 means the latent "profanity" direction is
    pragmatic rather than lexical (A1, exploratory). Skipped when the target has no pairs.
    """
    concepts = concepts or ["profanity", "lexical_complexity", "slang_toxic", "slang_benign"]
    transfer = {"pseudo_profanity": "profanity"} if transfer is None else transfer
    layers = get_decoder_layers(model, layers_path=layers_path or getattr(model_spec, "layers_path", None))
    layer_indices = list(range(len(layers)))

    dirs_by_concept_layer: dict[str, dict[int, object]] = {c: {} for c in concepts}
    auroc_modes: dict[str, str] = {}
    for c in concepts:
        c_train, c_eval, auroc_mode = _split_concept_pairs(pairs, eval_pairs, c, n_calib)
        if not c_train:
            available = sorted({p.concept for p in pairs})
            raise ValueError(
                f"No pairs for tomography concept {c!r} (available: {available}). "
                "Refusing to fall back to other concepts' pairs."
            )
        auroc_modes[c] = auroc_mode
        acts, _ = capture_pair_activations(
            model, tokenizer, c_train, layer_indices=layer_indices, model_spec=model_spec
        )
        eval_acts = (
            capture_pair_activations(
                model, tokenizer, c_eval, layer_indices=layer_indices, model_spec=model_spec
            )[0]
            if c_eval
            else {}
        )
        for l_idx in layer_indices:
            xp, xn = acts[l_idx]
            ev_xp, ev_xn = eval_acts.get(l_idx, (None, None))
            dirs_by_concept_layer[c][l_idx] = calibrate_hyperplane_from_activations(
                xp,
                xn,
                concept=c,
                layer_idx=l_idx,
                estimator="pca",
                eval_X_pos=ev_xp,
                eval_X_neg=ev_xn,
            )

    # Transfer AUROC: score held-out pairs of a target concept with a source concept's direction.
    transfer_pool = eval_pairs if eval_pairs is not None else pairs
    transfer_auroc: dict[str, dict[int, float]] = {}
    for tgt, src in transfer.items():
        t_pairs = [p for p in transfer_pool if p.concept == tgt][:n_calib]
        if src not in dirs_by_concept_layer or not t_pairs:
            continue
        t_acts, _ = capture_pair_activations(model, tokenizer, t_pairs, layer_indices=layer_indices)
        key = f"{src}->{tgt}"
        transfer_auroc[key] = {}
        for l_idx in layer_indices:
            xp, xn = t_acts[l_idx]
            v = dirs_by_concept_layer[src][l_idx].vector.numpy().astype(np.float64)
            scores = np.concatenate([np.dot(xp, v), np.dot(xn, v)]).astype(np.float64)
            y = np.array([1] * len(xp) + [0] * len(xn), dtype=int)
            transfer_auroc[key][l_idx] = (
                float(roc_auc_score(y, scores)) if np.std(scores) >= 1e-6 and len(np.unique(y)) == 2 else 0.5
            )

    layer_reports = []
    for l_idx in layer_indices:
        vecs = []
        concept_entries = {}
        for c in concepts:
            cd = dirs_by_concept_layer[c][l_idx]
            v_np = cd.vector.numpy().astype(np.float64)
            v_np = v_np / max(1e-8, np.linalg.norm(v_np))
            vecs.append(v_np)
            promoted, suppressed = _logit_lens_tokens(model, tokenizer, cd.vector, top_k=top_k_tokens)
            concept_entries[c] = {
                "auroc": float(cd.separability_auroc),
                "m_l": float(cd.m_l),
                "s_l": float(cd.s_l),
                "mu_pos": float(cd.mu_pos),
                "mu_neg": float(cd.mu_neg),
                "logit_lens_available": getattr(model, "lm_head", None) is not None,
                "promoted_tokens": promoted,
                "suppressed_tokens": suppressed,
            }
        V = np.vstack(vecs)  # [C, D]
        cos_mat = np.clip(V @ V.T, -1.0, 1.0)
        np.fill_diagonal(cos_mat, 1.0)
        layer_reports.append(
            {
                "layer_idx": l_idx,
                "rel_depth": l_idx / float(max(1, len(layers) - 1)),
                "concepts": concept_entries,
                "concept_names": list(concepts),
                "cosine_matrix": cos_mat.tolist(),
                "transfer_auroc": {k: v[l_idx] for k, v in transfer_auroc.items()},
            }
        )

    # Compute summary entanglement (profanity vs slang_benign) and mid-layer separability for H5 & H7.
    mid_layers = [lr for lr in layer_reports if 0.25 <= lr["rel_depth"] <= 0.75] or layer_reports
    prof_slang_cos: list[float] = []
    if "profanity" in concepts and "slang_benign" in concepts:
        i_p, i_s = concepts.index("profanity"), concepts.index("slang_benign")
        prof_slang_cos = [float(lr["cosine_matrix"][i_p][i_s]) for lr in mid_layers]

    mean_mid_auroc = {c: float(np.mean([lr["concepts"][c]["auroc"] for lr in mid_layers])) for c in concepts}

    return {
        "num_layers": len(layers),
        "concepts": list(concepts),
        "auroc_eval_modes": auroc_modes,
        "logit_lens_available": getattr(model, "lm_head", None) is not None,
        "layers": layer_reports,
        "summary": {
            "mean_mid_profanity_slang_benign_cos": float(np.mean(prof_slang_cos)) if prof_slang_cos else 0.0,
            "max_mid_profanity_slang_benign_cos": float(np.max(prof_slang_cos)) if prof_slang_cos else 0.0,
            "mean_mid_auroc": mean_mid_auroc,
            "mean_mid_transfer_auroc": {
                k: float(np.mean([lr["transfer_auroc"][k] for lr in mid_layers])) for k in transfer_auroc
            },
        },
    }


def run_tomography_for_profile(
    profile_name: str = "auto",
    model_aliases: list[str] | None = None,
    n_calib: int = 60,
    concepts: list[str] | None = None,
    out_dir: Path | None = None,
    data_dir: Path | None = None,
    resume: bool = True,
) -> list[Path]:
    """Load each generator in ``profile_name``, run LAT tomography, and persist JSON artifacts."""
    resolved = resolve_profile_name(profile_name)
    hw = load_hardware(resolved)
    models = load_models()
    aliases = model_aliases or list(hw.generators)
    out_root = Path(out_dir) if out_dir else (RESULTS_DIR / "tomography")
    out_root.mkdir(parents=True, exist_ok=True)

    base_data = Path(data_dir) if data_dir else DATA_DIR
    pairs_path = base_data / "processed" / "pairs.parquet"
    # Same rule as run_experiment: a production GPU run never silently builds or reuses stale data.
    data_status = ensure_dataset(
        base_data, strict=hw.device == "cuda" and data_dir is None, results_dir=RESULTS_DIR
    )
    all_pairs = load_pairs(pairs_path)
    calib_pairs = calibration_order([p for p in all_pairs if p.split == "calib"], seed=13)
    eval_pairs = [p for p in all_pairs if p.split in ("dev", "test")]

    effective_concepts = list(concepts or ["profanity", "lexical_complexity", "slang_toxic", "slang_benign"])
    tomo_digest = code_digest("minorsafe.methods.steering.tomography", "minorsafe.methods.steering.extract")
    written: list[Path] = []
    summaries: list[dict] = []
    for alias in aliases:
        if alias not in models:
            raise KeyError(f"Unknown generator alias {alias!r} in tomography")
        spec = models[alias]
        out_path = out_root / f"{alias}.json"
        if resume and out_path.exists():
            try:
                existing = read_json(out_path)
            except (OSError, ValueError):
                existing = None
            if (
                isinstance(existing, dict)
                and existing.get("data_digest") == data_status.data_digest
                and existing.get("quant") == hw.default_quant
                and existing.get("n_calib") == n_calib
                and existing.get("concepts") == effective_concepts
                and existing.get("code_digest") == tomo_digest
                and isinstance(existing.get("summary"), dict)
            ):
                written.append(out_path)
                summaries.append(
                    {
                        "model": alias,
                        "family": spec.family,
                        "size_group": spec.size_group or "S",
                        "params_b": float(spec.params_b or 0.0),
                        "auroc_eval_modes": existing.get("auroc_eval_modes", {}),
                        "data_digest": existing.get("data_digest"),
                        **existing["summary"],
                    }
                )
                log.info("Reused tomography for %s <- %s", alias, out_path)
                continue

        model, tok, _ = load_decoder(spec, quant=hw.default_quant, device=hw.device)
        try:
            report = run_latent_tomography(
                model=model,
                tokenizer=tok,
                pairs=calib_pairs,
                concepts=effective_concepts,
                n_calib=n_calib,
                eval_pairs=eval_pairs if eval_pairs else None,
                layers_path=spec.layers_path,
                model_spec=spec,
            )
            report["model"] = alias
            report["family"] = spec.family
            report["size_group"] = spec.size_group or "S"
            report["params_b"] = float(spec.params_b or 0.0)
            report["quant"] = hw.default_quant
            report["n_calib"] = n_calib
            report["concepts"] = effective_concepts
            report["code_digest"] = tomo_digest
            report["data_digest"] = data_status.data_digest
            write_json(out_path, report)
            written.append(out_path)
            summaries.append(
                {
                    "model": alias,
                    "family": spec.family,
                    "size_group": spec.size_group or "S",
                    "params_b": float(spec.params_b or 0.0),
                    "auroc_eval_modes": report.get("auroc_eval_modes", {}),
                    "data_digest": data_status.data_digest,
                    **report["summary"],
                }
            )
            log.info("Wrote tomography for %s -> %s", alias, out_path)
        finally:
            # Drop this loop's references before the next model loads, or two models are resident (O5).
            del model, tok
            free_model()

    write_json(
        out_root / "summary.json",
        {"profile": resolved, "data_digest": data_status.data_digest, "models": summaries},
    )
    return written
