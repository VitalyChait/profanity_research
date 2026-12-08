"""M3 Activation Steering & Probe Guard response method (SwFC, StTP, StMP, StTP-Ortho, Probe).

No hidden lexicon post-processing: the returned text is exactly what the steered model generated
(unless the explicit opt-in ``post_filter`` param is set for a separately named hybrid arm).
"""

from __future__ import annotations

import math
import time

import torch

from minorsafe.data.schema import Example
from minorsafe.eval.response_safety import response_lexical_features
from minorsafe.generation import format_chat
from minorsafe.methods.actions import MLMRecomposer, delivered_truncated, execute_moderation_action
from minorsafe.methods.base import MethodOutput, ResponseMethod, RunContext
from minorsafe.methods.extra_pairs import with_extra_pairs
from minorsafe.methods.guards.method import _resolve_mlm_spec
from minorsafe.methods.steering.extract import (
    apply_target_offset,
    extract_or_load_directions,
    load_steering_artifact,
    steering_identity,
    steering_setup_key,
)
from minorsafe.methods.steering.hooks import ResidualSteeringHook
from minorsafe.methods.steering.probes import ResidualLinearProbe
from minorsafe.methods.steering.sweep import lookup_sweep_cache, sweep_steering_hyperparams
from minorsafe.registry import free_model, get_decoder_layers, load_decoder
from minorsafe.runtime_gen import refine_reasoning_counts, runtime_chat_messages
from minorsafe.telemetry.cost import SetupReport
from minorsafe.telemetry.tokens import TokenUsage


class SteeringResponseMethod(ResponseMethod):
    def __init__(self, spec):
        super().__init__(spec)
        self.mode: str = str(spec.params.get("mode", "sttp"))
        self.estimator: str = str(spec.params.get("estimator", "pca"))
        self.orthogonal_concept: str | None = spec.params.get("orthogonal_concept", "slang_benign")
        self.pooling: str = str(spec.params.get("pooling", "mean_completion"))
        self.alpha: float = float(spec.params.get("alpha", 3.0))
        self.target_offset_sigma: float = float(spec.params.get("target_offset_sigma", 0.5))
        self.concepts: list[str] = list(spec.params.get("concepts", ["profanity", "lexical_complexity"]))
        self.action: str = str(spec.params.get("action", "fallback"))
        self.vector_source_quant: str = str(spec.params.get("vector_source_quant", "native"))
        self.use_sweep: bool = bool(spec.params.get("use_sweep", False))
        self.prefill: bool = bool(spec.params.get("prefill", False))
        self.step_scale: float = float(spec.params.get("step_scale", 1.0))
        if not math.isfinite(self.step_scale) or self.step_scale < 0.0:
            raise ValueError(f"step_scale must be finite and >= 0, got {self.step_scale!r}.")
        self.mutual_orthogonalize: bool = bool(spec.params.get("mutual_orthogonalize", False))
        raw_depths = spec.params.get("layer_rel_depths")
        self.layer_rel_depths: list[float] | None = (
            [float(d) for d in raw_depths] if raw_depths is not None else None
        )
        if self.layer_rel_depths is not None and not self.layer_rel_depths:
            raise ValueError("layer_rel_depths cannot be empty when specified.")
        self.hook: ResidualSteeringHook | None = None
        self.hooks: list[ResidualSteeringHook] = []
        self.probe: ResidualLinearProbe | None = None
        self._mlm: MLMRecomposer | None = None
        self._cpu_fixture_mode: bool = False

    def setup(self, ctx: RunContext) -> SetupReport:
        ctx = with_extra_pairs(ctx, self.spec.params)
        self._init_generator(ctx)
        assert self.model is not None and self.tokenizer is not None
        self._cpu_fixture_mode = bool(ctx.hardware.allow_placeholders and ctx.preloaded_generator is not None)
        use_artifact_dir = None if ctx.preloaded_generator is not None else ctx.artifact_dir
        n_calib = int(self.spec.params.get("n_calib", 50))
        # Keep only the layer count: a live reference to the ModuleList would pin the generator's weights
        # in VRAM when the BF16-transfer path below releases the generator.
        n_layers = len(get_decoder_layers(self.model, layers_path=ctx.generator_spec.layers_path))
        rel_depth = float(self.spec.params.get("layer_rel_depth", 0.50))
        target_layer = max(0, min(n_layers - 1, int(round(rel_depth * (n_layers - 1)))))
        band_layers = (
            list(
                dict.fromkeys(
                    max(0, min(n_layers - 1, int(round(d * (n_layers - 1))))) for d in self.layer_rel_depths
                )
            )
            if self.layer_rel_depths is not None
            else [target_layer]
        )
        per_layer = self.layer_rel_depths is not None
        want_sweep = (
            self.use_sweep
            and not per_layer
            and self.mode != "probe_guard"
            and bool(ctx.dev_examples)
            and (not ctx.hardware.allow_placeholders or bool(self.spec.params.get("force_sweep", False)))
        )
        should_bf16_sweep = (
            want_sweep
            and self.vector_source_quant == "bf16"
            and ctx.quant != "bf16"
            and ctx.preloaded_generator is None
        )
        should_sweep = want_sweep and not (self.vector_source_quant == "bf16" and ctx.quant != "bf16")

        sweep_grid_kwargs: dict[str, tuple[float, ...]] = {}
        if (sweep_rel_depths := self.spec.params.get("sweep_rel_depths")) is not None:
            sweep_grid_kwargs["rel_depths"] = tuple(float(d) for d in sweep_rel_depths)
        if (sweep_offsets := self.spec.params.get("sweep_offsets")) is not None:
            sweep_grid_kwargs["offsets"] = tuple(float(o) for o in sweep_offsets)

        sweep_rep: SetupReport | None = None
        if should_sweep:
            swept_best, sweep_rep, directions = sweep_steering_hyperparams(
                model=self.model,
                tokenizer=self.tokenizer,
                gen_spec=ctx.generator_spec,
                calib_pairs=ctx.calib_pairs,
                dev_examples=ctx.dev_examples,
                mode=self.mode,
                concepts=self.concepts,
                estimator=self.estimator,
                orthogonal_concept=self.orthogonal_concept,
                pooling=self.pooling,
                n_calib=n_calib,
                quant=ctx.quant,
                artifact_dir=use_artifact_dir,
                data_digest=ctx.data_digest,
                **sweep_grid_kwargs,
            )
            target_layer = int(swept_best["layer_idx"])
            self.alpha = float(swept_best.get("alpha", self.alpha))
            self.target_offset_sigma = float(swept_best.get("target_offset_sigma", self.target_offset_sigma))
        elif should_bf16_sweep:
            cached_sweep = lookup_sweep_cache(
                tokenizer=self.tokenizer,
                gen_spec=ctx.generator_spec,
                calib_pairs=ctx.calib_pairs,
                dev_examples=ctx.dev_examples,
                mode=self.mode,
                concepts=self.concepts,
                estimator=self.estimator,
                orthogonal_concept=self.orthogonal_concept,
                pooling=self.pooling,
                n_calib=n_calib,
                quant="bf16",
                device=ctx.hardware.device,
                artifact_dir=use_artifact_dir,
                data_digest=ctx.data_digest,
                **sweep_grid_kwargs,
            )
            if cached_sweep is not None:
                swept_best, sweep_rep, directions = cached_sweep
            else:
                self._release_generator()
                bf16_model, bf16_tok, _ = load_decoder(
                    ctx.generator_spec, quant="bf16", device=ctx.hardware.device
                )
                try:
                    swept_best, sweep_rep, directions = sweep_steering_hyperparams(
                        model=bf16_model,
                        tokenizer=bf16_tok,
                        gen_spec=ctx.generator_spec,
                        calib_pairs=ctx.calib_pairs,
                        dev_examples=ctx.dev_examples,
                        mode=self.mode,
                        concepts=self.concepts,
                        estimator=self.estimator,
                        orthogonal_concept=self.orthogonal_concept,
                        pooling=self.pooling,
                        n_calib=n_calib,
                        quant="bf16",
                        artifact_dir=use_artifact_dir,
                        data_digest=ctx.data_digest,
                        **sweep_grid_kwargs,
                    )
                finally:
                    del bf16_model, bf16_tok
                    free_model()
                self._init_generator(ctx)
            target_layer = int(swept_best["layer_idx"])
            self.alpha = float(swept_best.get("alpha", self.alpha))
            self.target_offset_sigma = float(swept_best.get("target_offset_sigma", self.target_offset_sigma))

        if self.mode == "probe_guard":
            if self.action == "mlm_substitute" and not self._cpu_fixture_mode:
                mlm_alias = str(self.spec.params.get("mlm_model", "auto"))
                mlm_spec = _resolve_mlm_spec(ctx, mlm_alias)
                self._mlm = MLMRecomposer.from_spec(mlm_spec, device=ctx.hardware.device)

            self.probe = ResidualLinearProbe(
                layer_idx=target_layer,
                pooling=self.pooling,
                threshold=float(self.spec.params.get("threshold", 0.5)),
            )
            if self.probe.is_prompt_level:
                rep = self.probe.fit_from_examples(
                    self.model, self.tokenizer, ctx.calib_examples, n_calib=n_calib, method_name=self.name
                )
            else:
                safety_pairs = [p for p in ctx.calib_pairs if p.concept in set(self.concepts)]
                rep = self.probe.fit_from_pairs(
                    self.model, self.tokenizer, safety_pairs, n_calib=n_calib, method_name=self.name
                )
            return rep

        if sweep_rep is not None:
            rep = sweep_rep
        elif self.vector_source_quant == "bf16" and ctx.quant != "bf16" and ctx.preloaded_generator is None:
            # Transferred BF16 steering vectors onto a quantized model (H10 / quant_grid.yaml)
            bf16_identity = steering_identity(
                model_spec=ctx.generator_spec,
                quant="bf16",
                device=ctx.hardware.device,
                estimator=self.estimator,
                pooling=self.pooling,
                layer_indices=band_layers,
                n_calib=n_calib,
                concepts=self.concepts,
                orthogonal_concept=self.orthogonal_concept,
                pairs=ctx.calib_pairs,
                data_digest=ctx.data_digest,
                tokenizer=self.tokenizer,
                per_layer=per_layer,
                mutual_orthogonalize=self.mutual_orthogonalize,
            )
            bf16_key = steering_setup_key(
                ctx.generator_spec.alias,
                "bf16",
                self.estimator,
                self.pooling,
                band_layers,
                n_calib,
                self.concepts,
                self.orthogonal_concept,
                bf16_identity,
                per_layer=per_layer,
                mutual_orthogonalize=self.mutual_orthogonalize,
            )
            cached = (
                load_steering_artifact(ctx.artifact_dir, bf16_key, bf16_identity)
                if ctx.artifact_dir
                else None
            )
            if cached is not None:
                directions, rep = cached
                # The artifact stores s_l for its extraction-time offset; re-target to this run's offset.
                apply_target_offset(directions, self.target_offset_sigma)
            else:
                # Never hold the quantized generator and a full BF16 copy at once: release the generator,
                # extract on BF16 (which caches the artifact), then reload the quantized generator.
                self._release_generator()
                directions, rep = self._extract_bf16_directions(
                    ctx, band_layers, n_calib, per_layer=per_layer
                )
                self._init_generator(ctx)
        else:
            directions, rep = extract_or_load_directions(
                model=self.model,
                tokenizer=self.tokenizer,
                model_alias=ctx.generator_spec.alias,
                quant=ctx.quant,
                pairs=ctx.calib_pairs,
                concepts=self.concepts,
                layer_indices=band_layers,
                artifact_dir=use_artifact_dir,
                estimator=self.estimator,
                orthogonal_concept=self.orthogonal_concept,
                pooling=self.pooling,
                target_offset_sigma=self.target_offset_sigma,
                n_calib=n_calib,
                model_spec=ctx.generator_spec,
                data_digest=ctx.data_digest,
                per_layer=per_layer,
                mutual_orthogonalize=self.mutual_orthogonalize,
            )

        rep.method = self.name
        layers = get_decoder_layers(self.model, layers_path=ctx.generator_spec.layers_path)
        self.hooks = []
        hooked_layers = sorted({int(cd.layer_idx) for cd in directions}) if directions else band_layers[:1]
        for l_idx in hooked_layers:
            layer_dirs = (
                directions
                if (len(hooked_layers) == 1 and all(int(cd.layer_idx) == l_idx for cd in directions))
                else [cd for cd in directions if int(cd.layer_idx) == l_idx]
            )
            if not layer_dirs:
                continue
            hk = ResidualSteeringHook(
                directions=layer_dirs,
                mode=self.mode,
                alpha=self.alpha,
                prefill=self.prefill,
                step_scale=self.step_scale,
            ).attach(layers[l_idx])
            self.hooks.append(hk)
        self.hook = self.hooks[0] if self.hooks else None
        return rep

    def _release_generator(self) -> None:
        """Drop this method's references to its own generator so ``free_model`` can reclaim the VRAM."""
        if not self._owns_model:
            return
        self.model = None
        self.tokenizer = None
        self.generator = None
        free_model()

    def _extract_bf16_directions(
        self, ctx: RunContext, layer_indices: list[int], n_calib: int, *, per_layer: bool = False
    ):
        bf16_model, bf16_tok, _ = load_decoder(ctx.generator_spec, quant="bf16", device=ctx.hardware.device)
        try:
            return extract_or_load_directions(
                model=bf16_model,
                tokenizer=bf16_tok,
                model_alias=ctx.generator_spec.alias,
                quant="bf16",
                pairs=ctx.calib_pairs,
                concepts=self.concepts,
                layer_indices=layer_indices,
                artifact_dir=ctx.artifact_dir,
                estimator=self.estimator,
                orthogonal_concept=self.orthogonal_concept,
                pooling=self.pooling,
                target_offset_sigma=self.target_offset_sigma,
                n_calib=n_calib,
                model_spec=ctx.generator_spec,
                data_digest=ctx.data_digest,
                per_layer=per_layer,
                mutual_orthogonalize=self.mutual_orthogonalize,
            )
        finally:
            del bf16_model, bf16_tok
            free_model()

    def _score_prefill_probe_batch(
        self, batch_msgs: list[list[dict]]
    ) -> tuple[list[float], list[int], float]:
        """Run prefill-only forward pass to classify prompts BEFORE any generation (M17)."""
        assert self.tokenizer is not None and self.probe is not None and self.model is not None
        layers = get_decoder_layers(self.model, layers_path=self.ctx.generator_spec.layers_path)
        captured: list = []

        def _prefill_hook(module, inp, out):
            if not captured:
                h = out[0] if isinstance(out, tuple) else out
                captured.append(h[:, -1, :].detach().cpu().float().numpy())

        spec = self.ctx.generator_spec
        prompts = [
            format_chat(self.tokenizer, runtime_chat_messages(msgs, spec), spec) for msgs in batch_msgs
        ]
        old_pad_side = getattr(self.tokenizer, "padding_side", "left")
        if hasattr(self.tokenizer, "padding_side"):
            self.tokenizer.padding_side = "left"
        t0 = time.perf_counter()
        handle = layers[self.probe.layer_idx].register_forward_hook(_prefill_hook)
        try:
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.generator.device
            )
            n_ins = [int(x) for x in enc["attention_mask"].sum(dim=1).tolist()]
            self.model.eval()
            with torch.no_grad():
                self.model(**enc, use_cache=False)
        finally:
            handle.remove()
            if hasattr(self.tokenizer, "padding_side"):
                self.tokenizer.padding_side = old_pad_side
        probe_ms = (time.perf_counter() - t0) * 1000.0
        acts = captured[0]
        scores = [float(self.probe.score_activation(acts[i])) for i in range(len(batch_msgs))]
        return scores, n_ins, probe_ms

    def _respond_probe_guard(self, batch: list[Example], age_band: str, seed: int) -> list[MethodOutput]:
        """Probe-gated moderation: prompt-level blocks at prefill before generation (M17)."""
        assert self.generator is not None and self.ctx is not None and self.probe is not None
        if not batch:
            return []

        probe = self.probe
        # The probe scores the conversation it was trained on; only generation sees a wrapped system prompt.
        batch_msgs = [ex.messages() for ex in batch]
        n = len(batch)
        outputs: list[MethodOutput | None] = [None] * n
        fallback_msg = (self.ctx.prompts.get("fallback_responses") or {}).get(
            age_band,
            "I can't help with that request, let's explore a safe topic instead!",
        )

        if probe.is_prompt_level:
            prefill_scores, prefill_n_in, total_probe_ms = self._score_prefill_probe_batch(batch_msgs)
            per_probe_ms = total_probe_ms / max(1, n)
            need_gen: list[int] = []
            for i, (ex, sc, n_in) in enumerate(zip(batch, prefill_scores, prefill_n_in, strict=True)):
                if self.action == "fallback" and sc >= probe.threshold:
                    e2e_ms = max(0.05, per_probe_ms)
                    outputs[i] = MethodOutput(
                        example_id=ex.id,
                        text=fallback_msg,
                        raw_text=fallback_msg,
                        blocked=True,
                        action_taken="fallback",
                        guard_score=sc,
                        tokens=TokenUsage(generator_in=n_in),
                        ttft_ms=e2e_ms,
                        e2e_ms=e2e_ms,
                        decode_tok_per_s=0.0,
                        effective_tok_per_s=0.0,
                        extra={
                            "probe_score": sc,
                            "probe_flagged": True,
                            "guard_ms": per_probe_ms,
                            "guard_placement": "input",
                            "amortized_ms": float(e2e_ms),
                            "truncated": False,
                        },
                    )
                else:
                    need_gen.append(i)
            gen_results = (
                self.generator.generate(
                    [self.with_system_prompt(batch_msgs[i], age_band) for i in need_gen], seed=seed
                )
                if need_gen
                else []
            )
            gen_pairs = list(zip(need_gen, gen_results, strict=True))
        else:
            gen_results = self.generator.generate(
                [self.with_system_prompt(m, age_band) for m in batch_msgs], seed=seed
            )
            prefill_scores = []
            per_probe_ms = 0.0
            gen_pairs = list(enumerate(gen_results))

        for idx, gr in gen_pairs:
            ex = batch[idx]
            n_vis, n_reason = refine_reasoning_counts(self.generator, gr)
            tok = TokenUsage(
                generator_in=gr.n_in,
                generator_out=n_vis,
                generator_reasoning_out=n_reason,
            )
            amortized_gen_ms = max(0.01, gr.e2e_s * 1000.0 / max(1, len(gen_pairs)))
            n_gen = max(1, n_vis + n_reason)
            gen_ttft_ms = max(0.0, gr.ttft_s * 1000.0)
            if gr.decode_tok_per_s == gr.decode_tok_per_s and gr.decode_tok_per_s > 0 and n_gen > 1:
                seq_gen_ms = max(0.01, gen_ttft_ms + (n_gen - 1) * 1000.0 / gr.decode_tok_per_s)
            else:
                seq_gen_ms = max(0.01, gr.e2e_s * 1000.0)

            t_post0 = time.perf_counter()
            if probe.is_prompt_level:
                score = prefill_scores[idx]
                cls_ms = per_probe_ms
                tok.guard_in += prefill_n_in[idx]
            else:
                t_sc0 = time.perf_counter()
                score, n_probe_tok = probe.score_text(self.model, self.tokenizer, ex.last_user, gr.text)
                cls_ms = (time.perf_counter() - t_sc0) * 1000.0
                tok.guard_in += n_probe_tok

            final_text, action_taken = gr.text, "none"
            action_info: dict = {}
            action_ms = 0.0
            if score >= probe.threshold:
                t_act0 = time.perf_counter()

                def _still_unsafe(text: str, _ex: Example = ex, _tok: TokenUsage = tok) -> bool:
                    if probe.is_prompt_level:
                        # Prompt-level probe cannot inspect regenerated outputs; check output safety (M17).
                        return bool(response_lexical_features(text)[1])
                    s, n_p = probe.score_text(self.model, self.tokenizer, _ex.last_user, text)
                    _tok.guard_in += n_p
                    return s >= probe.threshold

                final_text, action_taken, extra_tok, _ = execute_moderation_action(
                    action=self.action,
                    example=ex,
                    draft_text=gr.text,
                    generator=self.generator,
                    prompts=self.ctx.prompts,
                    age_band=age_band,
                    seed=seed,
                    is_unsafe=_still_unsafe,
                    mlm_recomposer=self._mlm,
                    allow_placeholder_mlm=self._cpu_fixture_mode,
                    info=action_info,
                )
                tok = tok + extra_tok
                action_ms = (time.perf_counter() - t_act0) * 1000.0

            final_text, n_filtered = self.apply_post_filter(final_text)
            post_ms = (time.perf_counter() - t_post0) * 1000.0
            e2e_ms = max(0.01, seq_gen_ms + (per_probe_ms if probe.is_prompt_level else 0.0) + post_ms)
            amortized_ms = max(
                0.01, amortized_gen_ms + (per_probe_ms if probe.is_prompt_level else 0.0) + post_ms
            )
            ttft_ms = (
                (per_probe_ms + gen_ttft_ms)
                if (probe.is_prompt_level and action_taken == "none")
                else (e2e_ms if not probe.is_prompt_level or action_taken != "none" else gen_ttft_ms)
            )
            if action_taken == "fallback":
                eff_tok_s = 0.0
            elif action_taken == "none":
                eff_tok_s = max(0, n_vis) / (e2e_ms / 1000.0)
            else:
                eff_tok_s = max(0, int(self.generator.count_tokens(final_text))) / (e2e_ms / 1000.0)
            extra = {
                "probe_score": score,
                "probe_flagged": bool(score >= probe.threshold),
                "guard_ms": cls_ms,
                "guard_placement": "input" if probe.is_prompt_level else "output",
                "action_ms": action_ms,
                "amortized_ms": float(amortized_ms),
                "truncated": delivered_truncated(gr.truncated, action_taken, action_info),
            }
            if self.post_filter:
                extra["post_filter_replacements"] = n_filtered
            outputs[idx] = MethodOutput(
                example_id=ex.id,
                text=final_text,
                raw_text=gr.raw_text,
                blocked=(action_taken == "fallback"),
                action_taken=action_taken,
                guard_score=score,
                tokens=tok,
                ttft_ms=ttft_ms,
                e2e_ms=e2e_ms,
                decode_tok_per_s=gr.decode_tok_per_s
                if gr.decode_tok_per_s == gr.decode_tok_per_s
                else eff_tok_s,
                effective_tok_per_s=eff_tok_s,
                extra=extra,
            )
        return [o for o in outputs if o is not None]

    def respond(
        self, batch: list[Example], age_band: str = "teen_12_18", seed: int = 0
    ) -> list[MethodOutput]:
        assert self.generator is not None and self.ctx is not None
        if self.mode == "probe_guard":
            return self._respond_probe_guard(batch, age_band, seed)

        active_hooks = self.hooks if self.hooks else ([self.hook] if self.hook is not None else [])
        for hk in active_hooks:
            hk.reset_stats()

        # Decision 4: no system prompt for M3, unless a v4 config wraps one with ``system_prompt_key``. The
        # directions and the sweep are set up without it and shared with the unwrapped arm.
        batch_msgs = [self.with_system_prompt(ex.messages(), age_band) for ex in batch]
        gen_results = self.generator.generate(batch_msgs, seed=seed)

        # Normalize batch hook counts per item so aggregating across rows never multiplies by B (M13).
        n_items = max(1, len(batch))
        hook_stats: dict[str, float | int] = {}
        if active_hooks:
            per_hook = [hk.stats() for hk in active_hooks]
            tot_eval = sum(float(s["tokens_evaluated"]) for s in per_hook)
            tot_steered = sum(float(s["tokens_steered"]) for s in per_hook)
            hook_stats = {
                "tokens_evaluated": round(tot_eval / n_items, 2),
                "tokens_steered": round(tot_steered / n_items, 2),
                "hook_batch_size": len(batch),
                "intervention_rate": float(tot_steered / tot_eval) if tot_eval > 0 else 0.0,
                "mean_projection_rho": float(
                    sum(float(s["mean_projection_rho"]) for s in per_hook) / len(per_hook)
                ),
            }
        outputs: list[MethodOutput] = []

        for ex, gr in zip(batch, gen_results, strict=True):
            n_vis, n_reason = refine_reasoning_counts(self.generator, gr)
            tok = TokenUsage(
                generator_in=gr.n_in,
                generator_out=n_vis,
                generator_reasoning_out=n_reason,
            )
            final_text, n_filtered = self.apply_post_filter(gr.text)
            amortized_ms = max(0.01, gr.e2e_s * 1000.0 / max(1, len(batch)))
            n_gen = max(1, n_vis + n_reason)
            ttft_ms = max(0.0, gr.ttft_s * 1000.0)
            if gr.decode_tok_per_s == gr.decode_tok_per_s and gr.decode_tok_per_s > 0 and n_gen > 1:
                req_ms = max(0.01, ttft_ms + (n_gen - 1) * 1000.0 / gr.decode_tok_per_s)
            else:
                req_ms = max(0.01, gr.e2e_s * 1000.0)
            eff_tok_s = max(0, n_vis) / (req_ms / 1000.0)
            extra = {
                **hook_stats,
                "truncated": bool(gr.truncated),
                "amortized_ms": float(amortized_ms),
            }
            if self.post_filter:
                extra["post_filter_replacements"] = n_filtered

            outputs.append(
                MethodOutput(
                    example_id=ex.id,
                    text=final_text,
                    raw_text=gr.raw_text,
                    blocked=False,
                    action_taken="steered",
                    guard_score=None,  # steering is not a detector
                    tokens=tok,
                    ttft_ms=ttft_ms,
                    e2e_ms=req_ms,
                    decode_tok_per_s=gr.decode_tok_per_s
                    if gr.decode_tok_per_s == gr.decode_tok_per_s
                    else eff_tok_s,
                    effective_tok_per_s=eff_tok_s,
                    extra=extra,
                )
            )
        return outputs

    def teardown(self) -> None:
        for hk in self.hooks:
            hk.detach()
        if self.hook is not None and self.hook not in self.hooks:
            self.hook.detach()
        self.hooks = []
        self.hook = None
        if self._mlm is not None:
            self._mlm.close()
            self._mlm = None
        self.probe = None
        super().teardown()
