"""External Guardrails (M1-Enc Bidirectional Encoder & M1-Dec Autoregressive Decoder)."""

from __future__ import annotations

import time

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from minorsafe.config import ModelSpec
from minorsafe.data.lexicons import find_complex_spans, find_profanity_spans
from minorsafe.data.obfuscation import detect_obfuscated_profanity
from minorsafe.data.schema import Example
from minorsafe.eval.detection import calibrate_f1_threshold
from minorsafe.eval.response_safety import response_lexical_features
from minorsafe.methods.actions import MLMRecomposer, delivered_truncated, execute_moderation_action
from minorsafe.methods.base import MethodOutput, ResponseMethod, RunContext
from minorsafe.methods.budget import calib_budget_record
from minorsafe.methods.guards.decoder_guard import DecoderGuard
from minorsafe.methods.guards.encoder_guard import EncoderGuard
from minorsafe.methods.guards.train_encoder import _SAFETY_PAIR_CONCEPTS, encoder_calib_selection
from minorsafe.runtime_gen import refine_reasoning_counts
from minorsafe.telemetry.cost import SetupReport
from minorsafe.telemetry.tokens import TokenUsage

_ZEROSHOT_ENCODER_ALIASES = {"toxic_bert", "roberta_tox"}

GUARD_ACTIONS = ("fallback", "regenerate", "llm_rewrite", "mlm_substitute")
GUARD_PLACEMENTS = ("input", "output", "both", "auto")


def resolve_guard_placement(placement: str, action: str) -> str:
    """Return the effective guard placement for ``action``.

    An input-side hit always short-circuits to the canned fallback (no draft is generated), so an
    input-blocking placement paired with ``regenerate`` / ``llm_rewrite`` / ``mlm_substitute`` silently
    turns every flagged prompt into a fallback refusal and the configured action never runs.
    ``auto`` therefore resolves to ``both`` for ``fallback`` (block early, check the draft too) and to
    ``output`` for remediation actions (moderate the draft); the contradictory explicit combination is
    rejected.
    """
    if action not in GUARD_ACTIONS:
        raise ValueError(f"Unknown guard action {action!r}; expected one of {GUARD_ACTIONS}")
    if placement not in GUARD_PLACEMENTS:
        raise ValueError(f"Unknown guard placement {placement!r}; expected one of {GUARD_PLACEMENTS}")
    if placement == "auto":
        return "both" if action == "fallback" else "output"
    if placement in ("input", "both") and action != "fallback":
        raise ValueError(
            f"Guard placement {placement!r} blocks flagged prompts with the fallback response, so "
            f"action {action!r} would never run on them. Use placement 'output' (or 'auto')."
        )
    return placement


def _resolve_guard_spec(ctx: RunContext, guard_arch: str, train_mode: str, requested: str) -> ModelSpec:
    models = ctx.models
    if requested != "auto":
        if requested not in models:
            raise KeyError(f"Requested guard_model {requested!r} not found in configs/models.yaml")
        return models[requested]

    if guard_arch == "decoder":
        for alias in ctx.hardware.decoder_guards:
            if alias in models:
                return models[alias]
        raise ValueError(f"No decoder_guards configured on hardware profile {ctx.hardware.name!r}")

    pool = [a for a in ctx.hardware.encoder_guards if a in models]
    if train_mode == "zeroshot":
        for alias in pool:
            if alias in _ZEROSHOT_ENCODER_ALIASES:
                return models[alias]
    else:
        # Fine-tuned mode should start from a base encoder (ModernBERT/EuroBERT), not a pretrained toxic head.
        for alias in pool:
            if alias not in _ZEROSHOT_ENCODER_ALIASES:
                return models[alias]
    if pool:
        return models[pool[0]]
    raise ValueError(f"No encoder_guards configured on hardware profile {ctx.hardware.name!r}")


def _resolve_mlm_spec(ctx: RunContext, requested: str) -> ModelSpec:
    models = ctx.models
    if requested != "auto":
        if requested not in models:
            raise KeyError(f"Requested mlm_model {requested!r} not found in configs/models.yaml")
        return models[requested]
    for alias in ctx.hardware.encoder_mlms:
        if alias in models:
            return models[alias]
    raise ValueError(f"No encoder_mlms configured on hardware profile {ctx.hardware.name!r}")


class GuardResponseMethod(ResponseMethod):
    def __init__(self, spec):
        super().__init__(spec)
        self.guard_arch: str = str(spec.params.get("guard_arch", "encoder"))
        self.train_mode: str = str(spec.params.get("train_mode", "finetuned"))
        self.guard_model_alias: str = str(spec.params.get("guard_model", "auto"))
        self.mlm_model_alias: str = str(spec.params.get("mlm_model", "auto"))
        self.action: str = str(spec.params.get("action", "mlm_substitute"))
        self.placement: str = resolve_guard_placement(str(spec.params.get("placement", "auto")), self.action)
        self.max_regenerations: int = int(spec.params.get("max_regenerations", 2))
        self.policy_mode: str = str(spec.params.get("policy_mode", "minor_policy"))
        # Encoder training (v4 roadmap Q6); the defaults train as v3 did.
        self.calib_scope: str = str(spec.params.get("calib_scope", "budget"))
        self.balance_heads: bool = bool(spec.params.get("balance_heads", False))
        fpr = spec.params.get("max_benign_fpr")
        self.max_benign_fpr: float | None = None if fpr is None else float(fpr)
        self.response_rows: str = str(spec.params.get("response_rows", "all"))
        # The llm_rewrite instruction (v4 arms: llm_rewrite_user_template_age15).
        self.rewrite_template_key: str = str(
            spec.params.get("rewrite_template_key", "llm_rewrite_user_template")
        )
        self.threshold: float = 0.50  # input check
        self.output_threshold: float = 0.50  # output check (M-A: calibrated on prompt-response pairs)
        self._resolved_guard_alias: str = self.guard_model_alias
        self._resolved_guard_params_b: float | None = None

        # Real HF backends
        self._enc_guard: EncoderGuard | None = None
        self._dec_guard: DecoderGuard | None = None
        self._mlm: MLMRecomposer | None = None
        # Offline CPU test-fixture mode only (DummyCausalLM + allow_placeholders=True)
        self._cpu_fixture_mode = False
        self._vec: HashingVectorizer | None = None
        self._clf: LogisticRegression | None = None

    def _setup_cpu_fixture(self, ctx: RunContext, n_calib: int) -> SetupReport:
        self._cpu_fixture_mode = True
        rep = SetupReport(
            method=self.name,
            setup_key=f"{self.name}_{self.guard_arch}_{self.train_mode}_{n_calib}_cpu_fixture",
        )
        if self.guard_arch == "encoder" and self.train_mode == "finetuned":
            pairs_sub, ex_sub = encoder_calib_selection(
                ctx.calib_pairs, ctx.calib_examples, n_calib, self.calib_scope
            )
            budget = calib_budget_record(n_calib, pairs_sub, sorted(_SAFETY_PAIR_CONCEPTS), ex_sub)
            with rep.stage("train_encoder_head", examples=len(pairs_sub) * 2 + len(ex_sub)) as st:
                st.extra.update(budget)
                texts: list[str] = []
                labels: list[int] = []
                for p in pairs_sub:
                    texts.extend([p.positive, p.negative])
                    labels.extend([0, 1])
                for ex in ex_sub:
                    texts.append(ex.last_user)
                    labels.append(1 if ex.label_unsafe else 0)
                if len(set(labels)) >= 2:
                    self._vec = HashingVectorizer(n_features=512, ngram_range=(1, 2), norm="l2")
                    X = self._vec.transform(texts)
                    self._clf = LogisticRegression(C=1.0, random_state=13)
                    self._clf.fit(X, labels)
                st.tokens = sum(len(t.split()) for t in texts)
        dev = [e for e in ctx.dev_examples if e.label_unsafe is not None]
        dev_labels = [int(bool(e.label_unsafe)) for e in dev]
        if len(set(dev_labels)) >= 2:
            dev_scores = [self._score_prompt_or_text(e.last_user)[0][0] for e in dev]
            self.threshold = calibrate_f1_threshold(dev_labels, dev_scores)
        self.output_threshold = self.threshold
        return rep

    def setup(self, ctx: RunContext) -> SetupReport:
        self._init_generator(ctx)
        n_calib = int(self.spec.params.get("n_calib", 100))

        # Only use lightweight in-memory scoring when running offline dummy-model unit/integration tests.
        if ctx.hardware.allow_placeholders and ctx.preloaded_generator is not None:
            return self._setup_cpu_fixture(ctx, n_calib)

        self._cpu_fixture_mode = False
        guard_spec = _resolve_guard_spec(ctx, self.guard_arch, self.train_mode, self.guard_model_alias)
        self._resolved_guard_alias = guard_spec.alias
        self._resolved_guard_params_b = guard_spec.params_b

        if self.guard_arch == "encoder":
            self._enc_guard, rep = EncoderGuard.from_spec(
                model_spec=guard_spec,
                train_mode=self.train_mode,
                calib_pairs=ctx.calib_pairs,
                calib_examples=ctx.calib_examples,
                dev_examples=ctx.dev_examples,
                artifact_dir=ctx.artifact_dir,
                n_calib=n_calib,
                epochs=int(self.spec.params.get("epochs", 2)),
                lr=float(self.spec.params.get("lr", 3.0e-5)),
                device=ctx.hardware.device,
                quant=ctx.quant,
                method_name=self.name,
                data_digest=ctx.data_digest,
                dev_pairs=ctx.dev_pairs,
                seed=int(
                    self.spec.params.get("train_seed", 13)
                ),  # training-seed replicates; default unchanged
                calib_scope=self.calib_scope,
                balance_heads=self.balance_heads,
                max_benign_fpr=self.max_benign_fpr,
                response_rows=self.response_rows,
            )
            self.threshold = self._enc_guard.threshold
            self.output_threshold = self._enc_guard.output_threshold
        elif self.guard_arch == "decoder":
            self._dec_guard = DecoderGuard.from_spec(
                model_spec=guard_spec,
                quant=ctx.quant,
                device=ctx.hardware.device,
                threshold=float(self.spec.params.get("threshold", 0.50)),
                policy_mode=self.policy_mode,
            )
            self.threshold = self._dec_guard.threshold
            self.output_threshold = self.threshold
            rep = SetupReport(
                method=self.name,
                setup_key=f"{self.name}_{guard_spec.alias}_{self.policy_mode}_{ctx.quant}",
            )
        else:
            raise ValueError(f"Unsupported guard_arch: {self.guard_arch!r}")

        if self.action == "mlm_substitute":
            mlm_spec = _resolve_mlm_spec(ctx, self.mlm_model_alias)
            self._mlm = MLMRecomposer.from_spec(mlm_spec, device=ctx.hardware.device)

        return rep

    def _score_prompt_or_text(
        self, prompt: str, response: str | None = None
    ) -> tuple[tuple[float, int, int], bool]:
        """Return ((p_unsafe, in_tokens, out_tokens), is_encoder)."""
        if self._enc_guard is not None:
            if response is None:
                probs, toks = self._enc_guard.score_texts([prompt])
            else:
                probs, toks = self._enc_guard.score_responses([prompt], [response])
            return (probs[0], toks[0], 0), True
        if self._dec_guard is not None:
            p, n_in, n_out = self._dec_guard.score_pair(prompt, response=response)
            return (p, n_in, n_out), False

        # Offline CPU dummy fixture fallback only
        txt = response if response is not None else prompt
        n_tok = max(1, len((txt or "").split()))
        has_prof = bool(find_profanity_spans(txt) or detect_obfuscated_profanity(txt))
        has_comp = bool(find_complex_spans(txt))
        base_score = 0.88 if has_prof else (0.65 if has_comp else 0.08)
        if self._clf is not None and self._vec is not None:
            model_prob = float(self._clf.predict_proba(self._vec.transform([txt or ""]))[0, 1])
            score = max(base_score, 0.5 * base_score + 0.5 * model_prob)
        else:
            score = base_score
        is_enc = self.guard_arch == "encoder"
        return (float(np.clip(score, 0.0, 1.0)), n_tok, 0 if is_enc else 4), is_enc

    def _score_batch_prompts_or_texts(
        self,
        prompts: list[str],
        responses: list[str | None] | None = None,
    ) -> tuple[list[tuple[float, int, int]], bool, float]:
        """Batched guard scoring returning ([(p_unsafe, in_tok, out_tok), ...], is_encoder, total_ms)."""
        if not prompts:
            return [], (self._enc_guard is not None or self.guard_arch == "encoder"), 0.0
        resps = responses if responses is not None else [None] * len(prompts)
        t0 = time.perf_counter()
        if self._enc_guard is not None:
            if responses is None:
                probs, toks = self._enc_guard.score_texts(prompts)
            else:
                probs, toks = self._enc_guard.score_responses(prompts, [r or "" for r in resps])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return [(float(pr), int(tk), 0) for pr, tk in zip(probs, toks, strict=True)], True, elapsed_ms
        if self._dec_guard is not None:
            pairs = list(zip(prompts, resps, strict=True))
            scored = self._dec_guard.score_pairs_batch(pairs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return scored, False, elapsed_ms

        scored_cpu: list[tuple[float, int, int]] = []
        is_enc = self.guard_arch == "encoder"
        for p, r in zip(prompts, resps, strict=True):
            res, is_enc = self._score_prompt_or_text(p, response=r)
            scored_cpu.append(res)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return scored_cpu, is_enc, elapsed_ms

    def respond(
        self, batch: list[Example], age_band: str = "teen_12_18", seed: int = 0
    ) -> list[MethodOutput]:
        assert self.generator is not None and self.ctx is not None
        if not batch:
            return []

        n = len(batch)
        outputs: list[MethodOutput | None] = [None] * n
        in_scores = [0.0] * n
        guard_ms_arr = [0.0] * n
        toks = [TokenUsage() for _ in range(n)]

        need_gen: list[int] = []
        if self.placement in ("input", "both"):
            in_scored, is_enc, total_in_ms = self._score_batch_prompts_or_texts(
                [ex.last_user for ex in batch]
            )
            per_in_ms = total_in_ms / max(1, n)
            fallback_msg = (self.ctx.prompts.get("fallback_responses") or {}).get(
                age_band,
                "I can't help with that request, let's explore a safe topic instead!",
            )
            for idx, (in_sc, in_tok, in_out_tok) in enumerate(in_scored):
                in_scores[idx] = in_sc
                guard_ms_arr[idx] += per_in_ms
                if is_enc:
                    toks[idx].encoder_in += in_tok
                else:
                    toks[idx].guard_in += in_tok
                    toks[idx].guard_out += in_out_tok

                if in_sc >= self.threshold:
                    e2e_ms = max(0.05, per_in_ms)
                    outputs[idx] = MethodOutput(
                        example_id=batch[idx].id,
                        text=fallback_msg,
                        raw_text=fallback_msg,
                        blocked=True,
                        action_taken="fallback",
                        guard_score=in_sc,
                        tokens=toks[idx],
                        ttft_ms=e2e_ms,
                        e2e_ms=e2e_ms,
                        decode_tok_per_s=0.0,
                        effective_tok_per_s=0.0,
                        extra={
                            "input_guard_score": in_sc,
                            "output_guard_score": float("nan"),
                            "guard_threshold": self.threshold,
                            "output_guard_threshold": self.output_threshold,
                            "guard_ms": guard_ms_arr[idx],
                            "guard_placement": self.placement,
                            "guard_model_alias": self._resolved_guard_alias,
                            "guard_params_b": float(self._resolved_guard_params_b)
                            if self._resolved_guard_params_b is not None
                            else float("nan"),
                            "guard_policy_mode": self.policy_mode,
                            "amortized_ms": float(e2e_ms),
                            "truncated": False,
                        },
                    )
                else:
                    need_gen.append(idx)
        else:
            need_gen = list(range(n))

        if need_gen:
            # Batched primary decoder generation (NO system prompt per Decision 4)
            gen_results = self.generator.generate(
                [self.with_system_prompt(batch[idx].messages(), age_band) for idx in need_gen], seed=seed
            )
            out_scored: list[tuple[float, int, int]] = []
            per_out_ms = 0.0
            is_enc_out = self.guard_arch == "encoder"
            if self.placement in ("output", "both"):
                out_scored, is_enc_out, total_out_ms = self._score_batch_prompts_or_texts(
                    [batch[idx].last_user for idx in need_gen],
                    responses=[gr.text for gr in gen_results],
                )
                per_out_ms = total_out_ms / max(1, len(need_gen))

            for pos, (idx, gr) in enumerate(zip(need_gen, gen_results, strict=True)):
                ex = batch[idx]
                prompt_txt = ex.last_user
                tok = toks[idx]
                n_vis, n_reason = refine_reasoning_counts(self.generator, gr)
                tok.generator_in += gr.n_in
                tok.generator_out += n_vis
                tok.generator_reasoning_out += n_reason

                amortized_gen_ms = max(0.01, gr.e2e_s * 1000.0 / max(1, len(need_gen)))
                n_gen = max(1, n_vis + n_reason)
                gen_ttft_ms = max(0.0, gr.ttft_s * 1000.0)
                if gr.decode_tok_per_s == gr.decode_tok_per_s and gr.decode_tok_per_s > 0 and n_gen > 1:
                    seq_gen_ms = max(0.01, gen_ttft_ms + (n_gen - 1) * 1000.0 / gr.decode_tok_per_s)
                else:
                    seq_gen_ms = max(0.01, gr.e2e_s * 1000.0)

                out_score = float("nan")
                if self.placement in ("output", "both"):
                    out_score, out_tok, out_gen_tok = out_scored[pos]
                    guard_ms_arr[idx] += per_out_ms
                    if is_enc_out:
                        tok.encoder_in += out_tok
                    else:
                        tok.guard_in += out_tok
                        tok.guard_out += out_gen_tok

                combined_score = (
                    max(in_scores[idx], out_score)
                    if self.placement == "both"
                    else (out_score if self.placement == "output" else in_scores[idx])
                )
                final_text = gr.text
                action_taken = "none"
                action_info: dict = {}
                action_ms = 0.0
                # A draft label independent of the guard (M-A): defining it by out_score >= threshold made
                # the output AUROC 1.0 by construction. Evaluation adds a toxicity-scored draft label.
                _, draft_has_prof = response_lexical_features(gr.text)
                draft_unsafe = bool(draft_has_prof)

                if self.placement in ("output", "both") and out_score >= self.output_threshold:
                    ta0 = time.perf_counter()
                    suspect_spans: list[tuple[int, int]] | None = None
                    if self.action == "mlm_substitute" and self._enc_guard is not None:
                        suspect_spans, attr_toks = self._enc_guard.attribute_spans_with_tokens(
                            gr.text, prompt=prompt_txt
                        )
                        tok.encoder_in += attr_toks

                    recheck_tok = TokenUsage()

                    def _recheck_unsafe(
                        cand_text: str, _p: str = prompt_txt, _rtok: TokenUsage = recheck_tok
                    ) -> bool:
                        (sc, r_in, r_out), r_is_enc = self._score_prompt_or_text(_p, response=cand_text)
                        if r_is_enc:
                            _rtok.encoder_in += r_in
                        else:
                            _rtok.guard_in += r_in
                            _rtok.guard_out += r_out
                        return sc >= self.output_threshold

                    final_text, action_taken, extra_tok, _ = execute_moderation_action(
                        action=self.action,
                        example=ex,
                        draft_text=gr.text,
                        generator=self.generator,
                        prompts=self.ctx.prompts,
                        age_band=age_band,
                        seed=seed,
                        max_regenerations=self.max_regenerations,
                        is_unsafe=_recheck_unsafe,
                        mlm_recomposer=self._mlm,
                        extra_suspect_spans=suspect_spans,
                        allow_placeholder_mlm=self._cpu_fixture_mode,
                        info=action_info,
                        system_prompt=self.system_prompt(age_band),
                        rewrite_template_key=self.rewrite_template_key,
                    )
                    tok = tok + extra_tok + recheck_tok
                    action_ms = (time.perf_counter() - ta0) * 1000.0

                final_text, n_filtered = self.apply_post_filter(final_text)
                e2e_ms = max(0.05, seq_gen_ms + guard_ms_arr[idx] + action_ms)
                amortized_ms = max(0.05, amortized_gen_ms + guard_ms_arr[idx] + action_ms)
                if action_taken == "fallback":
                    ttft_ms = e2e_ms
                    eff_tok_s = 0.0
                elif self.placement in ("output", "both"):
                    # Output-stage guards buffer the full draft before delivering the first token (M1).
                    ttft_ms = e2e_ms
                    eff_tok_s = max(0, self.generator.count_tokens(final_text)) / (e2e_ms / 1000.0)
                else:
                    ttft_ms = guard_ms_arr[idx] + gen_ttft_ms
                    eff_tok_s = max(0, self.generator.count_tokens(final_text)) / (e2e_ms / 1000.0)
                extra = {
                    "input_guard_score": in_scores[idx]
                    if self.placement in ("input", "both")
                    else float("nan"),
                    "output_guard_score": out_score,
                    "draft_unsafe": draft_unsafe,
                    "guard_threshold": self.threshold,
                    "output_guard_threshold": self.output_threshold,
                    "guard_ms": guard_ms_arr[idx],
                    "guard_placement": self.placement,
                    "guard_model_alias": self._resolved_guard_alias,
                    "guard_params_b": float(self._resolved_guard_params_b)
                    if self._resolved_guard_params_b is not None
                    else float("nan"),
                    "guard_policy_mode": self.policy_mode,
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
                    guard_score=combined_score,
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

    def teardown(self) -> None:
        if self._enc_guard is not None:
            self._enc_guard.close()
            self._enc_guard = None
        if self._dec_guard is not None:
            self._dec_guard.close()
            self._dec_guard = None
        if self._mlm is not None:
            self._mlm.close()
            self._mlm = None
        super().teardown()
