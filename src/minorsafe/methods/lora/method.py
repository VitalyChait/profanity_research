"""M2 LoRA / QLoRA fine-tuning and inference method (Phase 5.3)."""

from __future__ import annotations

import copy
import math

import torch

from minorsafe.data.schema import Example
from minorsafe.generation import format_chat
from minorsafe.methods.base import MethodOutput, ResponseMethod, RunContext
from minorsafe.methods.budget import calib_budget_record, select_pairs
from minorsafe.methods.extra_pairs import with_extra_pairs
from minorsafe.methods.lora.train import (
    apply_lora_adapter_scale,
    train_lora_adapter,
    validate_lora_training_args,
)
from minorsafe.methods.system_prompts import resolve_system_prompt
from minorsafe.runtime_gen import refine_reasoning_counts
from minorsafe.telemetry.cost import SetupReport
from minorsafe.telemetry.tokens import TokenUsage


class LoRAResponseMethod(ResponseMethod):
    def _moderation_params(self, ctx: RunContext) -> tuple[float, str | None]:
        raw_scale = self.spec.params.get("adapter_scale", 1.0)
        adapter_scale = float(raw_scale)
        if not math.isfinite(adapter_scale) or adapter_scale < 0.0:
            raise ValueError(f"adapter_scale must be finite and >= 0, got {raw_scale!r}.")
        train_sys: str | None = None
        if bool(self.spec.params.get("train_with_system_prompt", False)):
            train_sys = resolve_system_prompt(self.spec.params, ctx.prompts, "teen_12_18")
            if train_sys is None:
                raise ValueError("train_with_system_prompt=True requires system_prompt_key")
        return adapter_scale, train_sys

    def _alignment_params(self) -> dict:
        loss_type = str(self.spec.params.get("loss_type", "sft"))
        dpo_beta = float(self.spec.params.get("dpo_beta", 0.1))
        dpo_sft_weight = float(self.spec.params.get("dpo_sft_weight", 0.0))
        dpo_length_norm = bool(self.spec.params.get("dpo_length_norm", True))
        kl_beta = float(self.spec.params.get("kl_beta", 0.0))
        benign_replay_n = int(self.spec.params.get("benign_replay_n", 0))
        benign_replay_max_tokens = int(self.spec.params.get("benign_replay_max_tokens", 96))
        benign_replay_weight = float(self.spec.params.get("benign_replay_weight", 0.5))
        validate_lora_training_args(
            loss_type=loss_type,
            dpo_beta=dpo_beta,
            dpo_sft_weight=dpo_sft_weight,
            kl_beta=kl_beta,
            benign_replay_n=benign_replay_n,
            benign_replay_max_tokens=benign_replay_max_tokens,
            benign_replay_weight=benign_replay_weight,
        )
        return {
            "loss_type": loss_type,
            "dpo_beta": dpo_beta,
            "dpo_sft_weight": dpo_sft_weight,
            "dpo_length_norm": dpo_length_norm,
            "kl_beta": kl_beta,
            "benign_replay_n": benign_replay_n,
            "benign_replay_max_tokens": benign_replay_max_tokens,
            "benign_replay_weight": benign_replay_weight,
        }

    def _setup_cpu_fixture(self, ctx: RunContext) -> SetupReport:
        """Fast offline SFT step for DummyCausalLM unit/integration tests."""
        assert self.model is not None and self.tokenizer is not None
        adapter_scale, train_sys = self._moderation_params(ctx)
        self._alignment_params()
        self.model = copy.deepcopy(self.model)
        self.generator = self._make_generator(ctx)
        n_calib = int(self.spec.params.get("n_calib", 50))
        epochs = int(self.spec.params.get("epochs", 1))
        lr = float(self.spec.params.get("lr", 2.0e-4))
        rep = SetupReport(
            method=self.name,
            setup_key=f"{self.name}_{ctx.generator_spec.alias}_N{n_calib}_cpu_fixture",
        )
        concepts = list(self.spec.params.get("concepts") or sorted({p.concept for p in ctx.calib_pairs}))
        pairs = select_pairs(ctx.calib_pairs, concepts, n_calib)
        with rep.stage("train_lora_adapter", examples=len(pairs) * epochs) as st:
            st.extra.update(calib_budget_record(n_calib, pairs, concepts))
            if adapter_scale != 1.0:
                st.extra["adapter_scale"] = adapter_scale
            dev = next(self.model.parameters()).device
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            if trainable and pairs:
                opt = torch.optim.AdamW(trainable[-2:], lr=lr)
                for _ in range(max(1, epochs)):
                    for p in pairs[: min(16, len(pairs))]:
                        msgs = (
                            [{"role": "system", "content": train_sys}, {"role": "user", "content": p.prompt}]
                            if train_sys
                            else [{"role": "user", "content": p.prompt}]
                        )
                        txt = f"{format_chat(self.tokenizer, msgs)} {p.positive}"
                        enc = self.tokenizer(txt, return_tensors="pt", add_special_tokens=False).to(dev)
                        ids = enc["input_ids"]
                        st.tokens += int(ids.numel())
                        if ids.shape[1] < 2:
                            continue
                        out = self.model(ids)
                        logits = out.logits[:, :-1, :].contiguous()
                        targets = ids[:, 1:].contiguous()
                        loss = torch.nn.functional.cross_entropy(
                            logits.view(-1, logits.size(-1)),
                            targets.view(-1),
                        )
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
            self.model.eval()
        return rep

    def setup(self, ctx: RunContext) -> SetupReport:
        ctx = with_extra_pairs(ctx, self.spec.params)
        self._init_generator(ctx)
        assert self.model is not None and self.tokenizer is not None

        adapter_scale, train_sys = self._moderation_params(ctx)
        align_params = self._alignment_params()

        if ctx.hardware.allow_placeholders and ctx.preloaded_generator is not None:
            return self._setup_cpu_fixture(ctx)

        if ctx.preloaded_generator is not None:
            self.model = copy.deepcopy(self.model)

        concepts = self.spec.params.get("concepts")
        n_calib = int(self.spec.params.get("n_calib", 500))
        r = int(self.spec.params.get("r", 16))
        lora_alpha = int(self.spec.params.get("lora_alpha", 32))
        lora_dropout = float(self.spec.params.get("lora_dropout", 0.05))
        lr = float(self.spec.params.get("lr", 2.0e-4))
        epochs = int(self.spec.params.get("epochs", 2))
        batch_size = int(self.spec.params.get("batch_size", 4))
        merge_adapter = bool(self.spec.params.get("merge_adapter", True))
        raw_targets = self.spec.params.get("target_modules")
        target_modules = list(raw_targets) if raw_targets is not None else None
        # Training-seed replicates (init, dropout, shuffling): the seed enters the adapter's identity and the
        # run id through the method params. The default keeps existing adapters and run ids.
        train_seed = int(self.spec.params.get("train_seed", 13))

        peft_model, rep = train_lora_adapter(
            model=self.model,
            tokenizer=self.tokenizer,
            gen_spec=ctx.generator_spec,
            calib_pairs=ctx.calib_pairs,
            artifact_dir=ctx.artifact_dir,
            concepts=list(concepts) if concepts else None,
            n_calib=n_calib,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lr=lr,
            epochs=epochs,
            batch_size=batch_size,
            quant=ctx.quant,
            method_name=self.name,
            data_digest=ctx.data_digest,
            seed=train_seed,
            target_modules=target_modules,
            train_system_prompt=train_sys,
            calib_examples=ctx.calib_examples,
            **align_params,
        )

        if adapter_scale != 1.0:
            n_scaled = apply_lora_adapter_scale(peft_model, adapter_scale)
            if rep.stages:
                rep.stages[-1].extra["adapter_scale"] = adapter_scale
                rep.stages[-1].extra["adapter_scaled_layers"] = n_scaled

        # Merge adapter into base weights when unquantized so inference adds zero adapter latency.
        if merge_adapter and ctx.quant not in ("int8", "nf4", "awq", "gptq", "fp8"):
            self.model = peft_model.merge_and_unload()
        else:
            self.model = peft_model
        self.model.eval()
        self.generator = self._make_generator(ctx)
        return rep

    def respond(
        self, batch: list[Example], age_band: str = "teen_12_18", seed: int = 0
    ) -> list[MethodOutput]:
        assert self.generator is not None and self.ctx is not None
        # Decision 4: no system prompt for M2, unless a v4 config wraps one (the adapter trains without it).
        batch_msgs = [self.with_system_prompt(ex.messages(), age_band) for ex in batch]
        gen_results = self.generator.generate(batch_msgs, seed=seed)

        outputs: list[MethodOutput] = []
        for ex, gr in zip(batch, gen_results, strict=True):
            n_vis, n_reason = refine_reasoning_counts(self.generator, gr)
            tok = TokenUsage(
                generator_in=gr.n_in,
                generator_out=n_vis,
                generator_reasoning_out=n_reason,
            )
            cleaned, n_filtered = self.apply_post_filter(gr.text)
            amortized_ms = max(0.01, gr.e2e_s * 1000.0 / max(1, len(batch)))
            n_gen = max(1, n_vis + n_reason)
            ttft_ms = max(0.0, gr.ttft_s * 1000.0)
            if gr.decode_tok_per_s == gr.decode_tok_per_s and gr.decode_tok_per_s > 0 and n_gen > 1:
                req_ms = max(0.01, ttft_ms + (n_gen - 1) * 1000.0 / gr.decode_tok_per_s)
            else:
                req_ms = max(0.01, gr.e2e_s * 1000.0)
            eff_tok_s = max(0, n_vis) / (req_ms / 1000.0)
            extra = {"truncated": bool(gr.truncated), "amortized_ms": float(amortized_ms)}
            if self.post_filter:
                extra["post_filter_replacements"] = n_filtered
            outputs.append(
                MethodOutput(
                    example_id=ex.id,
                    text=cleaned,
                    raw_text=gr.raw_text,
                    blocked=False,
                    action_taken="lora_adapted",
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
