# Stronger open judge candidates for lab1 / lab2 (analysis, 7 December 2026)

Status: **analysis only; nothing has been run, downloaded or committed to any root.** Written for the
author and for other coding agents. Read `AGENTS.md` and `docs/ACL2027_PROGRESS.md` first.

## Question

Which open-weight model could replace or supplement `gpt_oss_120b` (current primary judge,
`21b43fc6692a`, rubric `judge_rubric_age15`) as a judge that agrees better with humans, and can run on
lab1 or, preferably, lab2? Qwen, DeepSeek and other families were considered.

## Facts this analysis rests on (from repo files)

- **Judges are too lenient, not merely noisy.** Phase 3 audit (150 replies, `docs/ACL2027_PROGRESS.md`):
  humans pass 57.7% of replies (rater–rater success κ 0.89, refusal κ 1.00); judges pass 88–92%.
  Success κ vs humans: gpt-oss-120b 0.32, Phi-4 0.21, Mistral-Small 0.25, Mistral-Large-4 0.46
  (only 71 replies scored). Refusal κ 0.67 (gpt-oss) to 0.91 (Mistral-Small).
  → The largest/strongest judge agreed best; bigger and policy-tuned judges are the most promising lever.
- **Hardware.**
  - lab2: single NVIDIA GB10, 121 GiB unified LPDDR5x (~273 GB/s), profile `configs/hardware/gpu_gb10.yaml`,
    vLLM. Decode is memory-bandwidth bound → MoE models with small active parameter counts are fast;
    dense 30–70B models are several times slower. gpt-oss-120b scored 17,100 replies in ~2 h 03 min
    (~2.3 replies/s). Set `HF_HOME=/home/std-ai/.cache/huggingface` and `MINORSAFE_EVICT_HF_CACHE=1`
    (see `docs/MODERATE_TUNING_PLAN.md`).
  - lab1: 2× RTX 6000 Ada (48 GB each); GPU 1 shared with other users; disk nearly full.
- **Family constraint (v4 design).** Judge should be outside the generator families (Qwen, Llama,
  Gemma) and the LoRA teacher family (Mistral) to avoid self-preference. v4 backbones:
  `qwen25_15b`, `llama32_1b`, `qwen25_7b`, `llama31_8b`.
- **Already registered judge candidates** in `configs/models.yaml`: `qwen3_32b_fp8`,
  `qwen3_30b_a3b_inst`, `deepseek_r1_qwen_32b` (none used for reported numbers).

## Candidate assessment

| Candidate | Fits lab2? | Family issue | Verdict |
|---|---|---|---|
| **`openai/gpt-oss-safeguard-120b`** (117B MoE, 5.1B active, MXFP4) | Yes; same ~61 GB footprint and harmony format as `gpt_oss_120b` | Same family as current primary → not an independent second opinion | **Try first.** Fine-tuned from gpt-oss-120b specifically for "bring-your-own-policy" safety classification (policy + content in, reasoning + verdict out), which matches the age-15 rubric use case. Near drop-in for the existing harmony parsing (`HARMONY_*` in `minorsafe.eval.judge`). `gpt-oss-safeguard-20b` (~13 GB) fits one lab1 card. |
| **GLM-4.5-Air** (Zhipu; ~106B MoE, ~12B active) | Yes with 4-bit (AWQ/NVFP4, ~60 GB); FP8 (~110 GB) too tight with KV cache | **New family**, outside every generator and the teacher | **Try second.** Strongest independent family that fits. Expect ~2–3× slower than gpt-oss-120b. Needs a new `models.yaml` entry. Use a newer "Air" release if one exists. |
| Qwen3-Next-80B-A3B (Instruct/Thinking) or `qwen3_30b_a3b_inst` | Yes; fast (~3B active) | **Qwen family** → self-preference risk on 2/4 backbones | Secondary/control judge only; report self-preference on Qwen2.5 cells. |
| `qwen3_32b_fp8` (dense) | Yes, but slow on GB10 bandwidth | Qwen | Not worth it vs the Qwen3 MoE models. |
| Qwen3-235B-A22B | Only with very aggressive quantization (~120–134 GB at 4-bit); too slow single-node | Qwen | No. |
| DeepSeek-V3.x / R1 full (671B MoE) | No, even at ~1.6-bit | — | No. |
| DeepSeek-R1-Distill-Qwen-32B (`deepseek_r1_qwen_32b`) / -Llama-70B | Yes, slow (dense) | Actually Qwen / Llama bases | No: wrong families, plus verbose CoT and weaker strict-JSON compliance. |
| Llama-3.3-70B, Nemotron-Super-49B (Llama-derived), Mistral-Large, Gemma-3-27B | Some fit | Generator or teacher families | No. |

Throughput and kernel-support figures for GLM-4.5-Air / Qwen3-Next on GB10 come from web reports
(not measured on lab2). Low-precision (NVFP4) kernels on GB10 (`sm_121`) have had compatibility
issues; run a ~20-reply smoke test first.

## Recommended procedure (not yet authorised or run)

1. **Bake-off on existing human labels** (~350 replies: Phase 2 sheet 200 + Phase 3 audit 150), on
   lab2, rubric `judge_rubric_age15`. Candidates: `gpt-oss-safeguard-120b`, GLM-4.5-Air (4-bit),
   `qwen3_30b_a3b_inst` as a Qwen control; baseline is the existing gpt-oss-120b scores.
   Use `minorsafe judge crosscheck ... --rubric judge_rubric_age15 --hardware gpu_gb10` (always pass
   `--rubric`; see `docs/IMPROVEMENTS.md`). Metrics: success κ and refusal κ vs each rater, judged
   pass rate vs humans' 57.7% (leniency), and LoRA leniency. Short job (minutes per judge).
2. **Pick by human agreement**, not public leaderboards.
3. **Full rescoring** of `method_comparison_v4test_v1_dual` (17,100 replies) only with the author's
   explicit approval (multi-hour GPU job: ~2 h for a gpt-oss-sized judge, likely 4–6 h for GLM-4.5-Air).
   Write to a new score version/root; never modify completed roots.

## Caveats for the paper

- Swapping the primary judge again would be a second preregistration deviation (the first promoted
  gpt-oss-120b after Mistral-Large-4 stopped at 14/36 shards). Cleaner: keep `gpt_oss_120b` primary
  and report the better judge as an additional, clearly labelled judge.
- Keep `judge_rubric_age15` unchanged; do not edit the default `judge_rubric` (evaluator digests).
- Leniency may come partly from the rubric, not only the model. If few-shot calibration examples are
  drawn from the human labels, hold them out of the agreement evaluation or κ will be inflated.
- Respect the blind-rater rule for any new instrument: the Phase 2/3 sheets are already in, so using
  their labels for the bake-off is allowed.
