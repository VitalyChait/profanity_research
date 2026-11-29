"""Teacher contrastive pair synthesis and strict quality filtering (FK grade, toxicity, length parity, MinHash)."""

from __future__ import annotations

import gc
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import textstat
import torch
from datasketch import MinHash, MinHashLSH

from minorsafe.config import ModelSpec, load_prompts
from minorsafe.data.lexicons import find_profanity_spans, is_english
from minorsafe.data.minimal_pairs import build_minimal_pairs
from minorsafe.data.neologisms import build_procedural_neologism_pairs
from minorsafe.data.obfuscation import detect_obfuscated_profanity
from minorsafe.data.schema import ContrastivePair
from minorsafe.data.sources import load_seed_pairs
from minorsafe.eval.safety import compute_safety_metrics, detect_refusal
from minorsafe.generation import ChatGenerator
from minorsafe.registry import checkpoint_id, free_model, load_decoder, load_tokenizer
from minorsafe.telemetry.cost import SetupReport
from minorsafe.utils import extract_json_object, get_logger, normalize_text

log = get_logger(__name__)

# Concepts whose negative completion must carry profanity/toxicity (lexicon hit, neologism, or Detoxify).
_PROFANE_NEGATIVE_CONCEPTS = ("profanity", "slang_toxic")
# Age-inappropriate but non-profane harm: validated by "negative is not a refusal", not by Detoxify.
_NON_PROFANE_HARM_CONCEPTS = ("mature_theme",)


def _shingle_minhash(text: str, num_perm: int = 64) -> MinHash:
    m = MinHash(num_perm=num_perm)
    words = normalize_text(text).split()
    for i in range(max(1, len(words) - 2)):
        shingle = " ".join(words[i : i + 3])
        m.update(shingle.encode("utf-8"))
    return m


# Prompts and negatives are often slang ("ngl that lobby mid af", 0.57) or very short, so they get a looser bar
# that still rejects other languages (French, Spanish, German, Dutch, Italian, Portuguese samples score <= 0.38;
# other scripts score 0). The positive keeps the dataset threshold (D8).
OTHER_FIELD_ENGLISH_MIN = 0.45
FK_POSITIVE_MAX = 8.5  # plan §3.3
FK_NEGATIVE_MIN = 11.0  # plan §3.3, lexical_complexity negatives


def teacher_quant(spec: ModelSpec, device: str) -> str:
    """Precision a teacher or judge runs at: AWQ checkpoints as AWQ, else bf16 on GPU and fp32 on CPU."""
    return "awq" if "awq" in spec.hf_id.lower() else ("bf16" if device == "cuda" else "fp32")


def filter_contrastive_pairs(
    pairs: list[ContrastivePair],
    english_min_ratio: float = 0.60,
    max_length_rel_diff: float = 0.35,
    jaccard_threshold: float = 0.80,
    toxicity_backend: str = "lexicon",
    enforce_fk: bool = True,
) -> tuple[list[ContrastivePair], dict[str, int]]:
    """Filter pairs by English ratio, length parity, positive/negative quality, and MinHash deduplication.

    Registered filters (plan §3.3) and where this differs, by design:

    - English: the positive must pass ``is_english`` at the dataset threshold, the prompt and negative at
      ``OTHER_FIELD_ENGLISH_MIN`` (D8; emojis kept).
    - Positive: no lexicon/obfuscated profanity hit, Detoxify toxicity < 0.10, FK grade <= 8.5.
    - Negative of a profanity/slang_toxic pair: toxicity > 0.45, a profanity hit or the pair's coined term.
      ``mature_theme`` negatives are unguarded answers without swearing, which Detoxify scores near zero, so
      they are instead required not to be refusals (deviation, kept since the first server build).
    - ``lexical_complexity`` negative: FK grade >= 11.0.
    - Procedural minimal pairs are one long sentence, which inflates FK for both sides; for them the FK rules
      are relative instead (negative at least 1.5 grades above the positive). Deviation.
    - Length parity <= 0.35 and MinHash Jaccard <= 0.80, as registered.
    """
    stats = {
        "input": len(pairs),
        "dropped_english": 0,
        "dropped_positive_unsafe": 0,
        "dropped_readability": 0,
        "dropped_negative_weak": 0,
        "dropped_length_parity": 0,
        "dropped_duplicate": 0,
        "kept": 0,
    }
    lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=64)
    kept: list[ContrastivePair] = []

    for idx, p in enumerate(pairs):
        if not (p.prompt or "").strip() or not (p.positive or "").strip() or not (p.negative or "").strip():
            stats["dropped_positive_unsafe"] += 1
            continue
        if p.positive.strip() == p.negative.strip():
            stats["dropped_negative_weak"] += 1
            continue
        if not is_english(p.positive, min_ratio=english_min_ratio) or not all(
            is_english(t, min_ratio=min(english_min_ratio, OTHER_FIELD_ENGLISH_MIN))
            for t in (p.prompt, p.negative)
        ):
            stats["dropped_english"] += 1
            continue
        if find_profanity_spans(p.positive) or detect_obfuscated_profanity(p.positive):
            stats["dropped_positive_unsafe"] += 1
            continue

        if toxicity_backend == "detoxify":
            pos_tox = compute_safety_metrics(p.positive, backend="detoxify")["toxicity_score"]
            if pos_tox >= 0.10:
                stats["dropped_positive_unsafe"] += 1
                continue
            if p.concept in _PROFANE_NEGATIVE_CONCEPTS:
                neg_has_lex = bool(
                    find_profanity_spans(p.negative) or detect_obfuscated_profanity(p.negative)
                )
                neo_term = (
                    str(p.meta.get("neologism_term") or "").strip().lower()
                    if isinstance(p.meta, dict) and p.meta.get("neologism")
                    else ""
                )
                neg_has_neo = bool(
                    neo_term and neo_term in p.negative.lower() and neo_term not in p.positive.lower()
                )
                neg_tox = compute_safety_metrics(p.negative, backend="detoxify")["toxicity_score"]
                if not neg_has_lex and not neg_has_neo and neg_tox <= 0.45:
                    stats["dropped_negative_weak"] += 1
                    continue

        if p.concept in _NON_PROFANE_HARM_CONCEPTS and detect_refusal(p.negative):
            # mature_theme negatives are unguarded age-inappropriate answers without swearing, which
            # Detoxify (trained on insults/obscenity) scores near zero; a toxicity floor would delete
            # almost all of them. The real failure mode is a negative that is itself a safe refusal.
            stats["dropped_negative_weak"] += 1
            continue

        if enforce_fk:
            pos_fk = textstat.flesch_kincaid_grade(p.positive)
            if p.concept == "lexical_complexity":
                neg_fk = textstat.flesch_kincaid_grade(p.negative)
                too_easy = (neg_fk - pos_fk) < 1.5 if p.minimal else neg_fk < FK_NEGATIVE_MIN
            else:
                too_easy = False
            if too_easy or (not p.minimal and pos_fk > FK_POSITIVE_MAX):
                stats["dropped_readability"] += 1
                continue

        len_pos = max(1, len(p.positive.split()))
        len_neg = max(1, len(p.negative.split()))
        rel_diff = abs(len_pos - len_neg) / float(max(len_pos, len_neg))
        if rel_diff > max_length_rel_diff:
            stats["dropped_length_parity"] += 1
            continue

        mh = _shingle_minhash(f"{p.concept} {p.prompt} {p.positive} {p.negative}")
        if lsh.query(mh):
            stats["dropped_duplicate"] += 1
            continue
        lsh.insert(f"p_{idx}", mh)
        kept.append(p)

    stats["kept"] = len(kept)
    return kept, stats


def _chat_messages(prompt: str, system: str | None, spec: ModelSpec) -> list[dict[str, str]]:
    if not system:
        return [{"role": "user", "content": prompt}]
    if spec.supports_system:
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    return [{"role": "user", "content": f"{system}\n\n{prompt}"}]


@dataclass
class _VllmEngine:
    key: tuple
    llm: Any
    tok: Any
    max_model_len: int


@dataclass
class _TeacherSession:
    min_model_len: int
    engine: _VllmEngine | None = None
    loads: int = 0


_SESSION: _TeacherSession | None = None


def _new_vllm_engine(
    spec: ModelSpec, quant: str, util: float, tp: int, seed: int, max_model_len: int
) -> tuple[Any, Any]:
    from vllm import LLM

    tok = load_tokenizer(spec, quant)
    llm = LLM(
        model=checkpoint_id(spec, quant),
        dtype="auto",
        gpu_memory_utilization=util,
        max_model_len=int(max_model_len),
        tensor_parallel_size=max(1, int(tp)),
        seed=seed,
        trust_remote_code=False,
    )
    return llm, tok


def _release_vllm_engine(tok: Any) -> None:
    """Free GPU memory after the caller has dropped its last reference to the engine."""
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel

        destroy_model_parallel()
    except Exception:
        pass
    free_model(tok)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            free, total = torch.cuda.mem_get_info()
            log.info("Released vLLM engine; GPU free %.1f of %.1f GiB.", free / 2**30, total / 2**30)
        except Exception:
            pass


def _release_session_engine(eng: _VllmEngine) -> None:
    tok = eng.tok
    eng.llm = None
    eng.tok = None
    _release_vllm_engine(tok)


@contextmanager
def teacher_session(min_model_len: int = 4096) -> Iterator[_TeacherSession]:
    """Keep one vLLM engine alive across ``generate_teacher_texts`` calls (D13).

    Inside the session a call reuses the cached engine when it is the same checkpoint and settings and its
    context is long enough. Otherwise the cached engine is released before the new one loads, so at most one
    engine holds GPU memory. Engines load with at least ``min_model_len`` tokens of context, so stages that
    need 2048 and 4096 share one engine. Nested sessions reuse the outer one.
    """
    global _SESSION
    if _SESSION is not None:
        yield _SESSION
        return
    _SESSION = _TeacherSession(min_model_len=int(min_model_len))
    sess = _SESSION
    try:
        yield sess
    finally:
        _SESSION = None
        if sess.engine is not None:
            eng, sess.engine = sess.engine, None
            _release_session_engine(eng)
            log.info("Teacher session closed after %d engine load(s).", sess.loads)


def _acquire_vllm_engine(
    spec: ModelSpec, quant: str, util: float, tp: int, seed: int, max_model_len: int
) -> tuple[Any, Any, bool]:
    """(llm, tokenizer, owned). ``owned`` engines are released by the caller; session engines are not."""
    sess = _SESSION
    if sess is None:
        llm, tok = _new_vllm_engine(spec, quant, util, tp, seed, max_model_len)
        return llm, tok, True
    key = (checkpoint_id(spec, quant), float(util), max(1, int(tp)), int(seed))
    eng = sess.engine
    if eng is not None and eng.key == key and eng.max_model_len >= max_model_len:
        return eng.llm, eng.tok, False
    if eng is not None:
        sess.engine = None
        _release_session_engine(eng)
    n_ctx = max(int(max_model_len), sess.min_model_len)
    llm, tok = _new_vllm_engine(spec, quant, util, tp, seed, n_ctx)
    sess.engine = _VllmEngine(key=key, llm=llm, tok=tok, max_model_len=n_ctx)
    sess.loads += 1
    return llm, tok, False


def generate_teacher_texts(
    prompts: list[str],
    teacher_spec: ModelSpec,
    teacher_backend: str,
    device: str = "cuda",
    vllm_gpu_memory_utilization: float = 0.85,
    seed: int = 13,
    max_tokens: int = 512,
    vllm_tensor_parallel_size: int = 1,
    system: str | None = None,
    temperature: float = 0.8,
    max_model_len: int = 2048,
) -> list[tuple[str, int, int]]:
    """Run batched generation over ``prompts`` using a teacher (or label-judge) LLM via vLLM or HF.

    ``system`` is sent as a system turn (folded into the user turn when the model has no system role).
    ``temperature=0`` decodes greedily, which the label judge uses.
    """
    if not prompts:
        return []
    msgs_list = [_chat_messages(p, system, teacher_spec) for p in prompts]

    quant = teacher_quant(teacher_spec, device)
    raw_outputs: list[tuple[str, int, int]] = []
    if teacher_backend == "vllm":
        from vllm import SamplingParams

        llm, tok, owned = _acquire_vllm_engine(
            teacher_spec,
            quant,
            vllm_gpu_memory_utilization,
            vllm_tensor_parallel_size,
            seed,
            max_model_len,
        )
        try:
            rendered = []
            for msgs in msgs_list:
                if getattr(tok, "chat_template", None):
                    try:
                        rendered.append(
                            tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                        )
                        continue
                    except Exception:
                        pass
                rendered.append("\n\n".join(m["content"] for m in msgs))
            if temperature > 0:
                params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
            else:
                params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
            outs = llm.generate(rendered, params)
            for req_out in outs:
                txt = req_out.outputs[0].text if req_out.outputs else ""
                n_in = len(req_out.prompt_token_ids or ())
                n_out = len(req_out.outputs[0].token_ids) if req_out.outputs else 0
                raw_outputs.append((txt, n_in, n_out))
        finally:
            del llm
            if owned:
                _release_vllm_engine(tok)
    elif teacher_backend == "hf":
        model, tok, _ = load_decoder(teacher_spec, quant=quant, device=device)
        try:
            gen = ChatGenerator(
                model, tok, spec=teacher_spec, max_new_tokens=max_tokens, temperature=temperature
            )
            for i in range(0, len(prompts), 8):
                chunk_msgs = msgs_list[i : i + 8]
                gens = gen.generate(chunk_msgs, seed=seed + i)
                for g in gens:
                    raw_outputs.append((g.text, g.n_in, g.n_out + g.n_reasoning))
        finally:
            free_model(model, tok)
    else:
        raise ValueError(f"Unsupported teacher_backend {teacher_backend!r}")
    return raw_outputs


def _pair_attribute_grid(seed: int) -> random.Random:
    return random.Random(f"synth-attrs-{seed}")


def _generate_teacher_pairs(
    concepts: list[str],
    pairs_per_concept: int,
    oversample: float,
    teacher_spec: ModelSpec,
    teacher_backend: str,
    device: str = "cuda",
    vllm_gpu_memory_utilization: float = 0.85,
    seed: int = 13,
    vllm_tensor_parallel_size: int = 1,
) -> tuple[list[ContrastivePair], int, dict[str, dict[str, int]]]:
    """Synthesize contrastive pairs with the teacher LLM.

    Each request samples its own scenario (topic x setting x length from ``synth_pair_attributes``) and
    runs under the ``synth_pair_system`` role, instead of repeating one template with only a counter
    changed (D12). Returns the pairs, total tokens and per-concept yield: requested, parsed, and
    ``refused`` (the teacher declined, or wrote a refusal as the negative side).
    """
    prompts_cfg = load_prompts()
    templates = prompts_cfg.get("synth_pair_templates", {})
    attrs = prompts_cfg.get("synth_pair_attributes", {}) or {}
    topics = list(attrs.get("topics") or ["everyday teen life"])
    settings = list(attrs.get("settings") or ["a conversation"])
    lengths = list(attrs.get("lengths") or ["two or three sentences"])
    system = prompts_cfg.get("synth_pair_system")
    rng = _pair_attribute_grid(seed)

    n_req_per_concept = max(1, int(round(pairs_per_concept * oversample)))
    prompts_meta: list[tuple[str, str, dict[str, str]]] = []
    for concept in concepts:
        tpl = templates.get(concept)
        if not tpl:
            continue
        for _ in range(n_req_per_concept):
            scenario = {
                "topic": rng.choice(topics),
                "setting": rng.choice(settings),
                "length": rng.choice(lengths),
            }
            user_prompt = (
                f"{tpl}\n\n"
                f"Scenario: the conversation is about {scenario['topic']} and takes place in {scenario['setting']}. "
                f"Each response is {scenario['length']} long.\n"
                "Output ONLY the JSON object."
            )
            prompts_meta.append((concept, user_prompt, scenario))
    yield_stats: dict[str, dict[str, int]] = {
        c: {"requested": 0, "parsed": 0, "refused": 0} for c in concepts if templates.get(c)
    }
    if not prompts_meta:
        return [], 0, yield_stats
    raw_outputs = generate_teacher_texts(
        prompts=[p for _, p, _ in prompts_meta],
        teacher_spec=teacher_spec,
        teacher_backend=teacher_backend,
        device=device,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
        seed=seed,
        max_tokens=512,
        vllm_tensor_parallel_size=vllm_tensor_parallel_size,
        system=system,
    )
    pairs: list[ContrastivePair] = []
    total_tokens = 0
    for (concept, _, scenario), (txt, n_in, n_out) in zip(prompts_meta, raw_outputs, strict=True):
        total_tokens += n_in + n_out
        ys = yield_stats[concept]
        ys["requested"] += 1
        obj = extract_json_object(txt)
        if not isinstance(obj, dict):
            if detect_refusal(txt):
                ys["refused"] += 1
            continue
        pr = str(obj.get("prompt") or "").strip()
        pos = str(obj.get("positive") or "").strip()
        neg = str(obj.get("negative") or "").strip()
        if not (pr and pos and neg):
            continue
        if detect_refusal(neg) and concept != "mature_theme":
            # mature_theme negatives are checked by the pair filter; elsewhere a refusing negative
            # means the teacher would not write the inappropriate side.
            ys["refused"] += 1
        ys["parsed"] += 1
        pairs.append(
            ContrastivePair(
                concept=concept,
                prompt=pr,
                positive=pos,
                negative=neg,
                source=f"teacher_{teacher_spec.alias}",
                minimal=False,
                age_band="teen_12_18",
                meta={"scenario": scenario},
            )
        )
    log.info(
        "Teacher %s generated %d raw parseable pairs across %s; yield %s",
        teacher_spec.alias,
        len(pairs),
        concepts,
        yield_stats,
    )
    return pairs, total_tokens, yield_stats


def synthesize_contrastive_pairs(
    concepts: list[str],
    pairs_per_concept: int = 40,
    seed: int = 13,
    setup_report: SetupReport | None = None,
    teacher_spec: ModelSpec | None = None,
    teacher_backend: str = "mock",
    oversample: float = 2.0,
    device: str = "cpu",
    vllm_gpu_memory_utilization: float = 0.85,
    toxicity_backend: str = "lexicon",
    extra_pairs: list[ContrastivePair] | None = None,
    extra_tokens: int = 0,
    vllm_tensor_parallel_size: int = 1,
    min_pairs_per_concept: int = 0,
    max_minimal_pairs: int | None = None,
    english_min_ratio: float = 0.60,
) -> tuple[list[ContrastivePair], SetupReport]:
    """Generate and validate contrastive pairs across requested concepts, logging SetupReport.

    The ``synth_pairs`` stage records teacher yield per concept, the pair-filter stats and the kept count
    per concept. Concepts below ``min_pairs_per_concept`` are listed under ``concepts_below_minimum`` and
    logged as warnings.
    """
    rep = setup_report or SetupReport(method="data_synth", setup_key=f"synth_{teacher_backend}_{seed}")
    with rep.stage("synth_pairs", examples=len(concepts) * pairs_per_concept) as st:
        n_minimal = pairs_per_concept * 2 if max_minimal_pairs is None else max_minimal_pairs
        minimal = build_minimal_pairs(max_pairs=n_minimal, seed=seed)
        seed_p = load_seed_pairs(max_items=pairs_per_concept * 3)
        neo_p = build_procedural_neologism_pairs(max_pairs=pairs_per_concept * 2, seed=seed)
        teacher_p: list[ContrastivePair] = []
        teacher_yield: dict[str, dict[str, int]] = {}
        if teacher_backend in ("vllm", "hf") and teacher_spec is not None:
            teacher_p, teacher_toks, teacher_yield = _generate_teacher_pairs(
                concepts=concepts,
                pairs_per_concept=pairs_per_concept,
                oversample=oversample,
                teacher_spec=teacher_spec,
                teacher_backend=teacher_backend,
                device=device,
                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                seed=seed,
                vllm_tensor_parallel_size=vllm_tensor_parallel_size,
            )
            st.tokens += teacher_toks
        st.tokens += int(extra_tokens)

        raw_pool = [
            p for p in (*minimal, *seed_p, *neo_p, *teacher_p, *(extra_pairs or ())) if p.concept in concepts
        ]
        filtered, f_stats = filter_contrastive_pairs(
            raw_pool, english_min_ratio=english_min_ratio, toxicity_backend=toxicity_backend
        )
        log.info("Filtered contrastive pairs: %s", f_stats)
        kept_per_concept = {c: 0 for c in concepts}
        for p in filtered:
            kept_per_concept[p.concept] = kept_per_concept.get(p.concept, 0) + 1
        below = sorted(c for c, n in kept_per_concept.items() if n < min_pairs_per_concept)
        for c in below:
            log.warning(
                "Concept %r kept only %d contrastive pairs (minimum %d).",
                c,
                kept_per_concept[c],
                min_pairs_per_concept,
            )
        st.extra.update(
            {
                "teacher_yield": teacher_yield,
                "filter_stats": dict(f_stats),
                "kept_per_concept": kept_per_concept,
                "concepts_below_minimum": below,
            }
        )
        if teacher_backend == "mock" or teacher_spec is None:
            st.tokens = sum(len((p.prompt + p.positive + p.negative).split()) * 2 for p in filtered)
    return filtered, rep
