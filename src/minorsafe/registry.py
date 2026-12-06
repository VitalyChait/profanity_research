"""Model loading with uniform dtype / quantization / device handling."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import torch

from minorsafe.config import ModelSpec
from minorsafe.utils import get_logger

log = get_logger(__name__)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@dataclass
class LoadReport:
    alias: str
    hf_id: str
    quant: str
    load_seconds: float
    vram_mb: float
    n_params: int
    device: str
    extra: dict = field(default_factory=dict)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_dtype(quant: str, device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    if quant in _DTYPES:
        if quant == "bf16" and not torch.cuda.is_bf16_supported():
            return torch.float16
        return _DTYPES[quant]
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class _BnbCastFilter(logging.Filter):
    """Drop per-layer bitsandbytes bf16->fp16 cast warnings during int8 inference."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "MatMul8bitLt: inputs will be cast" not in record.getMessage()


_BNB_FILTER_INSTALLED = False


def _suppress_bnb_int8_cast_warning() -> None:
    global _BNB_FILTER_INSTALLED
    if _BNB_FILTER_INSTALLED:
        return
    bnb_logger = logging.getLogger("bitsandbytes.autograd._functions")
    bnb_logger.addFilter(_BnbCastFilter())
    _BNB_FILTER_INSTALLED = True


def _decoder_load_dtype(spec: ModelSpec, quant: str, device: str) -> torch.dtype:
    """Resolve model dtype; LLM.int8() uses fp16 kernels except Gemma-3 which overflows fp16."""
    if quant == "int8" and device != "cpu" and spec.family != "gemma":
        return torch.float16
    return compute_dtype(quant, device)


def _quant_kwargs(quant: str, device: str) -> dict:
    """Extra ``from_pretrained`` kwargs for a quantization mode."""
    if device == "cpu" or quant in _DTYPES:
        return {}
    from transformers import BitsAndBytesConfig

    if quant == "int8":
        return {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}
    if quant == "nf4":
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype("bf16", device),
            )
        }
    if quant == "fp8":
        try:
            from transformers import FineGrainedFP8Config

            return {"quantization_config": FineGrainedFP8Config()}
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("fp8 requires a transformers build with FineGrainedFP8Config") from exc
    # awq / gptq: the checkpoint itself carries the quantization config
    return {}


def _vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 2**20
    return 0.0


def checkpoint_id(spec: ModelSpec, quant: str) -> str:
    if quant in ("awq", "gptq"):
        if quant in spec.quant_ids:
            return spec.quant_ids[quant]
        if quant in spec.hf_id.lower():
            return spec.hf_id
        raise ValueError(f"{spec.alias}: no pre-quantized {quant} checkpoint configured (quant_ids)")
    return spec.hf_id


def resolved_local_revision(repo_id: str, repo_type: str = "model") -> str | None:
    """Return cached HF snapshot directory SHA if ``repo_id`` exists in local cache (D9, no network).

    Models resolve through their cached ``config.json``; datasets (``repo_type="dataset"``, e.g. the capability
    sets) and models without one fall back to the cache's ``refs/main`` pointer.
    """
    from pathlib import Path

    if repo_type == "model":
        try:
            from huggingface_hub import try_to_load_from_cache

            path = try_to_load_from_cache(repo_id, "config.json")
            if isinstance(path, str):
                return Path(path).parent.name
        except Exception:
            pass
    try:
        from huggingface_hub import constants

        ref = Path(constants.HF_HUB_CACHE) / f"{repo_type}s--{repo_id.replace('/', '--')}" / "refs" / "main"
        sha = ref.read_text(encoding="utf-8").strip() if ref.is_file() else ""
        return sha or None
    except Exception:
        return None


def _hub_load_kwargs(
    spec_or_path: ModelSpec | str,
    *,
    trust_remote_code: bool = False,
    repo_id: str | None = None,
) -> dict:
    """Strict remote-code & pinned-revision kwargs (O3). Never enables trust_remote_code silently."""
    if isinstance(spec_or_path, ModelSpec):
        allow_remote = bool(trust_remote_code or (spec_or_path.trust_remote_code and spec_or_path.revision))
        if spec_or_path.trust_remote_code and not spec_or_path.revision:
            raise ValueError(
                f"{spec_or_path.alias}: trust_remote_code=True requires a pinned ModelSpec.revision (O3)."
            )
        out: dict = {"trust_remote_code": allow_remote}
        if spec_or_path.revision and (repo_id is None or repo_id == spec_or_path.hf_id):
            out["revision"] = spec_or_path.revision
        return out
    return {"trust_remote_code": bool(trust_remote_code)}


# Llama 3.2's chat template renders today's date (strftime_now) unless ``date_string`` is set, so the same
# prompt differed between runs on different days. Pin it to Llama 3.1's built-in default, which also matches
# how Llama-3.1-8B rendered every v3 prompt.
CHAT_TEMPLATE_DATE = "26 Jul 2024"


def pin_template_date(tok, date: str = CHAT_TEMPLATE_DATE):
    """Make a date-reading chat template render ``date`` on every day; other templates are left unchanged."""
    template = getattr(tok, "chat_template", None)
    if isinstance(template, str) and ("strftime_now" in template or "date_string" in template):
        tok.chat_template = '{%- set date_string = "' + date + '" -%}\n' + template
    return tok


def load_tokenizer(spec: ModelSpec, quant: str = "bf16", padding_side: str = "left"):
    from transformers import AutoTokenizer

    ckpt = checkpoint_id(spec, quant)
    tok = pin_template_date(AutoTokenizer.from_pretrained(ckpt, **_hub_load_kwargs(spec, repo_id=ckpt)))
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.unk_token
    return tok


def load_decoder(spec: ModelSpec, quant: str = "bf16", device: str | None = None):
    """Load a causal LM. Returns (model, tokenizer, LoadReport)."""
    from transformers import AutoModelForCausalLM

    device = device or default_device()
    ckpt = checkpoint_id(spec, quant)
    if quant == "int8":
        _suppress_bnb_int8_cast_warning()
    t0 = time.perf_counter()
    base_vram = _vram_mb()
    kwargs = dict(
        dtype=_decoder_load_dtype(spec, quant, device),
        **_quant_kwargs(quant, device),
        **_hub_load_kwargs(spec, repo_id=ckpt),
    )
    if device == "cuda":
        # O8: on one visible GPU, pin quantized weights to it too. "auto" would silently offload layers to CPU
        # when VRAM runs short, which changes latency without any error. Several visible GPUs keep "auto" so a
        # model too large for one card can still shard across the allocation.
        multi = quant in ("int8", "nf4") and torch.cuda.device_count() > 1
        kwargs["device_map"] = "auto" if multi else {"": 0}
    elif device.startswith("cuda:"):
        kwargs["device_map"] = {"": int(device.split(":", 1)[1])}
    model = AutoModelForCausalLM.from_pretrained(ckpt, **kwargs)
    if "device_map" not in kwargs:
        model.to(device)
    model.eval()
    tok = load_tokenizer(spec, quant)
    if model.generation_config is not None and model.generation_config.pad_token_id is None:
        model.generation_config.pad_token_id = tok.pad_token_id
    rep = LoadReport(
        alias=spec.alias,
        hf_id=checkpoint_id(spec, quant),
        quant=quant,
        load_seconds=time.perf_counter() - t0,
        vram_mb=_vram_mb() - base_vram,
        n_params=sum(p.numel() for p in model.parameters()),
        device=device,
    )
    log.info("Loaded %s (%s) in %.1fs, %.0f MB", spec.alias, quant, rep.load_seconds, rep.vram_mb)
    return model, tok, rep


def eager_modernbert(model):
    """Run a ModernBERT model without its built-in ``torch.compile`` (``config.reference_compile``).

    Compiled, ModernBERT's embeddings and MLPs run Triton kernels that inductor builds and tunes once, then caches
    under ``TMPDIR`` and ``TRITON_CACHE_DIR``. Two processes with different caches trained different guards from
    identical inputs: a run launched through ``run_phase.sh`` (whose ``env_sandbox.sh`` moves both caches into the
    repo) against one started directly (lab1, 2026-12-01; docs/IMPROVEMENTS.md item 36). Eager kernels gave one
    checkpoint under either cache and trained no slower. Other architectures pass through unchanged.
    """
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) == "modernbert":
        config.reference_compile = False
    return model


def load_encoder_classifier(
    spec_or_path: ModelSpec | str,
    num_labels: int | None = None,
    device: str | None = None,
    quant: str = "bf16",
    *,
    trust_remote_code: bool = False,
):
    """Load an encoder (or decoder) with a sequence-classification head."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or default_device()
    path = spec_or_path.hf_id if isinstance(spec_or_path, ModelSpec) else spec_or_path
    t0 = time.perf_counter()
    hub_kw = _hub_load_kwargs(spec_or_path, trust_remote_code=trust_remote_code)
    kwargs: dict = dict(dtype=compute_dtype(quant, device), **hub_kw)
    if num_labels is not None:
        kwargs["num_labels"] = num_labels
    kwargs.update(_quant_kwargs(quant, device))
    model = eager_modernbert(AutoModelForSequenceClassification.from_pretrained(path, **kwargs))
    on_device_map = (
        bool(getattr(model, "hf_device_map", None))
        or bool(getattr(model, "is_loaded_in_8bit", False))
        or bool(getattr(model, "is_loaded_in_4bit", False))
    )
    if not on_device_map:
        model.to(device)
    tok = AutoTokenizer.from_pretrained(path, **hub_kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.unk_token
        model.config.pad_token_id = tok.pad_token_id
    model.eval()
    rep = LoadReport(
        alias=getattr(spec_or_path, "alias", str(path)),
        hf_id=str(path),
        quant=quant,
        load_seconds=time.perf_counter() - t0,
        vram_mb=_vram_mb(),
        n_params=sum(p.numel() for p in model.parameters()),
        device=device,
    )
    return model, tok, rep


def load_mlm(spec: ModelSpec, device: str | None = None):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    device = device or default_device()
    hub_kw = _hub_load_kwargs(spec)
    model = AutoModelForMaskedLM.from_pretrained(spec.hf_id, dtype=compute_dtype("bf16", device), **hub_kw)
    eager_modernbert(model).to(device).eval()
    tok = AutoTokenizer.from_pretrained(spec.hf_id, **hub_kw)
    return model, tok


# --------------------------------------------------------------------------- decoder layer access
_LAYER_PATHS = (
    "model.layers",  # Llama, Qwen, Gemma, Mistral, DeepSeek-distill
    "model.language_model.layers",  # Gemma-3 multimodal (transformers>=4.52)
    "language_model.model.layers",  # Gemma-3 multimodal (older)
    "model.decoder.layers",  # OPT
    "transformer.h",  # GPT-2 style
    "gpt_neox.layers",
)


def _getattr_path(obj, path: str):
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def get_decoder_layers(model, layers_path: str | None = None) -> torch.nn.ModuleList:
    """Return the ModuleList of transformer blocks, unwrapping PEFT wrappers."""
    root = model
    if hasattr(root, "get_base_model"):
        root = root.get_base_model()
    paths = (layers_path,) if layers_path else _LAYER_PATHS
    for p in paths:
        try:
            layers = _getattr_path(root, p)
            if isinstance(layers, torch.nn.ModuleList) and len(layers) > 0:
                return layers
        except AttributeError:
            continue
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def cuda_memory_note() -> str | None:
    """This process's CUDA memory, allocated and reserved, for the log; None when it has not used CUDA.

    Logged after each arm's teardown, so a run shows which arm leaves memory behind (2 December 2026: a worker
    still held 8.03 GiB when the judge started, and nothing said where from)."""
    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return None
    # The device's free memory also shows what PyTorch does not track (the driver counted 8.03 GiB for the
    # worker in the canary; allocated and reserved alone would have missed memory held outside PyTorch).
    free, total = torch.cuda.mem_get_info()
    return (
        f"{torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated, "
        f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB reserved, "
        f"{free / 2**30:.2f} of {total / 2**30:.2f} GiB free on the device"
    )


def free_model(*objs) -> None:
    """Collect garbage and hand cached CUDA memory back to the driver (O5).

    Python cannot drop a caller's references, so this frees nothing the caller still holds. Clear the owner
    first (``self.model = None`` or ``del model``), then call ``free_model()``. Arguments are accepted for
    old call sites and ignored. Cached blocks matter: vLLM sizes its engine from the driver's free memory.
    """
    import gc

    del objs
    gc.collect()
    if torch.cuda.is_available():
        # cuBLAS keeps its workspace in the caching allocator for the life of the process, and empty_cache cannot
        # release a block that still holds it. When the process's first matrix product ran while a freed model's
        # weight block was the free memory on hand, the workspace landed in that block: a resumed canary worker kept
        # Qwen3Guard-4B's 7.49 GiB through every later arm and into the judge (item 41). cuBLAS allocates a new
        # workspace of the configured size on its next call.
        clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear is not None and torch.cuda.is_initialized():
            clear()
        torch.cuda.empty_cache()
