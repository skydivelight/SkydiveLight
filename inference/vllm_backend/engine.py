"""The vLLM adapter maps streaming markers to backend-neutral samples."""

from contextlib import aclosing
from hashlib import sha256
from math import isfinite
from pathlib import Path
from secrets import token_hex
import sys

from ..api import Capabilities, Speculation, StreamPolicy
from ..models import CONFIGS, SYNTAX, Model, template_for
from ..models.base import reasoning_profile
from ..runtime.backend import Sample
from .compatibility import check_runtime
from .multimodal import render
from .features import QwenFeatures, vision_stride
from .tuning import adapt_platform, configure_graphs, normalize
from .boundary import unpack
from .parser import public_output

SCHEDULER = "inference.vllm_backend.native.StreamingScheduler"
DEFAULT_IDLE_S = 15
_AUTO = object()


def validate_streaming(continuous_idle_s, vision_prefetch):
    if (type(continuous_idle_s) not in (float, int) or continuous_idle_s < 0
            or continuous_idle_s > 1e308 or not isfinite(continuous_idle_s)):
        raise ValueError("expected finite nonnegative continuous_idle_s")
    # An explicit zero also disables both dependent defaults. Explicitly
    # conflicting settings still fail validation before weights are loaded.
    if vision_prefetch is _AUTO:
        return "processor" if continuous_idle_s else "off"
    if vision_prefetch not in ("off", "processor", "encoder"):
        raise ValueError("unsupported vision_prefetch mode")
    if vision_prefetch != "off" and not continuous_idle_s:
        raise ValueError("vision_prefetch requires a continuous session")
    return vision_prefetch


def append_reserve(model, override):
    if override is None:
        return CONFIGS[model].APPEND_RESERVE_TOKENS if model is Model.DEEPSEEK else 0
    if type(override) is not int or override < 0 or model is not Model.DEEPSEEK:
        raise ValueError("append_reserve_tokens requires DeepSeek and a nonnegative integer")
    return override


def sample_from(part) -> Sample:
    revision, edit = unpack(part.stop_reason)
    stats = getattr(part, "spec_decode_metrics", None)
    speculation = None
    if stats is not None and part.finish_reason and revision is None:
        accepted = sum(index * count for index, count in enumerate(stats.histogram))
        speculation = Speculation(stats.num_draft_tokens, accepted)
    return Sample(tuple(part.token_ids), part.finish_reason, revision, edit, speculation=speculation)


TUNABLE = frozenset({
    "gpu_memory_utilization", "max_num_seqs", "max_num_batched_tokens",
    "enable_flashinfer_autotune", "prefix_match_unit", "kv_cache_dtype", "enforce_eager",
    "attention_config", "engram_config", "compilation_config", "per_request_spec_decode_metrics",
    "limit_mm_per_prompt", "mm_processor_cache_gb", "disable_log_stats", "cpu_offload_gb",
})


def engine_options(model: Model, weights: Path, *, ranks=1, tp=1, speculative=None,
                   draft_tokens=None, tuning=None, trust_local_tokenizer=False):
    """Keep hardware topology and optional draft models explicit, outside the protocol."""
    if not isinstance(model, Model) or not Path(weights).is_dir():
        raise ValueError("explicit model and local weights directory required")
    if any(type(n) is not int or n < 1 for n in (ranks, tp)):
        raise ValueError("invalid parallelism")
    opts = dict(model=str(Path(weights).resolve()), served_model_name=[model.value],
                scheduler_cls=SCHEDULER, async_scheduling=True, enable_prefix_caching=True,
                data_parallel_size=ranks, data_parallel_size_local=ranks, tensor_parallel_size=tp)
    config = CONFIGS[model]
    opts.update(config.OPTIONS)
    if type(trust_local_tokenizer) is not bool:
        raise ValueError("trust_local_tokenizer must be a boolean")
    if trust_local_tokenizer:
        if model is not Model.QWEN or not (Path(weights) / "tokenization_qwen4.py").is_file():
            raise ValueError("expected the vetted local Qwen4 tokenizer")
        opts.update(tokenizer_mode="qwen4", trust_remote_code=True)
    if tuning is not None:
        tuning = normalize(model, tuning)
        invalid = set(tuning) - TUNABLE
        if invalid:
            raise ValueError(f"unsupported deployment options: {sorted(invalid)}")
        opts.update(tuning)
    # vLLM counts cached image placeholders too. Both an omitted count and
    # None default to 999. No Python sequence can exceed sys.maxsize, so
    # context and encoder budgets govern admission unless explicitly tuned.
    limits = dict(opts.get("limit_mm_per_prompt", {}))
    image = limits.get("image")
    if image is None:
        limits["image"] = sys.maxsize
    elif isinstance(image, dict) and image.get("count") is None:
        limits["image"] = {**image, "count": sys.maxsize}
    opts["limit_mm_per_prompt"] = limits
    if draft_tokens is not None and (
            speculative is None or type(draft_tokens) is not int or draft_tokens < 1):
        raise ValueError("draft_tokens requires an enabled speculative method and a positive count")
    if speculative is not None:
        if speculative != config.DRAFT["method"]:
            raise ValueError("unsupported model and speculative method combination")
        opts["speculative_config"] = dict(config.DRAFT)
        if draft_tokens is not None:
            opts["speculative_config"]["num_speculative_tokens"] = draft_tokens
    return opts


def prepare_options(model, weights, *, continuous_idle_s=DEFAULT_IDLE_S, vision_prefetch=_AUTO,
                    incremental_worker=_AUTO, reasoning_effort=None, append_reserve_tokens=None,
                    max_model_len=None, graph_policy="vllm", **tuning):
    """Validate the same options for offline diagnostics and engine startup."""
    validate_streaming(continuous_idle_s, vision_prefetch)
    automatic = incremental_worker is _AUTO
    if automatic:
        incremental_worker = bool(continuous_idle_s)
    if type(incremental_worker) is not bool or (incremental_worker and not continuous_idle_s):
        raise ValueError("incremental_worker requires a continuous session")
    effort = reasoning_profile(model, reasoning_effort)
    append_reserve(model, append_reserve_tokens)
    opts = engine_options(model, weights, **tuning)
    if incremental_worker:
        worker = "ContinuousWorker" if automatic else "RequiredContinuousWorker"
        opts["worker_cls"] = f"inference.vllm_backend.worker.{worker}"
    if max_model_len is not None:
        if type(max_model_len) is not int or max_model_len <= 0:
            raise ValueError("max_model_len must be a positive integer")
        opts["max_model_len"] = max_model_len
    configure_graphs(model, opts, graph_policy)
    return opts, effort


def runtime_profile(weights, opts, engine):
    """Expose resolved topology and a reproducible, path-free deployment fingerprint."""
    cfg = getattr(engine, "vllm_config", None)
    parallel = getattr(cfg, "parallel_config", None)
    compile_config = getattr(cfg, "compilation_config", None)
    model = getattr(cfg, "model_config", None)
    cache = getattr(cfg, "cache_config", None)
    scheduler = getattr(cfg, "scheduler_config", None)
    attention = getattr(cfg, "attention_config", None)
    engram = getattr(cfg, "engram_config", None)
    draft = opts.get("speculative_config", {})
    config = weights / "config.json"
    return dict(
        weights_config=sha256(config.read_bytes()).hexdigest() if config.is_file() else None,
        snapshot=weights.name if weights.parent.name == "snapshots" else None,
        dp=getattr(parallel, "data_parallel_size", opts["data_parallel_size"]),
        tp=getattr(parallel, "tensor_parallel_size", opts["tensor_parallel_size"]),
        context=getattr(model, "max_model_len", opts.get("max_model_len")),
        graph=str(getattr(compile_config, "cudagraph_mode", "unknown")),
        eager=opts.get("enforce_eager", False),
        kv=str(getattr(cache, "cache_dtype", opts.get("kv_cache_dtype", "auto"))),
        prefix=opts["enable_prefix_caching"], prefix_unit=opts.get("prefix_match_unit"),
        method=draft.get("method"), draft=draft.get("num_speculative_tokens"),
        vision_limit=opts.get("limit_mm_per_prompt"),
        batch_tokens=getattr(scheduler, "max_num_batched_tokens", opts.get("max_num_batched_tokens")),
        max_seqs=getattr(scheduler, "max_num_seqs", opts.get("max_num_seqs")),
        gpu_fraction=getattr(cache, "gpu_memory_utilization", opts.get("gpu_memory_utilization")),
        indexer_kv=getattr(attention, "indexer_kv_dtype", None),
        engram_cpu_offload=getattr(engram, "cpu_offload", None),
        prefill_sizes=getattr(compile_config, "prefill_cudagraph_capture_token_sizes", None),
        decode_sizes=getattr(compile_config, "decode_cudagraph_capture_request_sizes", None),
        qwen_vision_stride=vision_stride(cfg) if Model.QWEN.value in opts["served_model_name"] else None,
    )


class VLLM:
    """One loaded engine. Sessions share the engine but not request IDs or cache salts."""

    def __init__(self, model, engine, ranks, *, reasoning_effort=None, append_reserve_tokens=None,
                 continuous_idle_s=DEFAULT_IDLE_S, vision_prefetch=_AUTO):
        self.vision_prefetch = validate_streaming(continuous_idle_s, vision_prefetch)
        self.idle_s = continuous_idle_s
        self.append_reserve = append_reserve(model, append_reserve_tokens)
        self.engine = engine
        self.ranks = ranks
        self.template = template_for(model, engine.get_tokenizer(), reasoning_effort=reasoning_effort)
        vocab = self.template.tokenizer.get_vocab()
        self.opens = tuple(vocab[m] for m in SYNTAX[model].opens if m in vocab)
        self.tool_end = vocab.get(SYNTAX[model].close) if model is Model.QWEN else None
        if SYNTAX[model].control_open and not self.opens:
            raise ValueError("missing native Qwen4 tool control token")
        self.capabilities = Capabilities(
            model_id=model.value, reasoning_effort=self.template.reasoning_effort,
            append_while_thinking=True,
            reset_on_frame=False,
            parsed_events=True, early_tool_commit=True, stream_type=True, stream_say=True, stream_actions=True,
            interrupt_public_output=True, history_resume=True, prefill_handoff=True,
            continuous=bool(self.idle_s), vision_prefetch=self.vision_prefetch != "off",
        )

    @classmethod
    async def load(cls, model: Model, weights: Path, *, version: str, ranks=1, tp=1,
                   speculative=None, max_model_len=None, draft_tokens=None, tuning=None,
                   trust_local_tokenizer=False, reasoning_effort=None, append_reserve_tokens=None,
                   continuous_idle_s=DEFAULT_IDLE_S, vision_prefetch=_AUTO, incremental_worker=_AUTO,
                   graph_policy="vllm"):
        opts, effort = prepare_options(
            model, weights, ranks=ranks, tp=tp, speculative=speculative, draft_tokens=draft_tokens,
            tuning=tuning, trust_local_tokenizer=trust_local_tokenizer, reasoning_effort=reasoning_effort,
            append_reserve_tokens=append_reserve_tokens, continuous_idle_s=continuous_idle_s,
            vision_prefetch=vision_prefetch, incremental_worker=incremental_worker,
            max_model_len=max_model_len, graph_policy=graph_policy)
        devices = adapt_platform(model, opts, check_runtime(version), graph_policy)
        from vllm.config.reasoning import ReasoningConfig
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        if CONFIGS[model].REASONING:
            opts["reasoning_config"] = ReasoningConfig(**CONFIGS[model].REASONING)
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**opts))
        try:
            await engine.check_health()
            backend = cls(model, engine, ranks, reasoning_effort=effort,
                          append_reserve_tokens=append_reserve_tokens,
                          continuous_idle_s=continuous_idle_s, vision_prefetch=vision_prefetch)
            backend.runtime = runtime_profile(Path(weights), opts, engine)
            backend.runtime.update(graph_policy=graph_policy, **devices)
            if continuous_idle_s:
                backend.runtime.update(continuous_idle_s=backend.idle_s, vision_prefetch=backend.vision_prefetch,
                                       incremental_worker="worker_cls" in opts)
            if (backend.runtime["dp"], backend.runtime["tp"]) != (ranks, tp):
                raise ValueError("unexpected loaded topology")
            return backend
        except BaseException:
            engine.shutdown()
            raise

    def close(self):
        self.engine.shutdown()

    def open_stream(self):
        from .continuous import Continuous
        return Continuous(self)

    def parser(self, tools, *, streams=StreamPolicy()):
        return public_output(self.template, tools, self.opens, streams=streams)

    def render_state(self, salt, rank):
        if self.template.model is Model.QWEN:
            return QwenFeatures.for_renderer(self.engine.input_processor.renderer,
                                             self.template.pad, salt, rank,
                                             getattr(self.engine, "vllm_config", None))
        return None

    async def prefill(self, prompt, opts):
        """Use the standard prefix cache. The sole sample is discarded inside the adapter."""
        state = opts.render_state
        rendered = await render(self.engine, prompt, 0, opts.salt, state)
        return await self.probe(rendered, opts, state=state)

    async def probe(self, rendered, opts, *, state=None):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        request_id = token_hex(16)
        params = SamplingParams(max_tokens=1, temperature=0, detokenize=False,
                                extra_args=state.transport() if state else None,
                                output_kind=RequestOutputKind.FINAL_ONLY)
        stream = self.engine.generate(rendered, params, request_id, data_parallel_rank=opts.rank)
        async with aclosing(stream):
            async for output in stream:
                if (output.request_id != request_id or not output.finished
                        or len(output.outputs) != 1 or len(output.outputs[0].token_ids) != 1
                        or output.outputs[0].finish_reason not in ("length", "stop")):
                    raise RuntimeError("unconfirmed prefill")
                return len(rendered["prompt_token_ids"]), getattr(output, "num_cached_tokens", None)
        raise RuntimeError("no prefill receipt")

    def _sampling(self, opts, request_id, revision, deadline_ns=None, **continuation):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        t = self.template
        end_user = t.eos if t.model is Model.QWEN else t._single("<｜Assistant｜>")
        features = opts.render_state.transport() if opts.render_state and not revision else {}
        return SamplingParams(
            **opts.sampling.sampler(), n=1, detokenize=False, output_kind=RequestOutputKind.DELTA,
            stop_token_ids=[t.eos],
            extra_args=dict(skydivelight_id=request_id, revision=revision, close=t.end,
                            **features, **continuation,
                            begin=t.begin, eos=t.eos,
                            profile=t.model.value, end_user=end_user,
                            append_reserve_tokens=self.append_reserve,
                            stream_names=opts.streams.names, stream_kinds=opts.streams.kinds,
                            opens=self.opens, qwen_tool_end=self.tool_end, deadline_ns=deadline_ns)
        )

    async def generate(self, prompts, request_id, opts):
        from vllm.engine.protocol import StreamingInput

        lengths, vision = {}, {}

        async def inputs():
            async for revision, prompt, receipt in prompts:
                stats = {}
                rendered = await render(self.engine, prompt, revision, opts.salt, opts.render_state,
                                        stats=stats)
                vision[revision] = tuple(stats.items())
                lengths[revision] = len(rendered["prompt_token_ids"])
                if receipt is not None:
                    if receipt.progress.status != "queued":
                        return
                    receipt.sent()
                deadline = receipt.deadline_ns if receipt is not None else None
                yield StreamingInput(prompt=rendered, sampling_params=self._sampling(
                    opts, request_id, revision, deadline))

        stream = self.engine.generate(
            inputs(), self._sampling(opts, request_id, 0), request_id, data_parallel_rank=opts.rank
        )
        # Closing AsyncLLM.generate aborts the underlying request, even on cancellation.
        revision = 0
        async with aclosing(stream):
            async for output in stream:
                if output.request_id != request_id or len(output.outputs) != 1:
                    raise RuntimeError("unexpected vLLM response identity or choice count")
                part = sample_from(output.outputs[0])
                yield Sample(part.token_ids, part.finish_reason, part.next_revision, part.edit,
                             lengths.pop(revision, None), getattr(output, "num_cached_tokens", None),
                             part.speculation, vision.pop(revision, ()))
                if part.next_revision is not None:
                    revision = part.next_revision
                    lengths[revision] += part.edit.shift + len(part.edit.notice)
