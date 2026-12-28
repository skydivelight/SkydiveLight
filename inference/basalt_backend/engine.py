"""Translate one ordered Basalt pipe into the revision-aware LocalEngine port."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import replace
from math import isfinite
from threading import Event
from time import monotonic_ns

from ..api import Capabilities, StreamPolicy
from ..models.base import Model, Prompt
from ..models.output import Reader
from ..models.qwen4.parser import SYNTAX
from ..runtime.backend import Sample
from ..runtime.continuation import Edit
from ..vllm_backend.boundary import public_edit
from .native import NativeDriver
from .qwen import BasaltTemplate


def _report(turn, segment, prefill, images, stats, start, first, end):
    """Only fixed numeric fields may leave the model worker. Missing values are -1."""
    def number(key):
        value = stats.get(key)
        if type(value) is int:
            return value
        return round(value, 2) if type(value) is float and isfinite(value) else -1

    fields = ("prompt_tokens", "reused", "prompt_read", "prompt_ms", "decode_ms", "generated")
    native = " ".join(f"{key}={number(key)}" for key in fields)
    first_ms = -1 if first is None else round((first - start) / 1e6, 2)
    total_ms = round((end - start) / 1e6, 2)
    try:
        print(f"[basalt] turn={turn} segment={segment} prefill={int(prefill)} images={images} "
              f"{native} first_ms={first_ms} total_ms={total_ms}", flush=True)
    except (OSError, ValueError):  # A closed diagnostic stream must not stop inference.
        pass


class BasaltBackend:
    """One local trust domain per process. Never expose this slot to multiple tenants."""

    ranks = 1
    capabilities = Capabilities(
        append_while_thinking=True, reset_on_frame=False, parsed_events=True,
        early_tool_commit=True, stream_type=True, stream_say=True, stream_actions=True,
        prefill_handoff=True, model_id=Model.QWEN.value, history_resume=True,
        reasoning_effort="low", interrupt_public_output=True,
    )

    def __init__(self, root, config, *, direct=False, interrupt_public_output=True, stats=False):
        if type(stats) is not bool:
            raise ValueError("engine.stats must be a boolean")
        self._stats = stats
        self._turn = 0
        self._driver = NativeDriver(root, config, direct=direct)
        self.capabilities = replace(self.capabilities, interrupt_public_output=interrupt_public_output)
        self._lock = asyncio.Lock()
        self._pool = None

    async def __aenter__(self):
        if self._pool is not None:
            raise RuntimeError("Basalt already running")
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="basalt-pipe")
        try:
            await asyncio.get_running_loop().run_in_executor(self._pool, self._driver.__enter__)
            self.template = BasaltTemplate(self._driver.srv)
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        async with self._lock:
            pool, self._pool = self._pool, None
            if pool:
                try:
                    await asyncio.get_running_loop().run_in_executor(pool, self._driver.close)
                finally:
                    pool.shutdown()

    def parser(self, tools, *, streams=StreamPolicy()):
        return self.template.parser(tools, streams)

    def render_state(self, salt, rank):
        return None

    def _reader(self, streams):
        if self.capabilities.interrupt_public_output:
            t = self.template
            return Reader(t.tokenizer, SYNTAX, t.begin, t.end, t.eos, t.opens, streams=streams)

    def _edit(self, reader, thinking, addition, receipt):
        if thinking:
            return Edit()
        if reader is not None:
            deadline = receipt.deadline_ns
            return public_edit(self.template.tokenizer, {"end_user": self.template.eos},
                               reader, addition.ids,
                               expired=None if deadline is None else monotonic_ns() >= deadline)

    async def _read(self, prompt, cap, sampling, stop, budget, *, segment, prefill=False):
        """Cancellation waits for pipe drainage even if the consumer has gone away."""
        if self._pool is None:
            raise RuntimeError("open BasaltBackend with async with")
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        cancel = Event()

        def pump():
            thinking = budget is not None
            if self._stats:
                if segment == 1:
                    self._turn += 1
                first, stats = None, {}
                start = monotonic_ns()
            try:
                tokens = self._driver.generate(prompt, cap, sampling, stop, cancel)
                for n, token in enumerate(tokens, 1):
                    if self._stats and n == 1:
                        first = monotonic_ns()
                    if token == self.template.end:
                        thinking = False
                    if thinking and n >= budget:
                        stop.set()
                    loop.call_soon_threadsafe(queue.put_nowait, token)
                if self._stats:
                    stats = self._driver.last
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)
                if self._stats:
                    _report(self._turn, segment, prefill, len(prompt.images), stats,
                            start, first, monotonic_ns())

        worker = loop.run_in_executor(self._pool, pump)
        try:
            while (token := await queue.get()) is not None:
                yield token
        finally:
            cancel.set()
            await asyncio.shield(worker)

    async def prefill(self, prompt, opts):
        async with self._lock:
            stream = self._read(prompt, 1, {"temperature": 0}, Event(), None, segment=1, prefill=True)
            async with aclosing(stream):
                async for _ in stream:
                    pass
            stats = self._driver.last
            if stats["finish"] not in ("stop", "length") or stats["generated"] != 1:
                raise RuntimeError("unconfirmed Basalt prefill")
            return stats["prompt_tokens"], stats.get("reused")

    async def generate(self, prompts, request_id, opts):
        async with self._lock, aclosing(prompts):
            _, prompt, _ = await anext(prompts)
            sampling = opts.sampling.sampler()
            remaining = sampling.pop("max_tokens")
            allowance = sampling.pop("thinking_token_budget")
            thinking = True
            reader = self._reader(opts.streams)
            accounted = 0
            segment = 0
            # Keep the next offer outstanding over forced thinking-budget boundaries.
            offer = asyncio.create_task(anext(prompts))
            try:
                while remaining:
                    stop = Event()
                    accepted = []
                    sent = None
                    budget = allowance if thinking else None
                    segment += 1
                    stream = self._read(prompt, remaining, sampling, stop, budget, segment=segment)
                    async with aclosing(stream):
                        async for token in stream:
                            accepted.append(token)
                            remaining -= 1
                            if token == self.template.end:
                                thinking = False
                            elif thinking:
                                allowance = max(0, allowance - 1)
                            if reader is not None and not thinking:
                                for _ in reader.read((token,)):
                                    pass
                            if offer.done() and sent is None and remaining:
                                rev, addition, receipt = offer.result()
                                edit = self._edit(reader, thinking, addition, receipt)
                                if edit is not None and receipt.progress.status == "queued":
                                    receipt.sent()
                                    sent = rev, addition, receipt, thinking
                                    stop.set()
                            yield Sample((token,), None)

                    stats = self._driver.last
                    finish = stats["finish"]
                    size = stats["prompt_tokens"]
                    # Replayed IDs count once. Physical cache hits stay separately observable.
                    usage = dict(input_tokens=max(0, size - accounted),
                                 cached_tokens=stats.get("reused"),
                                 vision=(("basalt_prompt", size),
                                         ("basalt_reused", stats.get("reused", 0))))
                    accounted = size + len(accepted)
                    if finish == "stop" or accepted[-1:] == [self.template.eos]:
                        eos = () if accepted[-1:] == [self.template.eos] else (self.template.eos,)
                        yield Sample(eos, "stop", **usage)
                        return
                    if finish == "length" or not remaining:
                        yield Sample((), "length", **usage)
                        return
                    if finish != "cancel" or not stop.is_set() or not accepted:
                        raise RuntimeError(f"unexpected Basalt finish {finish!r}")

                    prefix = prompt.ids + tuple(accepted)
                    edit = None
                    if sent is not None:
                        rev, addition, receipt, was_thinking = sent
                        # A speculative tail may have crossed a tool or UTF-8 boundary.
                        # Recompute at the actual end. Never cut a new public fragment
                        # on a STOP requested during private thought.
                        if was_thinking == thinking:
                            edit = self._edit(reader, thinking, addition, receipt)
                    if edit is not None:
                        # Even tokens accepted by speculative decoding *after* STOP belong
                        # to the old revision. Commit only after its final receipt.
                        prompt = Prompt(prefix + edit.apply(addition.ids), prompt.images + addition.images,
                                        len(prompt.images))
                        yield Sample((), "stop", next_revision=rev, edit=edit, **usage)
                        offer = asyncio.create_task(anext(prompts))
                        thinking = True
                        if reader:
                            reader.reset()
                        # Qwen's budget belongs to the logical turn, including MTP
                        # tokens in the STOP tail. Never buy more thought by appending.
                        if not allowance:
                            closure = (self.template.end,)
                            if reader:
                                tuple(reader.read(closure))
                            remaining -= 1
                            thinking = False
                            yield Sample(closure, None if remaining else "length")
                            prompt = Prompt(prompt.ids + closure, prompt.images, len(prompt.images))
                            accounted += 1
                    else:
                        # STOP can race </think>. Never interrupt a public tool or invent
                        # its closure. Resume that exact public prefix in this case.
                        closure = (self.template.end,) if thinking else ()
                        if closure and reader:
                            for _ in reader.read(closure):
                                pass
                        remaining -= len(closure)
                        thinking = False
                        yield Sample(closure, None if remaining else "length", **usage)
                        prompt = Prompt(prefix + closure, prompt.images, len(prompt.images))
                        accounted += len(closure)
            finally:
                offer.cancel()
                await asyncio.gather(offer, return_exceptions=True)
