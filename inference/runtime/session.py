"""Manage turn exclusivity and isolate inference cache scopes."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from secrets import token_hex

from ..api import Sampling, SessionOptions, StreamPolicy
from ..models.base import Prompt
from .backend import Backend, ContinuousBackend, Options, StreamFactory
from .cache import prime
from .generation import Turn
from .history import History, Segment


class Session:
    """The Harness owns semantic history. A new grant needs a new Session."""

    def __init__(
        self, backend: Backend, *, rank=0, defaults=None, options=SessionOptions(),
    ):
        if type(rank) is not int or not 0 <= rank < backend.ranks:
            raise ValueError("invalid data-parallel rank")
        self.backend = backend
        self._history = History()
        self._policy = options.streams
        self._busy = False
        self._closed = False
        self._active = None
        self._reset = self.backend.capabilities.reset_on_frame
        self._base = options.apply(defaults or Sampling(), supports_reset=self._reset)
        salt = token_hex(32)
        self.options = Options(self._base.effective(), rank, salt,
                               render_state=backend.render_state(salt, rank))
        self._stream: ContinuousBackend | None = None
        if backend.capabilities.continuous:
            if not isinstance(backend, StreamFactory):
                raise ValueError("missing continuous backend")
            self._stream = backend.open_stream()
        elif backend.capabilities.vision_prefetch:
            raise ValueError("preparation requires a continuous backend")

    async def close(self):
        self._closed = True
        if self._active is not None and self._active.result is None:
            await self._active.cancel()
        if self._stream is not None:
            await self._stream.close()
        self._history.invalidate()

    @property
    def sampling(self) -> Sampling:
        return self.options.sampling

    @asynccontextmanager
    async def _exclusive(self):
        if self._closed:
            raise RuntimeError("session closed")
        if self._busy:
            raise RuntimeError("concurrent turns require separate sessions")
        self._busy = True
        try:
            yield
        finally:
            self._busy = False

    @asynccontextmanager
    async def _start(self, prompt, tools, options, *, base=None):
        if self._closed:
            raise RuntimeError("session closed")
        opts = self.options
        if options is not None:
            sampling = options.apply(self._base, supports_reset=self._reset)
            opts = replace(opts, sampling=sampling.effective())
        names = tuple(t["function"]["name"] for t in tools)
        if len(set(names)) != len(names):
            raise ValueError("duplicate tool name")
        policy = StreamPolicy(names).intersect(self._policy)
        if options is not None:
            policy = policy.intersect(options.streams)
        previous = frame_seq = None
        if base is not None:
            frame_seq = base.ref.frame_seq
            if self._stream is not None and self._stream.claim():
                previous = Segment(base.prompt, base.previous)
            elif base.previous is not None:
                prompt = await asyncio.to_thread(Segment(base.prompt, base.previous).restart, prompt)
            else:
                prompt = Prompt(base.prompt.ids + prompt.ids, base.prompt.images + prompt.images,
                                len(base.prompt.images))
        # Once a new generation starts, a failure must not revive its parent's actions.
        self._history.invalidate()
        if self._stream is not None and previous is None:
            await self._stream.close()
        if self._closed:
            raise RuntimeError("session closed")
        turn = self._active = Turn(self, prompt, tools, replace(opts, streams=policy),
                                   previous=previous, frame_seq=frame_seq)
        try:
            yield turn
        finally:
            try:
                if turn.result is None:
                    await turn.cancel()
                else:
                    await turn._join()
            finally:
                self._active = None
                if self._stream is not None and (not turn.result or not turn.result.history):
                    await self._stream.close()

    async def _initial(self, messages, images, tools):
        prompt = await asyncio.to_thread(
            self.backend.template.initial, deepcopy(list(messages)), tuple(images),
            deepcopy(list(tools)) if tools else None,
        )

        return prompt

    @asynccontextmanager
    async def turn(self, messages, *, images=(), tools=None, options=None):
        async with self._exclusive():
            declared = tuple(deepcopy(tools or ()))
            prompt = await self._initial(messages, images, declared)
            async with self._start(prompt, declared, options) as turn:
                yield turn

    @asynccontextmanager
    async def resume(self, history, text="", *, image=None, tool_results=(), options=None):
        async with self._exclusive():
            base = self._history.resolve(history, prepared=False)
            if image is not None and history.frame_seq is not None and image.seq <= history.frame_seq:
                raise ValueError("stale frame")
            addition = await asyncio.to_thread(
                self.backend.template.continuation, base.receipts(tool_results), text, image,
            )
            async with self._start(addition, base.tools, options, base=base) as turn:
                yield turn

    async def prefill(self, messages, *, images=(), tools=None):
        async with self._exclusive():
            if self._stream is not None:
                await self._stream.close()
            declared = tuple(deepcopy(tools or ()))
            seed = tuple(deepcopy(messages))
            prompt = await self._initial(seed, images, declared)
            return await prime(self.backend, self.options, self._history, prompt, declared, seed)

    async def catch_up(self, history, messages, *, images=()):
        async with self._exclusive():
            base = self._history.resolve(history, prepared=True)
            if not messages:
                raise ValueError("expected newer history")
            seed = base.seed + tuple(deepcopy(messages))
            prompt = await self._initial(seed, base.prompt.images + tuple(images), base.tools)
            prompt = replace(prompt, reusable_images=len(base.prompt.images))
            return await prime(self.backend, self.options, self._history, prompt, base.tools, seed)

    @asynccontextmanager
    async def prepared(self, history, *, options=None):
        async with self._exclusive():
            base = self._history.resolve(history, prepared=True)
            prompt = replace(base.prompt, reusable_images=len(base.prompt.images))
            async with self._start(prompt, base.tools, options) as turn:
                yield turn
