"""Synthetic, manually clocked streams. No private engine, client or model imports."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from time import monotonic_ns

from inference.api import (Capabilities, Content, Finished, HistoryRef, Prefilled,
                           Progress, Revision, RGB, Sampling, SessionOptions, ToolFragment, Update)
from shared.events import FrameRef, Grant, Scope, Video
from server.observation import Observation, Region, View
from server.speech import Transcript


SCOPE = Scope("synthetic", 1)
GRANT = Grant(SCOPE, video=True, audio=True, input=True, overlay=True)


def frame_clock():
    """Elapsed nanoseconds in the same zero-based domain as the synthetic frames."""
    origin = monotonic_ns()
    return lambda: monotonic_ns() - origin


def frame(seq, scope=SCOPE):
    return FrameRef(scope, seq, f"capture-{seq}", seq, 512, 768)


def view(seq, scope=SCOPE):
    return View(frame(seq, scope), RGB(seq, 256, 256, bytes([seq % 256]) * 196608),
                Region(0, 0, 512, 768), Region(0, 0, 256, 256))


def observe(seq=None, *speech, feedback=""):
    return Observation(None if seq is None else view(seq), speech, feedback)


def words(rev, text, kind="final", uid="u"):
    return Transcript(SCOPE, uid, rev, kind, text)


class FakeBridge:
    plan_tool = {"type": "function", "function": {"name": "update_plan",
                 "description": "synthetic plan", "parameters": {"type": "object"}}}

    async def plan(self, cid, args, counts):
        return "Plan updated"

    async def ticket(self, cid, note, error, counts):
        pass

    async def finish(self, text, counts):
        pass


@asynccontextmanager
async def mock_bridge(settings, task):
    yield FakeBridge()


class Pipe:
    def __init__(self):
        self.queue = asyncio.Queue()

    def __call__(self):
        return self.__aiter__()

    def send(self, *values):
        for value in values:
            self.queue.put_nowait(value)

    async def get(self):
        return await asyncio.wait_for(self.queue.get(), timeout=2)

    async def __aiter__(self):
        while (value := await self.queue.get()) is not None:
            yield value


class Peer:
    def __init__(self):
        self.events = Pipe()
        self.audio = Pipe()
        self.video = Pipe()
        self.commands = Pipe()
        self.closed = False

    def send_frame(self, seq):
        self.video.send(Video(frame(seq), b"synthetic"))

    async def dispatch(self, command):
        self.commands.send(command)

    async def close(self):
        self.closed = True


class MockEngine:
    def __init__(self, model="qwen4"):
        self.capabilities = Capabilities(
            append_while_thinking=True, reset_on_frame=False,
            parsed_events=True, early_tool_commit=True, stream_type=True, stream_say=True, stream_actions=True,
            interrupt_public_output=True, prefill_handoff=True, model_id=model,
            history_resume=True)
        self.sessions = []
        self.started = Pipe()
        self.warmed = Pipe()
        self.gate = asyncio.Event()
        self.gate.set()
        self.counter = 0

    def session(self, options=SessionOptions()):
        session = Session(self, options)
        self.sessions.append(session)
        return session


class Session:
    def __init__(self, engine, options):
        self.engine = engine
        self.base = options.apply(Sampling(), supports_reset=engine.capabilities.reset_on_frame)
        self.sampling = self.base.effective()
        self.active = None
        self.ref = None
        self.prefix = []
        self.images = []

    @asynccontextmanager
    async def turn(self, messages, *, images=(), tools=None, options=None, mode="turn"):
        assert self.active is None
        self.engine.counter += 1
        sampling = (options or SessionOptions()).apply(
            self.base, supports_reset=self.engine.capabilities.reset_on_frame).effective()
        req = Request(self, mode, messages, images, tools, sampling)
        self.active = req
        self.engine.started.send(req)
        try:
            yield req
        finally:
            if not req.closed:
                await req.cancel()
            self.active = None

    def resume(self, history, text="", *, image=None, tool_results=(), options=None):
        assert history is self.ref
        self.received = tuple(tool_results)
        return self.turn([text], images=[image] if image else [], mode="resume", options=options)

    async def prefill(self, messages, *, images=(), tools=None):
        assert self.active is None
        self.prefix = list(messages)
        self.images = list(images)
        self.engine.warmed.send(self)
        await self.engine.gate.wait()
        self.ref = HistoryRef(str(len(self.prefix)), images[-1].seq if images else None)
        return Prefilled(self.ref, 10, None, 1)

    async def catch_up(self, history, messages, *, images=()):
        assert history is self.ref
        return await self.prefill(self.prefix + list(messages), images=self.images + list(images))

    def prepared(self, history, *, options=None):
        assert history is self.ref
        return self.turn(self.prefix, images=self.images, mode="prepared", options=options)


class Request:
    def __init__(self, session, mode, messages, images, tools, sampling):
        self.sampling = sampling.effective()
        self.deadlines = []
        self.session = session
        self.id = f"r{session.engine.counter}"
        self.mode, self.messages, self.images, self.tools = mode, messages, images, tools
        self.public = Pipe()
        self.decoded = asyncio.Event()
        self.producer_done = False
        self.added = Pipe()
        self.seq = images[-1].seq if images else (
            session.ref.frame_seq if mode == "resume" else None)
        self.seqs = [self.seq]
        self.progress = [Progress(status="applied")]
        self.waiters = [None]
        self.result = None
        self.commits = {}
        self.reject_once = False
        self.cancelled = False

    @property
    def closed(self):
        return self.producer_done

    async def wait_started(self):
        await self.decoded.wait()
        return not self.cancelled and (self.result is None or self.result.reason != "cancelled")

    async def events(self, *, on_decode=None):
        async for event in self.public():
            if (isinstance(event, ToolFragment) and event.phase == "commit"
                    and event.request_id == self.id and event.revision < len(self.seqs)
                    and self.progress[event.revision].status == "applied"
                    and self.seqs[event.revision] == event.frame_seq):
                self.commits[event.call_id] = event
            if isinstance(event, Finished):
                event = self.result = replace(event, committed_calls=tuple(self.commits))
            yield event

    def __aiter__(self):
        raise AssertionError("raw tokens must never be consumed")

    def append(self, text="", *, image=None, deadline_ns=None):
        assert not self.closed
        if self.reject_once or self.progress[-1].status in ("queued", "sent", "committed"):
            self.reject_once = False
            raise BufferError
        self.deadlines.append(deadline_ns)
        rev = len(self.progress)
        self.seqs.append(image.seq if image else self.seq)
        self.progress.append(Progress())
        waiter = asyncio.Event()
        self.waiters.append(waiter)

        async def wait():
            await waiter.wait()
            return self.progress[rev]

        update = Update(self.id, rev, self.seqs[rev], monotonic_ns(),
                        lambda: self.progress[rev], wait)
        self.added.send((text, image, update))
        return update

    def settle(self, status="applied", *, applied_ns=None):
        if status == "applied" and applied_ns is None:
            applied_ns = monotonic_ns()
        self.progress[-1] = replace(self.progress[-1], status=status, applied_ns=applied_ns)
        if status in ("applied", "committed_no_output"):
            self.seq = self.seqs[-1]
        if status not in ("queued", "sent", "committed"):
            self.waiters[-1].set()

    def emit(self, rev, cid="a", name="click", phase="commit", offset=0,
             text="", args='{"x":10,"y":20}', stream=None):
        event = ToolFragment(self.id, rev, self.seqs[rev], self.id + "/" + cid, name, phase,
                             offset, text, args, stream)
        self.decoded.set()
        self.public.send(event)
        return event

    def content(self, rev, text):
        self.decoded.set()
        self.public.send(Content(self.id, rev, self.seqs[rev], text))

    def end(self, reason="stop", disposition="not_applied", *, context_tokens=32):
        assert not self.closed
        if self.progress[-1].status in ("queued", "sent", "committed"):
            self.settle(disposition)
        revisions = tuple(Revision(i, seq, 0, self.progress[i], 1, None)
                          for i, seq in enumerate(self.seqs))
        self.session.ref = HistoryRef(self.id, self.seq) if reason == "stop" else None
        self.producer_done = True
        self.decoded.set()
        result = Finished(self.id, reason, revisions, tuple(self.commits), (), context_tokens, None,
                               self.session.ref, monotonic_ns(), self.sampling, None)
        if reason == "cancelled":
            self.result = result
            self.public.send(None)
        else:
            self.public.send(result, None)

    async def cancel(self):
        self.cancelled = True
        while not self.public.queue.empty():
            self.public.queue.get_nowait()
        if not self.closed:
            self.end("cancelled", "cancelled")
        else:
            self.public.send(None)
