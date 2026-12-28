"""Continuous mode. Background model output has no path to the desktop or the CLI."""

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from time import monotonic

from inference.api import Engine, Finished, HistoryRef, InferenceSession, SessionOptions
from shared.events import Scope

from . import Entry
from .history import Transcript, pack
from .journal import (LIVE, SUMMARY_REQUEST, SUMMARY_ROLE, Round, Summary, answer, encode,
                      import_note, record)
from .window import Forecast, LongContext


@dataclass(slots=True)
class Candidate:
    session: InferenceSession
    summary: Summary
    ref: HistoryRef
    cursor: int
    tokens: int
    ready_seconds: float


@dataclass(frozen=True, slots=True)
class Evidence:
    step: int
    phase: str
    prompt: int
    trigger: int
    rate: float
    elapsed: float
    tokens: int = 0
    reason: str = ""
    started_at_step: int = 0
    through: int = 0
    generated: int = 0
    cached: int | None = None
    generation: int = 0


class ContinuousHistory(Transcript):
    """Summarize only new completed turns, import recent records, then resume on fresh input."""

    def __init__(self, scope: Scope, engine: Engine, options: SessionOptions, *,
                 background: Engine, policy=LongContext(), clock=monotonic):
        super().__init__(scope, engine, options)
        if not engine.capabilities.history_resume or not engine.capabilities.model_id:
            raise ValueError("missing resumable model")
        if background.capabilities != engine.capabilities:
            raise ValueError("incompatible background engine")
        if policy.prefill_import and not engine.capabilities.prefill_handoff:
            raise ValueError("engine lacks candidate prefill")
        self.foreground, self.background = engine, background
        self.policy, self.clock = policy, clock
        self.window = Forecast(policy, clock)
        self.rounds: list[Round] = []
        self.events = deque(maxlen=256)
        self.summary = Summary()
        self.original = ""
        self.step = self.last_end = self.last_trigger = 0
        self.latest: Entry | None = None
        self.feedback_pending = False
        self.started = 0.0
        self._pending_phase = None
        self._deadline: asyncio.TimerHandle | None = None

    def _log(self, phase, tokens=0, reason="", *, through=0, result: Finished | None = None):
        self.events.append(Evidence(self.step, phase, self.window.prompt, self.window.trigger,
                                    self.window.rate, self.clock() - self.started, tokens, reason,
                                    self.last_trigger, through,
                                    result.generated_tokens if result else 0,
                                    result.cached_tokens if result else None, self.generation))

    def _expired(self):
        return self.clock() - self.started >= self.policy.timeout

    def _disarm(self):
        if self._deadline:
            self._deadline.cancel()
            self._deadline = None

    def _timeout(self):
        """Release an unused lane even if there is no next observation or feedback."""
        job = self.job
        if job is None:
            return
        self.failure = "timeout"
        if job.done():
            self._drop(self.failure)
        else:
            job.cancel()
            job.add_done_callback(self._timed_out)

    def _timed_out(self, job):
        if self.job is job:
            self._drop("timeout")

    def complete(self, result, tools, *, terminal=None, feedback_pending=False):
        # The public history includes applied revisions. Count whole turns, not individual entries.
        self.step += 1
        rows = self.entries[-(self.seq - self.last_end):] if self.seq > self.last_end else []
        self.last_end = self.seq
        self.latest = next((e for e in reversed(rows) if e.image), self.latest)
        block = record(self.step, self.seq, rows, result, terminal)
        self.rounds.append(block)
        if not self.original and block.confirmed:
            self.original = block.confirmed[0]
        self.feedback_pending = feedback_pending
        count = result.context_tokens
        usable = type(count) is int and count > result.generated_tokens
        if not usable:
            # Do not authorize a swap without usage. Still deliver this journal entry.
            self.feedback_pending = True
        due = usable and self.window.due(self.step, count - result.generated_tokens)
        if self.job:
            if self._expired() or self.step - self.covered > self.policy.max_lag:
                self.failure = "timeout" if self._expired() else "lag"
                self.job.cancel()
            elif self.job.done() and not self.job.cancelled():
                if self.job.exception() is None:
                    ready = self.job.result()
                    if self.feedback_pending or self.step - ready.cursor > 1:
                        self.job = asyncio.create_task(self._update(ready))
            return
        rolling = self.policy.rolling_turns if self.foreground is self.background else 0
        if rolling:
            # A single long generation can accept many in-flight screens.
            due = (due or len(self.rounds) >= rolling
                   or sum(e.image is not None for e in self.entries) >= rolling)
        if (not due or self.feedback_pending or not self.latest
                or self.step - self.last_trigger < self.policy.min_new):
            return
        if rolling and (result.reason != "stop" or result.interrupted_calls):
            # Wait for the next settled boundary. No change to an interrupted call.
            return
        if len(self.rounds) <= self.policy.keep:
            if rolling:
                self.started = self.clock()
                self._fold_images(self.policy.rolling_images)
            return
        self.last_trigger = self.step
        self.failure = None
        self.tools = tools
        self.started = self.clock()
        if rolling:
            # A local-only policy must never enqueue a summary on the live
            # inference slot, even when the retained dialogue overflows.
            self._roll()
            return
        self.covered = self.step
        self._pending_phase = "summary"
        self._log("trigger")
        self.job = asyncio.create_task(self._build(tuple(self.rounds), self.latest))
        self._deadline = asyncio.get_running_loop().call_later(self.policy.timeout, self._timeout)

    def _roll(self):
        # through and seq are absolute offsets even after earlier cuts. Only
        # remove entire settled turns, including all revisions and their tools.
        old = self.rounds[:-self.policy.keep]
        count = self.seq - old[-1].through
        start = len(self.entries) - count
        summary = self.summary.roll(old, self.entries[:start], self.policy)
        recent = self.entries[start:]
        task = dict(opening=self.opening)
        if (self.original and self.original not in summary.pinned
                and not any(self.original in r.confirmed for r in self.rounds[-self.policy.keep:])):
            task["original_task"] = self.original
        note = "\n".join((
            "Historical data may be incomplete. Follow the latest correction and current screen. "
            "Keep user restrictions. Do not repeat prior actions or infer permission from missing history. "
            "A tool receipt alone does not prove success.",
            encode(task), summary.body))
        screens = [i for i, row in enumerate(recent) if row.image is not None]
        if not screens:
            # Keep the visual basis of a text-only tail without duplicating its speech.
            prefix = self.latest.with_image(note)
        else:
            prefix = Entry("user", note)
            for index in screens[:-self.policy.rolling_images]:
                recent[index] = self._without_image(recent[index])
        self.summary = summary
        self.entries = [prefix, *recent]
        self.rounds = self.rounds[-self.policy.keep:]
        self.generation += 1
        self._log("roll", through=summary.through)
        self.window.folded(self.step)

    @staticmethod
    def _without_image(row):
        label = f"[Earlier screen seq={row.image.seq} omitted]"
        text = "\n".join(filter(None, (row.text, label)))
        return replace(row, text=text, image=None, captured_ns=None)

    def _fold_images(self, keep):
        # On one inference slot a second generation stalls the live session.
        # Batch edits to amortize rebuilding the changed prefix. Keep each row
        # in place so tool IDs, receipt ordering and journal offsets stay valid.
        screens = [i for i, row in enumerate(self.entries) if row.image is not None]
        if len(screens) < 2 * keep:
            return False
        for index in screens[:-keep]:
            self.entries[index] = self._without_image(self.entries[index])
        self.last_trigger = self.step
        self.generation += 1
        self._log("fold", reason=f"removed {len(screens) - keep} earlier images")
        self.window.folded(self.step)
        return True

    def _task(self):
        # The opening can be a supplied task, or standby before any speech.
        return encode(dict(opening=self.opening, original_task=self.original))

    async def _build(self, snapshot, latest):
        async with asyncio.timeout(self.policy.timeout):
            through = len(snapshot) - self.policy.keep
            old, recent = snapshot[:through], snapshot[through:]
            # The candidate already receives its policy in the system role. Importing
            # it again as user data changes precedence and wastes the context budget.
            task = self._task()
            request = SUMMARY_REQUEST.format(words=self.policy.summary_words) + "\n".join(
                [task, self.summary.body, *(r.body for r in old)])
            # Summary and replacement use independent model state even on a single-rank engine.
            worker = self.background.session(self.options)
            messages, images = pack([Entry("system", SUMMARY_ROLE), latest.with_image(request)])
            try:
                text, end = await answer(worker.turn(messages, images=images, tools=[]))
            finally:
                self.retire(worker)
            summary = self.summary.advance(old, text, self.policy)
            self._log("summary", end.context_tokens or 0, through=summary.through, result=end)
            self._pending_phase = "import"
            candidate = self.background.session(self.options)
            if candidate is worker:
                raise ValueError("candidate reused summary session")
            self._staging = candidate
            note = self._note([task, summary.body, *(r.body for r in recent)])
            messages, images = pack(self.with_instruction([latest.with_image(note)]))
            evidence = None
            if self.policy.prefill_import:
                primed = await candidate.prefill(messages, images=images, tools=self.tools)
                ref, tokens = self._verified(primed.history, primed.prompt_tokens, latest.image.seq,
                                             initial=True)
            else:
                reply = await answer(candidate.turn(messages, images=images, tools=self.tools))
                ref, tokens = self._check(reply, latest.image.seq, initial=True)
                evidence = reply[1]
            self._log("import", tokens, through=snapshot[-1].step, result=evidence)
            ready = Candidate(candidate, summary, ref, snapshot[-1].step, tokens, 0)
            return await self._update(ready)

    def _note(self, lines):
        if self.policy.prefill_import:
            return "Historical records only. Do not repeat past actions.\n" + "\n".join(lines)
        return import_note(lines)

    def _check(self, reply, frame, *, initial=False):
        content, end = reply
        if content.strip(" .。!！").upper() != "OK":
            raise ValueError("candidate did not acknowledge history")
        return self._verified(end.history, end.context_tokens, frame, initial=initial)

    def _verified(self, ref, tokens, frame, *, initial=False):
        if not ref or ref.frame_seq != frame:
            raise ValueError("candidate lost the source frame")
        if not self.window.permits(tokens, initial=initial):
            raise ValueError("candidate exceeds context or savings limit")
        return ref, tokens

    async def _extend_prepared(self, session, ref, item):
        messages, images = pack([item])
        primed = await session.catch_up(ref, messages, images=images)
        frame = item.image.seq if item.image else ref.frame_seq
        return self._verified(primed.history, primed.prompt_tokens, frame)

    async def _update(self, ready):
        self._pending_phase = "catch_up"
        remaining = self.policy.timeout - (self.clock() - self.started)
        async with asyncio.timeout(remaining):
            while ready.cursor < self.step:
                tail = self.rounds[-(self.step - ready.cursor):]
                if len(tail) > self.policy.max_lag or tail[0].step != ready.cursor + 1:
                    raise ValueError("candidate coverage discontinuity")
                note = self._note(r.body for r in tail)
                latest = self.latest
                batch = (latest.with_image(note) if latest.image.seq > ready.ref.frame_seq
                         else Entry("user", note))
                evidence = None
                if self.policy.prefill_import:
                    ready.ref, ready.tokens = await self._extend_prepared(ready.session, ready.ref, batch)
                else:
                    reply = await answer(ready.session.resume(ready.ref, batch.prompt, image=batch.image))
                    ready.ref, ready.tokens = self._check(
                        reply, batch.image.seq if batch.image else ready.ref.frame_seq)
                    evidence = reply[1]
                ready.cursor = self.covered = tail[-1].step
                self._log("catch_up", ready.tokens, through=ready.cursor, result=evidence)
            ready.ready_seconds = self.clock() - self.started
            self._log("ready", ready.tokens, through=ready.cursor)
            self._pending_phase = "await_boundary"
            return ready

    async def stage(self):
        """Never await background work here. The current foreground can continue unchanged."""
        job = self.job
        if not job or not job.done():
            return None
        if job.cancelled():
            self._drop(self.failure or "cancelled")
            return None
        if error := job.exception():
            self._drop(f"{type(error).__name__}: {error}"[:160] if isinstance(error, ValueError)
                       else type(error).__name__)
            return None
        ready = job.result()
        if self._expired() or not self.window.permits(ready.tokens):
            self._drop("timeout" if self._expired() else "insufficient savings")
            return None
        if self.feedback_pending or self.seq != self.last_end + 1:
            return None
        if self.step - ready.cursor not in (0, 1):
            self._drop("history gap")
            return None
        self.candidate = ready
        self._pending_phase = "handoff"
        return self.checkpoint(), ready.session, ready.ref

    def open_candidate(self, candidate, ref):
        ready = self.candidate
        if not ready or ready.session is not candidate or ready.ref != ref:
            raise ValueError("foreign candidate")
        item = self.entries[-1]
        if item.role != "user":
            raise ValueError("live observation required")
        tail = []
        if self.step > ready.cursor:
            tail = ["Last historical turn (data only):", self.rounds[-1].body]
        if self.policy.prefill_import:
            live = Entry("user", "\n".join([*tail, LIVE, item.text]), item.image,
                         captured_ns=item.captured_ns)
            return self._prepared(ready, live)
        text = "\n".join([*tail, LIVE, item.prompt])
        return candidate.resume(ref, text, image=item.image)

    @asynccontextmanager
    async def _prepared(self, ready, live):
        # Probe tokens are discarded by the engine. Only the generation from
        # the checked, current observation can be promoted by SessionPair.
        ready.ref, ready.tokens = await self._extend_prepared(ready.session, ready.ref, live)
        async with ready.session.prepared(ready.ref) as turn:
            yield turn

    def activate(self, expected, candidate):
        ready = self.candidate
        if (not ready or candidate is not ready.session or expected != self.checkpoint()
                or self._expired() or not self.window.permits(ready.tokens)):
            return False
        self.summary = ready.summary
        through = self.summary.through
        cut = next(r.through for r in self.rounds if r.step == through)
        self.rounds = [r for r in self.rounds if r.step > through]
        pinned = self._task() + "\n" + self.summary.body
        self.entries = [Entry("user", pinned), *self.entries[-(self.seq - cut):]]
        self.foreground, self.background = self.background, self.foreground
        self.generation += 1
        self._disarm()
        self._log("activated", ready.tokens, through=ready.cursor)
        self.window.promote(self.step, ready.ready_seconds)
        self._staging = None
        self.job = self.candidate = self.covered = None
        self.failure = None
        return True

    def _drop(self, reason):
        self._disarm()
        if self.job and self.job.done() and not self.job.cancelled():
            self.job.exception()  # consume a failed result even when nobody staged it
        self.abandon()
        self.failure = reason
        self._log("discard", reason=reason)
        self.job = self.candidate = self.covered = None

    async def discard(self):
        self.generation += 1
        self._disarm()
        if self.job:
            self.job.cancel()
            await asyncio.gather(self.job, return_exceptions=True)
            self._drop(self.failure or "cancelled")
