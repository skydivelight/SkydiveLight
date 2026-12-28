"""One grant, one foreground reader. Device delivery never runs in the reader."""

import asyncio
from collections import deque
from contextlib import aclosing
from dataclasses import replace
from time import monotonic_ns

from inference.api import Capabilities, Finished, Generation, ImagePreparation, InferenceSession, Update
from shared.events import Action, Control, Grant
from shared.protocol.preferences import DEFAULT_LANGUAGE

from ..actions.channels import Capacity, Channels
from ..actions.desktop import Desktop
from ..actions.ledger import FirstInput
from ..codex.session import open_bridge
from ..codex.transport import CLI
from ..memory import Memory
from ..observation import Observation
from ..observation.live import Schedule
from . import failures
from .dispatch import TurnDispatch
from .guidance import grid, initial_task, instruction_for
from .inbox import Inbox
from .segment import FOLLOWUP, final_text, task_end
from .sessions import SessionPair
from .turn import Offered, TurnFailure, TurnState, entry


REQUIRED_CAPABILITIES = ("parsed_events", "append_while_thinking", "early_tool_commit",
                         "interrupt_public_output")


class LiveHarness:
    def __init__(self, grant: Grant, capabilities: Capabilities, actions: Desktop,
                 memory: Memory, *, audit_size=128, instruction=None, language=DEFAULT_LANGUAGE,
                 cli: CLI = CLI(), bridge_factory=open_bridge, capacity: Capacity = Capacity(),
                 continuous_task: bool = False):
        if not (all(getattr(capabilities, name) for name in REQUIRED_CAPABILITIES)
                and (not grant.input or not actions.options.stream_type or capabilities.stream_type)
                and (not grant.overlay or not actions.options.visual_replies
                     or not actions.options.stream_say or capabilities.stream_say)):
            raise ValueError("missing public streaming capabilities")
        if memory.scope != grant.scope or actions.scope != grant.scope:
            raise ValueError("foreign grant")
        if capabilities != memory.engine.capabilities:
            raise ValueError("engine capabilities do not match the negotiated profile")
        if type(audit_size) is not int or audit_size <= 0:
            raise ValueError("invalid audit size")
        self.grant, self.cap = grant, capabilities
        self.actions, self.memory = actions, memory
        policy = getattr(memory, "policy", None)
        self._rolling = bool(getattr(policy, "rolling_turns", 0))
        self._trace_turns = getattr(policy, "trace_turns", False)
        self.wait_instruction = actions.protocol.wait_instruction
        self.task = initial_task(grant, instruction, self.wait_instruction)
        self.language = language
        self.memory.opening = self.task
        self.voice_start = instruction is None and grant.audio and grant.video
        if type(continuous_task) is not bool:
            raise ValueError("invalid continuous task setting")
        self.continuous_task = continuous_task
        self.memory.instruction = instruction_for(grant, actions, language, voice_start=self.voice_start,
                                                  continuous_task=continuous_task)
        self.tool_results = ()
        self.next_note = ""
        if "update_plan" in actions.channels:
            raise ValueError("update_plan belongs to Codex CLI")
        self.sessions = SessionPair(memory, cli, bridge_factory, self.task, lambda: actions.declarations(grant))
        self.inbox = Inbox(grant)
        self.results = deque(maxlen=audit_size)
        self.terminals = deque(maxlen=audit_size)
        self.failures = deque(maxlen=audit_size)
        self.dispositions = deque(maxlen=audit_size)
        self.commands = Channels(capacity, actions)
        self.wake = asyncio.Event()
        self.state = None
        self.turn = self.last = self.history = None
        self.eof = self.started = False
        self.generation = self.cutoff = 0
        self.video_floor = -1
        self.video_live = grant.video
        self.media = {}
        self.speech_receipts = None
        self.on_observed = None
        self.paused = self.revoked = False

    @property
    def tools(self):
        return self.sessions.tools

    @property
    def agent(self):
        return self.sessions.agent

    @property
    def session(self):
        return self.sessions.session

    def configure_observations(self, schedule: Schedule):
        if self.started:
            raise ValueError("configure negotiated observation policy before running")
        self.inbox = Inbox(self.grant, schedule, voice_start=self.voice_start)
        # Video and receipts travel independently. The post-action frame
        # might already be in the inbox when the receipt finally arrives.
        cadence = schedule.cadence
        self.actions.on_receipt = self.wake.set if cadence.post_input_ms or cadence.early_input_ns else None

    def video_status(self, error: str | None, *, through_seq: int = -1):
        self.video_live = error is None
        self.media["video"] = "live" if self.video_live else error
        if not self.video_live:
            self.video_floor = max(self.video_floor, through_seq)
            self.inbox.gap(self.video_floor)
            self.commands.discard("video gap")
            self.actions.video_gap(self.video_floor)

    async def control(self, event: Control):
        if event.kind in ("manual", "handoff"):
            if self.actions.ownership(event):
                if self.actions.manual:
                    self.commands.discard("user took control")
                self.wake.set()
            return
        if (event.kind == "resume" and event.changed_ns is not None
                and (type(event.changed_ns) is not int or event.changed_ns < 0)):
            return
        if (event.scope != self.grant.scope or self.revoked
                or (event.kind != "revoke" and event.generation <= self.generation)):
            return
        if event.kind != "resume":
            self.commands.discard(event.kind, overlays=event.kind != "pause")
        if event.kind == "cancel":
            for cancel in self.actions.cancel_previews():
                self.commands.put_nowait((event.generation, cancel))
        self.actions.invalidate(event, through_seq=self.inbox.high)
        self.generation = max(self.generation, event.generation)
        self.revoked = event.kind == "revoke"
        if event.kind != "cancel":
            self.paused = event.kind != "resume"
        if event.kind == "resume":
            self.inbox.resumed(event.changed_ns)
        if event.kind in ("pause", "resume"):
            self.wake.set()
            return
        self.cutoff = self.generation
        if self.speech_receipts:
            self.speech_receipts.discard()
        self.next_note = ""
        self.inbox.clear()
        self.history, self.tool_results = None, ()
        self.wake.set()
        if self.turn:
            await self.turn.cancel()
        await self.sessions.abort_candidate()

    def allowed(self, generation):
        return not self.revoked and generation >= self.cutoff

    def _input_block(self, frame, generation):
        if not self.grant.input or self.revoked or self.paused:
            return "input not authorized"
        if reason := self.actions.input_block(frame):
            return reason
        if not self.video_live or frame.seq <= self.video_floor:
            return "video gap"
        if generation != self.generation:
            return "stale generation"
        return None

    def deliverable(self, generation, command):
        if isinstance(command, Action):
            return self._input_block(command.basis.frame, generation) is None
        return self.allowed(generation)

    def ingest(self, item):
        if not self.revoked:
            self.inbox.put(item)
            self.wake.set()

    def disconnect(self):
        if not self.revoked:
            self.revoked = True
            self.commands.discard("disconnected", overlays=True)
            self.actions.invalidate(Control(self.grant.scope, self.generation, "revoke"))
            self.wake.set()

    async def _receive(self, observations):
        async for item in observations:
            if self.revoked:
                break
            self.ingest(item)
        self.eof = True
        self.wake.set()

    def _snapshot(self, original):
        item = original
        view = item.view or self.last
        if view:
            feedback = self.actions.feedback(view)
            if item.view and view.display:
                feedback = "\n".join(filter(None, (grid(view), feedback)))
            # A prompt only. Early speech and the input permission policy are independent.
            if (self.voice_start and self.inbox.pair and not item.speech
                    and not self.inbox.heard_final and not self.inbox.exposed):
                feedback = (feedback + "\n" if feedback else "") + (
                    f"[No user speech yet. Respond only with {self.wait_instruction}.]")
            if feedback:
                item = replace(item, feedback="\n".join(filter(None, (item.feedback, feedback))))
        return Offered(original, item, view, self.generation, self.actions.version if view else 0)

    def offer(self, turn: Generation, observation: Observation) -> Update:
        if turn is not self.turn or not self.allowed(self.owner):
            raise RuntimeError("inactive request")
        offered = self._snapshot(observation)
        item = entry(offered.rendered)
        update = turn.append(item.prompt, image=item.image, deadline_ns=observation.deadline_ns)
        view = observation.view or self.last
        if (update.request_id != turn.id or update.revision in self.state.inputs
                or update.frame_seq != (view.source.seq if view else None)):
            raise ValueError("invalid update identity")
        self.state.inputs[update.revision] = replace(offered, update=update)
        self.inbox.sent(observation)
        return update

    async def _wait_input(self, delay):
        try:
            async with asyncio.timeout(delay):
                await self.wake.wait()
        except TimeoutError:
            pass

    def _observed(self, revision, request_id):
        if revision in self.state.observed or not self.allowed(self.owner):
            return
        original = self.state.inputs[revision].original
        self.state.observed.add(revision)
        if original.view and self.on_observed:
            self.on_observed(original.view.source.seq)

    async def _append(self, turn, group):
        schedule = self.inbox.schedule
        quiet_ns = round(5e8 / schedule.cadence.hz) if schedule else 0
        candidate = prepared = worker = None
        while not turn.closed and self.allowed(self.owner):
            self.wake.clear()
            item, delay = self.inbox.select(active=True)
            if item is not None:
                # No yield between taking the newest frame and handing it to the model.
                try:
                    update = self.offer(turn, item)
                except BufferError:
                    self.inbox.restore(item)
                else:
                    candidate = prepared = None
                    status = (await update.wait()).status
                    if status != "applied":
                        return
                    offered = self.state.inputs[update.revision]
                    if self.speech_receipts and self.allowed(self.owner):
                        self.speech_receipts.applied(turn.id, update.revision, update.frame_seq,
                                                     offered.original, early=True)
                    self._observed(0, turn.id)
                    self._observed(update.revision, turn.id)
                    self.last = offered.view
                    self.inbox.applied(item, update.applied_ns)
                    self.actions.acknowledge(offered.feedback_version)
                    continue
            elif delay and schedule and (view := self.inbox.view) is not None:
                # At most one speculative image per input. Speech, action feedback
                # and the real frame are still selected just before submission.
                now = schedule.clock()
                if self.cap.vision_prefetch and isinstance(turn, ImagePreparation):
                    # With early observation EOS can arrive well before the next tick.
                    remaining = 0 if schedule.cadence.early else delay - quiet_ns / 1e9
                    if remaining > 0:
                        delay = remaining
                    elif prepared is None and turn.prepare_image(view.image):
                        prepared = view
                    await self._wait_input(delay)
                    continue
                if candidate is not view:
                    candidate, idle_until = view, now + quiet_ns
                remaining = (idle_until - now) / 1e9
                if remaining > 0:
                    delay = min(delay, remaining)
                elif prepared is None and (worker is None or worker.done()):
                    prepared = view
                    worker = group.create_task(asyncio.to_thread(view.image.cache_key, ""))
            await self._wait_input(delay)

    def _finish_actions(self, request_id):
        for cancel in self.actions.finish(request_id):
            if self.allowed(self.owner):
                self.commands.put_nowait((self.owner, cancel))

    def _record_outcomes(self, request_id, result, receipts):
        if result:
            self.results.append(result)
        for rev, offered, status, replies in self.state.outcomes(result, receipts):
            item, view, update = offered.rendered, offered.view, offered.update
            if (self.speech_receipts and self.allowed(self.owner)
                    and (status == "applied" or (status == "committed_no_output" and rev in self.state.observed))):
                self.speech_receipts.applied(request_id, rev, view.source.seq if view else None,
                                             offered.original, early=False)
            self.dispositions.append((request_id, rev, status, replace(item, view=None)))
            if status == "not_applied" and self.allowed(self.owner):
                self.inbox.restore(offered.original)
            elif status in ("applied", "committed_no_output", "committed"):
                if update and status == "applied":
                    self.inbox.applied(offered.original, update.applied_ns)
                self.actions.acknowledge(offered.feedback_version)
                if update:
                    self.memory.extend([entry(item)])
                self.last = view
            if replies:
                self.memory.extend(replies)

    async def _settle(self, turn):
        result = turn.result
        self._finish_actions(turn.id)
        if result and result.request_id != turn.id:
            raise ValueError("foreign terminal result")
        if result:
            for revision in self.state.observed_revisions(result):
                self._observed(revision, turn.id)
        if self._trace_turns:
            started, previous_agent = monotonic_ns(), self.agent
        receipts = await self.agent.settle(result)
        self.sessions.receipts_since_attempt += len(receipts)
        if self._trace_turns:
            settled = monotonic_ns()
        boundary = None
        text_reply = False
        if self.allowed(self.owner):
            if self.continuous_task:
                # A report cannot reset the live goal.
                text_reply = not self.state.partial and bool((final_text(result, self.state.output) or "").strip())
            else:
                boundary = task_end(result, self.state.output)
        if not boundary and self.allowed(self.owner):
            await self.sessions.renew_receipts()
        if self._trace_turns:
            renewed = monotonic_ns()
        if (result and self.allowed(self.owner) and result.reason in ("stop", "length")
                and not boundary and not text_reply and not receipts and not result.interrupted_calls):
            expected = "tool call or response" if self.continuous_task else "tool call or task status"
            note = (f"Not executed. No input sent. missing {expected}. "
                    f"Use {self.wait_instruction} if idle or awaiting a change.")
            await self.agent.missing_call(turn.id, note)
            self.sessions.receipts_since_attempt += 1
            if self.allowed(self.owner):
                self.next_note = note
        self._record_outcomes(turn.id, result, receipts)
        completed = bool(result and self.allowed(self.owner) and result.reason in ("stop", "length"))
        if completed:
            if (self.cap.history_resume
                    and result.history and result.reason == "stop"
                    and result.history.frame_seq == (self.last.source.seq if self.last else None)):
                self.history = result.history
                self.tool_results = tuple(r.message() for r in receipts)
            if self._rolling:
                generation = self.memory.checkpoint().memory_generation
            self.memory.complete(result, self.tools,
                                 terminal=boundary.status if boundary else None,
                                 feedback_pending=bool(self.next_note) or
                                 (self._rolling and bool(self.inbox.base)) or
                                 any(r.text and r.text != "Plan updated" for r in receipts))
            rebuilt = self._rolling and self.memory.checkpoint().memory_generation != generation
            if rebuilt:
                # The rebuilt transcript already includes the settled tool results.
                self.history, self.tool_results = None, ()
            if self._trace_turns:
                try:
                    print(f"[live] step={self.memory.step} context={result.context_tokens or 0} "
                          f"rounds={len(self.memory.rounds)} rebuild_next={int(rebuilt)} "
                          f"summary_pending={int(self.memory.preparing)} "
                          f"archive_finals={len(self.memory.summary.pinned)} "
                          f"archive_bytes={len(self.memory.summary.body.encode('utf8'))} "
                          f"receipt_wait_ms={(settled - started) / 1e6:.2f} "
                          f"renew_ms={(renewed - settled) / 1e6:.2f} "
                          f"renewed={int(previous_agent is not self.agent)}", flush=True)
                except (OSError, ValueError):
                    pass
        if self.allowed(self.owner):
            self.sessions.prepare()
        self.inbox.finish(early=completed)
        if self.speech_receipts:
            self.speech_receipts.finished()
        self.state = None
        return boundary

    async def _events(self, group, turn, offered):
        self.turn = turn
        schedule = self.inbox.schedule
        if schedule and schedule.cadence.early_input_ns:
            self.actions.first_input = FirstInput()
        self.inbox.begin(offered.original)
        self.last = offered.view
        self.state = TurnState({0: offered})
        dispatch = TurnDispatch(self.grant, self.commands, self.agent, self.state, self.owner, self._input_block)
        writer = group.create_task(self._append(turn, group))
        try:
            async for event in turn.events():
                self.wake.set()
                if event.request_id == turn.id and not isinstance(event, Finished):
                    self._observed(0, turn.id)
                if isinstance(event, Finished):
                    if event.request_id != turn.id:
                        raise ValueError("foreign finish")
                    yield event
                elif (event.request_id == turn.id and self.allowed(self.owner)
                      and dispatch.deliver(event, self.generation)):
                    yield event
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
            if not turn.closed:
                await turn.cancel()
            self.turn = None

    def _record_failure(self, turn, exc, stage):
        self.failures.append(TurnFailure(turn.id, stage, type(exc).__name__, tuple(self.state.commits)))
        kind = failures.category(exc)
        result = turn.result
        fresh = (stage == "generation" and self.generation == self.owner
                 and not self.revoked and not self.paused and self.video_live
                 and not any(down is not False for down, _ in self.actions.held.values())
                 and result is not None and result.request_id == turn.id
                 and failures.recoverable(kind, result, self.state))
        if not fresh:
            self._finish_actions(turn.id)
        return fresh

    async def _next_observation(self) -> Observation | None:
        """Wait for an eligible decision boundary. Do not keep a view across an await."""
        schedule = self.inbox.schedule
        budget = schedule.cadence.post_input_ms if schedule else 0
        until = monotonic_ns() + budget * 1_000_000 if budget else 0
        first = self.actions.first_input if schedule and schedule.ended else None
        # Keep observing even if progress reports stop.
        fallback = monotonic_ns() + max(schedule.cadence.early_input_ns,
                                        round(1e9 / schedule.cadence.hz)) if first else 0
        while not self.revoked:
            self.wake.clear()
            if self.paused:
                if self.eof:
                    return None
                await self.wake.wait()
                continue
            if first and not self.eof and not self.inbox.speech and self.inbox.view:
                # The image and running timestamp share the device clock. A server
                # sleep cannot turn an already captured picture into a newer one.
                if first.started_ns is not None:
                    if self.inbox.view.source.captured_ns < first.started_ns + schedule.cadence.early_input_ns:
                        await self._wait_input(None)
                        continue
                elif first.pending and (remaining := fallback - monotonic_ns()) > 0:
                    await self._wait_input(remaining / 1e9)
                    continue
            if (until and not self.eof and not self.inbox.speech and self.inbox.view
                    and (remaining := until - monotonic_ns()) > 0):
                # Receipt and capture times come from the same desktop clock.
                # The local clock is only for the bound. A correction, pause
                # or revoke must still wake us immediately.
                # A capture in the same refresh cycle as mouse-up can still
                # show the old control. Allow a short paint interval.
                captured = self.inbox.view.source.captured_ns
                paint_ns = min(budget, 25) * 1_000_000
                if self.actions.pending or any(
                        n.completed and n.end is not None and n.end + paint_ns > captured
                        for n in self.actions.notes):
                    await self._wait_input(remaining / 1e9)
                    continue
            item, delay = self.inbox.select(active=False)
            if item is not None:
                if self.next_note:
                    feedback = "\n".join(filter(None, (self.next_note, item.feedback)))
                    self.next_note = ""
                    item = replace(item, feedback=feedback)
                return item
            if self.eof and delay is None:
                return None
            await self._wait_input(delay)
        return None

    async def run(self, session: InferenceSession | None = None, observations=None):
        if self.started:
            raise RuntimeError("grant already used")
        self.started = True
        async with self.sessions.lifetime(session) as group:
            receiver = group.create_task(self._receive(observations)) if observations is not None else None
            opening = self.task
            await self.sessions.begin(opening)
            while (original := await self._next_observation()) is not None:
                self.owner = self.generation
                offered = self._snapshot(original)
                item = entry(offered.rendered, opening)
                opening = ""
                self.memory.extend([item])
                # Consume the resume ticket and ordered results together, before any
                # candidate work or resume can fail. Neither is valid for a retry.
                reference, results = self.history, self.tool_results
                self.history, self.tool_results = None, ()
                async with self.sessions.open(item, reference, results, lambda: self.allowed(self.owner)) as turn:
                    if turn is None:
                        continue
                    terminal = None
                    stage = "generation"
                    try:
                        async with aclosing(self._events(group, turn, offered)) as events:
                            async for event in events:
                                if isinstance(event, Finished):
                                    terminal = event
                                else:
                                    yield event
                        if terminal is not None and terminal != turn.result:
                            raise ValueError("terminal event and generation result disagree")
                        stage = "receipts"
                        boundary = await self._settle(turn)
                    except Exception as exc:
                        if not self._record_failure(turn, exc, stage):
                            raise
                        # Settle exactly once through the normal CLI/receipt path. A failed
                        # inference prefix has no reusable history ticket, even after commits.
                        await self._settle(turn)
                        if self.allowed(self.owner):
                            self.next_note = failures.recovery_note(turn.result, self.wait_instruction)
                        continue
                    if boundary:
                        self.terminals.append(boundary)
                        self.inbox.next_segment()
                        await self.sessions.end(boundary.text)
                        opening = FOLLOWUP
                    if terminal is not None:
                        yield terminal
                if opening and not self.revoked:
                    await self.sessions.begin(opening)
            if receiver:
                receiver.cancel()
            if not self.revoked:
                await self.sessions.end("Finished.")
