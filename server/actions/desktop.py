"""Closed tool set. Only decoded public text and validated source pixels leave here."""

import json
from collections.abc import Callable
from dataclasses import replace
from itertools import count
from uuid import uuid4

from inference.api import StreamPolicy, ToolFragment
from shared.actions import ActionPlan
from shared.actions.capabilities import InputCapabilities
from shared.actions.commands import bind
from shared.actions.identity import action_label
from shared.protocol.desktop import WINDOWS
from shared.events.overlay import ANNOTATION_SECONDS, PINNED_SECONDS, PINNED_LIMIT
from shared.events import (Action, AnnotationState, Basis, Control, FollowingAction, FrameRef,
                           Grant, Overlay, Receipt, Scope)

from ..observation import View
from ..observation.live import validate
from . import ActionOptions
from .authority import InputAuthority
from .catalog import CLEAR_QUEUE, ToolCatalog
from .feedback import ActionFeedback
from .holds import project
from .ledger import ActionLedger, Call, FirstInput
from .protocol import ActionProtocol, Prefix, Program, Route, arguments, plain


def rejection_detail(error, fallback="invalid arguments"):
    """An exception may contain model input. Only stable protocol reasons are public."""
    message = str(error)
    if message == "lane not authorized":
        return "permission not granted"
    if message in ("invalid key", "invalid chord", "conflicting or uncertain hold",
                   "uncertain modifier or button state", "key outside the desktop grant",
                   "invalid number", "invalid display text", "invalid annotation",
                   "expected integer shape coordinates and optional style", "expected positive radii",
                   "expected [x, y]", "empty bounding rectangle", "empty stroke",
                   "persistent marks unavailable", "expected absolute image coordinates",
                   "expected model point", "empty scroll", "invalid drag path",
                   "invalid modifier policy", "unbalanced hold", "inconsistent commit",
                   "invalid stream", "unsupported separator", "missing argument",
                   "point outside active image", "monitor gap", "outside desktop",
                   "Windows key unavailable", "protected launcher shortcut",
                   "unsupported operation",
                   "unsupported or duplicate option", "invalid key count",
                   "unsupported desktop call", "wrong argument count", "invalid statement boundary",
                   "altered program", "program limit", "timed input unavailable", "nested group",
                   "wait() must be last and take no arguments", "release must stand alone", "missing statement boundary",
                   "integer outside action budget", "lane not authorized", "unknown key"):
        return message
    return fallback


class Desktop:
    def __init__(self, scope: Scope, *, recent_limit: int = 1, protocol: ActionProtocol | None = None,
                 manual_priority: bool = True, profile=WINDOWS, options: ActionOptions = ActionOptions(),
                 streams: StreamPolicy = StreamPolicy(), clear_queue=False):
        self.options = options
        self.profile = profile
        self.input_caps = InputCapabilities.resolve(options, timeline=profile.timeline,
                                                    extra_keys=profile.extra_keys)
        self.authority = InputAuthority(scope, manual_priority)
        self.reports = ActionFeedback(recent_limit, options.show_progress)
        # Grant-local terminal evidence, no command parameters or typed text.
        # Device diagnostics are independent of the repeated model feedback.
        self.ledger = ActionLedger(scope, recent_limit)
        self.serial = count(1)
        self.devices = count(1)
        self.scope = scope
        self.on_receipt: Callable[[], None] | None = None
        self.first_input: FirstInput | None = None
        self.catalog = ToolCatalog(protocol, options, profile, streams, clear_queue=clear_queue)
        self.calls = {}
        self.programs = {}

    @property
    def generation(self):
        return self.authority.generation

    @property
    def manual(self):
        return self.authority.manual

    @property
    def manual_priority(self):
        return self.authority.manual_priority

    @property
    def version(self):
        return self.reports.version

    @property
    def notes(self):
        return self.reports.notes

    @property
    def resume_pending(self):
        return self.reports.resume_pending

    @property
    def pending(self):
        return self.ledger.pending

    @property
    def outcomes(self):
        return self.ledger.outcomes

    @property
    def held(self):
        return self.ledger.holds.projection()

    def ownership(self, control: Control) -> bool:
        if not self.authority.ownership(control):
            return False
        self.reports.handoff(not self.manual)
        if self.manual:
            self._stop_inputs("user took control")
            self.ledger.holds.clear()
        return True

    def input_block(self, frame: FrameRef) -> str | None:
        return self.authority.input_block(frame)

    def video_gap(self, through_seq):
        self._stop_inputs("video gap", through_seq)
        self.ledger.holds.expire(through_seq)

    def _stop_inputs(self, reason, through_seq=None):
        def affected(call):
            return through_seq is None or call.basis.frame.seq <= through_seq

        if self.first_input:
            self.first_input.pending.difference_update(
                label for label, call in self.pending.items() if affected(call))
            if through_seq is None:
                self.first_input.started_ns = None

        # A command handed to the transport can still receive a late receipt.
        for call in self.pending.values():
            if affected(call) and not call.interrupted_by:
                call.interrupted_by = reason
        for call in self.calls.values():
            if affected(call) and self.channels[call.name] == "input" and not call.closed:
                self._interrupt(call, reason)

    def invalidate(self, control: Control, *, through_seq=-1) -> None:
        if control.kind in ("manual", "handoff"):
            self.ownership(control)
            return
        if not self.authority.advance(control, through_seq):
            return
        if control.kind == "resume":
            self.reports.handoff(True)
        else:
            self._stop_inputs(control.kind)
        if control.kind in ("pause", "resume"):
            # Display authorization is independent of keyboard control. Keep its offsets.
            self.calls = {k: c for k, c in self.calls.items() if self.channels[c.name] == "overlay"}
        else:
            self.calls.clear()
        self.ledger.holds.clear()
        if self.authority.revoked:
            for label, call in tuple(self.pending.items()):
                self.record(Receipt(self.scope, label, call.generation, "unknown", None,
                                    "grant ended before device receipt"))
            self.notes.clear()

    @property
    def protocol(self):
        return self.catalog.protocol

    @property
    def channels(self):
        return self.catalog.channels

    def streams(self, grant) -> StreamPolicy:
        return self.catalog.streams(grant)

    def declarations(self, grant):
        return self.catalog.declarations(grant)

    def routes(self, event, view, grant):
        if self.catalog.expand is None or event.name == CLEAR_QUEUE.name:
            return (Route(event),)
        key = event.request_id, event.call_id
        program = self.programs.get(key)
        if event.stream == "action" and program is None:
            program = self.programs[key] = Program(event.revision, event.frame_seq, self.generation)
        if program and (program.failed or program.sealed or
                        (program.revision, program.frame_seq, program.generation) !=
                        (event.revision, event.frame_seq, self.generation)):
            raise ValueError("program no longer active")
        prior = self.calls.get(Route(event).key) if not program or not program.count else None
        prefix = replace(prior.prefix) if prior else Prefix()
        routes = self.catalog.expand(event, view, grant, self.options, prefix,
                                     streams=self.catalog.previews.get(event.name, ()), program=program)
        # Validate before sending any new lane, including an overlay that comes first.
        for route in routes[1:]:
            if route.operations and self.channels[route.event.name] == "input":
                self._project(ActionPlan(route.operations), view.source, "preflight")
        return routes

    def sealed(self, event):
        program = self.programs.get((event.request_id, event.call_id))
        return bool(program and program.sealed and not program.failed)

    def is_wait(self, route):
        f = route.event
        if self.channels.get(f.name) != "wait" or not f.call_id:
            return False
        try:
            ops = route.operations or self.protocol.decode(f, Prefix(), None)
            return len(ops) == 1 and ops[0].name == "wait"
        except (TypeError, ValueError, RecursionError):
            return False

    def plan(self, fragment: ToolFragment | Route, view: View, grant: Grant,
             generation: int, *, input_full=False) -> tuple[Action | Overlay, ...]:
        route = fragment if isinstance(fragment, Route) else Route(fragment)
        f = route.event
        channel = self.channels.get(f.name)
        if (channel not in ("input", "overlay") or self.authority.revoked or generation != self.generation
                or (channel == "input" and (self.input_block(view.source) or not grant.input))
                or (channel == "overlay" and not (grant.overlay and self.options.visual_replies))
                or grant.scope != self.scope or not grant.video
                or f.frame_seq != view.source.seq or not f.call_id):
            return ()
        validate(view, self.scope)
        basis = Basis(f.request_id, f.revision, view.source)
        key = route.key
        if f.name == CLEAR_QUEUE.name:
            return self._clear_queue(route, basis, generation)
        if key not in self.calls:
            self.calls[key] = Call(f.name, basis, next(self.serial), generation)
        call = self.calls[key]
        if call.closed:
            return ()
        if route.summary:
            first = self.calls.get((*key[:2], 0), call)
            call.summary = f"{route.public_name}{first.number} [frame {basis.frame.seq}] {route.summary}"
        if call.typing_id and call.results and not call.pending:
            return self._interrupt(call, "device already stopped typing")
        if call.name != f.name or basis != call.basis:
            return self._interrupt(call)
        if f.phase not in ("delta", "commit"):
            keep = (f.phase == "interrupted" and f.observation_cut is True
                    and f.stream == "say" and f.offset == len(call.prefix.text)
                    and not f.text and f.arguments_json is None)
            return self._interrupt(call, keep_caption=keep)
        try:
            ops = self._decode(route, call, channel, view)
            if ops and channel == "input":
                label = call.typing_id or action_label(next(self.devices))
                if (self.options.type_paste and ops[0].name == "type" and not ops[0].batch_start
                        and (len(ops) == 1 or call.typing_id)):
                    ops[0] = replace(ops[0], args=dict(ops[0].args, allow_paste=True))
                plan = ActionPlan(tuple(ops))
                projected = self._project(plan, view.source, label, stream=bool(call.typing_id))
        except (ValueError, TypeError, RecursionError) as exc:
            call.rejection = rejection_detail(exc)
            return self._interrupt(call)
        call.closed = f.phase == "commit"
        program = self.programs.get(key[:2])
        if call.preview and call.closed and not ops:
            # Seal even when the entire text has already been previewed.
            call.preview = False
            return (self._caption(call, "commit", ""),)
        if not ops and call.typing_id and call.closed:
            if program:
                program.last_input = call.typing_id
            return (self._seal(call, "commit"),)
        if not ops:
            self.reports.report(call)
            return ()
        if channel == "overlay":
            return (self._overlay(call, ops[0]),)
        call.has_typing = any(op.name == "type" for op in ops)
        if input_full and not call.typing_id:
            self._interrupt(call, "desktop input queue full")
            return ()
        return (self._input(call, plan, label, projected, program),)

    def _clear_queue(self, route, basis, generation):
        """One complete, authorized tool call. Do not reset the conversation or its grant."""
        event = route.event
        if (self.catalog.tools.get(event.name) is not CLEAR_QUEUE or route.key in self.calls
                or route.index or route.operations is not None or route.key[:2] in self.programs):
            return ()
        try:
            plain(event)
            if arguments(event):
                raise ValueError("unexpected queue control arguments")
        except (ValueError, TypeError, RecursionError):
            self.blocked(event, "clear_queue requires an empty object")
            return ()
        self._stop_inputs("queue cleared by model")
        for program in self.programs.values():
            if program.last_input and not program.sealed:
                program.failed = True
                program.rejection = "queue cleared by model"
        label = action_label(next(self.devices))
        call = Call(event.name, basis, next(self.serial), generation, operation=event.name, closed=True)
        self.calls[route.key] = call
        projected = {key: (False, label) for key in self.held}
        self.ledger.register(call, label, projected)
        return (Action(label, generation, basis, event.name, "{}"),)

    def _decode(self, route, call, channel, view):
        f = route.event
        deferred = None
        # Compound protocols have already validated their leading literal and
        # compiled any suffix. Simple tools must match their own declaration.
        if self.catalog.expand is None and not self.catalog.previews.get(f.name):
            if f.phase == "delta":
                return []
            if f.stream in self.catalog.tools[f.name].streams:
                deferred = "type" if f.stream == "type" else "caption"
                f = replace(f, offset=0, text="", stream=None, delay_ms=None,
                            clear_modifiers=False)
        if route.operations is None:
            ops = self.protocol.decode(f, call.prefix, view)
        else:
            ops = list(route.operations)
            call.prefix = route.prefix
        if deferred and (len(ops) != 1 or ops[0].name != deferred or ops[0].batch_start):
            raise ValueError("stream does not match committed action")
        if channel == "overlay":
            if len(ops) > 1 or any(o.name not in ("ink", "clear", "caption") for o in ops):
                raise ValueError("invalid overlay")
            if not self.options.persistent_marks and any("persistent" in o.args for o in ops):
                raise ValueError("persistent annotations unavailable")
        if ops and f.phase == "delta" and (len(ops) != 1 or ops[0].name not in ("caption", "type")):
            raise ValueError("only text can stream")
        return ops

    def _overlay(self, call, operation):
        call.operation = call.name
        name, args = operation.name, operation.args
        if name == "caption":
            call.preview = not call.closed
            return self._caption(call, "preview" if call.preview else "commit", args["text"])
        if name == "clear":
            args = {"source": "annotate", "uid": call.number}
        elif name == "ink":
            args = dict(args, uid=call.number, source="annotate")
            if args.get("persistent"):
                args["limit"] = PINNED_LIMIT
                args["duration_ms"] = PINNED_SECONDS * 1000
            else:
                args["duration_ms"] = ANNOTATION_SECONDS * 1000
        return Overlay(self.scope, uuid4().hex, name, json.dumps(args, ensure_ascii=False), call.basis)

    def _project(self, plan, frame, label, *, stream=False):
        def source_point(x, y):
            if (type(x) is not int or type(y) is not int
                    or not 0 <= x < frame.width or not 0 <= y < frame.height):
                raise ValueError("outside desktop")
            return x, y

        commands = bind(plan, self.input_caps, self.profile.platform, source_point,
                        phase="commit" if stream else "single", compound=plan.compound)
        return project(self.held, commands, label, self.input_caps)

    def _input(self, call, plan, label, projected, program):
        name, args = plan.payload()
        call.operation = name
        encoded = json.dumps(args, ensure_ascii=False)
        self.ledger.register(call, label, projected)
        if self.first_input and not call.typing_id:
            self.first_input.track(label, plan)
        phase, offset = "single", call.offset
        if call.typing_id or (name == "type" and not call.closed):
            phase = "commit" if call.closed else ("append" if call.typing_id else "begin")
            call.typing_id = label
            call.offset += len(plan.operations[0].args["text"])
        fields = label, call.generation, call.basis, name, encoded, phase, offset
        if program:
            after, program.last_input = program.last_input, label
            if after and after != label:
                return FollowingAction(*fields, after=after, same_clock=program.same_clock)
        return Action(*fields)

    @staticmethod
    def _seal(call, phase):
        return Action(call.typing_id, call.generation, call.basis, "type", "{}", phase, call.offset)

    def progress(self, event):
        if self.ledger.progress(event) and self.first_input:
            if self.first_input.started(event.action_id, event.changed_ns) and self.on_receipt:
                self.on_receipt()

    def dispatched(self, action):
        self.ledger.dispatched(action)

    def not_sent(self, action, reason):
        if receipt := self.ledger.unsent(action, reason):
            self.record(receipt)

    def _caption(self, call, phase, delta):
        # Retain the incremental field for consumers of the public event stream.
        # Display recipients replace by uid using the complete snapshot.
        args = {"source": "say", "phase": phase, "uid": call.number, "text": delta,
                "snapshot": call.prefix.text if phase in ("preview", "commit") else ""}
        return Overlay(self.scope, uuid4().hex, "caption", json.dumps(args, ensure_ascii=False),
                       call.basis)

    def cancel_previews(self):
        for call in self.calls.values():
            if call.preview:
                yield from self._interrupt(call)

    def accepted(self, fragment: ToolFragment | Route) -> bool:
        """Protocol acceptance only. Actual device completion is reported separately."""
        key = fragment.key if isinstance(fragment, Route) else Route(fragment).key
        call = self.calls.get(key)
        return bool(call and call.closed and not call.failed and call.operation)

    def rejection_reason(self, fragment, grant):
        call = self.calls.get(Route(fragment).key)
        reason = call.rejection if call else ""
        channel = self.channels.get(fragment.name)
        if (channel == "input" and not grant.input) or (channel == "overlay" and not grant.overlay):
            reason = "permission not granted"
        return reason or None

    def rejection(self, fragment, reason):
        if program := self.programs.get((fragment.request_id, fragment.call_id)):
            return (f"Remaining js actions rejected ({program.rejection or reason}). "
                    "Earlier actions or text may already have "
                    "run. Check device feedback before retrying.")
        call = self.calls.get(Route(fragment).key)
        if call and call.has_typing and (call.pending or call.results):
            reason = (reason or "incomplete type") + ". Do not repeat the prefix."
        message = "Rejected by Harness" + (f" ({reason})" if reason else "")
        if reason == "Windows key unavailable":
            return message + ". If Start is in scope, use Ctrl+Escape to open it. Never use Run."
        if reason in ("point outside active image", "monitor gap", "outside desktop"):
            return message + ". Choose a visible target inside the active pixels of one monitor."
        return message

    def reject_program(self, fragment, *, error=None, route=None):
        reason = rejection_detail(error, "invalid desktop program")
        call = self.calls.get(Route(fragment).key)
        program = self.programs.get((fragment.request_id, fragment.call_id))
        if program:
            if program.failed:
                return ()
            program.failed = True
            if fragment.phase == "interrupted":
                unit = "step" if program.steps == 1 else "steps"
                reason = f"interrupted after {program.steps} closed {unit}"
            elif route is not None:
                rejected = self.calls.get(route.key)
                detail = rejected.rejection if rejected else ""
                reason = f"step {route.index + 1}: {detail or 'not accepted'}"
            elif program.sealed or fragment.phase == "commit":
                reason = f"final check: {reason}"
            else:
                reason = f"step {program.steps + 1}: {reason}"
            number = next(self.serial)
            name = fragment.name if fragment.name in self.catalog.tools else "program"
            program.rejection = f"{name}{call.number if call else number} {reason}"
            self.reports.unsent(number, f"remaining {name} actions", program.rejection)
        if call is not None and not call.closed:
            return self._interrupt(call, reason)
        if not program:
            self.blocked(fragment, reason)
        return ()

    def blocked(self, fragment, reason):
        if fragment.phase != "commit" or Route(fragment).key in self.calls:
            return
        self.reports.unsent(next(self.serial), "input", reason)

    def display_error(self, reason):
        self.reports.unsent(next(self.serial), "display", reason)

    def _interrupt(self, call: Call, reason="", *, keep_caption=False):
        call.failed = True
        call.rejection = reason or call.rejection
        call.closed = True
        detail = f"not sent ({reason})" if reason else "interrupted"
        if keep_caption:
            detail = "interrupted by a new observation. The displayed prefix may remain visible."
        if not reason and call.rejection:
            detail += f" ({call.rejection})"
        if reason and call.has_typing and (call.pending or call.results):
            detail = "remaining input " + detail
        if call.has_typing and (call.pending or call.results):
            detail += ". Previous type incomplete. Do not repeat the prefix."
        self.reports.note(call, detail, None)
        self.reports.report(call)
        if call.typing_id and call.pending and not call.interrupted_by:
            return (self._seal(call, "cut"),)
        if call.preview:
            call.preview = False
            return (self._caption(call, "interrupted" if keep_caption else "cancel", ""),)
        return ()

    def finish(self, request_id: str):
        self.programs = {k: p for k, p in self.programs.items() if k[0] != request_id}
        retired = []
        for key in tuple(self.calls):
            if key[0] == request_id:
                call = self.calls.pop(key)
                if not call.closed:
                    retired.extend(self._interrupt(call))
        return retired

    def record(self, receipt: Receipt) -> None:
        if call := self.ledger.record(receipt):
            if self.first_input:
                self.first_input.settle(receipt)
            self.reports.report(call)
            if self.on_receipt:
                self.on_receipt()

    def annotations(self, event: AnnotationState):
        if event.scope == self.scope and self.options.visual_replies and not self.authority.revoked:
            self.reports.annotations(event)

    def acknowledge(self, version: int):
        self.reports.acknowledge(version)

    def feedback(self, frame: View) -> str:
        return self.reports.render(frame, pending=self.pending, calls=self.calls, held=self.held,
                                   blocked=self.input_block(frame.source))
