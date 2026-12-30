"""Publish a turn's validated output once. Device completion is independent."""

import json
from collections.abc import Callable
from uuid import uuid4

from inference.api import Content, ToolFragment
from shared.events import Basis, FrameRef, Grant, Overlay

from ..actions.channels import Channels
from ..actions.desktop import rejection_detail
from ..codex.session import SessionAgent
from .segment import public_caption
from .turn import Offered, TurnState


class TurnDispatch:
    def __init__(self, grant: Grant, commands: Channels, agent: SessionAgent, state: TurnState,
                 owner: int, input_block: Callable[[FrameRef, int], str | None]):
        self.grant, self.commands, self.actions = grant, commands, commands.actions
        self.agent, self.state = agent, state
        self.owner, self._input_block = owner, input_block

    def deliver(self, event, current: int) -> bool:
        offered = self.state.source(event)
        if offered is None:
            return False
        if isinstance(event, ToolFragment):
            return self._tool(event, offered, current)
        if isinstance(event, Content):
            self._content(event, offered.view)
        return True

    def _tool(self, event: ToolFragment, offered: Offered, current: int) -> bool:
        view = offered.view
        if event.phase == "commit":
            prior = self.state.commits.get(event.call_id)
            if prior is not None:
                if event != prior:
                    raise ValueError("conflicting committed tool")
                return False
            if event.call_id in self.agent.used:
                raise ValueError("reused tool ID")
            self.state.commits[event.call_id] = event
            self.state.partial.pop(event.call_id, None)
        else:
            # The terminal ledger also lists streams interrupted before commit.
            self.state.partial[event.call_id] = event
        reason = self._route(event, offered, current)
        if event.phase == "commit":
            self.agent.publish(event, self.actions.rejection(event, reason) if reason else None)
        return reason is None

    def _content(self, event: Content, view):
        self.state.output.setdefault(event.revision, []).append(event.text)
        if view and self.grant.overlay and self.actions.options.model_captions and event.text:
            visible = public_caption("".join(self.state.output[event.revision]))
            previous = self.state.captions.get(event.revision, "")
            if not visible.startswith(previous) or visible == previous:
                return
            self.state.captions[event.revision] = visible
            basis = Basis(event.request_id, event.revision, view.source)
            payload = json.dumps({"source": "content", "text": visible[len(previous):]},
                                 ensure_ascii=False)
            command = Overlay(self.grant.scope, uuid4().hex, "caption", payload, basis)
            self.commands.put_nowait((self.owner, command))

    def _route(self, event, offered, current) -> str | None:
        """Return a public reason for an unaccepted tool or None for an accepted event."""
        if event.name == "update_plan":
            return None if event.phase == "commit" else "incomplete plan"
        try:
            parts = self.actions.routes(event, offered.view, self.grant)
        except (TypeError, ValueError, OverflowError, RecursionError) as error:
            self._reject(event, error=error)
            return rejection_detail(error, "invalid desktop program")
        if not parts:
            return None if event.stream == "action" and self.actions.sealed(event) else "tool not accepted"
        for part in parts:
            reason = self._route_part(part, offered, current)
            if reason:
                if event.stream == "action":
                    self._reject(event, route=part)
                return reason
        return None

    def _reject(self, event, **context):
        for command in self.actions.reject_program(event, **context):
            self.commands.put_nowait((self.owner, command), call_id=event.call_id)

    def _route_part(self, route, offered, current) -> str | None:
        event = route.event
        if self.actions.is_wait(route):
            # Acknowledge the tool without device input. Later calls still belong
            # to this turn and must be reconciled before its prefix can be reused.
            return None
        self.state.acted = True
        view, generation = offered.view, offered.generation
        if not view:
            return "no observation"
        if self.actions.channels.get(event.name) == "input":
            if reason := self._input_block(view.source, generation):
                self.actions.blocked(event, reason)
                return reason
        for command in self.actions.plan(route, view, self.grant, current,
                                         input_full=self.commands.input.full()):
            if not self.commands.put_nowait((generation, command), call_id=event.call_id):
                return "device queue full"
        if event.phase == "commit" and not self.actions.accepted(route):
            return self.actions.rejection_reason(event, self.grant) or "tool not accepted"
        return None
