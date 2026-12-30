"""Retain unsent inputs, selecting the newest eligible image only at submission."""

import json

from shared.events import Grant

from ..observation import Observation
from ..observation.live import Schedule, validate
from ..speech.pairing import speech_text, valid_live


def render(item: Observation):
    fields = []
    if item.speech_prompt is not None:
        fields.append(item.speech_prompt)
    else:
        for t in item.speech:
            fields.append(json.dumps(dict(utterance_id=t.utterance_id, revision=t.revision,
                                          kind=t.kind, text=t.text), ensure_ascii=False))
    if item.feedback:
        fields.append(item.feedback)
    return "\n".join(fields)


class Inbox:
    def __init__(self, grant: Grant, schedule: Schedule | None = None, *, voice_start=False):
        self.grant = grant
        self.schedule = schedule
        self.pair = schedule is not None and grant.video and grant.audio
        self.standby = self.pair and voice_start and schedule.cadence.voice_standby
        self.latest = {}
        self.sealed = set()
        self.exposed = set()
        self.high = self.video_floor = self.capture_floor = -1
        self.view = None
        self.speech = {}
        self.feedback = []
        self.base = self.preview = None
        self.inflight = None
        self.confirmation = None
        self.heard_final = False
        self.idle_turns = 0

    def clear(self):
        self.confirmation = None
        self.heard_final = False
        self.idle_turns = 0
        self.view = self.base = self.preview = self.inflight = None
        self.speech.clear()
        self.exposed.clear()
        self.feedback.clear()

    def gap(self, through_seq):
        self.video_floor = max(self.video_floor, through_seq)
        self.high = max(self.high, self.video_floor)
        if self.view and self.view.source.seq <= self.video_floor:
            self.view = None

    def resumed(self, changed_ns):
        # User confirmation cannot consume a frame captured while paused.
        self.gap(self.high)
        if changed_ns is not None:
            self.capture_floor = max(self.capture_floor, changed_ns)

    def next_segment(self):
        # Keep pending finals and the newest preview, but start with a full replacement.
        self.base = None
        if self.standby:
            self.heard_final = False

    def put(self, item: Observation):
        if item.view and self.grant.video:
            validate(item.view, self.grant.scope)
            if item.view.source.seq > self.high and item.view.source.captured_ns > self.capture_floor:
                self.view = item.view
                self.high = item.view.source.seq
        for t in item.speech:
            uid = t.utterance_id
            if (not self.grant.audio or t.scope != self.grant.scope or uid in self.sealed
                    or t.revision <= self.latest.get(uid, -1)):
                continue
            if t.kind == "retract":
                if t.text != "":
                    continue
                self.latest[uid] = t.revision
                self.sealed.add(uid)
                # Already visible drafts need an ordered correction. A draft
                # still waiting for a frame can disappear without a new prompt.
                submitted = self.inflight and any(s.utterance_id == uid for s in self.inflight.speech)
                if uid in self.exposed or submitted:
                    self.speech[uid] = t
                else:
                    self.speech.pop(uid, None)
                if self.preview and self.preview.utterance_id == uid:
                    self.preview = None
                if self.base and self.base.utterance_id == uid:
                    self.base = None
                continue
            if self.schedule and not valid_live(t):
                continue
            self.preview = None if t.kind == "final" else t
            self.latest[uid] = t.revision
            self.speech[uid] = t
            if t.kind == "final":
                self.sealed.add(uid)
                if item.confirmed_edit:
                    self.confirmation = uid
        if item.feedback:
            self.feedback.append(item.feedback)

    def select(self, *, active: bool) -> tuple[Observation | None, float | None]:
        """Return the owned offer or seconds to next check. None means wait for input."""
        if not (self.view or self.speech or self.feedback):
            return None, None
        # Every desktop speech revision is selected with an actual image.
        if self.schedule and not active and self.grant.video and self.view is None:
            return None, None
        urgent = self.standby and any(t.kind == "final" for t in self.speech.values())
        if self.standby and not active and not self.heard_final and not urgent:
            # Do not spend context on idle video, or start a task from an
            # unconfirmed preview. put() continues replacing the latest frame.
            return None, None
        if active and self.schedule and not self.schedule.cadence.append_frames and not self.speech:
            return None, None
        first = next(iter(self.speech), None)
        deadline = None
        view = self.view
        if self.schedule or self.pair:
            prompt_only = first is not None and not self.pair
            if self.confirmation in self.speech and self.pair:
                if view is None:
                    return None, None
                prompt_only = False
            if active and prompt_only:
                view = None
            elif view is not None and self.schedule:
                delay, deadline = self.schedule.window(
                    view, active=active, speech_pending=bool(self.speech))
                if delay and not urgent:
                    return None, delay
            elif not view and self.pair and not prompt_only and not self.feedback:
                return None, None

        speech = []
        if view or not self.pair:
            # One paired ticket per image during decode. A new prompt consumes
            # outstanding finals and the latest draft in their original order.
            single = first is not None and active and (self.schedule or self.pair)
            keys = [first] if single else list(self.speech)
            if single and self.confirmation in self.speech:
                # The first observation in the resumed generation must include
                # the confirmed edit. Keep prior finals in order, leave later
                # utterances for their own normal observation.
                pending = list(self.speech)
                keys = pending[:pending.index(self.confirmation) + 1]
            for key in keys:
                speech.append(self.speech.pop(key))
        prompt = None
        if speech and (self.schedule or self.pair):
            base = self.base if self.pair and view else None
            lines = []
            for t in speech:
                lines.append(speech_text(t, base))
                base = t if self.pair and view else None
            prompt = "\n".join(lines)
        if view:
            self.view = None
        feedback = "\n".join(self.feedback)
        self.feedback.clear()
        return Observation(view, tuple(speech), feedback, deadline, prompt), None

    def begin(self, item: Observation):
        if self.schedule:
            self.schedule.begin(item.view)
        self._consume(item)

    def sent(self, item: Observation):
        self.inflight = item
        if self.schedule:
            self.schedule.sent()

    def _consume(self, item):
        for t in item.speech:
            if t.kind == "final":
                self.heard_final = True
                self.idle_turns = 0
            if t.utterance_id == self.confirmation:
                self.confirmation = None
            if t.kind in ("final", "retract"):
                self.exposed.discard(t.utterance_id)
            elif t.text:
                self.exposed.add(t.utterance_id)
        if item.speech and self.pair:
            last = item.speech[-1]
            self.base = last if item.view and last.utterance_id not in self.sealed else None

    def applied(self, item, applied_ns):
        if self.inflight is not item:
            return
        self.inflight = None
        if self.schedule and item.view:
            self.schedule.applied(item.view, applied_ns)
        self._consume(item)

    def settled(self, acted):
        """Count turns without a non-wait route; resume voice standby at the limit."""
        limit = self.schedule.cadence.standby_after if self.schedule else 0
        if not self.standby or not limit or acted:
            self.idle_turns = 0
            return
        self.idle_turns += 1
        if self.idle_turns >= limit:
            self.heard_final = False
            self.idle_turns = 0

    def finish(self, *, early):
        if self.inflight and self.inflight.speech:
            # No proof that the last prefix is still the visible one.
            self.base = None
        self.inflight = None
        if self.schedule:
            # At EOS, only the current unconsumed preview can accompany the
            # outstanding finals into a fresh prompt.
            for uid, t in tuple(self.speech.items()):
                if t.kind not in ("final", "retract") and t != self.preview:
                    del self.speech[uid]
            if early:
                self.schedule.finished()

    def restore(self, item: Observation):
        if self.inflight is item:
            self.inflight = None
        if (not self.view and item.view and item.view.source.seq > self.video_floor
                and item.view.source.captured_ns > self.capture_floor):
            self.view = item.view
        earlier = {}
        for t in item.speech:
            uid = t.utterance_id
            if self.latest[uid] == t.revision:
                earlier[uid] = t
            elif (uid not in self.exposed and uid in self.speech
                  and self.speech[uid].kind == "retract"):
                del self.speech[uid]
        self.speech = {**earlier, **self.speech}
        if item.feedback:
            self.feedback.insert(0, item.feedback)
