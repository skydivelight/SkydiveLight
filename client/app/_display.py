"""Reduce ordered Overlay events to a bounded, local drawing. No GUI calls."""

from dataclasses import dataclass
import json
import re
from threading import Lock
from time import monotonic

from shared.events import FrameRef, Grant, Overlay
from client.defaults import PERSISTENT_MARKS
from shared.events.overlay import (ANNOTATION_LIMIT, ANNOTATION_SECONDS, CAPTION_LIMIT, PINNED_LIMIT,
                                   PINNED_SECONDS, TEMPORARY_LIMIT, valid_shape, valid_text)


COLORS = {"mint": "#50f5be", "blue": "#58adff", "red": "#ff626b", "yellow": "#ffe45b"}
_PRIVATE = re.compile(r"<(?:/?(?:think|thinking|analysis|reasoning|tool_call|function|exec)\b|\|)"
                      r"|\[TASK=(?:DONE|FAIL|INFEASIBLE)\]", re.I)


def _text(value, limit):
    return valid_text(value, limit) and not _PRIVATE.search(value)


@dataclass(frozen=True, slots=True)
class Mark:
    shape: str
    points: tuple[tuple[int, int], ...]
    color: str
    text: str
    size: tuple[int, int]
    expires: float
    pinned: bool = False
    uid: int = 0
    frame: FrameRef | None = None

    def project(self, binding, *, cross_screen=False):
        """Return native anchors only for the original frame. Reject a stale lookup."""
        return binding.project_points(self.frame, self.points, cross_screen=cross_screen)


def _mark(data, frame, now, persistent_marks):
    shape, points = data.get("shape"), data.get("points")
    text, color = data.get("text", ""), data.get("color", "mint")
    pin = data.get("persistent", False)
    seconds = PINNED_SECONDS if pin else ANNOTATION_SECONDS
    if (not valid_shape(shape, points)
            or not isinstance(color, str) or color not in COLORS or not _text(text, ANNOTATION_LIMIT)
            or shape == "label" and not text.strip() or type(pin) is not bool
            or pin and (not persistent_marks or data.get("limit", PINNED_LIMIT) != PINNED_LIMIT)
            or data.get("duration_ms", seconds * 1000) != seconds * 1000):
        return None
    size = frame.width, frame.height
    if any(type(p) is not list or len(p) != 2 or any(
            type(v) is not int or not 0 <= v < limit for v, limit in zip(p, size)) for p in points):
        return None
    if shape != "label" and all(p == points[0] for p in points):
        return None
    if shape in ("box", "circle") and any(a == b for a, b in zip(*points)):
        return None
    return Mark(shape, tuple(map(tuple, points)), COLORS[color], text, size,
                now + seconds, pin, data["uid"], frame)


@dataclass(frozen=True, slots=True)
class Picture:
    captions: tuple[str, ...] = ()
    marks: tuple[Mark, ...] = ()
    pin_full: bool = False


@dataclass(slots=True)
class _Caption:
    text: str
    start: int = 0
    visible: str = ""
    dirty: bool = True


class Display:
    """One per grant. Renderers receive immutable values, never the producer lock."""

    def __init__(self, grant: Grant, *, persistent_marks=PERSISTENT_MARKS, clock=monotonic):
        self._scope = grant.scope
        self._closed = not (grant.overlay and grant.video)
        self._blocked = False
        self._floor_ns = -1
        self._persistent = persistent_marks
        self._clock = clock
        self._lock = Lock()
        self._marks = []
        self._last_ink = 0
        self._full_until = None
        self._until = None
        self._captions = {}
        self._consumed = {}
        self._sealed = {}
        self._seen = {}

    def _expire(self, now):
        self._marks = [m for m in self._marks if m.expires > now]
        if self._full_until is not None and (
                now >= self._full_until or sum(m.pinned for m in self._marks) < PINNED_LIMIT):
            self._full_until = None
        if self._until is not None and now >= self._until:
            for key in tuple(self._captions):
                self._retire(key)
            self._until = None

    def _retire(self, key):
        item = self._captions.pop(key)
        # An expired preview may resume with the whole prefix. Show only new words.
        if key not in self._sealed:
            self._consumed[key] = len(item.text)
            if len(self._consumed) > 128:
                del self._consumed[next(iter(self._consumed))]

    def read(self, fit=None, *, resized=False, lines=3) -> Picture:
        """One rolling block, no replay. A slow font must never delay revocation."""
        with self._lock:
            self._expire(self._clock())
            pending = [(key, item, item.text, item.start)
                       for key, item in self._captions.items() if item.dirty or resized]
        for key, item, snapshot, start in pending:
            remainder = snapshot[start:]
            text = remainder.lstrip()
            start += len(remainder) - len(text)
            visible, skipped = fit(text.rstrip()) if fit else (text.rstrip(), 0)
            with self._lock:
                if self._captions.get(key) is not item:
                    continue
                # Even under a continuous stream, publish this measured snapshot.
                # A newer suffix stays dirty for the next refresh.
                item.dirty = snapshot != item.text
                item.start = start + skipped
                item.visible = visible

        with self._lock:
            recent = "\n".join(i.visible for i in self._captions.values() if i.visible)
            visible = "\n".join(recent.split("\n")[-lines:])
            if visible and self._until is None:
                self._until = self._clock() + min(20, max(2.8, len(visible) / 9))
            return Picture((visible,) if visible else (), tuple(self._marks), self._full_until is not None)

    def clear(self, *, close=False, blocked=None, floor_ns=None):
        with self._lock:
            if blocked is not None:
                self._blocked = blocked
            if floor_ns is not None:
                self._floor_ns = max(self._floor_ns, floor_ns)
            self._closed |= close
            self._marks.clear()
            self._full_until = None
            self._captions.clear()
            self._until = None
            self._consumed.clear()
            if close:
                self._seen.clear()
                self._sealed.clear()

    def post(self, event: Overlay):
        if (self._closed or event.scope != self._scope or event.basis.frame.scope != self._scope
                or not isinstance(event.payload_json, str) or len(event.payload_json) > 65536):
            return
        try:
            data = json.loads(event.payload_json)
        except (ValueError, RecursionError):
            return
        if not isinstance(data, dict):
            return
        now = self._clock()
        with self._lock:
            if (self._closed or self._blocked or event.basis.frame.captured_ns <= self._floor_ns
                    or event.overlay_id in self._seen):
                return
            self._seen[event.overlay_id] = None
            if len(self._seen) > 128:
                del self._seen[next(iter(self._seen))]
            self._expire(now)
            if event.kind == "caption":
                self._caption(event.basis, data)
                return
            if event.kind == "clear" and not data:
                self._marks.clear()
                self._full_until = None
                return
            uid = data.get("uid")
            if (data.get("source") != "annotate" or type(uid) is not int
                    or uid <= self._last_ink):
                return
            if event.kind == "clear":
                self._last_ink = uid
                self._marks.clear()
                self._full_until = None
            elif event.kind == "ink":
                mark = _mark(data, event.basis.frame, now, self._persistent)
                if mark:
                    self._last_ink = uid
                    pinned = mark.pinned
                    group = [m for m in self._marks if m.pinned == pinned]
                    if pinned and len(group) >= PINNED_LIMIT:
                        self._full_until = now + 7
                        return
                    if not pinned and len(group) >= TEMPORARY_LIMIT:
                        self._marks.remove(group[0])
                    self._marks.append(mark)

    def _caption(self, basis, data):
        if data.get("source") != "say":
            return
        uid, phase = data.get("uid"), data.get("phase")
        if type(uid) is not int or uid <= 0 or phase not in ("preview", "commit", "cancel"):
            return
        key = basis, uid
        text = "" if phase == "cancel" else data.get("snapshot")
        terminal = phase != "preview"
        if key in self._sealed:
            return
        safe = _text(text, CAPTION_LIMIT)
        if terminal or not safe:
            self._sealed[key] = None
            if len(self._sealed) > 128:
                del self._sealed[next(iter(self._sealed))]
        if not safe or not text.strip():
            # A cancelled call keeps its caption until the normal expiry (#5):
            # a streamed answer must not vanish the moment new input interrupts.
            if phase != "cancel":
                self._captions.pop(key, None)
                self._consumed.pop(key, None)
            return
        item = self._captions.get(key)
        if item:
            if len(text) > len(item.text) and text.startswith(item.text):
                item.text, item.dirty = text, True
                self._until = None
            return
        start = self._consumed.get(key, 0)
        if terminal:
            self._consumed.pop(key, None)
        if not text[start:].strip():
            return
        if len(self._captions) >= 3:
            self._retire(next(iter(self._captions)))
        self._captions[key] = _Caption(text, start)
        self._until = None
