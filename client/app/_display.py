"""Reduce ordered Overlay events to a bounded, local drawing. No GUI calls."""

from dataclasses import dataclass, replace
import json
import re
from threading import Lock
from time import monotonic

from client.defaults import PERSISTENT_MARKS
from shared.events import FrameRef, Grant, Overlay
from shared.events.overlay import (ANNOTATION_LIMIT, ANNOTATION_SECONDS, CAPTION_LIMIT, PINNED_LIMIT,
                                   PINNED_SECONDS, TEMPORARY_LIMIT, valid_shape, valid_text)
from ._captions import duration, paragraphs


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
    shown: int = 0
    rows: tuple[tuple[int, str], ...] = ()
    updated: float = 0.
    expires: float | None = None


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
        self._captions = {}
        self._consumed = {}
        self._sealed = {}
        self._seen = {}

    def _expire(self, now):
        self._marks = [m for m in self._marks if m.expires > now]
        if self._full_until is not None and (
                now >= self._full_until or sum(m.pinned for m in self._marks) < PINNED_LIMIT):
            self._full_until = None
        for key, item in tuple(self._captions.items()):
            if item.expires is not None and now >= item.expires and item.shown == len(item.text):
                self._retire(key)

    def _retire(self, key):
        item = self._captions.pop(key)
        # An expired preview may resume with the whole prefix. Show only new words.
        if key not in self._sealed:
            self._consumed[key] = len(item.text)
            if len(self._consumed) > 128:
                del self._consumed[next(iter(self._consumed))]

    def read(self, fit=None, *, resized=False, lines=3, marker="") -> Picture:
        """Measure without the lock, then publish one rolling block atomically."""
        with self._lock:
            self._expire(self._clock())
            pending = [(key, item, item.text, item.start)
                       for key, item in self._captions.items() if item.shown < len(item.text) or resized]

        measured = []
        for key, item, snapshot, start in pending:
            remainder = snapshot[start:]
            text = remainder.lstrip()
            start += len(remainder) - len(text)
            rows = tuple((start + offset, row) for offset, row in (fit or paragraphs)(text.rstrip()))
            measured.append((key, item, snapshot, rows))

        with self._lock:
            now = self._clock()
            for key, item, snapshot, rows in measured:
                if self._captions.get(key) is not item:
                    continue
                # Appended text stays pending until the next refresh. A resize
                # or a duplicate commit never starts a second reading period.
                if snapshot[item.shown:].strip():
                    item.updated = now
                item.shown = len(snapshot)
                item.rows = rows
            visible = []
            for key, item in reversed(tuple(self._captions.items())):
                if not item.rows:
                    continue
                if lines <= 0:
                    self._retire(key)
                    continue
                item.rows = item.rows[-lines:]
                item.start = item.rows[0][0]
                item.expires = item.updated + duration(item.rows)
                if item.expires <= now:
                    self._retire(key)
                    continue
                # The scroll marker is decoration, never part of the source or reading time.
                prefix = marker if item.start else ""
                visible.append(prefix + "\n".join(row for _, row in item.rows))
                lines -= len(item.rows)
            block = "\n".join(reversed(visible))
            return Picture((block,) if block else (), tuple(self._marks), self._full_until is not None)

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
        if type(uid) is not int or uid <= 0 or phase not in ("preview", "commit", "interrupted", "cancel"):
            return
        key = basis, uid
        if key in self._sealed:
            return
        item = self._captions.get(key)
        text = data.get("snapshot")
        valid = _text(text, CAPTION_LIMIT)
        if phase != "preview" or not valid:
            self._sealed[key] = None
            if len(self._sealed) > 128:
                del self._sealed[next(iter(self._sealed))]
        if phase == "interrupted" and text == "" and item and item.rows:
            # Freeze exactly what was published. Invalidate any in-flight fit
            # by changing identity, without extending this caption's deadline.
            self._captions[key] = replace(item, text=item.text[:item.shown])
            return
        if (phase in ("cancel", "interrupted") or not valid or not text.strip()
                or (phase == "commit" and item and not text.startswith(item.text))):
            self._captions.pop(key, None)
            self._consumed.pop(key, None)
            return
        if item:
            if len(text) > len(item.text) and text.startswith(item.text):
                item.text = text
            return
        start = self._consumed.get(key, 0)
        if phase == "commit":
            self._consumed.pop(key, None)
        if not text[start:].strip():
            return
        if len(self._captions) >= 3:
            self._retire(next(iter(self._captions)))
        self._captions[key] = _Caption(text, start)
