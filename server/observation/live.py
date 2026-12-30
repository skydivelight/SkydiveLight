"""A single latest-frame slot, scheduled independently of desktop actions."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from time import monotonic_ns

from inference.api import ObservationWindow, RGB

from shared.events import Scope, Video

from . import Region, View
from .display import Display


def validate(view: View, scope: Scope) -> None:
    src = view.source
    if src.scope != scope or src.seq != view.image.seq or not src.capture_id:
        raise ValueError("unbound frame")
    if view.display and view != view.display.bind(src, view.image):
        raise ValueError("view differs from negotiated geometry")
    for box, width, height in ((view.region, src.width, src.height),
                               (view.content, view.image.width, view.image.height)):
        if (not all(type(n) is int for n in (box.x, box.y, box.width, box.height, width, height))
                or min(box.x, box.y) < 0 or min(box.width, box.height) <= 0
                or box.x + box.width > width or box.y + box.height > height):
            raise ValueError("invalid view geometry")


def to_source(view: View, x: int, y: int) -> tuple[int, int]:
    validate(view, view.source.scope)
    src, box = view.region, view.content
    if (type(x) is not int or type(y) is not int
            or not 0 <= x - box.x < box.width or not 0 <= y - box.y < box.height):
        raise ValueError("point outside active image")
    if view.display:
        return view.display.point(x, y)
    # Unnegotiated, arbitrary decoder crops have no physical monitor metadata.
    return (src.x + (x - box.x) * src.width // box.width,
            src.y + (y - box.y) * src.height // box.height)


class Latest:
    to_source = staticmethod(to_source)

    def __init__(self, scope: Scope, decode: Callable[[Video], Awaitable[View | RGB]],
                 *, display: Display | None = None):
        self.display = display
        self.scope = scope
        self.decode = decode
        self.latest = None

    async def ingest(self, frame: Video) -> None:
        if frame.frame.scope != self.scope:
            return
        view = await self.decode(frame)
        if isinstance(view, RGB):
            if not self.display:
                raise ValueError("RGB decoder requires negotiated display")
            view = self.display.bind(frame.frame, view)
        elif self.display and view.display != self.display:
            raise ValueError("decoder changed display")
        validate(view, self.scope)
        if view.source != frame.frame:
            raise ValueError("decoder changed capture identity")
        if self.latest is None or view.source.seq > self.latest.source.seq:
            hint = frame.source_change_seq
            if type(hint) is not int or not 0 <= hint <= frame.frame.seq:
                hint = None
            if self.latest is not None and hint is not None and hint <= self.latest.source.seq:
                if self.latest.source_change_seq != hint:
                    hint = None
            self.latest = replace(view, source_change_seq=hint)

    def select(self, *, after_seq: int | None) -> View | None:
        if self.latest and (after_seq is None or self.latest.source.seq > after_seq):
            return self.latest
        return None


@dataclass(frozen=True)
class Cadence:
    # Cadence during decoding. A completed turn can observe the latest frame sooner.
    hz: float = 2.0
    early: bool = True
    change: bool = True
    force: bool = True
    # Voice standby keeps receiving video without running idle model turns.
    voice_standby: bool = False
    # When disabled, new frames still accompany speech and start new turns.
    append_frames: bool = True
    # Resume voice standby after this many consecutive turns without a non-wait route.
    standby_after: int = 0
    # Bound the combined wait for an input receipt and a newer capture.
    post_input_ms: int = 0
    # Client clock: first running input to capture, only for early next turns.
    early_input_ms: int = 25

    def __post_init__(self):
        ObservationWindow.since(0, hz=self.hz, changed=True)
        if not all(type(flag) is bool for flag in (self.early, self.change, self.force,
                                                   self.voice_standby, self.append_frames)):
            raise ValueError("expected boolean observation switches")
        if type(self.standby_after) is not int or not 0 <= self.standby_after <= 1000:
            raise ValueError("invalid standby turn limit")
        if type(self.post_input_ms) is not int or not 0 <= self.post_input_ms <= 3000:
            raise ValueError("invalid post-input observation delay")
        if type(self.early_input_ms) is not int or not 0 <= self.early_input_ms <= 3000:
            raise ValueError("invalid early input interval")

    @property
    def early_input_ns(self):
        # Explicit completion-based policies retain their own wait and timeout.
        return self.early_input_ms * 1_000_000 if self.early and not self.post_input_ms else 0

    def delay(self, last: float | None, now: float, ended: bool) -> float:
        if last is None or (self.early and ended):
            return 0
        return max(0, last + 1 / self.hz - now)


def _same_picture(previous, current):
    if (previous.source.scope != current.source.scope or previous.display != current.display
            or previous.content != current.content or previous.region != current.region
            or previous.image.width != current.image.width
            or previous.image.height != current.image.height):
        return False
    if previous.source_change_seq is not None and current.source_change_seq is not None:
        return previous.source_change_seq == current.source_change_seq
    return previous.image.pixels == current.image.pixels


class Schedule:
    """One decision clock per grant. Selection itself never advances the clock."""

    def __init__(self, cadence: Cadence, *, clock=monotonic_ns):
        self.cadence = cadence
        self.clock = clock
        self.anchor = None
        self.basis = None
        self.ended = False

    def begin(self, view: View | None):
        self.ended = False
        if view is not None or self.anchor is None:
            self.anchor = self.clock()
        if view is not None:
            self.basis = view

    def sent(self):
        if not self.cadence.change:
            self.anchor = self.clock()

    def applied(self, view: View, applied_ns: int | None):
        self.basis = view
        if self.cadence.change:
            self.anchor = applied_ns if applied_ns is not None else self.clock()

    def finished(self):
        self.ended = True

    def window(self, view: View, *, active: bool, speech_pending: bool):
        if self.anchor is None or (not active and self.ended and self.cadence.early):
            return 0, None
        changed = (not active or not self.cadence.change or self.basis is None
                   or not _same_picture(self.basis, view))
        window = ObservationWindow.since(self.anchor, hz=self.cadence.hz, changed=changed,
                                         speech_pending=speech_pending)
        delay = max(0, window.due_ns - self.clock()) / 1e9
        return delay, window.deadline_ns if active and self.cadence.force else None
