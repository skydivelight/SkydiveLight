"""Read-only receipts, public events, private diagnostic batches and turn summaries."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from .options import Sampling


@dataclass(frozen=True, slots=True)
class Progress:
    status: Literal[
        "queued", "sent", "committed", "applied", "committed_no_output",
        "not_applied", "cancelled", "unconfirmed",
    ] = "queued"
    sent_ns: int | None = None
    boundary_ns: int | None = None
    applied_ns: int | None = None


@dataclass(frozen=True, slots=True)
class Update:
    """Read-only view. Context acceptance and evidence of new output are different."""

    request_id: str
    revision: int
    frame_seq: int | None
    offered_ns: int
    _read: Callable[[], Progress] = field(repr=False, compare=False)

    _wait: Callable[[], Awaitable[Progress]] = field(repr=False, compare=False)

    async def wait(self) -> Progress:
        """Wait for first evidence of new output or a final disposition."""
        return await self._wait()

    @property
    def status(self) -> str:
        return self._read().status

    @property
    def sent_ns(self) -> int | None:
        return self._read().sent_ns

    @property
    def boundary_ns(self) -> int | None:
        return self._read().boundary_ns

    @property
    def applied_ns(self) -> int | None:
        return self._read().applied_ns


@dataclass(frozen=True, slots=True)
class Delta:
    """Raw tokens, never displayable text or permission to execute."""

    request_id: str
    revision: int
    frame_seq: int | None
    token_ids: tuple[int, ...]
    received_ns: int
    finish: str | None
    cut: str | None = None


@dataclass(frozen=True, slots=True)
class Content:
    """Public text only. Private reasoning must stay in the inference layer."""

    request_id: str
    revision: int
    frame_seq: int | None
    text: str


@dataclass(frozen=True, slots=True)
class ToolFragment:
    """No model syntax. Offsets count Unicode code points in decoded public text."""

    request_id: str
    revision: int
    frame_seq: int | None
    call_id: str
    name: str
    phase: Literal["delta", "commit", "interrupted"]
    offset: int
    text: str = ""
    arguments_json: str | None = None
    stream: Literal["type", "say", "action"] | None = None
    delay_ms: int | None = None
    # The client must know the modifier policy before the first character.
    clear_modifiers: bool = False
    # True only for a matching stream cut to admit a new observation.
    observation_cut: bool = False


@dataclass(frozen=True, slots=True)
class Revision:
    """Immutable evidence for one offered revision, including rejected updates."""

    revision: int
    frame_seq: int | None
    offered_ns: int
    progress: Progress
    generated_tokens: int
    first_public_ns: int | None
    vision: tuple[tuple[str, str | int], ...] = ()


class HistoryUnavailable(ValueError):
    """The supplied history handle cannot resolve in this session and operation."""


@dataclass(frozen=True, slots=True)
class HistoryRef:
    """Opaque capability for the latest complete prefix held by its owning session."""

    key: str
    frame_seq: int | None


@dataclass(frozen=True, slots=True)
class Speculation:
    proposed: int
    accepted: int

    @property
    def rejected(self) -> int:
        return self.proposed - self.accepted


@dataclass(frozen=True, slots=True)
class Finished:
    """Summary for the Harness. IDs are for correlation only, never re-dispatch."""

    request_id: str
    reason: Literal["stop", "length", "cancelled", "error"]
    revisions: tuple[Revision, ...]
    committed_calls: tuple[str, ...]
    interrupted_calls: tuple[str, ...]
    context_tokens: int | None
    cached_tokens: int | None
    history: HistoryRef | None
    ended_ns: int
    options: Sampling
    speculation: Speculation | None

    @property
    def generated_tokens(self) -> int:
        return sum(item.generated_tokens for item in self.revisions)


@dataclass(frozen=True, slots=True)
class Prefilled:
    """One discarded decode after prefill. Does not imply KV residency or a cache hit."""

    history: HistoryRef
    prompt_tokens: int
    cached_tokens: int | None
    elapsed_ns: int
