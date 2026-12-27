"""Sparse overrides and resolved parameters for one logical generation."""

from dataclasses import asdict, dataclass, fields, replace
from math import isfinite


@dataclass(frozen=True, slots=True)
class Sampling:
    """One thinking budget per logical turn, shared by all its observations."""

    reset_on_frame: bool = False
    max_tokens: int = 32768
    thinking: int = 128
    seed: int = 42
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    def __post_init__(self):
        for name in ("max_tokens", "thinking", "seed", "top_k"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if type(self.reset_on_frame) is not bool:
            raise ValueError("reset_on_frame must be boolean")
        if not 0 < self.thinking < self.max_tokens:
            raise ValueError("expected 0 < thinking < max_tokens")
        if self.top_k < -1 or not 0 <= self.seed < 2**63:
            raise ValueError("invalid top_k or seed")
        for name, low, high in (
            ("temperature", 0, 2), ("top_p", 0, 1), ("min_p", 0, 1),
            ("repetition_penalty", 0, float("inf")), ("presence_penalty", -2, 2),
            ("frequency_penalty", -2, 2),
        ):
            value = getattr(self, name)
            if (type(value) not in (float, int) or not low <= value <= high
                    or not isfinite(value) or (not value and name in ("top_p", "repetition_penalty"))):
                raise ValueError(f"invalid {name}")

    def effective(self):
        """Match vLLM greedy normalization without changing the next turn's defaults."""
        if self.temperature == 0:
            return replace(self, top_p=1.0, top_k=0, min_p=0.0)
        if self.temperature < 0.01:
            return replace(self, temperature=0.01)
        return self

    def sampler(self):
        params = asdict(self)
        del params["reset_on_frame"]
        params["thinking_token_budget"] = params.pop("thinking")
        return params


def _intersection(items, allowed):
    if items is None or allowed is None:
        return items if allowed is None else allowed
    return tuple(item for item in items if item in allowed)


@dataclass(frozen=True, slots=True)
class StreamPolicy:
    """None inherits, an empty tuple disables. A prefix must pass both checks."""

    names: tuple[str, ...] | None = None
    kinds: tuple[str, ...] | None = None

    def __post_init__(self):
        names = self.names
        if names is not None:
            if (not isinstance(names, (tuple, list))
                    or any(type(n) is not str or not n for n in names)
                    or len(set(names)) != len(names)):
                raise ValueError("invalid streaming tools")
            object.__setattr__(self, "names", tuple(names))
        kinds = self.kinds
        if kinds is not None:
            if (not isinstance(kinds, (tuple, list)) or len(kinds) > 3
                    or any(k not in ("type", "say", "action") for k in kinds) or len(set(kinds)) != len(kinds)):
                raise ValueError("invalid streaming kinds")
            object.__setattr__(self, "kinds", tuple(kinds))

    def allows(self, name: str, kind: str) -> bool:
        return ((self.names is None or name in self.names)
                and (self.kinds is None or kind in self.kinds))

    def intersect(self, other: "StreamPolicy") -> "StreamPolicy":
        return StreamPolicy(_intersection(self.names, other.names), _intersection(self.kinds, other.kinds))


@dataclass(frozen=True, slots=True)
class SessionOptions:
    """Each omitted value inherits from deployment, session, then turn, in that order."""

    max_tokens: int | None = None
    thinking: int | None = None
    reset_on_frame: bool | None = None
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None

    # Transport policy, deliberately excluded from sampler parameters.
    stream_names: tuple[str, ...] | None = None
    # A single compound tool can expose both typing and captions.
    stream_kinds: tuple[str, ...] | None = None

    def __post_init__(self):
        policy = self.streams
        # Bound the explicit override, not the total number of tools in the prompt.
        if policy.names and (len(policy.names) > 64 or any(len(n) > 128 for n in policy.names)):
            raise ValueError("invalid streaming tools")
        object.__setattr__(self, "stream_names", policy.names)
        object.__setattr__(self, "stream_kinds", policy.kinds)

    @property
    def streams(self) -> StreamPolicy:
        return StreamPolicy(self.stream_names, self.stream_kinds)

    def with_streams(self, policy: StreamPolicy) -> "SessionOptions":
        return replace(self, stream_names=policy.names, stream_kinds=policy.kinds)

    def apply(self, base: Sampling, *, supports_reset: bool) -> Sampling:
        result = replace(base, **{f.name: v for f in fields(base) if (v := getattr(self, f.name)) is not None})
        if result.reset_on_frame and not supports_reset:
            raise ValueError("backend does not support frame budget reset")
        return result
