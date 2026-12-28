"""Token headroom for a single visible history. Each sample is an absolute prompt size."""

from collections import deque
from dataclasses import dataclass, replace
from math import ceil, isfinite
from time import monotonic


K = 1024


@dataclass(frozen=True, slots=True)
class LongContext:
    limit: int = 1024 * K
    reserve: int = 64 * K
    threshold: int = 384 * K
    warning: int = 320 * K
    high: int = 512 * K
    target: int = 64 * K
    ideal: int = 256 * K
    handover: int = 320 * K
    emergency: int = 384 * K
    gap: int = 64 * K
    retry_rate: int = 1500
    keep: int = 8
    pin: int = 8
    min_new: int = 2
    min_saved: int = 8192
    cooldown: int = 8
    max_lag: int = 512
    max_summary_bytes: int = 65536
    summary_words: int = 1200
    initial_seconds: float = 90.0
    timeout: float = 600
    handoff_timeout: float = 2.0
    prefill_import: bool = False
    rolling_turns: int = 0
    rolling_images: int = 4
    receipt_limit: int = 0
    trace_turns: bool = False

    def __post_init__(self):
        for name in self.__slots__:
            value = getattr(self, name)
            if name in ("prefill_import", "trace_turns"):
                if type(value) is not bool:
                    raise ValueError(name)
            elif name in ("rolling_turns", "receipt_limit"):
                if type(value) is not int or value < 0:
                    raise ValueError(name)
            elif name in ("timeout", "handoff_timeout", "initial_seconds"):
                if type(value) not in (int, float) or not isfinite(value) or not 0 < value <= 86400:
                    raise ValueError(name)
            elif type(value) is not int or value <= 0:
                raise ValueError(name)
        if self.rolling_turns and self.rolling_turns <= self.keep:
            raise ValueError("rolling window must exceed retained turns")
        if not (self.target <= self.ideal <= self.handover <= self.emergency <= self.threshold
                and self.handover + max(self.min_saved, self.gap) <= self.threshold
                and self.warning < self.threshold < self.high <= self.limit - self.reserve):
            raise ValueError("inconsistent context limits")

    def with_threshold(self, tokens: int):
        """Fit the replacement view below a smaller trigger without relaxing safety limits."""
        if type(tokens) is not int or not 0 < tokens <= self.threshold:
            raise ValueError("trigger outside deployment limit")
        if tokens == self.threshold:
            return self
        # Preserve the deployed headroom proportions. Keep the absolute minimum
        # saving, recent turns, summary protections and hard context reserve.
        def scale(size):
            return max(1, size * tokens // self.threshold)

        gap = max(self.min_saved, scale(self.gap))
        handover = min(scale(self.handover), tokens - gap)
        ideal = min(scale(self.ideal), handover)
        return replace(self, threshold=tokens, warning=scale(self.warning), gap=gap,
                       target=min(self.target, ideal), ideal=ideal, handover=handover,
                       emergency=scale(self.emergency))


def p95(samples):
    return sorted(samples)[ceil(0.95 * len(samples)) - 1]


class Forecast:
    def __init__(self, policy: LongContext, clock=monotonic):
        self.policy = policy
        self.clock = clock
        self.cycles = deque(maxlen=32)
        self.seconds = policy.initial_seconds
        self.samples = deque(maxlen=62)
        self.peaks = deque(maxlen=301)
        self._reset(0)

    def _reset(self, step):
        self.samples.clear()
        self.peaks.clear()
        self.last_step = self.switched = step
        self.rate = self.prompt = 0
        self.trigger = self.policy.threshold
        self.retry_at_risk = False
        self.pressure = "normal"

    def promote(self, step, ready_seconds):
        self.cycles.append(ready_seconds)
        if len(self.cycles) >= 5:
            self.seconds = max(60.0, 1.25 * p95(self.cycles))
        self._reset(step)

    def folded(self, step):
        """A local edit resets growth without sampling a background summary duration."""
        self._reset(step)

    def _growth(self, now, size):
        if not self.samples:
            self.samples.append((now, size))
            return 0

        def over(seconds):
            when, before = next((s for s in reversed(self.samples) if s[0] <= now - seconds),
                                self.samples[0])
            return max(0, size - before) / (now - when) if now > when else 0

        short, long = over(10), over(60)
        if now - self.samples[-1][0] >= 1:
            if now - self.samples[0][0] >= 10:
                self.peaks.append((now, short))
            self.samples.append((now, size))
        while self.peaks and now - self.peaks[0][0] > 300:
            self.peaks.popleft()
        return max(short, long, p95([rate for _, rate in self.peaks]) if self.peaks else 0)

    def due(self, step: int, prompt: int) -> bool:
        if step <= self.last_step or type(prompt) is not int or prompt <= 0:
            return False
        p = self.policy
        self.last_step, self.prompt = step, prompt
        self.rate = self._growth(self.clock(), prompt)
        safe = p.limit - p.reserve - ceil((self.rate + p.retry_rate) * self.seconds)
        floor = p.ideal + max(p.gap, p.min_saved)
        self.trigger = max(floor, min(p.threshold, safe))
        self.retry_at_risk = safe < max(prompt, floor)
        self.pressure = "high" if prompt >= p.high else "warning" if prompt >= p.warning else "normal"
        cooling = self.switched > 0 and step - self.switched < p.cooldown
        return prompt >= self.trigger and (not cooling or self.pressure == "high")

    def permits(self, tokens: int, *, initial=False) -> bool:
        p = self.policy
        limit = p.emergency if self.pressure == "high" else min(p.handover, self.trigger - p.gap)
        return (type(tokens) is int and 0 < tokens <= (p.target if initial else limit)
                and self.prompt - tokens >= p.min_saved)
