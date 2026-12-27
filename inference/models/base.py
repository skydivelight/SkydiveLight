"""Template invariants shared by approved model profiles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from ..api import RGB, Content, Delta, ToolFragment


class Model(Enum):
    QWEN = "Qwen/Qwen4-35B-A3B"
    DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


@dataclass(frozen=True, slots=True)
class Prompt:
    ids: tuple[int, ...]
    images: tuple[RGB, ...]
    reusable_images: int = 0


class OutputParser(Protocol):
    """One parser per logical generation. Never expose private reasoning."""

    def feed(self, batch: Delta) -> tuple[Content | ToolFragment, ...]: ...

    def reconcile(self, request_id: str, published: tuple[ToolFragment, ...]) -> None: ...


def reasoning_profile(model, value):
    """Expose distinct, thinking-enabled native templates only."""
    if value is None:
        return "low"
    # The V4.1 tokenizer renders both high and xhigh with a prefix of 75.
    supported = ("low", "high", "max" if model is Model.DEEPSEEK else "xhigh")
    if value not in supported:
        raise ValueError(f"expected one of {supported} for {model.value}")
    return value


class Template(ABC):
    """Use the model's own template for history, tools and the user update envelope."""

    model: Model
    user_marker: str
    image_marker: str
    eos_marker: str | None
    extra_reserved: tuple[str, ...] = ()

    def __init__(self, tokenizer, *, reasoning_effort=None):
        self.reasoning_effort = reasoning_profile(self.model, reasoning_effort)
        self.tokenizer = tokenizer
        self.begin = self._single("<think>")
        self.end = self._single("</think>")
        self.user = self._single(self.user_marker)
        self.pad = self._single(self.image_marker)
        self.eos = tokenizer.eos_token_id if self.eos_marker is None else self._single(self.eos_marker)
        required = {self.begin, self.end, self.user, self.pad, self.eos}
        if len(required) != 5 or not all(type(i) is int and i >= 0 for i in required):
            raise ValueError("invalid model control tokens")
        self.reserved = required | set(getattr(tokenizer, "all_special_ids", ()) or ())
        self.reserved.update(self._single(marker) for marker in self.extra_reserved)

    @abstractmethod
    def render(self, messages, image_count: int, tools) -> str: ...

    @abstractmethod
    def user_tail(self, ids: tuple[int, ...]) -> tuple[int, ...]: ...

    def _encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def _single(self, marker):
        ids = self._encode(marker)
        if len(ids) != 1:
            raise ValueError(f"wrong model template, expected one token for {marker}")
        return ids[0]

    def initial(self, messages, images=(), tools=None) -> Prompt:
        """History must be trusted, with placeholders in chronological image order."""
        images = tuple(images)
        if not all(isinstance(image, RGB) for image in images):
            raise TypeError("RGB frames required")
        if any(b.seq <= a.seq for a, b in zip(images, images[1:])):
            raise ValueError("initial frames out of order")
        text = self.render(messages, len(images), tools)
        ids = self._encode(text)
        if ids[-1:] != (self.begin,) or ids.count(self.pad) != len(images):
            raise ValueError("unexpected assistant prefix or image count")
        return Prompt(ids, images)

    @abstractmethod
    def tool_tail(self, ids: tuple[int, ...]) -> tuple[int, ...]: ...

    def continuation(self, results, text: str, image: RGB | None) -> Prompt:
        """Render only the suffix after the previous sampled assistant EOS."""
        if not isinstance(text, str) or (image is None and not text.strip()):
            raise ValueError("empty update")
        if any(self.reserved.intersection(self._encode(value))
               for value in (text, *(result["content"] for result in results))):
            raise ValueError("reserved control token in observation")
        parts = []
        if image is not None:
            parts.append({"type": "image"})
        parts.append({"type": "text", "text": text})
        messages = [*results, {"role": "user", "content": parts}]
        prompt = self.initial(messages, (image,) if image else ())
        tail = self.tool_tail(prompt.ids) if results else self.user_tail(prompt.ids)
        if tail.count(self.begin) != 1 or tail.count(self.pad) != len(prompt.images):
            raise ValueError("unexpected update envelope")
        return Prompt(tail, prompt.images)

    def update(self, text: str, image: RGB | None) -> Prompt:
        """In-turn observations also close the preceding assistant's thinking."""
        suffix = self.continuation((), text, image)
        return Prompt((self.end, self.eos) + suffix.ids, suffix.images)
