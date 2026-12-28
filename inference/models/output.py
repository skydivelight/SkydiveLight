"""Public stream with native argument conversion and exactly one decision per call."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json

from ..api import Content, Delta, StreamPolicy, ToolFragment
from .reconcile import FinalReview
from .literals import Literal, complete
from .statements import Boundaries
from .syntax import Syntax


@dataclass(frozen=True, slots=True)
class Envelope:
    body: str


class Reader:
    """Consumes accepted token IDs only. Incomplete UTF-8 and markup stay private."""

    def __init__(self, tokenizer, syntax: Syntax, begin: int, end: int, eos: int, opens=None,
                 *, streams=StreamPolicy()):
        self.streams = streams
        self.tokenizer = tokenizer
        self.syntax = syntax
        self.begin, self.end, self.eos = begin, end, eos
        if opens is None:
            vocab = tokenizer.get_vocab()
            opens = [vocab[m] for m in syntax.opens if m in vocab]
        self.opens = frozenset(opens)
        if syntax.control_open and not self.opens:
            raise ValueError("missing native Qwen4 tool control token")
        self.reset()

    def reset(self):
        self.thinking = True
        self.group = False
        self.buffer = ""
        self.waiting = []

    def read(self, ids: Iterable[int]):
        for token in ids:
            if token == self.eos:
                continue
            if token == self.begin:
                if self.group:
                    raise ValueError("reasoning inside tool")
                self.reset()
            elif token == self.end:
                self.thinking = False
            elif not self.thinking and token in self.opens:
                yield from self._decode()
                if self.group:
                    raise ValueError("nested tool")
                if self.waiting:
                    raise ValueError("incomplete character at tool start")
                self.group = True
            elif not self.thinking:
                self.waiting.append(token)
        yield from self._decode()

    def _decode(self):
        if not self.waiting:
            return
        text = self.tokenizer.decode(self.waiting, skip_special_tokens=False)
        if text.endswith("\ufffd"):
            if len(self.waiting) > 64:
                raise ValueError("undecodable token sequence")
            return
        if "\ufffd" in text:
            raise ValueError("invalid Unicode in model output")
        self.waiting.clear()
        self.buffer += text
        fmt = self.syntax
        while self.buffer:
            if not self.group:
                if fmt.control_open:
                    # Spelling <tool_call> with ordinary text tokens is not a tool.
                    out, self.buffer = self.buffer, ""
                    yield out
                    break
                found = [(self.buffer.index(m), m) for m in fmt.opens if m in self.buffer]
                if not found:
                    keep = max((k for m in fmt.opens for k in range(1, len(m))
                                if self.buffer.endswith(m[:k])), default=0)
                    split = len(self.buffer) - keep
                    out, self.buffer = self.buffer[:split], self.buffer[split:]
                    if out:
                        yield out
                    break
                index, mark = min(found)
                out, self.buffer = self.buffer[:index], self.buffer[index + len(mark):]
                self.group = True
                if out:
                    yield out
            elif fmt.control_open:
                body, sep, rest = self.buffer.partition(fmt.close)
                if not sep:
                    break
                self.group, self.buffer = False, rest
                yield Envelope(body.rstrip())
            else:
                self.buffer = self.buffer.lstrip()
                if self.buffer.startswith(fmt.close):
                    self.group = False
                    self.buffer = self.buffer[len(fmt.close):]
                    continue
                body, sep, rest = self.buffer.partition(fmt.end_call)
                if not sep:
                    break
                self.buffer = rest
                yield Envelope(body + sep)

    def cut(self) -> tuple[str, str] | None:
        """Return only format closure, never synthetic action content."""
        if self.waiting or self.thinking:
            return None
        if not self.group:
            return None if self.buffer else ("public", "")
        fmt = self.syntax
        if not self.buffer.strip() and not fmt.control_open:
            return ("public", fmt.close)
        candidate = fmt.stream_end(self.buffer)
        if not candidate:
            return None
        value, end = candidate
        return (value.stream, end) if self.streams.allows(value.name, value.stream) else None


class Output:
    """One reader across all revisions. Stable ordinals never restart at a cut."""

    def __init__(self, reader: Reader, names: set[str], parse: Callable[[str], tuple[str, dict]],
                 *, parse_all=None):
        self.reader = reader
        self.names = names
        self.streams = StreamPolicy(tuple(names)).intersect(reader.streams)
        self.parse = parse
        self.ordinal = 0
        self.previous: Literal | None = None
        self.statements = Boundaries()
        self.review = FinalReview(parse_all) if parse_all else None

    def reconcile(self, request_id, published):
        if self.review is not None:
            self.review.verify(request_id, self.reader, published)
        elif self.names or published:
            raise RuntimeError("missing final tool parser")

    def _fragment(self, batch, name, phase, value=None, arguments=None, *, observation_cut=False):
        old = self.previous
        if old and value and (old.stream != value.stream or old.delay_ms != value.delay_ms
                              or old.clear_modifiers != value.clear_modifiers
                              or old.name != name or not value.value.startswith(old.value)):
            raise ValueError("prefix changed after publication")
        offset = len(old.value) if old else 0
        active = value or old
        item = ToolFragment(
            batch.request_id, batch.revision, batch.frame_seq,
            f"{batch.request_id}/{self.ordinal}", name, phase, offset,
            value.value[offset:] if value else "", arguments,
            active.stream if active else None, active.delay_ms if active else None,
            active.clear_modifiers if active else False,
            observation_cut=observation_cut,
        )
        if phase == "delta":
            self.previous = value
        else:
            self.previous = None
            self.statements = Boundaries()
            self.ordinal += 1
        return item

    def _statements(self, batch, code):
        for source in self.statements.closed(code):
            if self.previous and self.previous.stream != "action":
                # Offsets now count source characters, not decoded literal text.
                # The server seals the original literal against this first call.
                self.previous = None
            name = self.statements.name
            yield self._fragment(batch, name, "delta", Literal(name, "action", source, None))

    def _complete(self, delta: Delta, body: str) -> Iterable[ToolFragment]:
        fmt = self.reader.syntax
        name, fields = fmt.fields(body)
        if name not in self.names:
            raise ValueError("tool not declared for this turn")
        actual, args = self.parse(fmt.opens[0] + body + fmt.close)
        if actual != name or not isinstance(args, dict) or set(args) != fields:
            raise ValueError("native tool parse disagrees with envelope")
        if self.previous and self.previous.stream == "action":
            source = self.statements.verify(name, args, self.previous.value)
            # A speculative decoding batch may contain both the final statements
            # and the native closing tags. Preserve the same statement boundaries.
            yield from self._statements(delta, source)
            value = self.previous
        else:
            value = complete(name, args, self.previous) if name in self.streams.names else None
        if value and not self.streams.allows(value.name, value.stream):
            value = None
        if self.previous and not value:
            yield self._fragment(delta, self.previous.name, "interrupted")
            return
        payload = json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        yield self._fragment(delta, name, "commit", value, payload)

    def feed(self, batch: Delta) -> tuple[Content | ToolFragment, ...]:
        if self.review is not None:
            self.review.accept(batch)
        events = []
        for item in self.reader.read(batch.token_ids):
            if isinstance(item, Envelope):
                events.extend(self._complete(batch, item.body))
            else:
                events.append(Content(batch.request_id, batch.revision, batch.frame_seq, item))
        name = self.statements.name
        if self.reader.group and name in self.names and self.streams.allows(name, "action"):
            code = self.reader.syntax.string_prefix(self.reader.buffer, name, self.statements.field)
            events.extend(self._statements(batch, code))
        if self.reader.group and not (self.previous and self.previous.stream == "action"):
            value = self.reader.syntax.prefix(self.reader.buffer, self.previous, preview=True)
            if value is None and batch.cut in ("type", "say"):
                candidate = self.reader.syntax.stream_end(self.reader.buffer)
                if candidate and candidate[0].stream == batch.cut:
                    value = candidate[0]
            if value and self.streams.allows(value.name, value.stream) and value != self.previous:
                events.append(self._fragment(batch, value.name, "delta", value))
        if batch.cut or batch.finish:
            if self.previous:
                events.append(self._fragment(
                    batch, self.previous.name, "interrupted",
                    observation_cut=not batch.finish and batch.cut == self.previous.stream,
                ))
            self.reader.reset()
            self.statements = Boundaries()
        return tuple(events)
