"""Adapt the release's template and argument conversion to the shared Qwen reader."""

from ..models.output import Output, Reader
from ..models.qwen4.parser import SYNTAX
from ..models.qwen4.template import QwenTemplate


class _RenderedText(str):
    """Carry Basalt's literal spans and segment boundaries from render to encode."""

    def __new__(cls, text, plain, cuts):
        result = super().__new__(cls, text)
        result.plain, result.cuts = plain, cuts
        return result


class Tokenizer:
    def __init__(self, service):
        self.service = service

    def apply_chat_template(self, messages, *, tools, tokenize, add_generation_prompt, **options):
        if tokenize or not add_generation_prompt:
            raise ValueError("expected a text prompt for generation")
        kwargs = self.service.thinking_kwargs(options)
        text, plain, cuts = self.service.render_text(messages, tools, kwargs)
        return _RenderedText(text, plain, cuts) if plain or cuts else text

    def encode(self, text, *, add_special_tokens=False):
        if isinstance(text, _RenderedText):
            return self.service.tok.encode(text, parse_special=True, plain=text.plain, cuts=text.cuts)
        return self.service.tok.encode(text, parse_special=True)

    def decode(self, ids, *, skip_special_tokens=False):
        return self.service.tok.decode(list(ids))


class BasaltTemplate(QwenTemplate):
    extra_reserved = ("<|vision_start|>", "<|vision_end|>")

    def __init__(self, service):
        super().__init__(Tokenizer(service))
        self.opens = tuple(self._single(marker) for marker in SYNTAX.opens)
        self.reserved.update(self.opens)

    def parser(self, tools, streams):
        reader = Reader(self.tokenizer, SYNTAX, self.begin, self.end, self.eos, self.opens,
                        streams=streams)
        if not tools:
            return Output(reader, set(), None)
        from serve.tool_calls import parse_tool_call

        schemas = {tool["function"]["name"]: tool["function"] for tool in tools}
        if len(schemas) != len(tools):
            raise ValueError("duplicate tool name")
        opening, closing = SYNTAX.opens[0], SYNTAX.close

        def parse(text):
            body = text.removeprefix(opening).removesuffix(closing).rstrip()
            name, fields = SYNTAX.fields(body)
            call = parse_tool_call(body, schemas[name])
            if call.name != name or set(call.arguments) != fields:
                raise ValueError("ambiguous Basalt tool call")
            return name, call.arguments

        def parse_all(text):
            while opening in text:
                _, _, rest = text.partition(opening)
                body, end, text = rest.partition(closing)
                if not end or opening in body:
                    raise ValueError("incomplete or nested tool call")
                yield parse(opening + body + end)

        return Output(reader, set(schemas), parse, parse_all=parse_all)
