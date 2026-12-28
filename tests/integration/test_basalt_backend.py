"""Drive the public LocalEngine API against a scripted single-thread Basalt pipe."""

import asyncio
import json
import re
import sys
from threading import Event, get_ident
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from inference.api import Content, Finished, RGB, SessionOptions, ToolFragment
from inference.basalt_backend import BasaltBackend
from inference.basalt_backend.qwen import BasaltTemplate
from inference.service import LocalEngine


IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
EOS = "<|im_end|>"
ASSISTANT = "<|im_start|>assistant\n<think>"
FIRST = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "看"}]}]
TEXT = [{"role": "user", "content": "hello"}]


class Codec:
    """UTF-8 bytes with distinct special IDs and one noncanonical sampled token."""

    special = {word: i for i, word in enumerate((
        "<think>", "</think>", "<|im_start|>", EOS, "<tool_call>",
        "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
    ))}
    reverse = {value: key.encode() for key, value in special.items()} | {42: b"private"}

    def encode(self, text, *, parse_special=False):
        parts = re.split("(" + "|".join(map(re.escape, self.special)) + ")", text)
        ids = []
        for part in parts:
            if parse_special and part in self.special:
                ids.append(self.special[part])
            else:
                ids.extend(256 + byte for byte in part.encode())
        return ids

    def decode(self, ids):
        return b"".join(self.reverse[t] if t < 256 else bytes([t - 256])
                        for t in ids).decode(errors="replace")


def ids(text):
    return tuple(Codec().encode(text, parse_special=True))


class Service:
    tok = Codec()

    def thinking_kwargs(self, options):
        return options

    def render_text(self, messages, tools, options):
        text = "<|im_start|>system\nS" + EOS + "\n"
        for message in messages:
            body = message["content"]
            if isinstance(body, list):
                body = "".join(IMAGE if item["type"] == "image" else item["text"] for item in body)
            text += f"<|im_start|>{message['role']}\n{body}{EOS}\n"
        return text + ASSISTANT, [], []


class TemplateTests(TestCase):
    def test_qwen_normalizes_tool_history_before_native_render(self):
        service = Service()
        service.render_text = Mock(wraps=service.render_text)
        template = BasaltTemplate(service)
        function = {"name": "js", "arguments": '{"code":"wait()"}'}
        message = {"role": "assistant", "content": "", "tool_calls": [{"function": function}]}
        template.initial([message, *TEXT], tools=[])
        messages, tools, options = service.render_text.call_args.args
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["arguments"], {"code": "wait()"})
        self.assertIsInstance(function["arguments"], str)
        self.assertEqual(options, {"reasoning_effort": "low", "preserve_thinking": True})
        self.assertEqual(tools, [])
        function["arguments"] = "[]"
        with self.assertRaisesRegex(ValueError, "object"):
            template.initial([message, *TEXT], tools=[])
        service.render_text.assert_called_once()

    def test_native_literal_spans_belong_to_the_rendered_prompt(self):
        service = Service()
        service.tok = Codec()
        template = BasaltTemplate(service)
        literal = "<|image_pad|>"
        text = literal + ASSISTANT
        spans, cuts = [(0, len(literal))], [len(literal)]
        service.render_text = Mock(side_effect=[(text, spans, cuts), (text, [], [])])
        protected = template.render(TEXT, 0, None)
        unprotected = template.render(TEXT, 0, None)
        self.assertEqual(protected, text)
        self.assertIn(template.pad, template.tokenizer.encode(unprotected))
        with patch.object(service.tok, "encode", return_value=[template.begin]) as encode:
            template.tokenizer.encode(protected)
            encode.assert_called_once_with(text, parse_special=True, plain=spans, cuts=cuts)


class Pipe:
    def __init__(self):
        self.srv = Service()
        self.replies, self.requests, self.outputs = [], [], []

    def __enter__(self):
        self.owner = get_ident()
        return self

    def close(self):
        if get_ident() != self.owner:
            raise AssertionError("pipe closed on the wrong worker")

    def generate(self, prompt, max_tokens, sampling, stop, cancel):
        if get_ident() != self.owner:
            raise AssertionError("pipe used on the wrong worker")
        self.requests.append((prompt, max_tokens, sampling))
        finish, reply = self.replies.pop(0)
        output = []
        for token in reply(stop, cancel) if callable(reply) else ids(reply):
            output.append(token)
            yield token
        self.outputs.append(tuple(output))
        self.last = dict(prompt_tokens=len(prompt.ids) + 4 * len(prompt.images),
                         generated=len(output), finish=finish, reused=0)


def until_stop(tail):
    """Wait for a real append/budget decision, then complete the speculative window."""
    def generate(stop, cancel):
        for _ in range(60):
            yield 42
            if stop.wait(.02):
                yield from ids(tail)
                return
        raise AssertionError("soft stop missing")
    return generate


async def collect(turn):
    async with asyncio.timeout(4):
        events = [event async for event in turn.events()]
    if not events or not isinstance(events[-1], Finished):
        raise AssertionError("missing terminal event")
    return events[:-1], events[-1]


class BasaltTurns(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pipe = Pipe()
        self.enterContext(patch("inference.basalt_backend.engine.NativeDriver",
                                return_value=self.pipe))
        backend = await self.enterAsyncContext(BasaltBackend("fake", "config"))
        self.session = LocalEngine(backend).session(SessionOptions(max_tokens=256, thinking=96))
        self.addAsyncCleanup(self.session.close)

    async def test_append_keeps_mtp_tail_exactly_once_and_resumes_from_applied_frame(self):
        old = RGB(1, 256, 256, bytes(256 * 256 * 3))
        new = RGB(2, 256, 256, bytes([123]) * (256 * 256 * 3))
        self.pipe.replies = [
            ("cancel", until_stop("XY")), ("stop", "hidden</think>好了" + EOS),
            ("stop", "</think>OK" + EOS),
        ]
        async with self.session.turn(FIRST, images=[old]) as turn:
            self.assertTrue(await turn.wait_started())
            receipt = turn.append("新", image=new)
            public, result = await collect(turn)
            self.assertEqual((await receipt.wait()).status, "applied")
        self.assertLessEqual(receipt.sent_ns, receipt.boundary_ns)
        self.assertLessEqual(receipt.boundary_ns, receipt.applied_ns)
        self.assertEqual("".join(e.text for e in public), "好了")
        self.assertTrue(all(e.revision == 1 and e.frame_seq == 2 for e in public))
        self.assertEqual(result.history.frame_seq, 2)
        first, changed = [request[0] for request in self.pipe.requests]
        previous, answer = self.pipe.outputs
        self.assertEqual(previous[-2:], ids("XY"))
        self.assertIn(42, previous)
        self.assertEqual(result.revisions[0].generated_tokens, len(previous))
        update = ids(f"</think>{EOS}\n<|im_start|>user\n{IMAGE}新{EOS}\n{ASSISTANT}")
        self.assertEqual(changed.ids, first.ids + previous + update)
        self.assertEqual(changed.images, (old, new))
        self.assertEqual(changed.reusable_images, 1)
        self.assertEqual(result.context_tokens, len(changed.ids) + 8 + len(answer))
        async with self.session.resume(result.history, "继续") as turn:
            _, resumed = await collect(turn)
        self.assertEqual(resumed.reason, "stop")
        final = self.pipe.requests[-1][0]
        self.assertEqual(final.images, (old, new))
        self.assertEqual(final.reusable_images, 2)
        self.assertEqual(final.ids, changed.ids + answer + ids(
            f"\n<|im_start|>user\n继续{EOS}\n{ASSISTANT}"))

    async def test_stop_racing_think_end_keeps_public_text_and_rejects_the_late_offer(self):
        self.pipe.replies = [("cancel", until_stop("</think>A")), ("stop", "B" + EOS)]
        async with self.session.turn(TEXT) as turn:
            self.assertTrue(await turn.wait_started())
            receipt = turn.append("late")
            public, result = await collect(turn)
        self.assertEqual(receipt.status, "not_applied")
        self.assertEqual("".join(e.text for e in public), "AB")
        self.assertEqual(result.revisions[1].generated_tokens, 0)
        self.assertEqual(self.pipe.requests[1][0].ids,
                         self.pipe.requests[0][0].ids + self.pipe.outputs[0])

    async def test_interrupt_public_type_preserves_delivered_prefix_without_commit(self):
        tool = {"type": "function", "function": {"name": "type"}}
        calls = SimpleNamespace(parse_tool_call=Mock(side_effect=AssertionError))
        self.enterContext(patch.dict(sys.modules, {"serve.tool_calls": calls}))

        def partial(stop, cancel):
            yield from ids("</think><tool_call><function=type><parameter=text>\nabc")
            for _ in range(50):
                if stop.wait(.02):
                    yield from ids("z")
                    return
                yield from ids("d")
            raise AssertionError("public typing was not interrupted")

        self.pipe.replies = [("cancel", partial), ("stop", "</think>ok" + EOS)]
        async with self.session.turn(TEXT, tools=[tool]) as turn:
            events = turn.events()
            first = await anext(events)
            self.assertEqual(first.stream, "type")
            receipt = turn.append("改用另一个结果")
            rest = [event async for event in events]
        self.assertEqual(receipt.status, "applied")
        self.assertEqual(rest[-1].committed_calls, ())
        self.assertEqual(rest[-1].interrupted_calls, (first.call_id,))
        self.assertEqual("".join(e.text for e in rest if isinstance(e, Content)), "ok")
        prefix = Codec().decode(self.pipe.requests[-1][0].ids)
        self.assertIn("z</parameter></function></tool_call>" + EOS, prefix)
        self.assertIn("interrupted", prefix)
        self.assertNotIn("</tool_call></think>", prefix)

    async def test_expired_frame_discards_incomplete_pointer_command(self):
        tool = {"type": "function", "function": {"name": "js"}}
        calls = SimpleNamespace(parse_tool_call=Mock(side_effect=AssertionError))
        self.enterContext(patch.dict(sys.modules, {"serve.tool_calls": calls}))
        ready = Event()

        def fragment(stop, cancel):
            yield from ids("</think><tool_call><function=js><parameter=code>click(")
            ready.set()
            for _ in range(50):
                if stop.wait(.02):
                    return
                yield from ids("1")
            raise AssertionError("missed the expiry")

        self.pipe.replies = [("cancel", fragment), ("stop", "</think>ok" + EOS)]
        async with self.session.turn(TEXT, tools=[tool]) as turn:
            self.assertTrue(await asyncio.to_thread(ready.wait, 2))
            receipt = turn.append("new", image=RGB(1, 256, 256, bytes(196608)), deadline_ns=1)
            public, result = await collect(turn)
        self.assertEqual(receipt.status, "applied")
        self.assertFalse(result.committed_calls)
        self.assertFalse(any(isinstance(e, ToolFragment) for e in public))
        self.assertIn("discarded", Codec().decode(self.pipe.requests[-1][0].ids))

    async def test_budget_inserts_one_think_end_after_all_verified_tokens(self):
        self.pipe.replies = [("cancel", until_stop("X")), ("stop", "公开" + EOS)]
        options = SessionOptions(max_tokens=24, thinking=2)
        async with self.session.turn(TEXT, options=options) as turn:
            public, result = await collect(turn)
        self.assertEqual("".join(e.text for e in public), "公开")
        self.assertEqual(self.pipe.outputs[0], (42, 42) + ids("X"))
        initial, followup = self.pipe.requests
        self.assertEqual(followup[0].ids, initial[0].ids + self.pipe.outputs[0] + ids("</think>"))
        self.assertEqual(followup[1], 20)
        self.assertEqual(result.reason, "stop")

    async def test_append_does_not_reset_thought_budget(self):
        def tail(stop, cancel):
            yield 42
            self.assertTrue(offered.wait(2))
            for _ in range(2):
                yield 42
                if stop.wait(.05):
                    break
            yield from ids("XY")

        offered = Event()
        self.pipe.replies = [("cancel", tail), ("stop", "ok" + EOS)]
        options = SessionOptions(max_tokens=30, thinking=3)
        async with self.session.turn(TEXT, options=options) as turn:
            self.assertTrue(await turn.wait_started())
            receipt = turn.append("new")
            await asyncio.sleep(.02)
            offered.set()
            public, _ = await collect(turn)
        self.assertEqual(receipt.status, "applied")
        self.assertEqual("".join(e.text for e in public), "ok")
        self.assertTrue(Codec().decode(self.pipe.requests[1][0].ids).endswith("<think></think>"))

    async def test_prepared_prefix_never_contains_discarded_prefill_tokens(self):
        self.pipe.replies = [("length", "Z"), ("length", "Y"), ("stop", "</think>ok" + EOS)]
        initial = await self.session.prefill(TEXT)
        latest = await self.session.catch_up(initial.history, TEXT)
        async with self.session.prepared(latest.history) as turn:
            public, result = await collect(turn)
        self.assertEqual("".join(e.text for e in public), "ok")
        self.assertEqual(result.reason, "stop")
        self.assertEqual([call[1] for call in self.pipe.requests], [1, 1, 256])
        self.assertEqual(self.pipe.requests[1][0].ids, self.pipe.requests[2][0].ids)
        self.assertEqual(latest.prompt_tokens, len(self.pipe.requests[2][0].ids))

    async def test_cancel_drains_worker_and_leaves_no_history(self):
        drained = Event()

        def pending(stop, cancel):
            yield 42
            if cancel.wait(2):
                drained.set()

        self.pipe.replies = [("cancel", pending), ("stop", "</think>ok" + EOS)]
        async with self.session.turn(TEXT) as turn:
            self.assertTrue(await turn.wait_started())
            await turn.cancel()
            self.assertTrue(drained.is_set())
            self.assertIsNone(turn.result.history)
            self.assertEqual(turn.result.reason, "cancelled")
        async with self.session.turn(TEXT) as turn:
            public, _ = await collect(turn)
        self.assertEqual("".join(e.text for e in public), "ok")

    async def test_public_tool_is_streamed_committed_and_resumed_with_its_receipt(self):
        code = "click(10,20)"
        body = f"<function=js><parameter=code>\n{code}\n</parameter></function>"
        tool = {"type": "function", "function": {"name": "js"}}
        parse = Mock(return_value=SimpleNamespace(name="js", arguments={"code": code}))
        calls = SimpleNamespace(parse_tool_call=parse)
        self.enterContext(patch.dict(sys.modules, {"serve.tool_calls": calls}))
        self.pipe.replies = [
            ("stop", "private</think><tool_call>" + body + "</tool_call>" + EOS),
            ("stop", "</think>done" + EOS),
        ]
        async with self.session.turn(TEXT, tools=[tool]) as turn:
            public, result = await collect(turn)
        self.assertTrue(all(isinstance(e, ToolFragment) for e in public))
        self.assertEqual([(e.phase, e.stream) for e in public],
                         [("delta", "action"), ("commit", "action")])
        self.assertEqual(public[0].text, code)
        self.assertEqual(json.loads(public[1].arguments_json), {"code": code})
        self.assertEqual(result.committed_calls, (public[0].call_id,))
        self.assertEqual(parse.call_count, 2)  # streaming parse and independent final review
        parse.assert_called_with(body, tool["function"])
        with self.assertRaises(ValueError):
            async with self.session.resume(result.history, "continue"):
                self.fail("missing tool result accepted")
        receipt = {"role": "tool", "tool_call_id": public[0].call_id, "content": "clicked"}
        async with self.session.resume(result.history, "continue", tool_results=[receipt]) as turn:
            public, _ = await collect(turn)
        self.assertEqual("".join(e.text for e in public if isinstance(e, Content)), "done")
        expected = ids(f"\n<|im_start|>tool\nclicked{EOS}\n"
                       f"<|im_start|>user\ncontinue{EOS}\n{ASSISTANT}")
        self.assertEqual(self.pipe.requests[1][0].ids,
                         self.pipe.requests[0][0].ids + self.pipe.outputs[0] + expected)
