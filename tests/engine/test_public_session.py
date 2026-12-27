"""Public-only consumption using the real new session and adapter, no vLLM install."""

import asyncio
import json
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from inference.api import Content, Finished, SessionOptions, ToolFragment
from inference.models import Model
from inference.service import LocalEngine
from inference.vllm_backend.engine import VLLM

from .fixtures import image
from .public_fixtures import wire
from .test_backend import Tokenizer, Transport


TOOLS = [{"type": "function", "function": {"name": "say", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}]
MESSAGES = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Start"}]}]


class Codec(Tokenizer):
    def __init__(self, model):
        super().__init__(model)
        self.vocab["<tool_call>"] = 77

    def get_vocab(self):
        return self.vocab

    def apply_chat_template(self, messages, **kwargs):
        parts = [p for m in messages if m.get("role") == "user" for p in m["content"]]
        rendered = super().apply_chat_template([{"content": parts}], **kwargs)
        results = "".join("[" + m["content"] + "]" for m in messages if m.get("role") == "tool")
        if not results:
            return rendered
        if self.model is Model.DEEPSEEK:
            return rendered.replace("<｜User｜>", "<｜User｜>" + results, 1)
        return rendered.replace("<|im_start|>user",
                                "<|im_start|>tool\n" + results + "<|im_end|>\n<|im_start|>user", 1)

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        table = {v: k for k, v in self.vocab.items()}
        return "".join(table[i] if i < 1000 else chr(i - 1000) for i in ids)


class Parser:
    def __init__(self, tokenizer, tools):
        assert tools == TOOLS

    def extract_tool_calls(self, text, request):
        assert request.tools == TOOLS and "hello" in text
        call = NS(function=NS(name="say", arguments=json.dumps({"text": "hello"})))
        return NS(content=None, tool_calls=[call], tools_called=True)


class Feed(Transport):
    def __init__(self, model):
        super().__init__(model)
        self.tokenizer = Codec(model)
        self.script = asyncio.Queue()
        self.warmed = []
        self.fail_probe = False

    def get_tokenizer(self):
        return self.tokenizer

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def send(self, *messages):
        for item in messages:
            self.script.put_nowait(item)

    async def render_cmpl_async(self, prompts, *, skip_mm_cache):
        raw, = prompts
        images = raw.get("multi_modal_data", {}).get("image", [])
        hashes = ["uuid:" + k for k in raw.get("multi_modal_uuids", {}).get("image", [])]
        return [dict(raw, mm_placeholders={"image": [1] * len(images)},
                     mm_kwargs={"image": images}, mm_hashes={"image": hashes})]

    async def generate(self, inputs, params, request_id, *, data_parallel_rank):
        def result(ids, reason=None, token=None):
            return NS(request_id=request_id, num_cached_tokens=7, finished=bool(reason),
                      outputs=[NS(token_ids=ids, finish_reason=reason, stop_reason=token)])

        if isinstance(inputs, dict):
            assert params.max_tokens == 1 and params.output_kind == "final"
            self.warmed.append(inputs)
            yield result([] if self.fail_probe else [77], "length")
            return
        try:
            self.inputs.append(await anext(inputs))
            while True:
                item = await self.script.get()
                if item == "append":
                    self.inputs.append(await anext(inputs))
                elif item == "eos":
                    eos = "<eos>" if self.model is Model.DEEPSEEK else "<|im_end|>"
                    final = result(self.ids(eos), "stop")
                    final.outputs[0].spec_decode_metrics = NS(num_draft_tokens=12, histogram=[1, 3, 2])
                    yield final
                    return
                elif item == "cut":
                    yield result(self.ids("X"), "stop", "skydivelight:continue:1")
                elif item == "length":
                    yield result(self.ids("!"), "length")
                    return
                else:
                    yield result(self.ids(item))
        finally:
            await inputs.aclose()


class PublicSession(unittest.IsolatedAsyncioTestCase):
    async def test_private_output_is_not_exposed_over_ipc(self):
        from pathlib import Path
        from inference.ipc import Resident, Target, connect

        for model in Model:
            backend = Feed(model)
            resident = Resident(VLLM(model, backend, 1), lease="fixture", version="perf")
            self.addAsyncCleanup(resident.close)
            server = await asyncio.start_server(resident.accept, "127.0.0.1", 0)
            port = server.sockets[0].getsockname()[1]
            target = Target(Path("unused"), "fixture", model.value, "perf", 0)

            def dial(_):
                return asyncio.open_connection("127.0.0.1", port)

            async with server, connect(target, _dial=dial) as engine, asyncio.timeout(4):
                session = engine.session()
                async with session.turn(MESSAGES, images=[image(1)], tools=TOOLS) as turn:
                    backend.send("hidden")
                    self.assertTrue(await asyncio.wait_for(turn.wait_started(), 3))
                    stream = turn.events()
                    first = asyncio.create_task(anext(stream))
                    await asyncio.sleep(0)
                    self.assertFalse(first.done())
                    turn.append("next", image=image(2))
                    backend.send("append", "cut", "private</think>answer", "eos")
                    self.assertEqual((await first).text, "answer")
                    [end] = [e async for e in stream]
                    self.assertGreater(end.generated_tokens, 0)

    async def test_stream_preserves_original_tool(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            head, tail = wire(model, value="hello")
            async with engine.session().turn(MESSAGES, images=[image(1)], tools=TOOLS) as turn:
                backend.send("why</think>", head + tail, "eos")
                events = [e async for e in turn.events()]
                commit, end = events[-2:]
                self.assertEqual((commit.name, commit.phase), ("say", "commit"))
                self.assertEqual(end.committed_calls, (commit.call_id,))

    def setUp(self):
        self.enterContext(patch.dict(sys.modules, {
            "vllm": NS(SamplingParams=NS),
            "vllm.engine.protocol": NS(StreamingInput=NS),
            "vllm.sampling_params": NS(RequestOutputKind=NS(DELTA="delta", FINAL_ONLY="final")),
            "vllm.renderers.inputs.preprocess": NS(parse_model_prompt=lambda cfg, raw: raw),
            "vllm.entrypoints.openai.chat_completion.protocol": NS(ChatCompletionRequest=NS),
            "vllm.tool_parsers.qwen4_engine_tool_parser": NS(Qwen4EngineToolParser=Parser),
            "vllm.tool_parsers.deepseekv41_engine_tool_parser": NS(DeepSeekV41EngineToolParser=Parser),
            "PIL": NS(Image=NS(frombytes=lambda mode, size, data: size)),
        }))

    def setup_engine(self, model):
        backend = Feed(model)
        engine = LocalEngine(VLLM(model, backend, 1))
        self.assertTrue(engine.capabilities.parsed_events)
        self.assertEqual(engine.capabilities.model_id, model.value)
        return backend, engine

    async def test_stream_progress_early_dispatch_then_exact_resume(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            session = engine.session()
            head, tail = wire(model, value="he")
            async with session.turn(MESSAGES, images=[image(1)], tools=TOOLS,
                                    options=SessionOptions(thinking=66)) as turn:
                receipt = turn.append("new", image=image(2))
                backend.send("hidden", "append", "cut", "private</think>answer", head)
                progress = await asyncio.wait_for(receipt.wait(), 1)
                self.assertEqual(progress.status, "applied")
                events = turn.events()
                text = await anext(events)
                self.assertIsInstance(text, Content)
                self.assertEqual((text.text, text.revision, text.frame_seq), ("answer", 1, 2))
                partial = await anext(events)
                self.assertEqual((partial.text, partial.offset), ("he", 0))
                backend.send("llo" + tail)
                call = await anext(events)
                self.assertIsInstance(call, ToolFragment)
                self.assertEqual((call.phase, call.offset, call.text), ("commit", 2, "llo"))
                self.assertFalse(turn.closed)
                backend.send("eos")
                end, = [item async for item in events]
                self.assertIsInstance(end, Finished)
                self.assertEqual(end.committed_calls, (partial.call_id,))
                self.assertEqual(end.revisions[1].progress, progress)
                self.assertEqual(end.cached_tokens, 7)
                self.assertEqual((end.speculation.accepted, end.speculation.rejected), (7, 5))
                self.assertEqual(end.options.thinking, 66)
                self.assertEqual(end.history.frame_seq, 2)
                self.assertEqual(turn.result, end)
                self.assertEqual(backend.inputs[0].sampling_params.thinking_token_budget, 66)
                self.assertEqual(backend.inputs[1].sampling_params.thinking_token_budget, 66)
            first, update = [item.prompt for item in backend.inputs]
            prefix = (first["prompt_token_ids"] + backend.ids("hiddenX") + update["prompt_token_ids"]
                      + backend.ids("private</think>answer" + head + "llo" + tail))
            self.assertEqual(end.context_tokens, len(prefix) + 1)
            with self.assertRaises(ValueError):
                async with engine.session().resume(end.history, "next"):
                    self.fail("foreign reference")
            with self.assertRaises(ValueError):
                async with session.resume(end.history, image=image(2)):
                    self.fail("stale frame")
            with self.assertRaisesRegex(ValueError, "each committed call"):
                async with session.resume(end.history, "next"):
                    self.fail("missing tool receipt")
            receipts = [dict(role="tool", tool_call_id=call.call_id, content="")]
            async with session.resume(end.history, "next", tool_results=receipts) as turn:
                backend.send("</think>ok", "eos")
                _, new_end = [event async for event in turn.events()]
                resumed = backend.inputs[-1]
                self.assertEqual(resumed.prompt["prompt_token_ids"][:len(prefix)], prefix)
                suffix = backend.tokenizer.decode(resumed.prompt["prompt_token_ids"][len(prefix):],
                                                  skip_special_tokens=False)
                self.assertLess(suffix.index("[]"), suffix.index("next"))
                self.assertNotIn("queued", suffix)
                self.assertNotIn("header", suffix)
                self.assertEqual(resumed.sampling_params.thinking_token_budget, 128)
                self.assertEqual(new_end.committed_calls, ())
                self.assertEqual(new_end.history.frame_seq, 2)
            with self.assertRaises(ValueError):
                async with session.resume(end.history, "expired"):
                    self.fail("expired reference")

    async def test_cancel_while_public_commit_is_buffered(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            async with engine.session().turn(MESSAGES, images=[image(1)], tools=TOOLS) as turn:
                events = turn.events()
                head, tail = wire(model, value="he")
                backend.send("</think>" + head, "llo" + tail, "eos")
                prefix = await anext(events)
                with self.assertRaises(RuntimeError):
                    await anext(turn)
                await turn.cancel()
                self.assertEqual([e async for e in events], [])
                self.assertEqual(turn.result.interrupted_calls, (prefix.call_id,))
                self.assertEqual(turn.result.reason, "cancelled")
                self.assertIsNone(turn.result.history)

    async def test_candidate_preheat_does_not_generate_a_tool_or_publish_a_failed_probe(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            active, candidate = engine.session(), engine.session()
            async with active.turn(MESSAGES, images=[image(1)]) as fg:
                info = await candidate.prefill(MESSAGES, images=[image(2)], tools=TOOLS)
                self.assertTrue(info.prompt_tokens > 0)
                self.assertFalse(fg.closed)
                backend.fail_probe = True
                with self.assertRaises(RuntimeError):
                    await candidate.prefill(MESSAGES, images=[image(3)])
                backend.send("eos")
                await asyncio.wait_for(anext(fg.events()), 1)
            async with candidate.prepared(info.history) as turn:
                backend.send("</think>ok", "length")
                *parts, result = [item async for item in turn.events()]
            self.assertEqual("".join(p.text for p in parts), "ok!")
            self.assertEqual(result.reason, "length")
            self.assertIsNone(result.speculation)
            self.assertEqual(result.committed_calls, ())
            self.assertIsNone(result.history)
            self.assertEqual(backend.inputs[-1].prompt, backend.warmed[0])
            self.assertNotEqual(backend.inputs[0].prompt["cache_salt"], backend.warmed[0]["cache_salt"])

    async def test_sparse_deployment_session_and_turn_override(self):
        for model in Model:
            transport = Feed(model)
            engine = LocalEngine(VLLM(model, transport, 1),
                                 defaults=SessionOptions(seed=73, top_k=37, thinking=62))
            session = engine.session(SessionOptions(top_p=0.82, temperature=0, min_p=0.04))
            self.assertEqual(session.sampling.top_k, 0)
            custom = SessionOptions(temperature=0.4, frequency_penalty=0.5, presence_penalty=-1,
                                    repetition_penalty=1.22, reset_on_frame=False)
            async with session.turn(MESSAGES, images=[image(1)], options=custom) as turn:
                turn.append("next")
                transport.send("append", "cut", "eos")
                result, = [e async for e in turn.events()]
            for request in transport.inputs:
                for key, value in result.options.sampler().items():
                    self.assertEqual(getattr(request.sampling_params, key), value)
            self.assertEqual((result.options.seed, result.options.thinking,
                              result.options.top_k, result.options.min_p), (73, 62, 37, 0.04))
            self.assertEqual((result.options.top_p, result.options.temperature), (0.82, 0.4))
            self.assertEqual(session.sampling.temperature, 0)
            self.assertEqual(engine.session().sampling.top_p, 0.95)

    async def test_stream_policy_can_only_narrow_and_matches_the_scheduler(self):
        for model in Model:
            transport = Feed(model)
            defaults = SessionOptions(stream_names=["say"], stream_kinds=["say"])
            engine = LocalEngine(VLLM(model, transport, 1), defaults=defaults)
            session = engine.session(SessionOptions(stream_kinds=["type"]))
            wider = SessionOptions(stream_names=("say", "other"), stream_kinds=("type", "say"))
            async with session.turn(MESSAGES, images=[image(1)], tools=TOOLS, options=wider) as turn:
                head, tail = wire(model, value="he")
                transport.send("</think>" + head, "llo" + tail, "eos")
                call, end = [item async for item in turn.events()]
                self.assertEqual((call.phase, call.stream, call.offset), ("commit", None, 0))
                self.assertEqual(end.committed_calls, (call.call_id,))
                args = transport.inputs[0].sampling_params.extra_args
                self.assertEqual((args["stream_names"], args["stream_kinds"]), (("say",), ()))

    async def test_deadline_is_bound_to_the_pending_observation_only(self):
        for model in Model:
            transport, engine = self.setup_engine(model)
            async with engine.session().turn(MESSAGES, images=[image(1)]) as turn:
                for deadline in (True, 0, -1, 0.5, 2**63):
                    with self.assertRaises(ValueError):
                        turn.append(image=image(2), deadline_ns=deadline)
                with self.assertRaises(ValueError):
                    turn.append("text", deadline_ns=15)
                turn.append(image=image(2), deadline_ns=1234)
                transport.send("append", "cut", "eos")
                result, = [e async for e in turn.events()]
                self.assertEqual(result.reason, "stop")
                times = [i.sampling_params.extra_args["deadline_ns"] for i in transport.inputs]
                self.assertEqual(times, [None, 1234])

    async def test_frame_reset_is_unavailable_for_both_adapters(self):
        for model in Model:
            transport, engine = self.setup_engine(model)
            self.assertFalse(engine.capabilities.reset_on_frame)
            self.assertFalse(engine.session().sampling.reset_on_frame)
            self.assertFalse(engine.session(SessionOptions(reset_on_frame=False)).sampling.reset_on_frame)
            with self.assertRaisesRegex(ValueError, "reset"):
                engine.session(SessionOptions(reset_on_frame=True))
            self.assertEqual(transport.inputs, [])

    async def test_invalid_configuration_never_reaches_engine(self):
        backend, engine = self.setup_engine(Model.QWEN)
        for change in (dict(top_k=True), dict(temperature=float("nan")), dict(top_p=0),
                       dict(seed=-1), dict(repetition_penalty=0), dict(frequency_penalty=4),
                       dict(min_p=-0.1), dict(reset_on_frame=True), dict(presence_penalty=3),
                       dict(stream_kinds=["say", "say"]), dict(stream_kinds=["click"]),
                       dict(stream_names=[f"tool{i}" for i in range(65)])):
            with self.assertRaises(ValueError):
                engine.session(SessionOptions(**change))
        self.assertEqual(backend.inputs, [])

    async def test_unknown_tool_is_not_public_or_resumable(self):
        backend, engine = self.setup_engine(Model.QWEN)
        async with engine.session().turn(MESSAGES, images=[image(1)]) as turn:
            backend.send("</think>" + "".join(wire(Model.QWEN)), "eos")
            with self.assertRaisesRegex(ValueError, "not declared"):
                await anext(turn.events())
            self.assertEqual(turn.result.reason, "error")
            self.assertEqual(turn.result.committed_calls, ())
            self.assertIsNone(turn.result.history)

    async def test_only_latest_candidate_can_catch_up_and_no_stale_reference(self):
        for model in Model:
            backend, engine = self.setup_engine(model)
            session = engine.session()
            first = await session.prefill(MESSAGES, images=[image(9)])
            later = await session.catch_up(first.history, MESSAGES, images=[image(10)])
            self.assertGreater(later.prompt_tokens, first.prompt_tokens)
            self.assertEqual(later.history.frame_seq, 10)
            with self.assertRaises(ValueError):
                await session.catch_up(first.history, MESSAGES, images=[image(11)])
            with self.assertRaises(ValueError):
                await session.catch_up(later.history, MESSAGES, images=[image(10)])
            async with session.prepared(later.history) as turn:
                backend.send("eos")
                result, = [item async for item in turn.events()]
            self.assertEqual(result.history.frame_seq, 10)
            self.assertEqual(result.committed_calls, ())
            self.assertEqual(backend.warmed[-1], backend.inputs[-1].prompt)

    async def test_confirmed_reference_and_eviction_retry_once_before_admission(self):
        for evict in (False, True):
            backend, engine = self.setup_engine(Model.QWEN)
            session = engine.session()
            initial = await session.prefill(MESSAGES, images=[image(3)])
            renderer = backend.render_cmpl_async
            expected_key = "uuid:" + image(3).cache_key(session.options.salt)
            backend.mm_processor_cache = NS(is_cached_item=lambda key: key == expected_key)
            payloads = []

            async def render(prompts, *, skip_mm_cache):
                data = prompts[0]["multi_modal_data"]["image"]
                payloads.append(data)
                if evict and data[0] is None:
                    raise ValueError("Cache miss for image at index 0 but data is not provided.")
                return await renderer(prompts, skip_mm_cache=skip_mm_cache)

            backend.render_cmpl_async = render
            async with session.prepared(initial.history) as turn:
                receipt = turn.append(image=image(4))
                backend.send("append", "cut", "</think>ok", "eos")
                await asyncio.wait_for(receipt.wait(), 1)
                text, end = [item async for item in turn.events()]
            self.assertEqual(payloads[0], [None])
            self.assertEqual(payloads[-1], [(256, 256)])
            self.assertEqual(len(payloads), 2 + int(evict))
            self.assertEqual(len(backend.inputs), 2)
            self.assertEqual(text.frame_seq, 4)
            self.assertEqual(end.revisions[-1].progress.status, "applied")
