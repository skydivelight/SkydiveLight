"""Offline Basalt protocol tests with a simulated native pipe, argument decoder and CLI."""

import asyncio
from contextlib import asynccontextmanager
import json
import re
import sys
from threading import Event
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from inference.api import Finished, SessionOptions
from inference.basalt_backend import BasaltBackend
from inference.service import LocalEngine
from server.actions.desktop import Desktop
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.memory.history import History
from server.memory.window import LongContext
from shared.events import Action, Receipt
from tests.integration.test_basalt_backend import Codec, EOS, Pipe as NativePipe, ids, until_stop
from tests.server.fakes import FakeBridge, GRANT, SCOPE, Pipe, observe, words


_JS = "<tool_call>\n<function=js>\n<parameter=code>\n"
_CLOSE = "\n</parameter>\n</function>\n</tool_call>"
_PLAN = ('<tool_call>\n<function=update_plan>\n<parameter=plan>\n'
         '[{"step":"检查按钮","status":"in_progress"}]' + _CLOSE)


class PlanBridge(FakeBridge):
    # The Basalt parser chooses JSON versus plain text from the declared type.
    plan_tool = {"type": "function", "function": {
        "name": "update_plan", "description": "Synthetic task plan",
        "parameters": {"type": "object", "required": ["plan"], "properties": {
            "explanation": {"type": "string"},
            "plan": {"type": "array", "items": {"type": "object", "required": ["step", "status"],
                     "properties": {"step": {"type": "string"}, "status": {"type": "string"}}}},
        }},
    }}


@asynccontextmanager
async def simulated_cli(settings, task):
    yield PlanBridge()


def parse_call(body, schema):
    """Decode these fixtures using the actual argument type from the Harness."""
    match = re.fullmatch(r"<function=(\w+)>\n<parameter=(\w+)>\n(.+)\n</parameter>\n</function>",
                         body.strip(), re.S)
    if not match or schema["name"] != match[1]:
        raise ValueError("unexpected simulated call")
    kind = schema["parameters"]["properties"][match[2]]["type"]
    value = match[3] if kind == "string" else json.loads(match[3])
    return SimpleNamespace(name=match[1], arguments={match[2]: value})


class BasaltLive(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pipe = NativePipe()
        self.enterContext(patch("inference.basalt_backend.engine.NativeDriver", return_value=self.pipe))
        self.enterContext(patch.dict(sys.modules, {"serve.tool_calls": SimpleNamespace(parse_tool_call=parse_call)}))
        backend = await self.enterAsyncContext(BasaltBackend("fake", "config"))
        engine = LocalEngine(backend)
        options = SessionOptions(max_tokens=1024, thinking=128, reset_on_frame=False)
        self.desktop = Desktop(SCOPE)
        self.harness = LiveHarness(GRANT, engine.capabilities, self.desktop, History(SCOPE, engine, options),
                                   bridge_factory=simulated_cli)
        self.source = Pipe()
        self.ends = asyncio.Queue()
        self.gates = (Event(), Event())

        async def consume():
            async for event in self.harness.run(engine.session(options), self.source()):
                if isinstance(event, Finished):
                    self.ends.put_nowait(event)

        self.reader = asyncio.create_task(consume())
        self.addAsyncCleanup(self.shutdown)

    async def shutdown(self):
        for gate in self.gates:
            gate.set()
        self.source.send(None)
        await asyncio.wait_for(self.reader, 4)

    async def command(self):
        generation, command = await asyncio.wait_for(self.harness.commands.get(), 3)
        self.assertIsInstance(command, Action)
        self.assertTrue(self.harness.deliverable(generation, command))
        return command

    async def finished(self):
        result = await asyncio.wait_for(self.ends.get(), 3)
        self.assertEqual(result.reason, "stop")
        self.assertFalse(self.harness.failures)
        return result

    async def test_stream_open_js_then_resume_with_ordered_tool_results_and_no_replay(self):
        def split_program(stop, cancel):
            yield from ids("</think>" + _PLAN + "\n" + _JS + "move(10,20)")
            if not self.gates[0].wait(4):
                raise AssertionError("first statement was held until native tool closure")
            yield from ids(";click(30,40)")
            if not self.gates[1].wait(4):
                raise AssertionError("second statement was held until native tool closure")
            yield from ids(_CLOSE + "\n" + _JS + "key('F10')" + _CLOSE + EOS)

        self.pipe.replies = [
            ("stop", split_program),
            ("stop", "</think>" + _JS + "wait()" + _CLOSE + EOS),
        ]
        self.source.send(observe(10, words(0, "检查按钮")))
        first = await self.command()
        self.assertFalse(self.harness.turn.closed)
        self.assertEqual(first.basis.frame.seq, 10)
        self.assertEqual([tool["function"]["name"] for tool in self.harness.tools], ["js", "update_plan"])
        self.gates[0].set()
        second = await self.command()
        self.assertNotEqual(first.action_id, second.action_id)
        self.assertFalse(self.harness.turn.closed)
        self.assertEqual(len(self.harness.agent.calls), 1)  # Only the plan is sealed.
        self.gates[1].set()
        result = await self.finished()
        self.assertEqual(len(result.committed_calls), 3)
        self.assertEqual(json.loads(self.harness.agent.plan),
                         {"plan": [{"step": "检查按钮", "status": "in_progress"}]})
        receipts = self.harness.tool_results
        self.assertEqual(tuple(r["tool_call_id"] for r in receipts), result.committed_calls)
        self.assertEqual([r["content"] for r in receipts[:2]], ["Plan updated", ""])
        rejection = receipts[2]["content"]
        self.assertIn("unknown key", rejection)
        self.assertIn("rejected", rejection)
        self.assertEqual(set(self.desktop.pending), {first.action_id, second.action_id})
        for command in (first, second):
            self.desktop.record(Receipt(SCOPE, command.action_id, command.generation, "completed", 11))
        self.assertTrue(self.harness.commands.empty())
        self.source.send(observe(12, words(1, "next observation", uid="next")))
        resumed = await self.finished()
        self.assertEqual(resumed.history.frame_seq, 12)
        original, continued = (r[0] for r in self.pipe.requests)
        prefix = original.ids + self.pipe.outputs[0]
        self.assertEqual(continued.ids[:len(prefix)], prefix)
        self.assertEqual([image.seq for image in continued.images], [10, 12])
        self.assertEqual(continued.reusable_images, 1)
        suffix = Codec().decode(continued.ids[len(prefix):])
        self.assertEqual(suffix.count("<|im_start|>tool\n"), 3)
        self.assertLess(suffix.index("Plan updated"), suffix.index(rejection))
        self.assertLess(suffix.index(rejection), suffix.index("next observation"))
        self.assertIn("step 1 move(10,20) completed", suffix)
        self.assertIn("step 2 click(30,40) completed", suffix)
        self.assertIn("remaining js actions not sent", suffix)
        self.assertTrue(self.harness.commands.empty())

    async def test_append_during_thought_keeps_native_tail_and_binds_action_to_new_frame(self):
        started = Event()

        def thinking(stop, cancel):
            started.set()
            yield from until_stop("XY")(stop, cancel)

        self.pipe.replies = [
            ("cancel", thinking),
            ("stop", "</think>" + _JS + "click(10,20)" + _CLOSE + EOS),
        ]
        self.source.send(observe(21, words(0, "看这里")))
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        self.source.send(observe(22, words(1, "改用新目标", uid="correction")))
        command = await self.command()
        result = await self.finished()
        self.assertEqual((command.basis.request_id, command.basis.revision, command.basis.frame.seq),
                         (result.request_id, 1, 22))
        self.assertEqual(result.history.frame_seq, 22)
        self.assertEqual(len(result.committed_calls), 1)
        self.assertEqual([r.progress.status for r in result.revisions], ["applied", "applied"])
        initial, changed = (r[0] for r in self.pipe.requests)
        buffered = self.pipe.outputs[0]
        self.assertEqual(buffered[-2:], ids("XY"))
        prefix = initial.ids + buffered
        self.assertEqual(changed.ids[:len(prefix)], prefix)
        suffix = Codec().decode(changed.ids[len(prefix):])
        self.assertEqual(suffix.count("改用新目标"), 1)
        self.assertEqual([image.seq for image in changed.images], [21, 22])
        self.assertEqual(changed.reusable_images, 1)
        self.assertTrue(self.harness.commands.empty())

    async def test_unicode_typing_streams_once_and_omitted_native_eos_is_restored_once(self):
        def typing(stop, cancel):
            yield from ids("</think>" + _JS + 'type("你')
            if not self.gates[0].wait(4):
                raise AssertionError("typed prefix was delayed until tool closure")
            yield from ids('好")' + _CLOSE)

        self.pipe.replies = [("stop", typing), ("stop", "</think>" + _JS + "wait()" + _CLOSE + EOS)]
        self.source.send(observe(30, words(0, "输入你好")))
        first = await self.command()
        self.assertEqual((first.name, first.phase, first.offset), ("type", "begin", 0))
        self.assertEqual(json.loads(first.arguments_json)["text"], "你")
        self.assertFalse(self.harness.turn.closed)
        self.gates[0].set()
        result = await self.finished()
        self.assertEqual(len(result.committed_calls), 1)
        commands = [first]
        while not self.harness.commands.empty():
            commands.append(await self.command())
        self.assertEqual(commands[-1].phase, "commit")
        self.assertEqual({cmd.action_id for cmd in commands}, {first.action_id})
        typed = ""
        for command in commands:
            self.assertEqual(command.offset, len(typed))
            typed += json.loads(command.arguments_json).get("text", "")
        self.assertEqual(typed, "你好")
        self.source.send(observe(31))
        await self.finished()
        original, continued = (r[0] for r in self.pipe.requests)
        prefix = original.ids + self.pipe.outputs[0]
        self.assertEqual(continued.ids[:len(prefix)], prefix)
        self.assertTrue(Codec().decode(continued.ids[len(prefix):]).startswith(EOS + "\n<|im_start|>tool\n"))
        self.assertTrue(self.harness.commands.empty())


class BasaltLongSession(IsolatedAsyncioTestCase):
    async def test_bounded_history_rebuild_then_resume_with_the_basalt_template(self):
        pipe = NativePipe()
        self.enterContext(patch("inference.basalt_backend.engine.NativeDriver", return_value=pipe))
        self.enterContext(patch.dict(sys.modules, {"serve.tool_calls": SimpleNamespace(parse_tool_call=parse_call)}))
        backend = await self.enterAsyncContext(BasaltBackend("fake", "config"))
        engine = LocalEngine(backend)
        policy = LongContext(rolling_turns=8, keep=4, rolling_images=2, receipt_limit=6)
        memory = ContinuousHistory(SCOPE, engine, SessionOptions(thinking=1), background=engine, policy=policy)
        harness = LiveHarness(GRANT, engine.capabilities, Desktop(SCOPE), memory,
                              bridge_factory=simulated_cli, continuous_task=True)
        pipe.replies = [("stop", "</think>" + _JS + "wait()" + _CLOSE + EOS)] * 18
        harness.ingest(observe(1, words(1, "只看不发")))
        async with asyncio.timeout(20):
            async for event in harness.run():
                if isinstance(event, Finished):
                    if memory.step == 18:
                        harness.eof = True
                    elif memory.step == 5:
                        harness.ingest(observe(6, words(1, "改看下一页", uid="new")))
                    else:
                        harness.ingest(observe(memory.step + 1))
        self.assertFalse(harness.failures)
        self.assertTrue(harness.commands.empty())
        self.assertEqual(len(pipe.requests), 18)
        for step in (9, 13, 17):
            rebuilt, resumed = (request[0] for request in pipe.requests[step - 1:step + 1])
            self.assertEqual([im.seq for im in rebuilt.images], [step - 2, step - 1, step])
            text = Codec().decode(rebuilt.ids)
            self.assertEqual(text.count("只看不发"), 1)
            self.assertEqual(text.count("改看下一页"), 1)
            self.assertEqual(text.count("<|im_start|>tool\n"), 4)
            self.assertEqual(resumed.reusable_images, 3)
