"""Exercise the local history policy without a desktop, model, CLI or microphone."""

import asyncio
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

from deployment.basalt_stack import parser, roles
from server.actions.desktop import Desktop
from server.harness.live import LiveHarness
from server.memory import Entry
from server.memory.continuous import ContinuousHistory
from server.memory.history import pack
from server.memory.window import LongContext
from server.tool import Tool
from tests.server.fakes import GRANT, SCOPE, MockEngine, Pipe, mock_bridge, observe, view, words
from tests.server.test_live import OPTIONS, until
from tests.standalone_tools import Structured


def policy(**changes):
    _, _, server, _ = roles(parser().parse_args(["--root", ".", "--config", "test.basalt.config"]))
    return replace(LongContext(**server["memory"]), **changes)


class RollingHistory(IsolatedAsyncioTestCase):
    def setup_memory(self, **changes):
        self.engine = MockEngine()
        self.memory = ContinuousHistory(SCOPE, self.engine, OPTIONS, background=self.engine,
                                        policy=policy(**changes))
        self.addAsyncCleanup(self.memory.discard)

    def finish(self, entries, *, reason="stop", pending=False, prompt=2000, interrupted=()):
        m = self.memory
        m.extend(entries)
        result = SimpleNamespace(request_id=str(m.step + 1), reason=reason, context_tokens=prompt + 1,
                                 generated_tokens=1, interrupted_calls=interrupted, revisions=())
        m.complete(result, [], feedback_pending=pending)

    def test_invalid_budgets(self):
        for bad in (dict(rolling_turns=8), dict(rolling_turns=True), dict(rolling_images=0),
                    dict(receipt_limit=-1), dict(receipt_limit=False), dict(trace_turns=1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                policy(**bad)

    async def test_multi_revision_turns_keep_matched_receipts_and_latest_plan(self):
        self.setup_memory(rolling_turns=6, keep=2, rolling_images=2)
        m = self.memory
        for i in range(1, 14):
            args = json.dumps({"step": i})
            planning = i in (1, 3, 4)
            call = Tool(1, f"call-{i}", "update_plan" if planning else "js", args)
            result = "Plan updated" if i in (1, 3) else "bad plan" if planning else ""
            voice = ("只浏览，不要购买",) if i == 1 else ("改为看第二页",) if i == 4 else ()
            self.finish([Entry("user", f"old draft {i}", view(i*2).image, confirmed=voice),
                         Entry("user", f"confirmed action {i}", view(i*2+1).image, captured_ns=i),
                         Entry("assistant", "public reply" if i == 1 else "", tool_calls=(call,)),
                         Entry("tool", result, tool_call_id=call.call_id)])
        # Two images per turn reach the six-image limit on turn three.
        # With two images retained, the next two turns reach it again.
        self.assertEqual([e.step for e in m.events], [3, 5, 7, 9, 11, 13])
        self.assertEqual([e.through for e in m.events], [1, 3, 5, 7, 9, 11])
        self.assertEqual([r.step for r in m.rounds], [12, 13])
        self.assertEqual((m.seq, m.last_end, m.step), (52, 52, 13))
        self.assertEqual(m.summary.pinned, ("只浏览，不要购买", "改为看第二页"))
        data = json.loads(m.summary.body)
        self.assertEqual(json.loads(data["last_accepted_plan"]), {"step": 3})
        self.assertEqual(data["last_public_reply"], "public reply")
        self.assertNotIn("old draft", m.entries[0].text)
        messages, images = pack(m.entries)
        self.assertEqual([im.seq for im in images], [26, 27])
        self.assertIn("confirmed action 13", str(messages))
        self.assertEqual([c["id"] for e in messages for c in e.get("tool_calls", ())],
                         ["call-12", "call-13"])
        self.assertEqual([e["tool_call_id"] for e in messages if e["role"] == "tool"],
                         ["call-12", "call-13"])

    async def test_pending_and_interrupted_wait_for_a_safe_boundary(self):
        self.setup_memory(rolling_turns=4, keep=2)
        for i in range(3):
            self.finish([Entry("user", "wait", view(i).image)])
        for fields in (dict(pending=True), dict(reason="length"), dict(interrupted=("unfinished",)),
                       dict(prompt=0)):
            self.finish([Entry("user", "pending")], **fields)
            self.assertEqual(self.memory.generation, 0)
            self.assertIsNone(self.memory.job)
        self.finish([Entry("user", "continue")])
        self.assertEqual(self.memory.generation, 1)
        self.assertEqual([im.seq for im in pack(self.memory.entries)[1]], [2])
        self.assertEqual(self.memory.entries[-1].text, "continue")

    async def test_earlier_token_trigger_and_no_duplicate_speech(self):
        self.setup_memory()
        for i in range(9):
            sentence = ("只读",) if i == 3 else ()
            self.finish([Entry("user", "".join(sentence), view(i).image, confirmed=sentence)],
                        prompt=24576 if i == 8 else 2000)
        self.assertEqual(self.memory.events[-1].phase, "roll")
        self.assertEqual(self.memory.events[-1].prompt, 24576)
        self.assertEqual(str(pack(self.memory.entries)[0]).count("只读"), 1)
        self.assertIsNone(self.memory.job)

    async def test_overflow_keeps_original_and_latest_instructions_off_the_model_slot(self):
        self.setup_memory(rolling_turns=4, keep=2, max_summary_bytes=80)
        for i, text in enumerate(("only read" * 20, "不要提交", "检查", "等等")):
            self.finish([Entry("user", text, view(i).image, confirmed=(text,))],
                        prompt=25_000 if i == 3 else 2000)
        self.assertIsNone(self.memory.job)
        self.assertEqual(self.memory.events[-1].phase, "roll")
        self.assertEqual(self.memory.summary.pinned, ("不要提交",))
        self.assertLessEqual(len(self.memory.summary.body.encode()), 80)
        self.assertIn("only read" * 20, self.memory.entries[0].text)
        self.assertIn("不要提交", self.memory.entries[0].text)
        self.assertEqual([r.step for r in self.memory.rounds], [3, 4])

    async def test_more_than_32_finals_then_repeated_tasks_never_schedule_a_summary(self):
        # The earlier 160-turn fixture only included three final utterances.
        # Mix many commands and revisions before a long sequence of actions.
        self.setup_memory()
        m = self.memory
        for i in range(1, 241):
            voice = (f"确认第{i}次，先别提交",) if i <= 84 else ()
            rows = [Entry("user", "".join(voice), view(2*i).image, confirmed=voice)]
            if i % 5 == 0:
                rows.append(Entry("user", "newer view", view(2*i+1).image))
            self.finish(rows, prompt=4_000 + 1100 * len(m.rounds))
            self.assertIsNone(m.job)
            self.assertLess(len(m.rounds), 24)
            self.assertLess(sum(e.image is not None for e in m.entries), 24)
        self.assertGreater(m.generation, 10)
        self.assertEqual(set(e.phase for e in m.events), {"roll"})
        self.assertEqual(len(m.summary.pinned), 84)
        self.assertIn("确认第38次，先别提交", m.entries[0].text)
        self.assertIn("确认第84次，先别提交", m.entries[0].text)

    async def test_byte_limit_counts_escaped_utf8_and_keeps_whole_recent_finals_and_plan(self):
        self.setup_memory(rolling_turns=4, keep=2, pin=2, max_summary_bytes=360)
        plan = Tool(0, "plan", "update_plan", '{"step":"check"}')
        for i in range(1, 21):
            voice = f'第{i}条，禁止提交<"测试">。' * 2
            rows = [Entry("user", voice, view(i).image, confirmed=(voice,))]
            if i == 1:
                rows.extend([Entry("assistant", "x" * 20_000, tool_calls=(plan,)),
                             Entry("tool", "Plan updated", tool_call_id=plan.call_id)])
            self.finish(rows, prompt=18_000)
            self.assertIsNone(self.memory.job)
            self.assertLessEqual(len(self.memory.summary.body.encode("utf8")), 360)
        summary = self.memory.summary
        data = json.loads(summary.body)
        self.assertEqual(data["last_accepted_plan"], plan.arguments)
        self.assertNotIn("last_public_reply", data)
        self.assertEqual(summary.pinned[-2:], tuple(f'第{i}条，禁止提交<"测试">。' * 2 for i in (17, 18)))
        self.assertIn("第1条", self.memory.entries[0].text)

    async def test_many_inflight_frames_fold_before_eight_turns(self):
        self.setup_memory()
        for i in (0, 12):
            self.finish([Entry("user", f"revision {j}", view(j).image) for j in range(i, i + 12)])
        self.assertEqual(self.memory.events[-1].phase, "fold")
        self.assertEqual(len(self.memory.rounds), 2)
        messages, images = pack(self.memory.entries)
        self.assertEqual(len(messages), 24)
        self.assertEqual([im.seq for im in images], [20, 21, 22, 23])
        self.assertIsNone(self.memory.job)

    async def test_160_turns_keep_voice_corrections_and_do_not_replay_actions(self):
        self.setup_memory(trace_turns=True)
        memory = self.memory
        harness = LiveHarness(GRANT, self.engine.capabilities, Desktop(SCOPE, protocol=Structured()),
                              memory, bridge_factory=mock_bridge, continuous_task=True)
        source, output = Pipe(), StringIO()
        phrases = {1: "打开浏览器，只看视频", 45: "现在改用资源管理器", 102: "不要删除文件"}

        async def consume():
            async for _ in harness.run(self.engine.session(OPTIONS), source()):
                pass

        async with asyncio.timeout(60), asyncio.TaskGroup() as group:
            with redirect_stdout(output):
                runner = group.create_task(consume())
                for step in range(1, 161):
                    speech = [words(1, phrases[step], uid=str(step))] if step in phrases else []
                    source.send(observe(step, *speech))
                    turn = await self.engine.started.get()
                    if step >= 25 and (step - 25) % 16 == 0:
                        self.assertEqual(turn.mode, "turn")
                        self.assertEqual([im.seq for im in turn.images], list(range(step - 4, step + 1)))
                        self.assertEqual(sum(m["role"] == "tool" for m in turn.messages), 8)
                        for n, phrase in phrases.items():
                            if n < step:
                                self.assertEqual(str(turn.messages).count(phrase), 1)
                    elif step > 1:
                        self.assertEqual(turn.mode, "resume")
                    self.assertTrue(harness.commands.empty())
                    turn.emit(0)
                    await harness.commands.get()
                    turn.end(context_tokens=5000)
                    await until(lambda: memory.step == step)
                    self.assertLessEqual(len(memory.rounds), 23)
                    self.assertLessEqual(len(memory.entries), 1 + 3 * 23)
                    self.assertIsNone(memory.job)
                source.send(None)
                await runner
        self.assertEqual([e.step for e in memory.events], list(range(24, 161, 16)))
        self.assertEqual(output.getvalue().count("rebuild_next=1"), 9)
        self.assertEqual(output.getvalue().count("renewed=1"), 2)
        self.assertNotIn("浏览器", output.getvalue())
        self.assertFalse(harness.failures)
