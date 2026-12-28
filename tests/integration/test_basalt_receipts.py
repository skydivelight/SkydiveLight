"""In-process CLI rollover with synthetic observations and no device or model."""

import asyncio
from contextlib import asynccontextmanager
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from server.actions.desktop import Desktop
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.memory.window import K, LongContext
from shared.events import Control
from tests.server.fakes import FakeBridge, GRANT, MockEngine, Pipe, SCOPE, observe
from tests.server.test_live import OPTIONS, until
from tests.standalone_tools import Structured


class ReceiptRolling(IsolatedAsyncioTestCase):
    @asynccontextmanager
    async def bridge(self, settings, task):
        bridge = FakeBridge()
        bridge.ticket = AsyncMock()
        bridge.plan = AsyncMock(return_value="Plan updated")
        bridge.finish = AsyncMock()
        bridge.closed = False
        self.bridges.append(bridge)
        try:
            if len(self.bridges) > 1:
                await self.gate.wait()
            yield bridge
        finally:
            bridge.closed = True

    def start(self, limit=0):
        self.bridges = []
        self.gate = asyncio.Event()
        self.gate.set()
        self.engine = MockEngine()
        self.source = Pipe()
        self.memory = ContinuousHistory(SCOPE, self.engine, OPTIONS, background=self.engine,
                                        policy=LongContext(keep=1, receipt_limit=limit))
        self.h = LiveHarness(GRANT, self.engine.capabilities, Desktop(SCOPE, protocol=Structured()),
                             self.memory, bridge_factory=self.bridge, continuous_task=True)
        self.session = self.engine.session(OPTIONS)

        async def consume():
            async for _ in self.h.run(self.session, self.source()):
                pass

        self.job = asyncio.create_task(consume())
        self.addAsyncCleanup(self.close)

    async def close(self):
        self.gate.set()
        if not self.job.done():
            await self.h.control(Control(SCOPE, self.h.generation + 1, "revoke"))
        await asyncio.wait_for(self.job, 2)
        self.assertTrue(all(b.closed for b in self.bridges))

    async def turn(self):
        self.source.send(observe(10 + self.memory.step))
        return await self.engine.started.get()

    async def click(self, turn, tokens=100):
        step = self.memory.step
        event = turn.emit(0)
        await asyncio.wait_for(self.h.commands.get(), 2)
        turn.end(context_tokens=tokens)
        await until(lambda: self.memory.step > step)
        return event.call_id

    async def test_roll_preserves_checked_plan_ids_and_model_resume_without_replay(self):
        self.start(2)
        first = await self.turn()
        previous = self.h.agent
        first.emit(0, name="update_plan", args='{"plan":[{"step":"check","status":"in_progress"}]}')
        first.end(context_tokens=100)
        await until(lambda: self.h.sessions.standby is not None)
        standby = await self.h.sessions.standby.ready
        standby.plan.assert_not_awaited()
        self.assertIsNotNone(previous.plan)
        call_id = await self.click(await self.turn(), 200)
        current = self.h.agent
        self.assertIs(current.bridge, standby)
        self.assertEqual(current.context_base, 200)
        self.assertEqual(current.plan, previous.plan)
        self.assertIn(call_id, current.used)
        standby.plan.assert_awaited_once()
        standby.ticket.assert_not_awaited()
        await until(lambda: previous.bridge.closed)
        self.assertEqual(previous.bridge.ticket.await_count, 2)
        self.assertEqual(previous.bridge.finish.await_args.args[1]["total_tokens"], 200)
        resumed = await self.turn()
        self.assertEqual(resumed.mode, "resume")
        self.assertIs(resumed.session, self.session)
        self.assertEqual([r["tool_call_id"] for r in self.session.received], [call_id])
        self.assertTrue(self.h.commands.empty())
        await self.click(resumed, 220)
        self.assertEqual(current.account["total_tokens"], 20)

    async def test_two_tickets_in_one_turn_count_separately_and_reset_on_handoff(self):
        self.start(2)
        turn = await self.turn()
        previous = self.h.agent
        turn.emit(0, cid="first")
        turn.emit(0, cid="second")
        turn.end()
        await until(lambda: self.memory.step == 1)
        self.assertEqual(previous.bridge.ticket.await_count, 2)
        self.assertIsNot(self.h.agent, previous)
        self.assertIsNone(self.h.sessions.standby)
        self.assertEqual(self.h.sessions.receipts_since_attempt, 0)

    async def test_default_basalt_limit_warms_at_60_and_retires_off_the_live_path(self):
        self.start(64)
        for _ in range(59):
            await self.click(await self.turn())
        self.assertIsNone(self.h.sessions.standby)
        previous = self.h.agent
        release = asyncio.Event()

        async def slow_finish(*_):
            await release.wait()

        previous.bridge.finish.side_effect = slow_finish
        try:
            await self.click(await self.turn())
            warm = await self.h.sessions.standby.ready
            for _ in range(3):
                await self.click(await self.turn())
            self.assertIs(self.h.agent, previous)
            await self.click(await self.turn())
            self.assertIs(self.h.agent.bridge, warm)
            self.assertEqual(previous.bridge.ticket.await_count, 64)
            await self.click(await self.turn())
            self.assertEqual(warm.ticket.await_count, 1)
            self.assertFalse(previous.bridge.closed)
        finally:
            release.set()
        await until(lambda: previous.bridge.closed)

    async def test_failed_standby_validation_keeps_live_cli_and_model(self):
        self.start(2)
        await self.click(await self.turn())
        current = self.h.agent
        standby = await self.h.sessions.standby.ready
        standby.plan_tool = {}
        cid = await self.click(await self.turn(), 210)
        await until(lambda: standby.closed)
        self.assertIs(self.h.agent, current)
        self.assertEqual(current.account["total_tokens"], 210)
        self.assertIn(cid, current.used)
        current.bridge.finish.assert_not_awaited()
        standby.ticket.assert_not_awaited()
        next_turn = await self.turn()
        self.assertEqual(next_turn.mode, "resume")
        await self.click(next_turn, 240)
        self.assertEqual(current.bridge.ticket.await_count, 3)

    async def test_missing_call_counts_and_slow_startup_defers_rotation(self):
        self.start(2)
        self.gate.clear()
        first = await self.turn()
        first.end()
        await until(lambda: self.memory.step == 1)
        current = self.h.agent
        self.assertTrue(current.bridge.ticket.await_args.args[2])
        await self.click(await self.turn())
        self.assertIs(self.h.agent, current)
        self.gate.set()
        standby = await self.h.sessions.standby.ready
        await self.click(await self.turn())
        self.assertIs(self.h.agent.bridge, standby)
        self.assertEqual(current.bridge.ticket.await_count, 3)
        standby.ticket.assert_not_awaited()

    async def test_pending_memory_candidate_has_priority_and_uses_the_same_standby(self):
        self.start(3)
        await self.click(await self.turn(), 390 * K)
        standby = await self.h.sessions.standby.ready
        await self.click(await self.turn(), 390 * K)
        summary = await self.engine.started.get()
        await self.click(await self.turn(), 390 * K)
        self.assertIs(self.h.agent.bridge, self.bridges[0])
        summary.content(0, "Last action submitted. Check its outcome before continuing.")
        summary.end()
        for _ in range(2):  # Import the snapshot and catch up the third turn.
            batch = await self.engine.started.get()
            batch.content(0, "OK")
            batch.end()
        await self.memory.job
        candidate = await self.turn()
        candidate.decoded.set()
        await until(lambda: self.h.session is candidate.session)
        self.assertIsNot(self.h.session, self.session)
        self.assertIs(self.h.agent.bridge, standby)
        self.assertEqual(self.h.agent.context_base, 0)
        self.assertEqual(len(self.bridges), 2)
        standby.ticket.assert_not_awaited()

    async def test_disabled_does_not_warm_a_receipt_cli(self):
        self.start()
        for _ in range(3):
            await self.click(await self.turn())
        self.assertIsNone(self.h.sessions.standby)
        self.assertEqual(len(self.bridges), 1)
