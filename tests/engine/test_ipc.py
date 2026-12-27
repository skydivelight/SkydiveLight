"""Exercise the actual transport in two processes without model weights or desktop access."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from inference.api import (
    Content, Engine, Finished, Generation, HistoryUnavailable, InferenceSession,
    RGB, SessionOptions, ToolFragment,
)
from inference.ipc import Grid, Target, connect
from inference.models import Model


def frame(seq):
    return RGB(seq, 256, 256, bytes([7]) * (256 * 256 * 3))


class ResidentTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "engine"
        self.unix = os.name == "posix"
        self.target = Target(path, "fixture", Model.QWEN.value, "test1", 0,
                             ("stream_say", "history_resume"))
        self.dial = None
        await self.start()

    async def start(self, model=Model.QWEN):
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-Bu", "-m", "tests.engine.resident_fixture",
            str(self.target.path) if self.unix else "loopback", model.name,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )
        self.addAsyncCleanup(self.stop, self.proc)
        pid, self.port = json.loads(await asyncio.wait_for(self.proc.stdout.readline(), 8))
        self.assertNotEqual(pid, os.getpid())
        if not self.unix:
            self.dial = lambda _: asyncio.open_connection("127.0.0.1", self.port)

    async def stop(self, process):
        process.stdin.close()
        try:
            self.assertEqual(await asyncio.wait_for(process.wait(), 6), 0)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise

    async def engine(self, **kwargs):
        ctx = connect(replace(self.target, **kwargs), _dial=self.dial)
        return await self.enterAsyncContext(ctx)

    async def test_negotiation_and_reuse(self):
        for wrong in (dict(lease="wrong"), dict(model=Model.DEEPSEEK.value),
                      dict(version="test2"), dict(digest="changed"), dict(rank=2),
                      dict(ranks=1), dict(runtime_digest="wrong"),
                      dict(required=("kv_transfer",)), dict(required=("stream_type",))):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                await self.engine(**wrong)
        first = await self.engine()
        self.assertIsInstance(first, Engine)
        await first.close()
        again = await self.engine()
        self.assertEqual(first.identity, again.identity)
        with self.assertRaises(ValueError):
            again.session(SessionOptions(reset_on_frame=True))

    async def test_append_events_and_ordered_continuation(self):
        session = (await self.engine()).session(SessionOptions(seed=887))
        self.assertIsInstance(session, InferenceSession)
        async with asyncio.timeout(5), session.turn(
            [{"test": 1}], images=[frame(1)], tools=[{"function": {"name": "say"}}],
            options=SessionOptions(top_k=17),
        ) as turn:
            self.assertIsInstance(turn, Generation)
            with self.assertRaises(ValueError):
                turn.append(image=frame(1))
            receipt = turn.append("更正", image=frame(2), deadline_ns=888)
            with self.assertRaises(BufferError):
                turn.append("busy")
            progress = await receipt.wait()
            self.assertEqual(progress.status, "applied")
            self.assertLessEqual(receipt.offered_ns, receipt.sent_ns)
            self.assertLessEqual(receipt.sent_ns, receipt.boundary_ns)
            self.assertLessEqual(receipt.boundary_ns, receipt.applied_ns)
            events = [e async for e in turn.events()]
            a, b, delta, commit, summary = events
            self.assertIsInstance(a, Content)
            self.assertEqual((b.revision, b.frame_seq), (0, 1))
            self.assertIsInstance(delta, ToolFragment)
            self.assertEqual((delta.text, delta.revision, delta.frame_seq), ("你好", 1, 2))
            self.assertEqual(commit.phase, "commit")
            self.assertIsInstance(summary, Finished)
            self.assertEqual(summary.options.seed, 887)
            self.assertEqual(summary.options.top_k, 17)
            self.assertEqual(summary.speculation.rejected, 1)
            self.assertEqual(summary.revisions[1].progress, progress)
            self.assertEqual(summary.revisions[1].offered_ns, receipt.offered_ns)
            self.assertEqual(summary.committed_calls, (delta.call_id,))
            with self.assertRaises(RuntimeError):
                await anext(turn)
        ref = summary.history
        with self.assertRaises(ValueError) as failed:
            async with session.resume(ref, "now"):
                self.fail("accepted missing result")
        self.assertNotIsInstance(failed.exception, HistoryUnavailable)
        result = {"role": "tool", "tool_call_id": delta.call_id, "content": ""}
        async with session.resume(ref, "now", image=frame(3), tool_results=[result]) as turn:
            rows = [e async for e in turn.events()]
            self.assertEqual(rows[-1].committed_calls, ())
            self.assertEqual(rows[-1].history.frame_seq, 3)
        with self.assertRaises(HistoryUnavailable):
            async with session.resume(ref, "again"):
                self.fail("reused stale history")

    async def test_shared_transfer_and_space_exhaustion_keep_frame_identity(self):
        from unittest.mock import patch
        from contextlib import nullcontext

        engine = await self.engine(grid=Grid(256, 256, 1))
        for shared in (True, False):
            session = engine.session()
            fail = patch("inference.ipc.client.Frames.create", side_effect=OSError("full"))
            with nullcontext() if shared else fail:
                async with session.turn([{"test": 1}], images=[frame(2)]) as turn:
                    receipt = turn.append(image=frame(3))
                    events = [event async for event in turn.events()]
                    self.assertEqual((await receipt.wait()).status, "applied")
                    self.assertEqual(events[-1].history.frame_seq, 3)
            self.assertEqual(session.frame_counts, (2, 0) if shared else (0, 2))
            await session.close()

    async def test_concurrent_resources_and_prefill(self):
        front = await self.engine()
        background = await self.engine(rank=1)
        self.assertEqual(front.identity.instance, background.identity.instance)
        self.assertNotEqual(front.identity.rank, background.identity.rank)
        a, b = front.session(), background.session()
        async with asyncio.timeout(5), a.turn([{"test": 1}]) as turn:
            self.assertEqual((await anext(turn)).token_ids, (10,))
            with self.assertRaises(RuntimeError):
                await a.prefill([{"test": 0}])
            initial = await b.prefill([{"test": 0}], images=[frame(1)])
            warm = await b.catch_up(initial.history, [{"test": 0}], images=[frame(2)])
            self.assertEqual(warm.prompt_tokens, 2)
            self.assertEqual(warm.history.frame_seq, 2)
            with self.assertRaises(HistoryUnavailable):
                async with front.session().prepared(warm.history):
                    self.fail("shared a private history")
            async with b.prepared(warm.history) as other:
                self.assertEqual([e.token_ids async for e in other], [(11,), (9,)])
                self.assertEqual(other.result.reason, "stop")
            await turn.cancel()
            self.assertEqual(turn.result.reason, "cancelled")

    async def test_empty_eos_late_update_and_cancellation(self):
        session = (await self.engine()).session()
        async with asyncio.timeout(5):
            async with session.turn([{"test": 2}]) as turn:
                receipt = turn.append("correction")
                self.assertEqual((await receipt.wait()).status, "committed_no_output")
                self.assertEqual([x.revision async for x in turn], [0, 0, 0])
                self.assertEqual(turn.result.revisions[1].progress, await receipt.wait())
            async with session.turn([{"test": 0}]) as turn:
                update = turn.append("too late")
                self.assertEqual((await update.wait()).status, "not_applied")
                self.assertEqual([e.token_ids async for e in turn], [(10,), (9,)])
                self.assertEqual(turn.result.revisions[-1].progress, await update.wait())
            async with session.turn([{"test": 3}]) as turn:
                receipt = turn.append("input")
                while receipt.status == "queued":
                    await asyncio.sleep(0.001)
                self.assertEqual(receipt.status, "sent")
                await turn.cancel()
                self.assertEqual((await receipt.wait()).status, "unconfirmed")
                self.assertEqual([e async for e in turn], [])
            async with session.turn([{"test": 4}]) as turn:
                await anext(turn)
                await asyncio.sleep(0.02)
                await turn.cancel()
                self.assertEqual([e async for e in turn], [])
                self.assertIsNone(turn.result.history)

    async def test_error_is_terminal_and_connection_loss_never_replays(self):
        engine = await self.engine()
        session = engine.session()
        async with asyncio.timeout(6):
            async with session.turn([{"test": 5}]) as turn:
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    _ = [event async for event in turn.events()]
                self.assertEqual(turn.result.reason, "error")
            async with session.turn([{"test": 3}]) as turn:
                await anext(turn)
                pending = turn.append("uncertain")
                await self.stop(self.proc)
                with self.assertRaises(ConnectionError):
                    await anext(turn)
                self.assertEqual((await pending.wait()).status, "unconfirmed")
                self.assertIsNone(turn.result.history)
            await self.start()
            with self.assertRaisesRegex(ValueError, "identity"):
                async with engine.session().turn([{"test": 0}]):
                    self.fail("unexpected reattachment to replacement process")

    async def test_single_rank_explicit_shared_instance(self):
        await self.stop(self.proc)
        await self.start(Model.DEEPSEEK)
        with self.assertRaises(ValueError):
            await self.engine(model=Model.DEEPSEEK.value, rank=1)
        a, b = [await self.engine(model=Model.DEEPSEEK.value, rank=0) for _ in range(2)]
        self.assertEqual(a.identity, b.identity)
        self.assertFalse(a.session().sampling.reset_on_frame)
        with self.assertRaisesRegex(ValueError, "reset"):
            a.session(SessionOptions(reset_on_frame=True))
        probe = await a.session().prefill([{"test": 0}])
        with self.assertRaises(HistoryUnavailable):
            async with b.session().prepared(probe.history):
                self.fail("incorrect shared prefix")

    async def test_cancel_undelivered_early_call_before_reading_finish(self):
        session = (await self.engine()).session()
        async with asyncio.timeout(5), session.turn(
                [{"test": 6}], tools=[{"function": {"name": "say"}}]) as turn:
            stream = turn.events()
            self.assertIsInstance(await anext(stream), Content)
            while not turn.closed:
                await asyncio.sleep(0.001)
            await turn.cancel()
            self.assertEqual([event async for event in stream], [])
            self.assertEqual(turn.result.committed_calls, ())
            self.assertEqual(turn.result.reason, "cancelled")
            self.assertIsNone(turn.result.history)

    async def test_close_wakes_waiting_reader_and_releases_session(self):
        engine = await self.engine()
        session = engine.session()
        async with asyncio.timeout(5), session.turn([{"test": 1}]) as turn:
            await anext(turn)
            waiter = asyncio.create_task(anext(turn))
            await asyncio.sleep(0)
            await session.close()
            with self.assertRaises(ConnectionError):
                await waiter
            self.assertEqual(turn.result.reason, "error")
        with self.assertRaises(ConnectionError):
            await session.prefill([{"test": 0}])
        self.assertEqual((await engine.session().prefill([{"test": 0}])).prompt_tokens, 1)
