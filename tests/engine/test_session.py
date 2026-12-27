import asyncio
from unittest import IsolatedAsyncioTestCase

from inference.models import Model
from inference.api import SessionOptions
from inference.runtime.session import Session
from tests.engine.fixtures import Controlled, image, output


class TurnTests(IsolatedAsyncioTestCase):
    async def test_revision_bound_to_first_new_output_not_marker(self):
        for model in Model:
            source = Controlled(model)
            session = Session(source)
            async with session.turn([], images=[image(10)]) as turn:
                receipt = turn.append("new command", image=image(11))
                for k, v in (("frame_seq", 99), ("revision", 10), ("status", "applied")):
                    with self.assertRaises((AttributeError, TypeError)):
                        setattr(receipt, k, v)
                with self.assertRaises(BufferError):
                    turn.append("retain this outside the engine")
                source.send("send", output([1, 2], "stop", "skydivelight:continue:1"))
                self.assertEqual(await source.sent.get(), (1, ("new command", image(11))))
                old = await anext(turn)
                self.assertEqual((old.revision, old.frame_seq, old.finish), (0, 10, None))
                self.assertEqual(receipt.status, "committed")
                self.assertIsNone(receipt.applied_ns)
                source.send(output([], None), output([3]))
                new = await anext(turn)
                self.assertEqual((new.revision, new.frame_seq), (1, 11))
                self.assertEqual(receipt.status, "applied")
                self.assertLessEqual(receipt.offered_ns, receipt.sent_ns)
                self.assertLessEqual(receipt.sent_ns, receipt.boundary_ns)
                self.assertLessEqual(receipt.boundary_ns, receipt.applied_ns)
                with self.assertRaises(ValueError):
                    turn.append(image=image(10))
                speech = turn.append("correction")
                source.send("send", output([4], "stop", "skydivelight:continue:2"),
                            output([5], "stop"))
                rest = [event async for event in turn]
                self.assertEqual([(e.revision, e.frame_seq) for e in rest], [(1, 11), (2, 11)])
                self.assertEqual(speech.status, "applied")
                self.assertTrue(all(d.request_id == turn.id for d in [old, new, *rest]))
                with self.assertRaises(RuntimeError):
                    turn.append("too late")
            self.assertTrue(source.closed.is_set())

    async def test_no_new_tokens_after_committed_input(self):
        source = Controlled()
        async with Session(source).turn([]) as turn:
            update = turn.append("last words")
            source.send("send", output([1], "stop", "skydivelight:continue:1"),
                        output([], "length"))
            events = [e async for e in turn]
            self.assertEqual(events[-1].finish, "length")
            self.assertEqual(update.status, "committed_no_output")
            self.assertIsNotNone(update.boundary_ns)
            self.assertIsNone(update.applied_ns)

    async def test_natural_stop_wins_before_marker(self):
        source = Controlled()
        async with Session(source).turn([]) as turn:
            update = turn.append("late")
            source.send("send", output([8], "stop"))
            rows = [d async for d in turn]
            self.assertEqual([(d.revision, d.token_ids) for d in rows], [(0, (8,))])
            self.assertEqual(update.status, "not_applied")
            self.assertIsNone(update.boundary_ns)

    async def test_wrong_marker_error_and_disconnect(self):
        for part in (output([4], "stop", "skydivelight:continue:2"), "eof",
                     output([], "abort"), RuntimeError("disconnected")):
            source = Controlled()
            async with Session(source).turn([]) as turn:
                update = turn.append("not acknowledged")
                source.send("send", part)
                with self.assertRaises(RuntimeError):
                    await anext(turn)
                self.assertEqual(update.status, "unconfirmed")

    async def test_cancel_discards_buffer_and_distinguishes_inflight(self):
        source = Controlled()
        async with Session(source).turn([]) as turn:
            update = turn.append("sent")
            source.send(output([101]), output([102]), "send")
            await source.sent.get()
            self.assertEqual((await anext(turn)).token_ids, (101,))
            await turn.cancel()
            self.assertEqual([item async for item in turn], [])
            self.assertEqual(update.status, "unconfirmed")
            self.assertTrue(source.closed.is_set())

    async def test_cancel_wakes_waiter_even_if_repeated(self):
        source = Controlled()
        async with Session(source).turn([]) as turn:
            update = turn.append("not sent")
            reader = asyncio.create_task(anext(turn, None))
            await asyncio.sleep(0)
            await turn.cancel()
            await turn.cancel()
            self.assertIsNone(await asyncio.wait_for(reader, 1))
            self.assertEqual(update.status, "cancelled")

    async def test_overload_explicit_and_no_leak(self):
        source = Controlled()
        async with Session(source).turn([]) as turn:
            source.send(*[output([x]) for x in range(300)])
            await asyncio.wait_for(source.closed.wait(), 1)
            with self.assertRaises(BufferError):
                _ = [item async for item in turn]

    async def test_separate_grants_and_overlapping_requests(self):
        source = Controlled()
        a = Session(source)
        b = Session(source, rank=1)
        self.assertNotEqual(a.options.salt, b.options.salt)
        self.assertFalse(a.sampling.reset_on_frame)
        self.assertFalse(Session(Controlled(Model.DEEPSEEK)).sampling.reset_on_frame)
        async with a.turn([]) as turn:
            async with b.turn([]) as other:
                self.assertNotEqual(turn.id, other.id)
                with self.assertRaises(RuntimeError):
                    async with a.turn([]):
                        self.fail("same session admitted twice")
        async with a.turn([]) as next_turn:
            self.assertNotEqual(turn.id, next_turn.id)

    async def test_invalid_options_rejected(self):
        for opts in (dict(rank=2), dict(thinking=0), dict(thinking=True),
                     dict(max_tokens=128), dict(reset_on_frame=True)):
            with self.assertRaises(ValueError):
                Session(Controlled(), rank=opts.pop("rank", 0), options=SessionOptions(**opts))
