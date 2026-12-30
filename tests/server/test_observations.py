"""Shared-clock scheduling and speech ownership, with no media service or device."""

from dataclasses import replace
import asyncio
import unittest

from inference.api import Sampling, SessionOptions
from server.harness.inbox import Inbox, render
from server.observation.live import Cadence, Schedule
from shared.events import ActionProgress, Receipt
from tests.server.fakes import GRANT, MockEngine, observe, view, words
from tests.server.test_live import Run, until


class Clock:
    def __init__(self):
        self.now = 1_000_000_000

    def __call__(self):
        return self.now


def same(seq):
    return replace(view(seq), image=replace(view(10).image, seq=seq))


class WindowTests(unittest.TestCase):
    def test_voice_standby_uses_fresh_video_and_wakes_on_final(self):
        clock = Clock()
        cadence = Cadence(.25, early=False, voice_standby=True, append_frames=False)
        box = Inbox(GRANT, Schedule(cadence, clock=clock), voice_start=True)
        for seq in range(1, 100):
            box.put(observe(seq))
            self.assertEqual(box.select(active=False), (None, None))
        box.put(observe(100, words(0, "unfinished", "draft")))
        self.assertEqual(box.select(active=False), (None, None))
        box.put(observe(None, words(1, "begin")))
        first, _ = box.select(active=False)
        self.assertEqual(first.view.source.seq, 100)
        self.assertEqual(first.speech[0].text, "begin")
        box.begin(first)
        box.put(observe(101))
        clock.now += 10_000_000_000
        self.assertEqual(box.select(active=True), (None, None))
        following, _ = box.select(active=False)
        self.assertEqual(following.view.source.seq, 101)
        box.begin(following)
        box.put(observe(None, words(0, "correction", uid="v")))
        self.assertEqual(box.select(active=True), (None, None))
        box.put(observe(102))
        correction, _ = box.select(active=True)
        self.assertEqual(correction.view.source.seq, 102)
        self.assertEqual(correction.speech[0].text, "correction")
        box.next_segment()
        box.put(observe(103))
        self.assertEqual(box.select(active=False), (None, None))
        box.put(observe(104, words(0, "next", uid="w")))
        self.assertEqual(box.select(active=False)[0].view.source.seq, 104)

    def test_standby_resumes_after_idle_turns_and_wakes_on_a_new_final(self):
        clock = Clock()
        cadence = Cadence(.25, early=False, voice_standby=True, append_frames=False, standby_after=2)
        box = Inbox(GRANT, Schedule(cadence, clock=clock), voice_start=True)
        box.put(observe(1, words(1, "begin")))
        first, _ = box.select(active=False)      # a pending final is urgent
        box.begin(first)
        box.settled(True)                        # the request turn routed an action
        for seq in (2, 3):
            clock.now += 10_000_000_000
            box.put(observe(seq))
            self.assertIsNotNone(box.select(active=False)[0])
            box.settled(False)                   # turns without an action count toward the limit
        clock.now += 10_000_000_000
        box.put(observe(4))
        self.assertEqual(box.select(active=False), (None, None))   # two in a row resume standby
        box.put(observe(5, words(2, "again", uid="w")))
        wake, _ = box.select(active=False)       # a new final wakes it
        self.assertEqual(wake.speech[0].text, "again")

    def test_standby_turn_limit_is_off_by_default(self):
        clock = Clock()
        box = Inbox(GRANT, Schedule(Cadence(.25, early=False, voice_standby=True,
                                           append_frames=False), clock=clock), voice_start=True)
        box.put(observe(1, words(1, "begin")))
        first, _ = box.select(active=False)
        box.begin(first)
        for seq in range(2, 6):
            clock.now += 10_000_000_000
            box.put(observe(seq))
            self.assertIsNotNone(box.select(active=False)[0])
            box.settled(False)
        self.assertTrue(box.heard_final)      # without a limit the first final stays active

    def test_standby_requires_voice_start_and_both_media(self):
        for grant, voice_start in ((GRANT, False), (replace(GRANT, audio=False), True)):
            schedule = Schedule(Cadence(2, voice_standby=True))
            box = Inbox(grant, schedule, voice_start=voice_start)
            box.put(observe(1))
            self.assertEqual(box.select(active=False)[0].view.source.seq, 1)
        for bad in (dict(voice_standby=1), dict(append_frames="no"),
                    dict(post_input_ms=True), dict(post_input_ms=-1), dict(post_input_ms=3001),
                    dict(early_input_ms=True), dict(early_input_ms=-1), dict(early_input_ms=3001)):
            with self.assertRaises(ValueError):
                Cadence(1, **bad)

    def test_confirmed_edit_requires_frame_and_preserves_earlier_speech(self):
        box = Inbox(GRANT, Schedule(Cadence(2), clock=Clock()))
        box.put(observe(None, words(0, "previous", uid="one")))
        box.put(replace(observe(None, words(0, "stop", uid="two"), feedback="confirmed"),
                        confirmed_edit=True))
        box.put(observe(None, words(0, "next", uid="three")))
        self.assertEqual(box.select(active=True), (None, None))
        box.put(observe(10))
        item, _ = box.select(active=True)
        self.assertEqual(item.view.source.seq, 10)
        self.assertEqual([t.text for t in item.speech], ["previous", "stop"])
        self.assertIn("confirmed", item.feedback)
        self.assertEqual(list(box.speech), ["three"])

    def test_fractional_period_changed_static_and_waiting_voice(self):
        clock = Clock()
        schedule = Schedule(Cadence(2.5), clock=clock)
        schedule.begin(view(10))
        clock.now += 125_000_000
        for v, voice, expected in ((view(11), False, 0.275), (same(11), False, 0.675),
                                   (same(11), True, 0.275)):
            self.assertEqual(schedule.window(v, active=True, speech_pending=voice),
                             (expected, 1_800_000_000))
        clock.now = 2_000_000_000
        self.assertEqual(schedule.window(view(12), active=True, speech_pending=False),
                         (0, 1_800_000_000))

    def test_byte_identical_sources_ignore_codec_noise_only_until_deadline(self):
        schedule = Schedule(Cadence(2), clock=Clock())
        schedule.begin(replace(view(10), source_change_seq=10))
        noisy = replace(view(11), source_change_seq=10)
        self.assertEqual(schedule.window(noisy, active=True, speech_pending=False), (1., 2000000000))
        self.assertEqual(schedule.window(noisy, active=True, speech_pending=True)[0], .5)
        for changed in (view(11), replace(same(11), source_change_seq=11)):
            self.assertEqual(schedule.window(changed, active=True, speech_pending=False)[0], .5)
        schedule.finished()
        self.assertEqual(schedule.window(noisy, active=False, speech_pending=False), (0, None))

    def test_early_independent_and_change_force_off(self):
        for early in (True, False):
            clock = Clock()
            schedule = Schedule(Cadence(1000.5, early=early), clock=clock)
            schedule.begin(view(10))
            schedule.finished()
            delay, deadline = schedule.window(same(11), active=False, speech_pending=False)
            self.assertEqual(delay, 0 if early else round(1e9 / 1000.5) / 1e9)
            self.assertIsNone(deadline)
        clock = Clock()
        s = Schedule(Cadence(4, change=False, force=False), clock=clock)
        s.begin(view(10))
        clock.now += 20_000_000
        s.sent()
        clock.now += 50_000_000
        s.applied(view(10), clock.now)
        self.assertEqual(s.window(same(11), active=True, speech_pending=False), (0.2, None))
        for bad in (dict(change=1), dict(early="yes"), dict(force=None)):
            with self.assertRaises(ValueError):
                Cadence(1, **bad)

    def test_pair_waits_for_frame_and_uses_only_latest_draft(self):
        clock = Clock()
        box = Inbox(GRANT, Schedule(Cadence(2.5), clock=clock))
        box.put(observe(None, words(0, "先", "draft")))
        self.assertEqual(box.select(active=False), (None, None))
        box.put(observe(10, words(1, "先选", "draft")))
        initial, _ = box.select(active=False)
        self.assertEqual([s.text for s in initial.speech], ["先选"])
        box.begin(initial)
        box.put(observe(None, words(2, "先选择", "draft")))
        self.assertEqual(box.select(active=True), (None, None))
        box.put(replace(observe(), view=same(11)))
        self.assertEqual(box.select(active=True), (None, 0.4))
        clock.now += 400_000_000
        item, _ = box.select(active=True)
        self.assertEqual(item.deadline_ns, 1_800_000_000)
        self.assertIn('"择"', render(item))
        self.assertNotIn("先选", render(item))
        box.sent(item)
        self.assertEqual(box.base.text, "先选")
        box.restore(item)
        box.put(observe(12, words(3, "先选择文件", "draft")))
        retry, _ = box.select(active=True)
        self.assertIn('"择文件"', render(retry))
        self.assertEqual(retry.view.source.seq, 12)

    def test_no_instruction_from_silence_or_video_gap(self):
        clock = Clock()
        box = Inbox(GRANT, Schedule(Cadence(1), clock=clock))
        box.begin(observe(10))
        box.put(observe(11))
        box.gap(11)
        clock.now += 3_000_000_000
        self.assertEqual(box.select(active=True), (None, None))
        box.put(observe(11))
        self.assertEqual(box.select(active=True), (None, None))
        box.put(observe(12))
        item, _ = box.select(active=True)
        self.assertEqual(render(item), "")
        self.assertFalse(item.speech)
        self.assertIsNone(box.base)
        box.put(observe(None, words(0, "待送", "draft")))
        self.assertEqual(box.select(active=True), (None, None))
        box.put(observe(13))
        restored, _ = box.select(active=True)
        self.assertIn("待送", render(restored))

    def test_finish_carries_finals_and_latest_preview_only(self):
        box = Inbox(GRANT, Schedule(Cadence(1)))
        box.begin(observe(10))
        for item in (words(0, "retired", "draft", "a"), words(0, "confirmed", uid="b"),
                     words(0, "live", "draft", "c"), words(1, "", uid="c")):
            box.put(observe(None, item))
        box.finish(early=True)
        box.put(observe(11))
        next_item, _ = box.select(active=False)
        self.assertEqual([t.text for t in next_item.speech], ["confirmed", "live"])
        self.assertNotIn("retired", render(next_item))
        self.assertIn("Provisional", render(next_item))
        self.assertNotIn("c", box.sealed)

    def test_all_phrases_require_fresh_image_even_after_resume(self):
        for text in ("停手！", " Pause, please? ", "緊急停止", "STOP TYPING", "普通指令"):
            for kind in ("draft", "final"):
                box = Inbox(GRANT, Schedule(Cadence(2)))
                box.put(observe(10))
                box.resumed(11)
                box.put(observe(11, words(1, text, kind)))
                self.assertEqual(box.select(active=True), (None, None))
                box.put(observe(12))
                item, _ = box.select(active=True)
                self.assertEqual((item.view.source.seq, item.speech[0].text), (12, text))


class StreamTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def captured(seq, ms, *speech):
        v = view(seq)
        return replace(observe(seq, *speech), view=replace(
            v, source=replace(v.source, captured_ns=ms * 1_000_000)))

    async def test_first_running_sets_capture_floor_not_last_action_or_completion(self):
        for model in ("qwen4", "deepseek"):
            run = self.live(model=model)
            turn = await run.start()
            turn.emit(0, "a")
            turn.emit(0, "b")
            a, b = await run.command(), await run.command()
            def running(action, ms):
                run.actions.progress(ActionProgress(GRANT.scope, action.action_id, 0, "running",
                                                    ms * 1_000_000))
            running(a, 100)
            running(b, 122)
            run.actions.record(Receipt(GRANT.scope, a.action_id, 0, "completed", 120_000_000))
            run.h.ingest(self.captured(11, 124))
            turn.end()
            await until(lambda: run.h.state is None and not run.h.wake.is_set())
            self.assertTrue(run.engine.started.queue.empty())
            run.h.ingest(self.captured(12, 125))
            async with asyncio.timeout(.5):
                self.assertEqual((await run.engine.started.get()).seq, 12)
            self.assertIn(b.action_id, run.actions.pending)
            await run.close()

    async def test_video_before_progress_selects_latest_without_waiting_again(self):
        run = self.live()
        turn = await run.start()
        turn.emit(0)
        a = await run.command()
        run.h.ingest(self.captured(11, 120))
        turn.end()
        await until(lambda: run.h.state is None and not run.h.wake.is_set())
        run.actions.progress(ActionProgress(GRANT.scope, a.action_id, 0, "queued", 1))
        run.actions.progress(ActionProgress(GRANT.scope, a.action_id, 1, "running", 2))
        run.h.ingest(self.captured(12, 140))
        await asyncio.sleep(0)
        self.assertTrue(run.engine.started.queue.empty())
        run.actions.progress(ActionProgress(GRANT.scope, a.action_id, 0, "running", 110_000_000))
        async with asyncio.timeout(.25):
            self.assertEqual((await run.engine.started.get()).seq, 12)

    async def test_wait_speech_and_refusal_do_not_require_an_effect(self):
        for mode in ("speech", "refused", "disabled"):
            run = Run(self)
            run.h.configure_observations(Schedule(Cadence(1, early_input_ms=0 if mode == "disabled" else 25)))
            turn = await run.start()
            turn.emit(0)
            a = await run.command()
            if mode == "refused":
                run.actions.record(Receipt(GRANT.scope, a.action_id, 0, "not_sent", 99_000_000))
            else:
                run.actions.progress(ActionProgress(GRANT.scope, a.action_id, 0, "running", 100_000_000))
            turn.end()
            await until(lambda: run.h.state is None)
            run.h.ingest(self.captured(11, 90, *([words(1, "steer")] if mode == "speech" else [])))
            async with asyncio.timeout(.4):
                self.assertEqual((await run.engine.started.get()).seq, 11)
            await run.close()

    async def test_standby_resumes_after_wait_only_turns_and_wakes_on_a_final(self):
        run = Run(self)
        run.h.configure_observations(Schedule(Cadence(2, voice_standby=True, standby_after=2)))
        first = await run.start(10, words(0, "begin"))
        self.assertEqual(first.seq, 10)
        first.emit(0, "wait", "wait_for_observation", args="{}")
        first.end()
        await until(lambda: run.h.state is None)
        run.h.ingest(observe(11))
        async with asyncio.timeout(.8):
            second = await run.engine.started.get()       # one turn without an action is not enough
        self.assertEqual(second.seq, 11)
        second.emit(0, "wait", "wait_for_observation", args="{}")
        second.end()
        await until(lambda: run.h.state is None)
        run.h.ingest(observe(12))
        await asyncio.sleep(.1)
        self.assertTrue(run.engine.started.queue.empty())  # two in a row resume standby
        run.h.ingest(observe(13, words(1, "again", uid="w")))
        async with asyncio.timeout(.8):
            third = await run.engine.started.get()        # a new final wakes it
        self.assertEqual(third.seq, 13)

    async def test_no_progress_falls_back_and_old_turn_cannot_block_next(self):
        run = Run(self)
        run.h.configure_observations(Schedule(Cadence(10, append_frames=False)))
        turn = await run.start()
        turn.emit(0)
        action = await run.command()
        turn.end()
        run.h.ingest(observe(11))
        async with asyncio.timeout(.8):
            next_turn = await run.engine.started.get()
        run.actions.progress(ActionProgress(GRANT.scope, action.action_id, 0, "running", 100_000_000))
        next_turn.emit(0, "wait", "wait_for_observation", args="{}")
        next_turn.end()
        run.h.ingest(observe(12))
        async with asyncio.timeout(.4):
            self.assertEqual((await run.engine.started.get()).seq, 12)

    async def test_caption_and_standalone_delay_do_not_trigger_paint_wait(self):
        from tests.integration.test_timed_actions import PROFILE, fragment
        run = Run(self, protocol=None, profile=PROFILE)
        run.h.configure_observations(Schedule(Cadence(1)))
        turn = await run.start()
        turn.emit(0, "a", "js", args=fragment("say('ok');delay(500)").arguments_json)
        self.assertEqual((await run.command()).kind, "caption")
        self.assertEqual((await run.command()).name, "timeline")
        turn.end()
        run.h.ingest(observe(11))
        async with asyncio.timeout(.4):
            self.assertEqual((await run.engine.started.get()).seq, 11)

    async def test_receipt_wakes_a_turn_when_the_post_action_frame_arrived_first(self):
        run = Run(self)
        run.h.configure_observations(Schedule(Cadence(2, post_input_ms=2600, append_frames=False)))
        first = await run.start()
        first.emit(0)
        action = await run.command()
        first.end()
        current = view(11)
        painted = replace(current, source=replace(current.source, captured_ns=90_000_000))
        run.source.send(replace(observe(), view=painted))
        await until(lambda: run.h.inbox.high == 11 and run.h.state is None and not run.h.wake.is_set())
        self.assertTrue(run.engine.started.queue.empty())
        run.actions.record(Receipt(GRANT.scope, action.action_id, 0, "completed", 60_000_000))
        async with asyncio.timeout(.5):
            self.assertEqual((await run.engine.started.get()).seq, 11)

    async def test_post_input_wait_prefers_new_capture_and_allows_speech(self):
        run = Run(self)
        run.h.configure_observations(Schedule(Cadence(1, post_input_ms=500, append_frames=False)))
        first = await run.start()
        first.emit(0)
        action = await run.command()
        run.actions.record(Receipt(GRANT.scope, action.action_id, 0, "completed", 12))
        run.source.send(observe(11))
        first.end()
        await until(lambda: run.h.inbox.high == 11 and run.h.state is None)
        self.assertTrue(run.engine.started.queue.empty())
        current = view(13)
        painted = replace(current, source=replace(current.source, captured_ns=30_000_000))
        run.source.send(replace(observe(), view=painted))
        second = await run.engine.started.get()
        self.assertEqual(second.seq, 13)
        second.emit(0)
        await run.command()
        second.end()
        run.source.send(observe(14, words(0, "new instruction")))
        async with asyncio.timeout(.3):
            third = await run.engine.started.get()
        self.assertEqual(third.seq, 14)

    async def test_pending_input_does_not_block_forever(self):
        run = Run(self)
        run.h.configure_observations(Schedule(Cadence(1, post_input_ms=10)))
        turn = await run.start()
        turn.emit(0)
        await run.command()
        turn.end()
        run.source.send(observe(11))
        self.assertEqual((await run.engine.started.get()).seq, 11)

    def live(self, *, model="qwen4", early=True):
        run = Run(self, model)
        run.clock = Clock()
        schedule = Schedule(Cadence(2.5, early=early), clock=run.clock)
        run.h.configure_observations(schedule)
        return run

    async def test_sampling_sparse_session_and_effective_turn(self):
        for model in ("qwen4", "deepseek"):
            engine = MockEngine(model)
            session = engine.session(SessionOptions(seed=7))
            self.assertIsInstance(session.sampling, Sampling)
            self.assertFalse(session.sampling.reset_on_frame)
            async with session.turn([], options=SessionOptions(temperature=0)) as req:
                req.end()
                result, = [e async for e in req.events()]
            self.assertEqual((result.options.seed, result.options.top_k), (7, 0))
            self.assertEqual(session.sampling.top_k, 20)

    async def test_dual_profile_deadline_is_anchored_to_applied_image_not_offer_or_text(self):
        for model in ("qwen4", "deepseek"):
            run = self.live(model=model)
            turn = await run.start()
            run.clock.now += 400_000_000
            run.source.send(replace(observe(), view=same(11)))
            await until(lambda: run.h.inbox.high == 11)
            self.assertTrue(turn.added.queue.empty())
            run.source.send(observe(None, words(1, "新草稿", "draft")))
            text, image, receipt = await turn.added.get()
            self.assertEqual((image.seq, receipt.revision), (11, 1))
            self.assertIn("新草稿", text)
            self.assertIn("[Screen seq=11 captured_ms=0]", text)
            self.assertNotIn("Stay on standby", text)
            self.assertEqual(turn.deadlines, [1_800_000_000])
            run.clock.now = 2_100_000_000
            turn.settle(applied_ns=2_000_000_000)
            await until(lambda: run.h.inbox.inflight is None)
            turn.emit(0)
            click = await run.command()
            self.assertEqual(click.basis.frame.seq, 10)
            run.source.send(observe(None, words(1, "停手", uid="urgent")))
            await until(lambda: "urgent" in run.h.inbox.speech)
            self.assertTrue(turn.added.queue.empty())
            run.clock.now = 2_400_000_000
            run.source.send(observe(12), observe(13))
            text, image, receipt = await turn.added.get()
            self.assertEqual((image.seq, turn.deadlines[-1]), (13, 2_800_000_000))
            self.assertEqual(receipt.frame_seq, 13)
            self.assertIn("停手", text)
            self.assertIn(click.action_id, run.actions.pending)
            self.assertEqual(run.h.generation, 0)
            await run.close()

    async def test_short_draft_is_replaced_before_next_frame(self):
        for model in ("qwen4", "deepseek"):
            run = self.live(model=model)
            turn = await run.start()
            run.source.send(observe(None, words(1, "停手", "draft")))
            await until(lambda: "u" in run.h.inbox.speech)
            self.assertTrue(turn.added.queue.empty())
            run.source.send(observe(None, words(2, "停手后继续看右边")))
            await until(lambda: run.h.inbox.speech["u"].revision == 2)
            self.assertTrue(turn.added.queue.empty())
            run.clock.now += 400_000_000
            run.source.send(observe(11))
            text, image, receipt = await turn.added.get()
            self.assertIn("停手后继续看右边", text)
            self.assertEqual((image.seq, receipt.frame_seq), (11, 11))
            self.assertEqual(run.h.generation, 0)
            turn.settle(applied_ns=run.clock.now)
            await run.close()

    async def test_stable_slot_reuses_digest_without_holding_speech(self):
        run = self.live()
        turn = await run.start()
        view = observe(11, words(1, "first"))
        run.h.ingest(view)
        await asyncio.sleep(0)
        run.clock.now += 210_000_000
        run.h.wake.set()
        await until(lambda: bool(view.view.image._digest))
        self.assertTrue(turn.added.queue.empty())
        run.clock.now += 190_000_000
        run.h.wake.set()
        text, image, receipt = await turn.added.get()
        self.assertIs(image, view.view.image)
        self.assertEqual(receipt.frame_seq, 11)
        self.assertIn("first", text)

    async def test_blocked_digest_does_not_reserve_frame_or_speech(self):
        from threading import Event
        from unittest.mock import patch
        from inference.api import RGB
        run = self.live()
        turn = await run.start()
        started, release = Event(), Event()
        original = RGB.cache_key

        def slow(image, salt):
            started.set()
            release.wait(4)
            return original(image, salt)

        with patch.object(RGB, "cache_key", slow):
            try:
                run.h.ingest(observe(11, words(1, "first")))
                await asyncio.sleep(0)
                run.clock.now += 210_000_000
                run.h.wake.set()
                await until(started.is_set)
                run.h.ingest(observe(12))
                run.h.ingest(observe(13))
                run.h.ingest(observe(10))
                run.clock.now += 190_000_000
                text, image, receipt = await asyncio.wait_for(turn.added.get(), 1)
                self.assertEqual((image.seq, receipt.frame_seq), (13, 13))
                self.assertIn("first", text)
            finally:
                release.set()

    async def test_slow_adoption_and_high_refresh_do_not_hash_obsolete_frames(self):
        from unittest.mock import patch
        from inference.api import RGB
        for lag in (31, 45, 60, 75):
            run = Run(self)
            clock = Clock()
            run.h.configure_observations(Schedule(Cadence(1), clock=clock))
            turn = await run.start()
            with patch.object(RGB, "cache_key", autospec=True) as digest:
                for seq in range(11, 71 + lag):
                    clock.now = 1_000_000_000 + (seq - 10) * 1_000_000_000 // 30
                    run.h.ingest(observe(seq))
                    await asyncio.sleep(0)
                    if seq == 40:
                        _, first, _ = await turn.added.get()
                        self.assertEqual(first.seq, 40)
                    if seq == 40 + lag:
                        self.assertTrue(turn.added.queue.empty())
                        turn.settle(applied_ns=clock.now)
                        await until(lambda: run.h.inbox.inflight is None)
                _, latest, update = await asyncio.wait_for(turn.added.get(), 1)
                self.assertEqual((latest.seq, update.frame_seq), (70 + lag, 70 + lag))
                digest.assert_not_called()
            await run.close()

    async def test_earlier_pair_cannot_be_overtaken_by_priority_final(self):
        run = self.live()
        turn = await run.start()
        run.source.send(observe(None, words(1, "准备", uid="a")),
                        observe(None, words(2, "STOP", uid="b")))
        await until(lambda: len(run.h.inbox.speech) == 2)
        self.assertTrue(turn.added.queue.empty())
        run.clock.now += 400_000_000
        run.source.send(observe(11))
        text, _, _ = await turn.added.get()
        self.assertIn("准备", text)
        self.assertNotIn("STOP", text)
        run.source.send(observe(None, words(1, "wait", uid="c")))
        await until(lambda: "c" in run.h.inbox.speech)
        turn.settle(applied_ns=run.clock.now)
        run.clock.now += 400_000_000
        run.source.send(observe(12))
        text, image, _ = await turn.added.get()
        self.assertIn("STOP", text)
        self.assertEqual(image.seq, 12)
        turn.settle(applied_ns=run.clock.now)
        run.clock.now += 400_000_000
        run.source.send(observe(13))
        text, image, _ = await turn.added.get()
        self.assertIn("wait", text)
        self.assertEqual(image.seq, 13)

    async def test_correction_withdrawal_final_and_sealed_utterance(self):
        run = self.live()
        turn = await run.start(10, words(1, "打开", "draft"))
        self.assertNotIn("Continue the current task", str(turn.messages))
        self.assertIn("Check for a new request or correction", str(turn.messages))
        for rev, kind, value, expected in (
                (2, "draft", "打开文档", '"文档"'),
                (3, "correction", "打开文档一", "打开文档一"),
                (4, "draft", "", "withdrawn"),
                (5, "draft", "打开文档二", "打开文档二"),
                (6, "final", "打开文档二保存", "End of speech] 打开文档二保存")):
            run.clock.now += 400_000_000
            run.source.send(observe(9 + rev, words(rev, value, kind)))
            text, _, _ = await turn.added.get()
            self.assertIn(expected, text)
            turn.settle(applied_ns=run.clock.now)
        run.clock.now += 400_000_000
        run.source.send(observe(16, words(7, "stale", "draft"), words(8, "again")))
        text, _, _ = await turn.added.get()
        self.assertEqual(text, "[Screen seq=16 captured_ms=0]")

    async def test_late_pair_uses_next_prompt_once_without_unconfirmed_prefix(self):
        run = self.live()
        first = await run.start()
        run.clock.now += 400_000_000
        run.source.send(observe(11, words(1, "late draft", "draft")))
        await first.added.get()
        first.end(disposition="unconfirmed")
        await until(lambda: len(run.h.results) == 1)
        second = await run.start(12, words(2, "late draft extended", "draft"))
        self.assertIn("late draft extended", second.messages[0])
        run.clock.now += 400_000_000
        run.source.send(observe(13, words(3, "late final")))
        await second.added.get()
        second.end(disposition="not_applied")
        third = await run.engine.started.get()
        self.assertEqual(third.seq, 13)
        self.assertEqual(third.messages[0].count("late final"), 1)
        third.end()
        await until(lambda: len(run.h.results) == 3)
        fourth = await run.start(14)
        self.assertNotIn("late final", fourth.messages[0])

    async def test_early_off_waits_for_period_and_fresh_pixels(self):
        run = self.live(early=False)
        first = await run.start()
        first.end()
        await until(lambda: len(run.h.results) == 1)
        run.source.send(observe(11))
        await until(lambda: run.h.inbox.high == 11)
        self.assertTrue(run.engine.started.queue.empty())
        run.source.send(observe(12))
        await until(lambda: run.h.inbox.high == 12)
        self.assertTrue(run.engine.started.queue.empty())
        run.clock.now += 400_000_000
        run.h.wake.set()
        second = await run.engine.started.get()
        self.assertEqual(second.seq, 12)

    async def test_default_early_after_wait_without_duplicate_frame_or_instruction(self):
        run = self.live()
        first = await run.start()
        first.emit(0, "wait", "wait_for_observation", args="{}")
        await until(lambda: bool(run.public))
        first.end()
        await until(lambda: len(run.h.results) == 1)
        run.source.send(observe(10))
        await until(lambda: run.source.queue.empty())
        self.assertTrue(run.engine.started.queue.empty())
        next_turn = await run.start(11)
        self.assertEqual(next_turn.seq, 11)
        self.assertEqual(next_turn.mode, "resume")
        self.assertEqual([image.seq for image in next_turn.images], [11])
        self.assertEqual(next_turn.messages, [
            "[No user speech yet. Respond only with wait_for_observation().]\n"
            "[Screen seq=11 captured_ms=0]"])
        self.assertNotIn(run.h.task, next_turn.messages[0])
        self.assertEqual(run.h.generation, 0)
