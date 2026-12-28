"""Exercise the wire values, reducer and actual drawing calls behind synthetic OS boundaries."""

import ctypes
from dataclasses import replace
import json
from threading import Event, Thread
import unittest
from unittest.mock import Mock, call, patch
from uuid import uuid4

from client.app import SessionView
from client.app._captions import tail
from client.app.windows._canvas import CanvasLayer, TargetArea, paint
from client.app._display import COLORS, Picture
from client.app.windows._panel import Panel, _summary
from client.app.windows._windows import Windows
from client.platform.windows.capture.geometry import FullDesktop, Monitor, Window
from server.actions import ActionOptions
from server.actions.desktop import Desktop
from server.speech.receipts import VoicePolicy, SpeechReceipts
from shared.events import AnnotationState, Basis, Overlay, Scope, SpeechAck
from shared.wire import decode, encode
from tests.integration.test_windows_session import Rig
from tests.server.fakes import GRANT, SCOPE, frame, observe, words
from tests.server.test_actions import command, dispatch
from tests.server.test_live import Run, until
from tests.windows_controls.test_app import Variable, finished


BASIS = Basis("request", 0, frame(10))
OTHER = Scope(SCOPE.session_id, SCOPE.epoch + 1)


def event(kind="caption", basis=BASIS, **data):
    return Overlay(SCOPE, uuid4().hex, kind, json.dumps(data), basis)


def mark(uid, **overrides):
    args = dict(source="annotate", uid=uid, shape="arrow", points=[[10, 20], [30, 40]])
    return event("ink", **(args | overrides))


def say(snapshot, phase="preview", uid=1):
    return event(source="say", phase=phase, uid=uid, text="delta", snapshot=snapshot)


class OverlayContract(unittest.TestCase):
    def test_tool_and_renderer_share_limits_but_clear_is_not_a_stroke(self):
        from client.app._display import _mark
        from server.actions.protocol import _ANNOTATE
        from tests.standalone_tools import _SAY
        from shared.events.overlay import (ANNOTATION_LIMIT, CAPTION_LIMIT, COLORS as NAMES,
                                           LINE_POINTS, PINNED_LIMIT, TEMPORARY_LIMIT)
        self.assertEqual(_SAY.properties["text"]["maxLength"], CAPTION_LIMIT)
        self.assertEqual(_ANNOTATE.properties["text"]["maxLength"], ANNOTATION_LIMIT)
        self.assertEqual(_ANNOTATE.properties["points"]["maxItems"], LINE_POINTS)
        self.assertEqual(tuple(COLORS), NAMES)
        self.assertIn(f"up to {PINNED_LIMIT} marks", _ANNOTATE.schema(
            persistent_marks=True)["function"]["description"])
        self.assertIsNone(_mark(dict(shape="clear", points=[]), BASIS.frame, 0, True))
        self.assertIsNone(_mark(dict(shape=[], points=[]), BASIS.frame, 0, True))
        data = dict(uid=1, shape="line", points=[[x, 1] for x in range(LINE_POINTS)])
        self.assertIsNotNone(_mark(data, BASIS.frame, 0, True))
        data["points"].append([1, 1])
        self.assertIsNone(_mark(data, BASIS.frame, 0, True))
        with self.assertRaises(ValueError):
            AnnotationState(SCOPE, TEMPORARY_LIMIT + PINNED_LIMIT + 1, False)


class DisplayIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_older_connection_never_gets_an_unknown_report(self):
        rig = Rig()
        bind = rig.session._bind_annotations = Mock()
        await rig.start()
        try:
            rig.source.post(1)
            await rig.link.peer.video.get()
            bind.assert_not_called()
        finally:
            await rig.end()

    async def test_two_synthetic_models_to_wire_session_and_canvas(self):
        for model in ("qwen4", "deepseek"):
            with self.subTest(model=model):
                run = Run(self, model=model, protocol=None)
                now = 0.
                ui, rig = SessionView(GRANT, clock=lambda: now), Rig()
                rig.session.show = ui.show
                rig.link.annotation_reports = True
                rig.session._bind_annotations = ui.bind_annotations
                await rig.start()
                try:
                    rig.source.picture.send((frame(10), b"synthetic"))
                    ref = (await rig.link.peer.video.get()).frame
                    turn = await run.start()
                    async def deliver():
                        message = decode(encode(await run.command()))
                        self.assertEqual(message.basis.frame, ref)
                        rig.link.commands.send(message)

                    turn.content(0, "公开内容\n[TASK=DONE]")
                    await deliver()
                    turn.emit(0, "s", "js", "delta", 0, "第", None, "say")
                    await deliver()
                    await until(lambda: ui.display.read().captions == ("第",))
                    canvas = Mock()
                    canvas.bbox.return_value = (20, 120, 140, 160)
                    with patch("client.app.windows._canvas.current_rect", return_value=(0, 0, 512, 768)):
                        area = TargetArea(Monitor(1))
                    paint(canvas, area, ui.display.read())
                    turn.emit(0, "s", "js", "commit", 1, "一", command("say('第一')").arguments_json, "say")
                    await deliver()
                    turn.emit(0, "a", "js", args=command("box(1,2,3,4)").arguments_json)
                    await deliver()
                    await until(lambda: len(ui.display.read().marks) == 1)
                    ui.annotations(paint(canvas, area, ui.display.read()))
                    visible = decode(encode(await rig.link.peer.events.get()))
                    self.assertEqual(visible, AnnotationState(SCOPE, 1, False))
                    run.actions.annotations(visible)
                    for sequence in (11, 12):
                        run.source.send(observe(sequence))
                        prompt, _, _ = await turn.added.get()
                        self.assertIn("Annotations still visible", str(prompt))
                        turn.settle()
                    self.assertEqual([c.kwargs["text"] for c in canvas.create_text.call_args_list],
                                     ["第", "第一"])
                    turn.emit(0, "c", "js", args=command("annotate({shape:'clear',points:[]})").arguments_json)
                    await deliver()
                    await until(lambda: not ui.display.read().marks)
                    ui.annotations(paint(canvas, area, ui.display.read()))
                    removed = decode(encode(await rig.link.peer.events.get()))
                    self.assertEqual(removed, AnnotationState(SCOPE, 0, True))
                    run.actions.annotations(removed)
                    for sequence in (13, 14):
                        run.source.send(observe(sequence))
                        prompt, _, _ = await turn.added.get()
                        self.assertEqual("All annotations disappeared" in str(prompt), sequence == 13)
                        turn.settle()
                    self.assertFalse(rig.device.events)
                    turn.end()
                finally:
                    await rig.end()
                    await run.close()


class VisualState(unittest.TestCase):
    def test_manual_takeover_pause_and_new_generation_cancel_and_reject_late_pages(self):
        session = SessionView(GRANT, persistent_marks=True)
        def send(uid, stamp):
            basis = replace(BASIS, frame=replace(BASIS.frame, captured_ns=stamp))
            session.show(replace(mark(uid, persistent=True), basis=basis))
            session.show(replace(say(str(uid), uid=uid), basis=basis))

        send(1, 10)
        self.assertEqual(len(session.display.read().marks), 1)
        session.update(generation=1, paused=True, changed_ns=20)
        send(2, 21)
        self.assertEqual(session.display.read(), Picture())
        session.update(generation=2, paused=False, changed_ns=30)
        send(3, 30)
        self.assertEqual(session.display.read(), Picture())
        send(4, 31)
        self.assertEqual(session.display.read().captions, ("4",))
        session.update(generation=2, manual=True, changed_ns=40)
        session.update(generation=2, manual=False, changed_ns=39)  # stale handback
        session.update(generation=1, manual=False, changed_ns=45)
        send(5, 42)
        self.assertTrue(session.snapshot().manual)
        self.assertEqual(session.display.read(), Picture())
        session.update(generation=2, manual=False, changed_ns=50)
        send(6, 51)
        self.assertEqual(session.display.read().captions, ("6",))
        session.update(generation=2, manual=False, changed_ns=60)  # collapsed takeover
        self.assertEqual(session.display.read(), Picture())
        send(7, 61)
        session.update(generation=2, manual=False, changed_ns=60)
        self.assertEqual(session.display.read().captions, ("7",))
        session.update(generation=3, changed_ns=70)
        send(8, 69)
        self.assertEqual(session.display.read(), Picture())
        send(9, 71)
        self.assertEqual(len(session.display.read().marks), 1)
        session.update(end_reason="connection")
        send(10, 80)
        self.assertEqual(session.display.read(), Picture())

    def setUp(self):
        self.now = 0.
        self.view = SessionView(GRANT, persistent_marks=True, clock=lambda: self.now)
        self.read = self.view.display.read

    def test_ordinary_text_is_never_shown_even_from_older_servers(self):
        first = event(source="content", text="看")
        for item in (first, first, event(source="content", text="这里")):
            self.view.show(item)
        self.assertEqual(self.read(), Picture())
        self.view.show(say("A"))
        self.view.show(say("A!"))
        self.assertEqual(self.read().captions, ("A!",))
        self.view.show(say("", "interrupted"))
        self.view.show(say("late"))
        self.view.show(say("text", "commit", 2))
        self.view.show(say("late preview", uid=2))
        self.view.show(event(source="content", text="new", basis=replace(BASIS, revision=1)))
        self.assertEqual(self.read().captions, ("A!\ntext",))
        self.now = 3.
        self.assertEqual(self.read(), Picture())

    def test_filter_private_tags_and_task_markers_including_split_content(self):
        for fragment in ("hello <", "think>hidden", "secret", "</think>"):
            self.view.show(event(source="content", text=fragment))
        for uid, snapshot in enumerate(("<analysis>private", "<|hidden|>", "[TASK=DONE]",
                                        "<exec>bad", "a\0b", "a" * 2049), start=1):
            self.view.show(say(snapshot, uid=uid))
        self.assertEqual(self.read(), Picture())
        self.view.show(say("x" * 2048, uid=7))
        self.assertEqual(len(self.read().captions[0]), 2048)

    def test_display_authority_and_late_callbacks_cannot_cross_grants(self):
        for grant in (replace(GRANT, overlay=False), replace(GRANT, scope=OTHER)):
            view_only = SessionView(grant)
            view_only.show(mark(1))
            view_only.show(say("denied"))
            self.assertEqual(view_only.display.read(), Picture())
        self.view.show(replace(mark(1), scope=OTHER))
        self.view.show(replace(say("wrong frame"), basis=replace(BASIS, frame=frame(1, OTHER))))
        self.assertEqual(self.read(), Picture())
        self.view.show(mark(2))
        self.view.show(say("here"))
        self.view.stop()
        self.view.show(mark(3))
        self.view.show(say("late"))
        self.assertEqual(self.read(), Picture())

    def test_mark_lifetimes_clear_does_not_cancel_caption_or_revive_old_marks(self):
        for uid in range(1, 18):
            self.view.show(mark(uid, persistent=True, text=str(uid)))
        self.view.show(mark(18))
        self.assertEqual(len(self.read().marks), 17)
        self.now = 6.99
        self.assertEqual([m.text for m in self.read().marks[:16]], [str(i) for i in range(1, 17)])
        self.assertTrue(self.read().pin_full)
        self.now = 7.
        self.assertEqual(len(self.read().marks), 16)
        self.assertFalse(self.read().pin_full)
        self.now = 29.999
        self.assertEqual(len(self.read().marks), 16)
        self.view.show(say("keep"))
        self.now = 30.
        self.assertEqual(self.read(), Picture(("keep",)))
        self.view.show(event("clear", source="annotate", uid=19))
        self.view.show(mark(18))
        self.assertEqual(self.read(), Picture(("keep",)))
        self.view.show(mark(20, persistent=True))
        self.assertEqual(len(self.read().marks), 1)
        self.view.clear()
        self.assertEqual(self.read(), Picture())

    def test_individual_deadlines_and_replacement_even_at_same_count(self):
        changes = []
        self.view.bind_annotations(changes.append)
        def draw():
            self.view.annotations(tuple(m.uid for m in self.read().marks))
        self.view.show(mark(1, persistent=True))
        draw()
        self.now = 5
        self.view.show(mark(2, persistent=True))
        draw()
        self.now = 30
        self.view.show(mark(3))
        draw()
        self.now = 35
        draw()
        self.now = 37
        draw()
        draw()
        self.assertEqual([(c.visible, c.disappeared) for c in changes],
                         [(1, False), (2, False), (2, True), (1, True), (0, True)])
        self.assertEqual(decode(encode(AnnotationState(SCOPE, 80, True))).visible, 80)

    def test_pinned_and_timed_capacities_are_independent(self):
        for uid in range(1, 18):
            self.view.show(mark(uid, persistent=True, text=str(uid)))
        for uid in range(18, 83):
            self.view.show(mark(uid, text=str(uid)))
        picture = self.read()
        self.assertEqual(len(picture.marks), 80)
        pinned = [m.text for m in picture.marks if m.pinned]
        timed = [m.text for m in picture.marks if not m.pinned]
        self.assertEqual(pinned, list(map(str, range(1, 17))))
        self.assertEqual(timed, list(map(str, range(19, 83))))
        self.view.show(event("clear", source="annotate", uid=83))
        self.assertEqual(self.read(), Picture())

    def test_burst_rolls_without_replay_or_extension_on_duplicate_commit(self):
        for uid in range(1, 101):
            self.view.show(say(str(uid), uid=uid))
        self.assertEqual(self.read().captions, ("98\n99\n100",))
        self.now = 2.79
        self.view.show(say("100", "commit", 100))
        self.assertEqual(self.read().captions, ("98\n99\n100",))
        self.now += .02
        self.assertEqual(self.read(), Picture())
        self.now += 30.
        self.assertEqual(self.read(), Picture())

    def test_pixel_layout_scrolls_before_timeout_and_resumes_without_old_prefix(self):
        def fit(text):
            return tail(text, len, 3)

        self.view.show(say("ABCDEFGHI"))
        self.assertEqual(self.read(fit).captions, ("ABC\nDEF\nGHI",))
        self.now = .05
        self.view.show(say("ABCDEFGHIJKL"))
        self.assertEqual(self.read(fit).captions, ("DEF\nGHI\nJKL",))
        self.now = .1
        self.view.show(say("ABCDEFGHIJKLMNOPQ"))
        self.assertEqual(self.read(fit).captions, ("JKL\nMNO\nPQ",))
        self.now = 3.
        self.assertEqual(self.read(fit), Picture())
        self.view.show(say("ABCDEFGHIJKLMNOPQ"))
        self.assertEqual(self.read(fit), Picture())
        self.view.show(say("ABCDEFGHIJKLMNOPQRST", "commit"))
        self.assertEqual(self.read(fit).captions, ("RST",))
        self.now = 6.
        self.assertEqual(self.read(fit), Picture())

    def test_observation_cut_keeps_visible_text_and_rejects_late_commit(self):
        self.view.show(say("abc" * 50))
        self.view.show(say("two", uid=2))
        self.view.show(say("end", uid=3))
        self.assertEqual(self.read(lambda text: tail(text, len, 3)).captions, ("abc\ntwo\nend",))
        for uid in (2, 1):
            self.view.show(say("", "interrupted", uid))
            self.view.show(say("late", "commit", uid))
        self.assertEqual(self.read().captions, ("abc\ntwo\nend",))
        self.now = 10.
        self.assertEqual(self.read(), Picture())

    def test_cancel_retracts_only_its_call_and_rejects_late_commit(self):
        self.view.show(say("keep", uid=1))
        self.view.show(say("remove", uid=2))
        self.assertEqual(self.read().captions, ("keep\nremove",))
        self.view.show(say("", "cancel", 2))
        self.view.show(say("late", "commit", 2))
        self.assertEqual(self.read().captions, ("keep",))

    def test_expiry_starts_at_the_last_visible_update_and_is_capped(self):
        self.view.show(say("one"))
        self.read()
        self.now = 2.79
        self.view.show(say("x" * 600, uid=2))
        self.read()
        self.now = 2.81
        self.assertEqual(self.read().captions, ("x" * 600,))
        self.now = 5.
        self.view.show(say("x" * 601, uid=2))
        self.read()
        self.now = 24.99
        self.view.show(say("", "interrupted", 2))
        self.assertTrue(self.read().captions)
        self.now = 25.
        self.assertFalse(self.read().captions)

    def test_short_text_still_gets_its_minimum_after_append(self):
        self.view.show(say("a"))
        self.read()
        self.now = 2.
        self.view.show(say("ab"))
        self.read()
        self.now = 4.79
        self.assertEqual(self.read().captions, ("ab",))
        self.now = 4.8
        self.assertFalse(self.read().captions)

    def test_scrolled_lines_stay_retired_when_another_call_expires(self):
        self.view.show(say("old\n" + "W" * 90))
        self.read(lines=2)
        self.view.show(say("new", uid=2))
        self.assertEqual(self.read(lines=2).captions, ("W" * 90 + "\nnew",))
        self.now = 3.
        self.assertEqual(self.read(resized=True).captions, ("W" * 90,))
        self.now = 10.
        self.assertFalse(self.read().captions)

    def test_cut_preserves_only_published_text_even_during_font_measurement(self):
        self.view.show(say("unseen", uid=1))
        self.view.show(say("", "interrupted", 1))
        self.assertFalse(self.read().captions)
        self.view.show(say("seen", uid=2))
        self.read()
        self.view.show(say("seen and pending", uid=2))

        def fit(text):
            self.view.show(say("", "interrupted", 2))
            return ((0, text),)

        self.assertEqual(self.read(fit).captions, ("seen",))
        self.assertEqual(self.read(resized=True).captions, ("seen",))

    def test_latest_sentence_and_last_word_stay_visible_on_small_surface(self):
        self.view.show(say("word par"))
        fit = lambda text: tail(text, len, 8, 1)
        self.assertEqual(self.read(fit, lines=1).captions, ("word par",))
        self.view.show(say("word parcel", "commit"))
        self.assertEqual(self.read(fit, lines=1).captions, ("parcel",))
        self.view.show(say("next", uid=2))
        self.assertEqual(self.read(fit, lines=1).captions, ("next",))

    def test_long_stream_shows_every_increment_once_and_bulk_commit_keeps_tail(self):
        text = "".join(chr(0x4E00 + i) for i in range(2048))
        fit = lambda text: tail(text, len, 40)
        seen = set()
        for n in range(16, len(text)+1, 16):
            self.view.show(say(text[:n], "commit" if n == len(text) else "preview"))
            visible, = self.read(fit).captions
            self.assertLessEqual(len(visible.splitlines()), 3)
            self.assertTrue(visible.endswith(text[n-1]))
            seen.update(visible.replace("\n", ""))
        self.assertEqual(seen, set(text))
        self.view.show(say(text, "commit", 2))
        self.assertEqual(self.read(fit).captions[0].replace("\n", ""), text[-120:])
        self.now = 13.33  # 120 visible characters, excluding layout line breaks
        self.assertTrue(self.read(fit).captions)
        self.now = 13.34
        self.assertEqual(self.read(fit), Picture())

    def test_punctuation_stays_with_its_neighbour_without_exceeding_width(self):
        self.assertEqual(tail("已完成，继续", len, 3), ((0, "已完"), (2, "成，继"), (5, "续")))
        self.assertEqual(tail("打开「设置」", len, 3), ((0, "打开"), (2, "「设"), (4, "置」")))
        self.assertEqual(tail("Next step.", len, 9), ((0, "Next"), (5, "step.")))
        self.assertEqual(tail("啊！", len, 1), ((0, "啊"), (1, "！")))

    def test_unicode_tabs_paragraphs_and_width_in_pixels(self):
        measured = lambda text: sum(1 if c.isascii() else 2 for c in text)
        self.assertEqual(tail("字母字\n\tA", measured, 5), ((0, "字母"), (2, "字"), (4, "    A")))
        self.assertEqual(tail("word other", measured, 8, 1), ((5, "other"),))
        self.assertEqual(tail("字母", measured, 1, 1), ((1, "母"),))
        self.view.show(say("字" * 80))
        self.assertEqual(self.read().captions, ("字" * 80,))
        self.now = 8.88
        self.assertTrue(self.read().captions)
        self.now = 8.89
        self.assertFalse(self.read().captions)
        self.view.show(say("字" * 45, uid=2))
        self.read()
        self.now = 13.88
        self.assertTrue(self.read().captions)
        self.now = 13.89
        self.assertFalse(self.read().captions)

    def test_slow_font_measurement_does_not_block_cancel_or_publish_cancelled_page(self):
        entered, release = Event(), Event()
        results = []
        def fit(text):
            entered.set()
            release.wait(2)
            return ((0, text),)
        self.view.show(say("cancel me"))
        worker = Thread(target=lambda: results.append(self.read(fit)))
        worker.start()
        try:
            self.assertTrue(entered.wait(1))
            self.view.show(say("", "cancel"))
            self.assertTrue(worker.is_alive())
        finally:
            release.set()
            worker.join(2)
        self.assertEqual(results, [Picture()])

    def test_peer_cannot_enable_pinning_or_supply_out_of_bounds_points(self):
        ui = SessionView(GRANT)
        for uid, args in enumerate([
            dict(persistent=True), dict(duration_ms=999999), dict(points=[[1, 1], [512, 10]]),
            dict(points=[[True, 2], [3, 4]]), dict(shape="line", points=[[1, 2]] * 65),
            dict(color="other"), dict(shape="unknown"), dict(shape="label", points=[[0, 0]]),
            dict(shape="label", points=[[1, 1]], text="x" * 97),
        ], start=1):
            ui.show(mark(uid, **args))
        ui.show(replace(mark(20), payload_json="{"))
        self.assertEqual(ui.display.read(), Picture())
        ui.show(mark(21, shape="label", points=[[1, 1]], text="字" * 96))
        self.assertEqual(len(ui.display.read().marks[0].text), 96)

    def test_genuine_planner_payloads_use_source_coordinates_once(self):
        desk = Desktop(SCOPE, options=ActionOptions(persistent_marks=True))
        for i, shape in enumerate(("arrow", "box", "circle", "line", "label")):
            args = dict(shape=shape, color=tuple(COLORS)[i % 4], points=[[10, 20], [30, 40]])
            if shape == "label":
                args.update(points=[[5, 6]], text="在此", persistent=True)
            f = replace(command(f"annotate({json.dumps(args)})"), call_id=str(i))
            overlay, = dispatch(desk, f)
            self.view.show(overlay)
        picture = self.read()
        self.assertEqual(len(picture.marks), 5)
        self.assertEqual({m.color for m in picture.marks}, set(COLORS.values()))
        canvas = Mock()
        canvas.bbox.return_value = (0, 0, 60, 24)
        with patch("client.app.windows._canvas.current_rect", return_value=(-512, 0, 0, 768)):
            area = TargetArea(Monitor(1))
        paint(canvas, area, picture)
        self.assertEqual(canvas.create_line.call_args_list[0].args, (20, 60, 60, 120))
        self.assertEqual(canvas.create_line.call_args_list[0].kwargs["arrow"], "last")
        self.assertEqual(canvas.create_line.call_args_list[-1].kwargs["arrow"], "none")
        self.assertEqual(canvas.create_oval.call_count, 2)
        self.assertEqual(canvas.create_rectangle.call_count, 3)
        self.assertEqual(canvas.create_text.call_args.kwargs["text"], "在此")
        clear = replace(command('annotate({"shape":"clear","points":[]})'), call_id="clear")
        self.view.show(dispatch(desk, clear)[0])
        self.assertEqual(self.read(), Picture())


class WindowsLayer(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ctypes, "WinDLL", create=True, side_effect=AssertionError))
        self.tk, self.windows, self.root = Mock(), Mock(), Mock()
        self.tk.BooleanVar = Variable
        self.canvas = self.tk.Canvas.return_value
        self.canvas.bbox.return_value = (1, 5, 60, 37)
        self.layer = self.tk.Toplevel.return_value
        self.layer.winfo_screenwidth.return_value = 1000
        self.layer.winfo_reqwidth.return_value = 500
        self.ui = SessionView(GRANT)
        self.ui.show(mark(1))
        self.ui.show(say("hello"))

    def test_measured_stream_refreshes_caption_without_repainting_marks(self):
        with patch("client.app.windows._canvas.current_rect", return_value=(0, 0, 512, 768)):
            layer = CanvasLayer(self.tk, self.root, self.windows, Monitor(1))
            layer._font = Mock()
            layer._font.measure.side_effect = lambda s: len(s) * 100
            layer._font.metrics.return_value = 22
            picture = self.ui.display.read(layer.fit)
            self.assertEqual(picture.captions, ("hell\no",))
            layer.render(picture)
            self.assertEqual(self.canvas.create_line.call_count, 2)
            self.ui.show(say("helloworld"))
            picture = self.ui.display.read(layer.fit)
            self.assertEqual(picture.captions, ("hell\nowor\nld",))
            layer.render(picture)
            self.canvas.delete.assert_called_with("caption")
            self.assertEqual(self.canvas.create_line.call_count, 2)
            calls = layer._font.measure.call_count
            layer.render(self.ui.display.read(layer.fit))
            self.assertEqual(layer._font.measure.call_count, calls)
            layer.render(replace(picture, pin_full=True))
            self.assertIn("16/16", self.canvas.create_text.call_args.kwargs["text"])

    def test_window_motion_focus_and_identity(self):
        owner = self.enterContext(patch("client.app.windows._canvas.window_owner", return_value=(9, 77)))
        rect = self.enterContext(patch("client.app.windows._canvas.current_rect", return_value=(0, 0, 512, 768)))
        layer = CanvasLayer(self.tk, self.root, self.windows, Window(42))
        self.windows.exclude.assert_called_once_with(self.layer, passive=True)
        self.windows.active_window.return_value = True
        picture = self.ui.display.read()
        layer.render(picture)
        self.assertEqual(self.canvas.create_text.call_args.kwargs["text"], "hello")
        self.assertEqual(self.canvas.create_line.call_count, 2)
        rect.return_value = (-100, -80, 412, 688)
        layer.render(picture)
        self.windows.place.assert_called_with(self.layer, rect.return_value)
        self.windows.active_window.return_value = False
        layer.render(picture)
        self.assertEqual(layer.picture, Picture())
        self.windows.active_window.return_value = True
        layer.render(picture)
        self.assertEqual(self.canvas.create_line.call_count, 4)
        owner.return_value = (99, 77)
        with self.assertRaises(OSError):
            layer.render(picture)

    def test_negative_monitor_origin_holes_and_layout_changes(self):
        monitors = self.enterContext(patch("client.app.windows._canvas.monitors", return_value=(
            (Monitor(1), (0, 0, 256, 256)), (Monitor(2), (-256, 256, 0, 768)))))
        layer = CanvasLayer(self.tk, self.root, self.windows, FullDesktop())
        self.windows.place.assert_called_once_with(self.layer, (-256, 0, 256, 768))
        self.assertEqual(layer.render(self.ui.display.read()), ())
        self.canvas.create_line.assert_not_called()  # [10,20] lies in a hole
        self.ui.show(mark(2, points=[[256, 10], [270, 40]]))
        layer.render(self.ui.display.read())
        self.assertEqual(self.canvas.create_line.call_args.args, (256, 10, 270, 40))
        monitors.return_value = monitors.return_value[:1]
        with self.assertRaises(OSError):
            layer.render(self.ui.display.read())

    def test_native_placement_requires_matching_physical_bounds(self):
        win = object.__new__(Windows)
        win._root = Mock(return_value=13)
        win._move = Mock(return_value=True)
        def measured(hwnd, out):
            rect = out._obj
            rect.left, rect.top, rect.right, rect.bottom = (-20, -40, 492, 728)
            return True
        win._rect = measured
        win.place(self.layer, (-20, -40, 492, 728))
        win._move.assert_called_with(13, None, -20, -40, 512, 768, 0x14)
        with self.assertRaises(OSError):
            win.place(self.layer, (-20, -40, 493, 728))

    def test_cross_display_marks_are_clipped_and_same_screen_is_selectable(self):
        layout = ((Monitor(1), (0, -100, 256, 156)), (Monitor(2), (-256, 156, 0, 668)))
        self.enterContext(patch("client.app.windows._canvas.monitors", return_value=layout))
        self.ui.show(mark(2, points=[[260, 5], [220, 260]]))  # line crosses a hole
        self.ui.show(mark(3, points=[[80, 400], [110, 450]]))
        for cross in (True, False):
            layer = CanvasLayer(self.tk, self.root, self.windows, FullDesktop(), cross_screen=cross)
            self.windows.clip.assert_called_with(self.layer, ((256, 0, 512, 256), (0, 256, 256, 768)))
            self.canvas.create_line.reset_mock()
            self.assertEqual(layer.render(self.ui.display.read()), (2, 3) if cross else (3,))
            coords = [c.args for c in self.canvas.create_line.call_args_list]
            self.assertEqual((260, 5, 220, 260) in coords, cross)
            self.assertIn((80, 400, 110, 450), coords)
            self.assertNotIn((10, 20, 30, 40), coords)

    def test_foreground_display_reflows_latest_lines_without_replay(self):
        layout = ((Monitor(7), (0, 0, 384, 768)), (Monitor(8), (-128, 0, 0, 768)))
        self.enterContext(patch("client.app.windows._canvas.monitors", return_value=layout))
        layer = CanvasLayer(self.tk, self.root, self.windows, FullDesktop())
        layer._font = Mock()
        layer._font.metrics.return_value = 20
        layer._font.measure.side_effect = lambda s: len(s) * 48
        now = 0.
        ui = SessionView(GRANT, clock=lambda: now)
        text = "一二三四五六七八九十" * 3
        ui.show(say(text))
        self.windows.foreground_monitor.return_value = 7
        layer.render(layer.read(ui.display))
        self.assertEqual(self.canvas.create_text.call_args.args[0], 320)
        self.assertEqual(layer.picture.captions[0].replace("\n", ""), text[-18:])
        self.windows.foreground_monitor.return_value = 8
        layer.render(layer.read(ui.display))
        self.assertEqual(self.canvas.create_text.call_args.args[0], 64)
        self.assertEqual(layer.picture.captions[0].replace("\n", ""), text[-3:])
        self.windows.foreground_monitor.return_value = 999
        now = 1.
        layer.render(layer.read(ui.display))
        self.assertEqual(layer.picture.captions[0].replace("\n", ""), text[-3:])
        self.assertEqual(self.canvas.create_text.call_args.args[0], 64)
        self.windows.foreground_monitor.return_value = 7
        layer.render(layer.read(ui.display))
        self.assertEqual(self.canvas.create_text.call_args.args[0], 320)

    def test_region_ownership_transfers_only_on_success(self):
        for ok in (True, False):
            windows = object.__new__(Windows)
            windows._region = Mock(side_effect=(10, 11, 12))
            windows._combine = Mock(return_value=3)
            windows._root = Mock(return_value=90)
            windows._clip = Mock(return_value=ok)
            windows._delete = Mock()
            rects = ((0, 0, 300, 200), (300, 60, 600, 200))
            if ok:
                windows.clip(self.layer, rects)
            else:
                with self.assertRaises(OSError):
                    windows.clip(self.layer, rects)
            windows._clip.assert_called_once_with(90, 10, True)
            self.assertEqual(windows._combine.call_args_list,
                             [call(10, 10, 11, 2), call(10, 10, 12, 2)])
            self.assertEqual(windows._delete.call_args_list,
                             [call(11), call(12)] + ([] if ok else [call(10)]))

    def test_failed_capture_exclusion_destroys_empty_canvas(self):
        self.windows.exclude.side_effect = OSError("affinity")
        with patch("client.app.windows._canvas.current_rect", return_value=(0, 0, 512, 768)):
            with self.assertRaises(OSError):
                CanvasLayer(self.tk, self.root, self.windows, Monitor(1))
        self.layer.destroy.assert_called_once()
        self.canvas.create_text.assert_not_called()

    def test_user_opt_in_and_optional_paint_failure_preserve_local_stop(self):
        layer = self.enterContext(patch("client.app.windows._panel.CanvasLayer"))
        ready, stopped = Event(), Event()
        events = []
        def local(kind):
            events.append(kind)
            stopped.set()
        async def start(grant, ui):
            ui.bind(local)
            ui.update(video="live")
            ready.set()
            stopped.wait(3)
        panel = Panel(self.root, self.tk, Mock(), self.windows, start, "source", "peer", None, "zh",
                      allow_overlay=True, overlay_target=Monitor(1))
        for opt_in in (False, True):
            ready.clear()
            stopped.clear()
            panel.target = Monitor(1) if opt_in else None
            panel.authorize()
            self.assertTrue(ready.wait(2))
            self.assertEqual(panel.view.grant.overlay, opt_in)
            if opt_in:
                layer.return_value.render.side_effect = OSError("invalid geometry")
                panel.render()
                self.assertTrue(panel.display_failed)
                layer.return_value.close.assert_called_once()
                self.assertNotIn("invalid geometry", str(panel.last))
            else:
                layer.assert_not_called()
            panel.stop()
            self.assertFalse(finished(panel.view).error)
            panel.render()
            self.assertEqual(panel._available_features()["overlay"], opt_in)
        self.assertEqual(events, ["revoke", "revoke"])


class SpeechDisplay(unittest.TestCase):
    def test_two_utterances_new_revision_late_duplicate_scope_and_reconnect(self):
        now = 10.
        ui = SessionView(GRANT, clock=lambda: now)
        first = SpeechAck(SCOPE, "first", 1, "r1", 1, None, True)
        now += 1.25
        ui.speech_ack(first)
        second = replace(first, utterance_id="second", request_id="r2", frame_seq=77, early=False)
        now += .75
        ui.speech_ack(second)
        ui.speech_ack(replace(first, speech_revision=3))
        ui.speech_ack(first)
        ui.speech_ack(replace(second, scope=OTHER, speech_revision=4))
        state = ui.snapshot()
        self.assertEqual([(r.number, r.event.speech_revision) for r in state.speech_ack], [(1, 3), (2, 1)])
        for zh, label in ((True, "提前回执"), (False, "Early receipt")):
            _, stats = _summary(zh, GRANT, state, 2)
            self.assertIn(label, stats)
            self.assertIn("00:02.000", stats)
            self.assertIn("#2 v1", stats)
            self.assertNotIn("second", stats)
        ui.stop()
        ui.speech_ack(replace(first, speech_revision=8))
        self.assertEqual(ui.snapshot().speech_ack, state.speech_ack)
        fresh = SessionView(replace(GRANT, scope=OTHER))
        fresh.speech_ack(second)
        self.assertFalse(fresh.snapshot().speech_ack)

    def test_receipt_policy_does_not_invent_unobserved_speech_or_retraction(self):
        for paired_early in (True, False):
            reports = SpeechReceipts(SCOPE, VoicePolicy(True, paired_early))
            obs = observe(12, words(1, "a"), words(2, "", "retract", "b"))
            reports.applied("r", 0, 12, obs, early=True)
            reports.applied("r", 0, 12, obs, early=False)
            ui = SessionView(GRANT)
            ui.speech_ack(reports.pending.get_nowait())
            self.assertTrue(reports.pending.empty())
            receipt, = ui.snapshot().speech_ack
            self.assertIs(receipt.event.early, paired_early)
            self.assertEqual(receipt.event.frame_seq, 12)
