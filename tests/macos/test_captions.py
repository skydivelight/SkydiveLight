"""Exercise the real macOS caption layout with deterministic font metrics."""
from importlib.util import find_spec, module_from_spec
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from client.app._display import Display
from shared.events import Basis, Overlay
from tests.server.fakes import GRANT, frame


class CaptionLayout(unittest.TestCase):
    def setUp(self):
        self.drawn = []
        self.native = Mock(NSView=object)

        def string(value):
            width = sum(8 if c.isascii() else 16 for c in value)
            return SimpleNamespace(
                sizeWithAttributes_=lambda attrs: SimpleNamespace(width=width, height=20),
                drawInRect_withAttributes_=lambda rect, attrs: self.drawn.append((value, rect)))

        self.native.NSString.stringWithString_.side_effect = string
        spec = find_spec("client.app.macos.overlay")
        module = module_from_spec(spec)
        with patch.dict(sys.modules, AppKit=self.native):
            spec.loader.exec_module(module)
        self.layout = module.Captions
        self.box = self.native.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_

    def paint(self, text, w=1000, h=760):
        self.drawn.clear()
        layout = self.layout(w, h)
        display = Display(GRANT)
        payload = dict(source="say", phase="commit", uid=1, snapshot=text)
        display.post(Overlay(GRANT.scope, "caption", "caption", json.dumps(payload),
                             Basis("request", 0, frame(10))))
        picture = layout.read(display)
        layout.draw(picture.captions, w, h)
        (x, y), (width, height) = self.box.call_args.args[0]
        self.assertLessEqual(height, .4 * h)
        self.assertEqual(y + height, h - 26)
        for row, ((left, top), (available, pitch)) in self.drawn:
            self.assertGreaterEqual(left, x)
            self.assertLessEqual(left + available, x + width)
            self.assertLessEqual(layout.size(row).width, available)
            self.assertLessEqual(top + pitch, y + height)
        return "\n".join(row for row, _ in self.drawn), height

    def test_grows_upward_and_keeps_more_than_144_characters_and_three_lines(self):
        _, short = self.paint("Hi")
        text = ("中英混排标题\n" + "一二三四五六七八九十" * 3 + "\n") * 5
        visible, tall = self.paint(text)
        self.assertGreater(tall, short)
        self.assertEqual(visible, text.rstrip())
        self.assertGreater(len(visible), 144)

    def test_when_full_show_the_latest_whole_words_and_an_ellipsis(self):
        text = " ".join(f"word{i}" for i in range(100))
        visible, _ = self.paint(text, 310, 380)
        self.assertTrue(visible.startswith("…word"))
        self.assertTrue(visible.endswith("word99"))
        self.assertTrue(text.endswith(visible[1:].replace("\n", " ")))

    def test_scroll_marker_survives_append_and_never_costs_a_word_or_extends_time(self):
        now = 0.
        display = Display(GRANT, clock=lambda: now)
        layout = self.layout(300, 100)  # One row of 30 ASCII characters plus the marker.
        for text in ("first\n" + "a" * 29, "first\n" + "a" * 30):
            payload = dict(source="say", phase="preview", uid=1, snapshot=text)
            display.post(Overlay(GRANT.scope, str(len(text)), "caption", json.dumps(payload),
                                 Basis("request", 0, frame(10))))
            self.assertEqual(layout.read(display).captions, ("…" + text.split("\n")[1],))
        now = 30 / 9
        self.assertFalse(layout.read(display).captions)

    def test_narrow_surface_preserves_tail_of_unbroken_text(self):
        visible, _ = self.paint("界" * 300 + "完成", 224, 216)
        self.assertTrue(visible.startswith("…"))
        self.assertTrue(visible.endswith("完成"))


@unittest.skipUnless(sys.platform == "darwin" and find_spec("AppKit"), "requires macOS AppKit")
class NativeCaptionMetrics(unittest.TestCase):
    def test_native_font_measurement_without_opening_a_window(self):
        from client.app.macos.overlay import Captions
        layout = Captions(760, 500)
        rows = layout.fit("Welcome 欢迎 " * 100)
        self.assertGreater(len(rows), 1)
        self.assertLessEqual(len(rows), layout.lines)
        for _, text in rows:
            self.assertLessEqual(layout.size(text).width, layout.width)
