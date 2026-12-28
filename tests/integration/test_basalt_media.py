"""Basalt's dynamic image protocol with a synthetic encoder and no native process."""

from pathlib import Path
import sys
from threading import Event, local
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from inference.api import RGB
from inference.basalt_backend import native
from inference.models.base import Prompt


def frame(seq, color):
    return RGB(seq, 256, 256, bytes([color]) * (256 * 256 * 3))


def png(image):
    return image.pixels[:1]


class NamedMedia(TestCase):
    def setUp(self):
        self.driver = native.NativeDriver(Path.cwd() / "fake-release", Path("model.json"))
        self.driver._PNG_BUDGET = 0  # every accidental trip through PNG becomes visible
        self.stop, self.cancel = Event(), Event()
        self.seen = {}
        self.vision = Mock(in_engine=True, mode="dynamic", media_cache=False, seen=self.seen)
        self.vision._gather.side_effect = self.gather
        self.vision._combine.side_effect = lambda jobs, media: SimpleNamespace(jobs=jobs, media=media)
        self.vision.encode.side_effect = lambda data: (object(), [1] * len(data))
        self.srv = Mock(vision=self.vision, embeddings=local())
        self.srv.engine.generate.side_effect = self.generate
        self.srv.engine.batch, self.srv.engine.max_context = 1, 1024
        self.srv.engine.last = dict(prompt_tokens=10, generated=1, finish="length")
        self.srv.dialect.name = "qwen4"
        self.srv.tok.tokens = range(100)
        self.srv.tok.encode.return_value = [8]
        self.srv._expand_images.side_effect = lambda ids, counts: ids
        self.srv.drop_embeddings.side_effect = lambda: setattr(self.srv.embeddings, "path", None)
        self.build = Mock(return_value={"version": "0.11.0"})
        self.enterContext(patch.dict(sys.modules, {"serve.server": SimpleNamespace(engine_build_of=self.build)}))
        self.enterContext(patch.object(native, "_build_service", return_value=self.srv))
        self.png = self.enterContext(patch.object(native, "_png", side_effect=png))

    def gather(self, jobs, pins):
        items = []
        for kind, data, opts in jobs:
            self.assertEqual((kind, opts), ("image", None))
            key = "media-" + data.hex()
            pins.append(key)
            items.append(SimpleNamespace(key=key, rows=data[0] + 1, blob=data))
        return items

    def generate(self, *args, embeddings, **kwargs):
        # The engine acknowledges images at its first real token.
        for item in getattr(embeddings, "media", ()):
            self.seen[item.key] = SimpleNamespace(key=item.key, rows=item.rows, blob=None)
        yield 12

    def render(self, *images):
        p = Prompt((7, 8, 9) * len(images), images, reusable_images=len(images) - 1)
        return list(self.driver.generate(p, 1, {}, self.stop, self.cancel))

    def test_warm_history_only_encodes_new_pixels_and_preserves_order(self):
        a, b, c = frame(1, 1), frame(2, 2), frame(3, 3)
        with self.driver:
            self.assertEqual(self.render(a, b), [12])
            self.assertEqual(self.render(b, frame(7, 1), c, b, c), [12])
            self.assertEqual(self.render(c, b, a), [12])
            self.assertEqual(self.png.call_count, 3)
            self.assertEqual(self.vision._gather.call_count, 2)
            self.assertEqual(self.vision._gather.call_args.args[0], [("image", b"\x03", None)])
            self.assertEqual(self.srv._expand_images.call_args_list[1].args[1], [3, 2, 4, 3, 4])
            self.assertEqual([m.blob for m in self.vision._combine.call_args_list[1].args[1]],
                             [None, None, b"\x03", None, b"\x03"])
            self.vision.encode.assert_not_called()
        self.assertFalse(self.driver._media_keys)

    def test_changed_pixels_with_same_sequence_and_native_eviction(self):
        a, b = frame(8, 4), frame(9, 5)
        with self.driver:
            self.render(a, b)
            self.render(frame(8, 6), b)
            self.assertEqual(self.srv._expand_images.call_args.args[1], [7, 6])
            self.assertEqual(self.png.call_count, 3)
            self.seen.clear()
            self.render(a, b)
            self.assertEqual(self.png.call_count, 5)
            self.assertEqual(self.vision._unpin.call_args.args[0], ["media-04", "media-05"])

    def test_retry_materializes_all_sources_once_even_after_png_eviction(self):
        a, b = frame(1, 1), frame(2, 2)

        def retry(*args, embeddings, **kwargs):
            jobs = embeddings.jobs
            self.assertEqual(len(jobs), 3)
            self.assertEqual(self.png.call_count, 2)
            self.assertEqual([job[1] for job in jobs], [b"\x01", b"\x02", b"\x01"])
            self.assertEqual(jobs[1], ("image", b"\x02", None))
            self.assertEqual(list(jobs), jobs[:])
            self.assertEqual(self.png.call_count, 4)
            yield 12

        with self.driver:
            self.render(a)
            self.srv.engine.generate.side_effect = retry
            self.assertEqual(self.render(a, b, a), [12])
        self.assertIsNone(self.srv.embeddings.path)

    def test_names_are_bounded_and_local_eviction_is_a_safe_miss(self):
        self.driver._MEDIA_KEYS = 2
        a, b, c = frame(1, 1), frame(2, 2), frame(3, 3)
        with self.driver:
            self.render(a, b)
            self.render(a, c)
            self.assertEqual(len(self.driver._media_keys), 2)
            self.render(b)
            self.assertEqual(self.png.call_count, 4)

    def test_cancel_before_ack_never_creates_a_false_cache_hit(self):
        a = frame(1, 1)
        with self.driver:
            self.srv._expand_images.side_effect = lambda ids, counts: self.cancel.set() or ids
            self.assertEqual(self.render(a), [])
            self.srv.engine.generate.assert_not_called()
            self.assertIsNone(self.srv.embeddings.path)
            self.vision._unpin.assert_called_once_with(["media-01"])
            self.cancel.clear()
            self.srv._expand_images.side_effect = lambda ids, counts: ids
            self.assertEqual(self.render(a), [12])
            self.assertEqual(self.png.call_count, 2)

    def test_gather_and_combine_errors_release_pins_without_replaying(self):
        def fail(jobs, pins):
            pins.append("media-01")
            raise OSError("broken encode")

        with self.driver:
            self.vision._gather.side_effect = fail
            with self.assertRaisesRegex(OSError, "broken encode"):
                self.render(frame(1, 1))
            self.vision._gather.side_effect = self.gather
            self.vision._combine.side_effect = OSError("broken file")
            with self.assertRaisesRegex(OSError, "broken file"):
                self.render(frame(1, 1))
        self.assertEqual([c.args[0] for c in self.vision._unpin.call_args_list], [["media-01"]] * 2)
        self.assertEqual(self.srv.drop_embeddings.call_count, 2)
        self.vision.encode.assert_not_called()
        self.srv.engine.generate.assert_not_called()

    def test_unknown_release_incompatible_modes_and_missing_api_fall_back(self):
        for attr, value in (("media_cache", True), ("mode", "cpu"), ("in_engine", False),
                            ("_gather", None), ("_unpin", None), ("_combine", None), ("seen", None)):
            with self.subTest(attr=attr), patch.object(self.vision, attr, value), self.driver:
                self.assertEqual(self.render(frame(1, 1)), [12])
                self.vision.encode.assert_called_once()
                self.vision.encode.reset_mock()
        for version in (None, {"version": "0.12.0"}):
            self.build.return_value = version
            with self.subTest(version=version), self.driver:
                self.assertEqual(self.render(frame(1, 1)), [12])
                self.vision.encode.assert_called_once()
                self.vision.encode.reset_mock()
