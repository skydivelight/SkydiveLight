"""Exercise the native adapter without importing a Basalt release or opening a device."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
import sys
from threading import Event, local
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from inference.api import RGB
from inference.basalt_backend import native
from inference.models.base import Prompt


class BasaltDriver(TestCase):
    def setUp(self):
        self.root = Path.cwd() / "fake-basalt"
        self.driver = native.NativeDriver(self.root, self.root / "model.json")
        self.stop, self.cancel = Event(), Event()
        self.srv = srv = Mock(embeddings=local())
        srv.tok.tokens = range(100)
        srv.tok.encode.return_value = [8]
        srv.dialect.name = "qwen4"
        srv.engine.batch, srv.engine.max_context = 1, 32
        srv.engine.last = dict(prompt_tokens=2, generated=1, finish="length", reused=0)
        srv.engine.generate.return_value = self._stream(None, 10)
        srv.vision.encode.return_value = (object(), [3])
        srv._expand_images.return_value = [7, 8, 8, 8, 9]
        self.dropped = []

        def drop():
            self.dropped.append(getattr(srv.embeddings, "path", None))
            srv.embeddings.path = None

        srv.drop_embeddings.side_effect = drop
        self.build = self.enterContext(patch.object(native, "_build_service", return_value=srv))

    @staticmethod
    def _stream(*tokens):
        yield from tokens

    def run_prompt(self, prompt=Prompt((1, 2), ()), cap=1):
        return list(self.driver.generate(prompt, cap, {"temperature": 0}, self.stop, self.cancel))

    def test_prefill_is_a_one_token_native_request_without_images(self):
        cwd, paths = Path.cwd(), sys.path.copy()
        with self.driver as driver:
            self.assertEqual(driver.max_context, 32)
            self.assertEqual(Path.cwd(), cwd)
            self.assertIn(str(self.root / "tools"), sys.path)
            self.assertEqual(self.run_prompt(), [10])
            self.srv.engine.generate.assert_called_once_with(
                [1, 2], 1, {"temperature": 0}, self.cancel, embeddings=None, stop_soon=self.stop)
            self.srv.engine.last["generated"] = 99
            self.assertEqual(driver.last["generated"], 1)
            self.srv.vision.encode.assert_not_called()
        self.assertEqual(sys.path, paths)
        self.srv.engine.close.assert_called_once()
        self.srv.vision.close.assert_called_once()

    def test_soft_stop_drains_accepted_tokens_and_keeps_eos(self):
        def generate(*args, **kwargs):
            yield 11
            self.assertTrue(kwargs["stop_soon"].is_set())
            self.assertFalse(self.cancel.is_set())
            yield None
            yield 12
            yield 99
            self.srv.engine.last.update(finish="cancel", generated=3)

        self.srv.engine.generate.side_effect = generate
        with self.driver as driver:
            stream = driver.generate(Prompt((1, 2), ()), 8, {}, self.stop, self.cancel)
            self.assertEqual(next(stream), 11)
            self.stop.set()
            with self.assertRaisesRegex(RuntimeError, "busy"):
                self.run_prompt()
            self.assertEqual(list(stream), [12, 99])
            self.assertEqual(driver.last["finish"], "cancel")

    @skipUnless(find_spec("PIL"), "optional benchmark dependency")
    def test_retry_gets_the_original_media_object_and_all_source_frames(self):
        first = RGB(1, 256, 256, bytes(256 * 256 * 3))
        next_frame = RGB(2, 256, 256, bytes([200]) * (256 * 256 * 3))
        first_prompt = Prompt((7, 8, 9), (first,))
        update = Prompt((7, 8, 9, 10, 7, 8, 9), (first, next_frame), reusable_images=1)
        with self.driver, patch.object(native, "_png", wraps=native._png) as png:
            self.run_prompt(first_prompt)
            media = object()
            self.srv.vision.encode.return_value = (media, [3, 2])
            self.srv._expand_images.return_value = [7, 8, 8, 8, 9, 10, 7, 8, 8, 9]
            self.srv.engine.generate.return_value = self._stream(13)
            self.assertEqual(self.run_prompt(update), [13])
            self.assertEqual(png.call_count, 2)
            before, after = [call.args[0] for call in self.srv.vision.encode.call_args_list]
            self.assertIs(after[0], before[0])
            self.assertTrue(after[0].startswith(b"\x89PNG"))
            self.assertNotEqual(after[0], after[1])
            self.srv._expand_images.assert_called_with(list(update.ids), [3, 2])
            call = self.srv.engine.generate.call_args
            self.assertEqual(call.args[0], [7, 8, 8, 8, 9, 10, 7, 8, 8, 9])
            self.assertIs(call.kwargs["embeddings"], media)
            self.assertIs(self.dropped[-1], media)

    def test_context_checked_after_expansion_and_media_released_on_errors(self):
        frame = RGB(1, 256, 256, bytes(256 * 256 * 3))
        prompt = Prompt((7, 8, 9), (frame,))
        with self.driver, patch.object(native, "_png", return_value=b"png"):
            with self.assertRaisesRegex(ValueError, "context"):
                self.run_prompt(prompt, 28)
            self.srv._expand_images.side_effect = ValueError("missing vision start")
            with self.assertRaisesRegex(ValueError, "vision start"):
                self.run_prompt(prompt)
        self.srv.engine.generate.assert_not_called()
        self.assertEqual(self.dropped, [self.srv.vision.encode.return_value[0]] * 2)

    def test_native_retry_can_include_previous_tokens_in_final_prompt_count(self):
        frame = RGB(1, 256, 256, bytes(256 * 256 * 3))
        prompt = Prompt((7, 8, 9), (frame,))
        # The first two tokens become part of the five-token prompt on retry.
        self.srv.engine.last.update(prompt_tokens=7, generated=1)
        self.srv.engine.generate.return_value = self._stream(10, 11, 12)
        with self.driver, patch.object(native, "_png", return_value=b"png"):
            self.assertEqual(self.run_prompt(prompt, 3), [10, 11, 12])
            self.assertEqual(self.driver.last, self.srv.engine.last)

    def test_replaying_long_history_does_not_evict_new_frames_before_use(self):
        frames = tuple(RGB(i, 256, 256, bytes([i]) * (256 * 256 * 3)) for i in range(3))
        self.driver._PNG_BUDGET = 2
        with self.driver, patch.object(native, "_png", side_effect=lambda f: bytes([f.seq])) as png:
            for _ in range(2):
                self.assertEqual(self.driver._pixels(frames), [b"\x00", b"\x01", b"\x02"])
            self.assertEqual(png.call_count, 4)

    def test_invalid_raw_stream_never_becomes_a_completed_generation(self):
        with self.driver:
            for tokens in ((True,), (-1,), (100,), ("42",), (1, 2), (None,)):
                with self.subTest(tokens=tokens):
                    self.srv.engine.generate.return_value = self._stream(*tokens)
                    with self.assertRaisesRegex(RuntimeError, "token stream"):
                        self.run_prompt()
                    self.assertEqual(self.driver.last, {})

    def test_pre_cancelled_requests_and_invalid_prompts_do_not_launch(self):
        with self.driver:
            for ids in ((), (True,), (-1,), (100,), (8,)):
                with self.assertRaises(ValueError):
                    self.run_prompt(Prompt(ids, ()))
            self.cancel.set()
            self.assertEqual(self.run_prompt(), [])
        self.srv.engine.generate.assert_not_called()

    def test_shutdown_closes_an_abandoned_stream_on_the_owner_thread(self):
        closed = []

        def generate(*args, **kwargs):
            try:
                yield 1
            finally:
                closed.append(True)

        self.srv.engine.generate.side_effect = generate
        with self.driver, ThreadPoolExecutor(1) as pool:
            with self.assertRaisesRegex(RuntimeError, "worker"):
                pool.submit(self.run_prompt).result()
            stream = self.driver.generate(Prompt((1,), ()), 1, {}, self.stop, self.cancel)
            self.assertEqual(next(stream), 1)
        self.assertEqual(closed, [True])
        self.assertEqual(self.dropped, [None])
        self.driver.close()
        self.srv.engine.close.assert_called_once()

    def test_loader_failure_closes_model_and_restores_import_paths(self):
        paths = sys.path.copy()
        self.srv.ensure_loaded.side_effect = RuntimeError("load failed")
        with self.assertRaisesRegex(RuntimeError, "load failed"), self.driver:
            self.fail("the loader should have failed")
        self.assertEqual(sys.path, paths)
        self.srv.engine.close.assert_called_once()
        self.srv.vision.close.assert_called_once()


class ReleaseConfig(TestCase):
    def test_absolute_config_and_direct_override_go_to_the_release_parser(self):
        root = Path.cwd() / "basalt"
        config = Path.cwd() / "models" / "one.json"
        server = Mock(__file__=str(root / "serve" / "server.py"))
        options = SimpleNamespace(max_running=1, mock_engine=False, vision="dynamic")
        server.model_settings.return_value = [(options, ["used"], ["file"], ["extra"])]
        with patch.dict(sys.modules, serve=SimpleNamespace(server=server)), \
                patch.object(Path, "resolve", lambda p, **kwargs: p):
            service = native._build_service(root, config, True)
        self.assertIs(service, server.build_model.return_value)
        self.assertEqual(server.model_settings.call_args.args[1], [
            "--config", str(config), "--engine-bin", str(root / "bin" / "basalt.exe"),
            "--totals-file", "off", "--ple-io", "direct",
        ])
        server.main.assert_not_called()
