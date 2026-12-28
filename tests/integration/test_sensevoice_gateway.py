"""CPU gateway and PCM behaviour without model downloads, sockets or a microphone."""

import asyncio
from contextlib import asynccontextmanager
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import Mock, patch

from deployment.sensevoice_gateway import make_decoder
from server.speech.asr import SpeechSettings
from server.speech.gateway import Sentence
from skydivelight import cli, speech


def options(*args):
    return cli.config(cli.parser().parse_args(["asr", "--backend", "sensevoice", *args]))


class Configuration(TestCase):
    def test_cpu_only(self):
        cfg = options("model", "--threads", "2", "--port", "9200")
        self.assertEqual(cfg["listen"], "tcp://127.0.0.1:9200")
        self.assertEqual(cfg["threads"], 2)
        for args in (("--upstream", "socket"), ("model", "--threads", "0"),
                     ("model", "--tp", "1"), ("model", "--gpu-memory-utilization", "0.2")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                options(*args)

    def test_missing_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("model.int8.onnx", "tokens.txt"):
                with self.assertRaisesRegex(ValueError, name):
                    make_decoder(root, 1)
                (root / name).write_bytes(b"fixture")

    def test_doctor_does_not_require_a_huggingface_snapshot(self):
        args = cli.parser().parse_args(["doctor", "asr", "model", "--backend", "sensevoice"])
        with patch("deployment.sensevoice_gateway.make_decoder") as decoder:
            self.assertEqual(cli.run(args)["backend"], "sensevoice")
        decoder.assert_called_once_with(Path("model").resolve(), 4)


@skipUnless(find_spec("numpy"), "CPU speech requires NumPy")
class Decoder(IsolatedAsyncioTestCase):
    def setUp(self):
        # Keep NumPy's native modules loaded after the temporary sherpa stub.
        import_module("numpy")
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("model.int8.onnx", "tokens.txt"):
            (self.root / name).write_bytes(b"fixture")
        backend = Mock()
        self.factory = backend.OfflineRecognizer.from_sense_voice
        self.recognizer = self.factory.return_value
        self.recognizer.create_stream.return_value.result.text = " 点击 Settings "
        with patch.dict("sys.modules", sherpa_onnx=backend):
            self.decode = make_decoder(self.root, 2)

    async def test_pcm_and_revisions(self):
        self.assertEqual(self.factory.call_args.kwargs["provider"], "cpu")
        self.assertEqual(self.factory.call_args.kwargs["language"], "auto")
        events = []
        sentence = Sentence("test", self.decode, events.append, SpeechSettings(), 10)
        for seq in range(1, 11):
            sentence.add(seq, b"\0\x40" * 320)
        await sentence.task
        self.assertEqual([e["kind"] for e in events], ["speech_start", "partial"])
        frequency, samples = self.recognizer.create_stream.return_value.accept_waveform.call_args.args
        self.assertEqual((frequency, len(samples), samples[0]), (16000, 3200, .5))
        sentence.end()
        self.assertEqual(events[-1]["kind"], "final")
        self.assertEqual(events[-1]["text"], "点击 Settings")
        self.recognizer.decode_stream.assert_called_once()
        await sentence.close()

    async def test_cancel_does_not_overlap_native_decode_or_emit_stale_text(self):
        started, release = Event(), Event()

        def recognize(stream):
            started.set()
            if not release.wait(3):
                raise TimeoutError

        self.recognizer.decode_stream.side_effect = recognize
        previews = []
        first = asyncio.create_task(self.decode(bytes(6400), previews.append))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            pending = asyncio.create_task(self.decode(bytes(6400), previews.append))
            await asyncio.sleep(.02)
            self.recognizer.decode_stream.assert_called_once()
        finally:
            release.set()
        self.assertEqual(await pending, "点击 Settings")
        self.assertEqual(previews, ["点击 Settings"])

    async def test_windows_start_and_cancel(self):
        ready = asyncio.Event()

        @asynccontextmanager
        async def listener(target, accept, credentials):
            ready.set()
            yield

        cfg = options(str(self.root), "--partial-blocks", "12", "--silent-blocks", "50")
        with patch("deployment.sensevoice_gateway.make_decoder", return_value=self.decode), \
                patch("deployment.speech_gateway.listener", listener), \
                patch("deployment.speech_gateway.os", SimpleNamespace(name="nt")), \
                patch.object(asyncio.get_running_loop(), "add_signal_handler") as add_signal, \
                patch("builtins.print"):
            task = asyncio.create_task(speech.launch(cfg))
            await asyncio.wait_for(ready.wait(), 2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            add_signal.assert_not_called()
