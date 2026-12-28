"""Speech benchmark contracts without a model, server, Windows voice or microphone."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import MagicMock, patch

import sky
from client.capture import BLOCK_BYTES, BLOCK_NS
from inference.api import RGB
from tools.voice_samples import microphone, replay


class Bootstrap(TestCase):
    def test_explicit_cpu_backend_uses_checkout(self):
        with patch("skydivelight.cli.main") as run:
            for args in (["asr", "models/sensevoice", "--backend=sensevoice"],
                         ["doctor", "asr", "model", "--backend", "sensevoice"]):
                sky.main(args)
                run.assert_called_with(args)


@skipUnless(find_spec("numpy") and find_spec("PIL"), "optional voice benchmark")
class SpeechBenchmark(IsolatedAsyncioTestCase):
    async def test_microphone_is_opt_in_and_closes_on_early_exit(self):
        device = MagicMock()
        device.PortAudioError = OSError
        mic = device.RawInputStream.return_value
        mic.__enter__.return_value.read.return_value = bytes(BLOCK_BYTES), False
        with patch.dict("sys.modules", sounddevice=device):
            source = microphone()
            device.RawInputStream.assert_not_called()
            _, data = await anext(source)
            self.assertEqual(len(data), BLOCK_BYTES)
            await source.aclose()
            mic.__exit__.assert_called_once()
            device.RawInputStream.side_effect = OSError("no device")
            with self.assertRaisesRegex(RuntimeError, "default microphone"):
                await anext(microphone())

    async def test_replay_preserves_clock_and_silence_after_speech(self):
        from tools.basalt_voice import Speech

        voice = b"\x00\x40" * (BLOCK_BYTES // 2)
        speech = Speech()
        with patch("tools.voice_samples.asyncio.sleep"):
            blocks = [b async for _, b in speech.track(replay(voice * 3, 300), -45)]
        self.assertEqual(speech.last - speech.first, 3 * BLOCK_NS)
        self.assertEqual(blocks[:3], [voice] * 3)
        self.assertGreater(len(blocks), 3 + 15)
        self.assertTrue(all(b == bytes(BLOCK_BYTES) for b in blocks[3:]))

    def test_only_the_transcript_reaches_the_prompt(self):
        from tools.basalt_voice import normalized, spoken_request

        raw = "Click the Fi button."
        body = spoken_request("local", raw, RGB(1, 256, 256, bytes(256 * 256 * 3)))
        self.assertTrue(body["response_format"]["json_schema"]["strict"])
        prompt = body["messages"][0]["content"][1]["text"]
        self.assertIn(raw, prompt)
        self.assertNotIn("Files", prompt)
        self.assertNotEqual(normalized(raw), normalized("Click the Files button."))
        self.assertEqual(normalized("请 点击 搜索。"), normalized("请点击搜索"))

    def test_misses_and_slow_hits_stay_in_denominator(self):
        from tools.basalt_voice import report

        output = StringIO()
        with redirect_stdout(output):
            report("zh", [(False, False, None, None, None, None),
                          (True, True, 300, 700, 1000, 2100),
                          (False, True, 300, 400, 700, 1800)])
        self.assertIn("exact=1/3  hits=2/3  hits<1s=1/3", output.getvalue())
