"""Numeric diagnostics at the scripted native pipe boundary. No model or devices."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from inference.api import RGB, SessionOptions
from inference.basalt_backend import engine, loader
from inference.models import Model
from inference.service import LocalEngine
from tests.integration.test_basalt_backend import EOS, FIRST, TEXT, Pipe, collect, until_stop


class StatsPipe(Pipe):
    max_context = 8192

    def generate(self, *args):
        yield from super().generate(*args)
        self.last.update(reused=len(self.requests), prompt_read=3, prompt_ms=2.5, decode_ms=4.25,
                         other="never print this")


class BasaltStats(IsolatedAsyncioTestCase):
    def setUp(self):
        self.pipe = StatsPipe()
        self.enterContext(patch.object(engine, "NativeDriver", return_value=self.pipe))
        self.out = self.enterContext(redirect_stdout(StringIO()))

    def session(self, backend):
        session = LocalEngine(backend).session(SessionOptions(max_tokens=64, thinking=1))
        self.addAsyncCleanup(session.close)
        return session

    async def test_default_is_silent_without_sampling_the_clock(self):
        self.pipe.replies = [("stop", "</think>ok" + EOS)]
        backend = await self.enterAsyncContext(engine.BasaltBackend("fake", "config"))
        session = self.session(backend)
        with patch.object(engine, "monotonic_ns") as clock:
            async with session.turn(TEXT) as turn:
                await collect(turn)
        clock.assert_not_called()
        self.assertEqual(self.out.getvalue(), "")

    async def test_loader_reports_each_physical_segment_and_prefill(self):
        self.pipe.replies = [("cancel", until_stop("X")), ("stop", "公开" + EOS), ("length", "Y")]
        with patch.object(loader, "_profile", return_value={}):
            backend = await loader.load(Model.QWEN, Path(__file__), version="0.11.0",
                                        root=Path.cwd(), stats=True)
        self.addAsyncCleanup(backend.close)
        session = self.session(backend)
        image = RGB(1, 256, 256, bytes(256 * 256 * 3))
        times = (0, 6, 9, 10, 12, 16, 17, 20, 21)
        with patch.object(engine, "monotonic_ns", side_effect=[n * 1_000_000 for n in times]):
            async with session.turn(FIRST, images=(image,)) as turn:
                public, result = await collect(turn)
            await session.prefill(TEXT)
        self.assertEqual("".join(x.text for x in public), "公开")
        self.assertEqual(result.cached_tokens, 1)
        output = self.out.getvalue()
        self.assertNotIn(result.request_id, output)
        rows = []
        for line in output.splitlines():
            self.assertRegex(line, r"^\[basalt\]( [a-z_]+=-?\d+(\.\d+)?)+$")
            rows.append({k: float(v) for k, v in (f.split("=") for f in line.split()[1:])})
        self.assertEqual([(r["turn"], r["segment"], r["prefill"], r["images"]) for r in rows],
                         [(1, 1, 0, 1), (1, 2, 0, 1), (2, 1, 1, 0)])
        self.assertEqual([(r["first_ms"], r["total_ms"]) for r in rows], [(6, 9), (2, 6), (3, 4)])
        self.assertEqual([r["reused"] for r in rows], [1, 2, 3])
        self.assertEqual([r["generated"] for r in rows], list(map(len, self.pipe.outputs)))
        self.assertEqual(rows[0]["prompt_tokens"], len(self.pipe.requests[0][0].ids) + 4)
        self.assertEqual((rows[0]["prompt_read"], rows[0]["prompt_ms"], rows[0]["decode_ms"]),
                         (3, 2.5, 4.25))

    async def test_no_untrusted_values_or_stale_metrics_on_failure(self):
        def fail(*args):
            raise OSError("secret message")
        self.pipe.replies = [("cancel", fail)]
        self.pipe.last = {"reused": 999}
        backend = await self.enterAsyncContext(engine.BasaltBackend("fake", "config", stats=True))
        session = self.session(backend)
        with self.assertRaisesRegex(OSError, "secret message"):
            async with session.turn(TEXT) as turn:
                await collect(turn)
        self.assertNotIn("secret", self.out.getvalue())
        self.assertIn("first_ms=-1 ", self.out.getvalue())
        self.assertIn("reused=-1 ", self.out.getvalue())
        engine._report(2, 1, False, 0, dict(prompt_ms="secret", decode_ms=float("nan")), 0, None, 0)
        self.assertIn("prompt_ms=-1 decode_ms=-1", self.out.getvalue())
        self.assertNotIn("secret", self.out.getvalue())

    def test_stats_requires_explicit_boolean(self):
        with self.assertRaisesRegex(ValueError, "stats"):
            loader.check_settings(Model.QWEN, "0.11.0", Path.cwd(), False, stats="false")
