"""Offline deployment tests. The listener, version probe and engine are simulated."""

import asyncio
from contextlib import asynccontextmanager, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from deployment.config import load
from deployment.engine import options
from deployment.server import engine_target
from deployment.services import ExternalService
from inference.basalt_backend import BasaltBackend, loader
from inference.ipc.identity import Identity, runtime_digest
from inference.ipc.serve import serve
from inference.models import Model


ROOT = Path(__file__).resolve().parent / "fake-release"


def config():
    return dict(
        service=dict(url="tcp://127.0.0.1:19001", lease="offline-only"),
        model=dict(adapter="qwen", version="0.11.0", weights=__file__),
        engine=dict(backend="basalt", root=str(ROOT), direct=True),
    )


class BasaltConfig(TestCase):
    def test_relative_weights_and_absolute_release_directory(self):
        source = f"""
[service]
url = "tcp://[::1]:19001"
lease = "offline-only"
[model]
adapter = "qwen"
version = "0.11.0"
weights = "model.basalt.config"
[engine]
backend = "basalt"
root = '{ROOT.as_posix()}'
direct = true
[sampling]
max_tokens = 512
thinking = 64
temperature = 0.0
"""
        with patch.object(Path, "open", return_value=BytesIO(source.encode())):
            settings = options(load(ROOT / "engine.toml"))
        self.assertEqual(settings["model"], Model.QWEN)
        self.assertEqual(settings["weights"], ROOT / "model.basalt.config")
        self.assertEqual(settings["network"].host, "::1")
        self.assertEqual(settings["options"]["sampling"],
                         dict(max_tokens=512, thinking=64, temperature=0.0))

    def test_rejects_nonlocal_or_multiple_endpoints_before_creating_listeners(self):
        for endpoint in ("tcp://0.0.0.0:19001", "tcp://[::]:19001", "tls://192.0.2.1:81",
                         "tcp://example.org:9000", "unix:///tmp/inference"):
            cfg = config()
            cfg["service"]["url"] = endpoint
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, "loopback"):
                options(cfg)
        cfg = config()
        cfg["service"]["socket"] = "/tmp/extra"
        with self.assertRaisesRegex(ValueError, "loopback"):
            options(cfg)

    def test_requires_lease_supported_version_and_strict_backend_options(self):
        for section, changes in (
            ("service", dict(lease="")), ("model", dict(adapter="deepseek")),
            ("model", dict(version="0.10.0")), ("engine", dict(root="relative")),
            ("engine", dict(direct="false")), ("engine", dict(ranks=2)),
            ("engine", dict(backend="unknown")), ("engine", dict(tp=1)),
        ):
            cfg = config()
            cfg[section].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                options(cfg)

    def test_version_probe_must_match_before_allocating_a_model(self):
        for build in (None, {"version": "0.10.0"}):
            probe = Mock(return_value=build)
            module = SimpleNamespace(engine_build_of=probe)
            with patch.dict(sys.modules, {"serve.config": module}), \
                    patch.object(Path, "resolve", lambda p, **kwargs: p), \
                    self.assertRaisesRegex(ValueError, "version"):
                loader._profile(ROOT, Path(__file__), "0.11.0")
            probe.assert_called_once_with(str(ROOT / "bin" / "basalt.exe"))


class BasaltResident(IsolatedAsyncioTestCase):
    def setUp(self):
        self.stop = asyncio.Event()
        self.stop.set()
        self.backend = MagicMock(ranks=1, capabilities=BasaltBackend.capabilities,
                                 _driver=SimpleNamespace(max_context=8192))
        self.backend.close = AsyncMock()
        self.opened = []

        @asynccontextmanager
        async def listen(listener, accept):
            self.opened.append((listener.host, listener.port))
            yield

        self.enterContext(patch.object(ExternalService, "listen", listen))
        self.out = self.enterContext(redirect_stdout(StringIO()))

    async def test_opt_in_loads_one_local_backend_and_reports_its_actual_context(self):
        ready = options(config())
        profile = dict(backend="basalt", version="0.11.0", commit=None, weights_config="hash")
        with patch.object(loader, "BasaltBackend", return_value=self.backend) as build, \
                patch.object(loader, "_profile", return_value=profile) as probe:
            await serve(**ready, stop=self.stop)
        probe.assert_called_once_with(ROOT, Path(__file__).resolve(), "0.11.0")
        build.assert_called_once_with(ROOT, Path(__file__).resolve(), direct=True)
        self.backend.__aenter__.assert_awaited_once()
        self.backend.close.assert_awaited_once()
        self.assertEqual(self.opened, [("127.0.0.1", 19001)])
        public = json.loads(self.out.getvalue())
        self.assertNotIn("offline-only", self.out.getvalue())
        self.assertNotIn("fake-release", self.out.getvalue())
        self.assertEqual(public["ranks"], 1)
        self.assertEqual(public["runtime"]["context"], 8192)
        self.assertEqual(public["runtime_digest"], runtime_digest(public["runtime"]))
        target = engine_target(dict(config()["service"], version="0.11.0", rank=0,
                                    runtime_digest=public["runtime_digest"]), Model.QWEN)
        identity = Identity(ready["lease"], public["version"], "test-instance", public["digest"],
                            public["ranks"], 0, self.backend.capabilities, runtime=public["runtime"])
        identity.check(**target.request())

    async def test_direct_serve_cannot_bypass_the_local_listener_check(self):
        ready = options(config())
        ready["network"] = ExternalService("::", 9000, "inference")
        load_backend = AsyncMock()
        with self.assertRaisesRegex(ValueError, "loopback"):
            await serve(**ready, loader=load_backend, stop=self.stop)
        load_backend.assert_not_awaited()
        self.assertFalse(self.opened)

    async def test_listener_failure_awaits_async_shutdown(self):
        @asynccontextmanager
        async def fail(*args):
            raise OSError("in use")
            yield

        with patch.object(ExternalService, "listen", fail), \
                self.assertRaisesRegex(OSError, "in use"):
            await serve(**options(config()), loader=AsyncMock(return_value=self.backend),
                        stop=self.stop)
        self.backend.close.assert_awaited_once()

    async def test_windows_fallback_restores_process_signal_handlers(self):
        loop = asyncio.get_running_loop()
        handlers = {}

        def install(sig, handler):
            previous = handlers.get(sig, signal.SIG_DFL)
            handlers[sig] = handler
            return previous

        @asynccontextmanager
        async def listen(*args):
            handlers[signal.SIGINT](signal.SIGINT, None)
            yield

        self.backend.runtime = {}
        with patch.object(loop, "add_signal_handler", side_effect=NotImplementedError), \
                patch.object(signal, "signal", side_effect=install), \
                patch.object(ExternalService, "listen", listen):
            async with asyncio.timeout(2):
                await serve(**options(config()), loader=AsyncMock(return_value=self.backend))
        self.assertEqual(handlers, {signal.SIGINT: signal.SIG_DFL, signal.SIGTERM: signal.SIG_DFL})
        self.backend.close.assert_awaited_once()

    async def test_default_vllm_loader_and_synchronous_close_are_preserved(self):
        cfg = config()
        cfg["engine"] = {"tp": 2}
        cfg["model"]["version"] = "test-version"
        self.backend.runtime = {}
        self.backend.close = Mock()
        with patch("inference.vllm_backend.engine.VLLM.load", return_value=self.backend) as start:
            await serve(**options(cfg), stop=self.stop)
        start.assert_awaited_once_with(Model.QWEN, Path(__file__), version="test-version", tp=2)
        self.backend.close.assert_called_once()
