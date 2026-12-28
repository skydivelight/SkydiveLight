"""Exercise stock preflight and loopback RPC. No model, microphone, desktop or real input."""
import asyncio
from contextlib import ExitStack
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from deployment import basalt_stack as stack
from deployment.server import server_options
from deployment.resident import open_live
from inference.api import Finished
from server.harness.live import LiveHarness
from server.memory.continuous import ContinuousHistory
from server.runtime.session import Endpoint
from shared.events import Action, Overlay
from shared.protocol.desktop import DesktopOffer
from tests.integration.test_basalt_backend import Pipe, EOS
from tests.integration.test_basalt_live_engine import parse_call, simulated_cli
from tests.server.fakes import GRANT, observe, words


def free_ports():
    with ExitStack() as sockets:
        ports = []
        for _ in range(3):
            sock = sockets.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            ports.append(str(sock.getsockname()[1]))
        return ports


class WindowsStack(IsolatedAsyncioTestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(stack, "HOME", home))
        self.enterContext(patch.object(stack, "NATIVE", home / "native"))
        for name in ("bin/basalt.exe", "serve/server.py", "model.int8.onnx",
                     "tokens.txt", "native/datachannel.dll", "native/skydivelight_capture.dll"):
            path = home / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"test")
        (home / "client.toml").write_text(
            '[network]\nurl="127.0.0.1:7443"\n[rtc]\nlibrary="native/datachannel.dll"\n'
            '[client]\nplatform="windows"\ntarget="desktop"\n'
            'capture_library="native/skydivelight_capture.dll"\n', encoding="utf8")
        self.args = stack.parser().parse_args(["--root", str(home), "--config", __file__,
                                                "--weights", str(home), "--codex", sys.executable])

    async def test_config_preserves_original_client_consent_and_shared_engine(self):
        engine, asr, harness, command = stack.roles(self.args)
        client = await stack.preflight(self.args, engine, asr, harness, command)
        self.assertEqual(client["client"]["target"], "desktop")
        self.assertEqual(client["client"]["expected_model"], "QWEN")
        self.assertNotIn("--allow-input", command)
        self.assertEqual(asr["backend"], "sensevoice")
        self.assertEqual(asr["listen"], harness["asr"]["url"])
        self.assertTrue(harness["server"]["continuous_task"])
        self.assertEqual(harness["memory"]["rolling_turns"], 24)
        self.assertEqual(harness["memory"]["keep"], 8)
        self.assertEqual(harness["memory"]["rolling_images"], 4)
        self.assertEqual(harness["memory"]["receipt_limit"], 64)
        self.assertEqual(harness["memory"]["threshold"], 24 * 1024)
        self.assertFalse(harness["memory"]["trace_turns"])
        self.assertFalse(engine["engine"]["stats"])
        self.assertEqual(harness["foreground"], harness["background"])
        self.assertEqual(engine["service"]["lease"], harness["foreground"]["lease"])
        self.assertNotEqual(stack.roles(self.args)[0]["service"]["lease"], engine["service"]["lease"])
        self.args.port = self.args.engine_port
        with self.assertRaises(ValueError):
            stack.roles(self.args)

    def test_thinking_defaults_to_512_and_allows_explicit_overrides(self):
        for argv, expected in (([], 512), (["--thinking", "1"], 1), (["--thinking", "64"], 64)):
            with self.subTest(argv=argv):
                args = stack.parser().parse_args(["--root", str(stack.HOME), "--config", __file__, *argv])
                resident, _, _, _ = stack.roles(args)
                self.assertEqual(stack.engine.options(resident)["options"]["sampling"]["thinking"], expected)

    async def test_saved_paths_are_file_relative_and_cli_overrides_are_temporary(self):
        model = stack.HOME / "模型 A.basalt.config"
        model.write_bytes(b"test")
        paths = stack.HOME / "basalt.toml"
        saved = "[engine]\nroot = '.'\n[model]\nweights = '模型 A.basalt.config'\n"
        paths.write_text(saved, encoding="utf8")
        self.args.root = self.args.config = None
        resident, *others = stack.roles(self.args)
        self.assertEqual(Path(resident["engine"]["root"]), stack.HOME.resolve())
        self.assertEqual(Path(resident["model"]["weights"]), model.resolve())
        await stack.preflight(self.args, resident, *others)
        other = Path("another release")
        for argv, root, config in ((["--root", str(other)], other, model),
                                   (["--config", __file__], stack.HOME, Path(__file__))):
            args = stack.parser().parse_args(argv)
            self.assertEqual(stack.model_paths(args), (root.resolve(), config.resolve()))
        self.assertEqual(paths.read_text(encoding="utf8"), saved)

    def test_paths_are_required_without_local_settings(self):
        for argv in ([], ["--root", "."], ["--config", __file__]):
            with self.subTest(argv=argv), self.assertRaisesRegex(ValueError, "--root.*--config"):
                stack.roles(stack.parser().parse_args(argv))

    def test_explicit_paths_bypass_invalid_local_settings(self):
        (stack.HOME / "basalt.toml").write_text("[engine]\nroot = 123\n", encoding="utf8")
        self.assertEqual(stack.model_paths(self.args), (stack.HOME.resolve(), Path(__file__).resolve()))
        self.args.root = None
        with self.assertRaisesRegex(ValueError, "root"):
            stack.model_paths(self.args)

    async def test_stats_are_explicit_and_reach_both_roles(self):
        self.args.stats = True
        engine, _, harness, _ = stack.roles(self.args)
        self.assertTrue(stack.engine.options(engine)["options"]["stats"])
        self.assertTrue(server_options(harness)["settings"].memory.trace_turns)

    async def test_launches_the_standard_client(self):
        child = SimpleNamespace(wait=AsyncMock(return_value=0), returncode=0)
        with patch.object(asyncio, "create_subprocess_exec", return_value=child) as launch:
            await stack.run_client(["client"])
        launch.assert_awaited_once_with(sys.executable, "-X", "utf8", "-m",
                                        "skydivelight", "client", cwd=stack.ROOT)

    async def test_monitor_list_exits_before_preflight(self):
        self.args = stack.parser().parse_args(["--list-monitors"])
        screen = (SimpleNamespace(hmonitor=42), (0, 0, 1920, 1080))
        with patch.object(stack, "screens", return_value=[screen]), patch("builtins.print") as emit, \
                patch.object(stack, "preflight") as preflight:
            await stack.start(self.args)
        preflight.assert_not_called()
        emit.assert_called_once_with("1 主屏  1920×1080  左上角 (0, 0)")

    async def test_monitor_overrides_target_for_one_launch_only(self):
        screens = [(SimpleNamespace(hmonitor=42), (0, 0, 1920, 1080)),
                   (SimpleNamespace(hmonitor=67), (-1080, 0, 0, 1920))]
        self.enterContext(patch.object(stack, "screens", return_value=screens))
        path = stack.HOME / "client.toml"
        previous = path.read_bytes()
        for value, expected in (("primary", 42), ("2", 67)):
            self.args.monitor = value
            config = await stack.preflight(self.args, *stack.roles(self.args))
            self.assertEqual(config["client"]["target"], "monitor")
            self.assertEqual(config["client"]["monitor"], expected)
        self.assertEqual(path.read_bytes(), previous)
        for value in ("0", "3", "unknown"):
            self.args.monitor = value
            with self.assertRaises(ValueError):
                stack.roles(self.args)

    async def test_client_waits_for_preflight_and_does_not_retry_a_rejection(self):
        async def resident(*, ready, **kwargs):
            ready.set()
            await asyncio.Event().wait()

        self.enterContext(patch.object(stack.engine, "serve", side_effect=resident))
        self.enterContext(patch.object(stack.speech, "launch", new=AsyncMock()))
        self.enterContext(patch.object(stack.server, "host", new=AsyncMock()))
        gui = self.enterContext(patch.object(stack, "run_client", new=AsyncMock()))
        self.enterContext(patch.object(stack, "preflight", new=AsyncMock(return_value={})))
        ready = {"asr_status": {"default": "gateway_ready"}}
        check = self.enterContext(patch.object(stack.doctor, "check", new=AsyncMock()))
        check.side_effect = [ready, TimeoutError(), ready, ConnectionRefusedError(), ready, {}]
        async with asyncio.timeout(3):
            await stack.start(self.args)
        self.assertEqual([call.args[0] for call in check.await_args_list], ["server", "client"] * 3)
        gui.assert_awaited_once()

        check.side_effect = [ready, PermissionError("unexpected deployment")]
        with self.assertRaises(ExceptionGroup) as error:
            await stack.start(self.args)
        self.assertIsInstance(error.exception.exceptions[0], PermissionError)
        gui.assert_awaited_once()

    async def test_original_client_negotiates_with_harness_and_resident_before_gui(self):
        self.args.port, self.args.engine_port, self.args.asr_port = map(int, free_ports())
        pipe = Pipe()
        pipe.max_context = 384000
        self.enterContext(patch("inference.basalt_backend.engine.NativeDriver", return_value=pipe))
        self.enterContext(patch("inference.basalt_backend.loader._profile", return_value={"backend": "basalt"}))
        self.enterContext(patch("deployment.sensevoice_gateway.make_decoder", return_value=AsyncMock()))
        self.enterContext(patch.dict(sys.modules, {"serve.tool_calls": SimpleNamespace(parse_tool_call=parse_call)}))
        config = stack.roles(self.args)
        self.enterContext(patch.object(stack, "roles", return_value=config))
        pipe.replies = [("stop", "</think><tool_call>\n<function=js>\n<parameter=code>\n"
                          "say('你好');move(20,40)\n</parameter>\n</function>\n</tool_call>" + EOS)]
        entered = []

        async def gui(command):
            _, _, harness, _ = stack.roles(self.args)
            entered.append(command)
            self.assertEqual(harness["server"]["language"], "zh")
            self.assertIn(f"127.0.0.1:{self.args.port}", command)
            opts = server_options(harness)
            offer = DesktopOffer(GRANT, ((0, 0, 512, 768),), True, True, True, True, True, True,
                                 True, True, clear_queue=True)
            endpoint = Endpoint.from_offer(offer, scale=opts["scale"])
            async with open_live(GRANT, opts["settings"], endpoint, foreground=opts["foreground"],
                                 background=opts["background"], decode=AsyncMock(), cli=opts["cli"]) as live:
                h = live.harness
                self.assertIsInstance(h, LiveHarness)
                self.assertIsInstance(h.memory, ContinuousHistory)
                self.assertIs(h.memory.foreground, h.memory.background)
                self.assertTrue(h.continuous_task)
                self.assertTrue(h.actions.options.stream_say)
                h.sessions.bridge_factory = simulated_cli
                h.ingest(observe(1, words(0, "请问好再移动鼠标")))
                h.eof = True
                events = [event async for event in h.run()]
                self.assertIsInstance(events[-1], Finished)
                commands = [(await h.commands.get())[1] for _ in range(h.commands.qsize())]
                self.assertTrue(any(isinstance(c, Overlay) and c.kind == "caption" for c in commands))
                self.assertEqual([c.name for c in commands if isinstance(c, Action)], ["mousemove"])

        self.enterContext(patch.object(stack, "run_client", side_effect=gui))
        async with asyncio.timeout(10):
            await stack.start(self.args)
        self.assertEqual(len(entered), 1)
        self.assertEqual(len(pipe.requests), 1)
        for port in (self.args.port, self.args.engine_port, self.args.asr_port):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
