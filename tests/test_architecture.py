"""Regressions for the product boundaries. No GPU, desktop, microphone or sockets."""

import ast
from dataclasses import FrozenInstanceError
from importlib import import_module
from pathlib import Path
from typing import get_type_hints
import subprocess
import sys
import tomllib
import unittest
from unittest.mock import Mock, patch

from client.session import DesktopSession
from inference.api import Engine, Generation, InferenceSession, SessionOptions
from inference.models import Model
from inference.service import LocalEngine
from server.harness import Harness
from server.runtime import Runtime
from shared.events import Action, Basis, FrameRef, Scope
from shared.protocol import ClientLink, ServerLink
from tests.engine.fixtures import Controlled, output

ROOT = Path(__file__).resolve().parents[1]


class Boundaries(unittest.TestCase):
    def test_model_envelopes_and_cli_do_not_choose_the_action_language(self):
        for source in ("inference/models/output.py", "inference/models/syntax.py",
                       "inference/models/qwen4/parser.py", "inference/models/deepseek/parser.py",
                       "server/codex/session.py", "server/harness/live.py",
                       "server/harness/sessions.py", "server/harness/dispatch.py", "server/harness/turn.py",
                       "server/actions/authority.py", "server/actions/feedback.py",
                       "server/actions/desktop.py", "deployment/live.py", "server/runtime/session.py",
                       "client/platform/windows/session.py"):
            tree = ast.parse((ROOT / source).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotIn(node.value, {"exec_command", "js", "short_js", "xdotool"}, source)
                    self.assertNotIn("wait_for_observation()", node.value, source)

    def test_every_wire_language_has_one_frontend(self):
        from server.actions.catalog import FRONTENDS
        from shared.actions.dialects import DIALECTS

        self.assertEqual(DIALECTS.keys(), FRONTENDS.keys())
        for name, declaration in DIALECTS.items():
            self.assertEqual(name, declaration.name)
            self.assertTrue(FRONTENDS[name]().tools)

    def test_turn_dispatch_never_waits_on_a_device_or_cli(self):
        path = ROOT / "server" / "harness" / "dispatch.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(n, (ast.Await, ast.AsyncFor, ast.AsyncWith))
                             for n in ast.walk(tree)))

    def test_device_core_has_no_model_dialect_or_native_backend(self):
        # Screen selection, JS parsing and native APIs belong outside the common worker.
        for folder in ("client/input", "client/session"):
            for path in (ROOT / folder).glob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        imports = [node.module or ""]
                    elif isinstance(node, ast.Import):
                        imports = [it.name for it in node.names]
                    else:
                        continue
                    for name in imports:
                        self.assertFalse(name.startswith(("client.platform.", "platform.windows",
                                                          "platform.macos", "platform.linux",
                                                          "ctypes", "win32", "AppKit")), path)
                literals = {n.value for n in ast.walk(tree)
                            if isinstance(n, ast.Constant) and isinstance(n.value, str)}
                self.assertFalse(literals & {"js", "short_js", "xdotool", "exec_command",
                                             "qwen4", "deepseek"}, path)

    def test_platform_options_are_local_and_the_approval_engine_is_headless(self):
        from dataclasses import fields
        from client.app.preferences import LocalOptions
        from client.session.options import SessionPlan, SessionSettings
        for schema in (LocalOptions, SessionPlan, SessionSettings):
            forbidden = {"mapping", "paste_read_ms", "hwnd", "monitor", "confirmed_layout", "dll"}
            self.assertFalse(forbidden & {f.name for f in fields(schema)})
        for module in ("client/app/approval.py", "client/session/options.py",
                       "client/app/controller.py", "client/application.py"):
            tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse({"windows", "linux", "macos", "tkinter", "ctypes"}
                                     & set((node.module or "").split(".")), module)
                if isinstance(node, ast.Import):
                    for name in node.names:
                        self.assertFalse({"windows", "linux", "macos", "tkinter", "ctypes"}
                                         & set(name.name.split(".")), module)

    def test_session_configuration_is_resolved_only_at_ingress(self):
        from dataclasses import fields
        from client.input import InputLimits
        from client.session.options import SessionChoices, SessionPlan, SessionSettings, SessionPolicy
        choices = {f.name for f in fields(SessionChoices)}
        for value in fields(SessionSettings):
            if value.name in choices:
                continue
            domain = value.metadata["owner"]
            self.assertIn(domain, (InputLimits, SessionPolicy))
            self.assertEqual(value.default, getattr(domain(), value.name))
        self.assertEqual({f.name for f in fields(SessionPlan)} - choices, {"options", "limits", "policy"})
        for module in ("client/application.py", "client/session/headless.py", "deployment/client.py"):
            tree = ast.parse((ROOT / module).read_text(encoding="utf-8"))
            budgets = {f.name for f in fields(SessionSettings)} - choices
            literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                        and isinstance(n.value, str)}
            self.assertFalse(literals & budgets, module)

    def test_only_runner_submits_device_input(self):
        for name in ("timeline", "executor", "stream", "scheduler", "queue", "gate"):
            path = ROOT / "client" / "input" / (name + ".py")
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, {"down", "up", "paste", "press_chord",
                                                      "cleanup_up", "scroll", "click", "move"}, path)
                    if name == "timeline":
                        self.assertNotIn(node.func.attr, {"sleep", "wait", "get_running_loop"}, path)

    def test_desktop_composition_has_no_native_capture_or_input_imports(self):
        for module in ("client", "common", "server"):
            source = (ROOT / "deployment" / f"{module}.py").read_text(encoding="utf-8")
            self.assertNotIn("client.platform.windows", source)
        for path in ("client/platform/windows/devices.py", "client/session/device.py"):
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith(
                        ("server.", "inference.", "transport", "ssl")), path)

    def test_platform_factories_are_independent_of_gui_and_network(self):
        path = ROOT / "client/platform/windows/devices.py"
        modules = [n.module for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                   if isinstance(n, ast.ImportFrom) and n.module]
        self.assertFalse(any(m.startswith(("client.app", "deployment", "transport")) for m in modules))

    def test_public_connector_matches_the_transport_used_by_the_launcher(self):
        import transport
        from deployment import client, server
        for owner, name in ((client, "Connection"), (client, "connect"), (server, "listen")):
            self.assertIs(getattr(owner, name), getattr(transport, name))

    def test_composition_packages_load_without_installing_unrelated_roles(self):
        for entry, blocked in [
                ("deployment.config", ("client", "server", "transport", "inference", "deployment.access")),
                ("deployment.access", ("client", "server", "inference", "deployment.client")),
                ("deployment.speech_gateway", ("client", "inference", "av", "httpx")),
                ("transport", ("client", "server", "deployment", "inference", "cryptography")),
                ("client.session.connection", ("client.app", "deployment", "transport", "server")),
                ("client.capture", ("client.media.av", "client.app", "av", "ctypes")),
                ("client.platform.windows.capture", ("client.media.av", "av", "client.app", "transport")),
                ("server.runtime.session", ("deployment", "transport", "inference.ipc", "inference.models"))]:
            with self.subTest(entry=entry):
                expr = f"import sys, {entry}; print(sorted(set({blocked!r}) & sys.modules.keys()))"
                result = subprocess.run([sys.executable, "-c", expr], cwd=ROOT, capture_output=True,
                                        timeout=15, check=True, text=True)
                self.assertEqual(result.stdout.strip(), "[]")

    def test_role_imports_in_clean_interpreters(self):
        for entry, blocked in [
                ("deployment.client", ("server", "inference", "client.platform.windows.devices", "xcffib")),
                ("deployment.x11", ("server", "inference", "client.app", "xcffib")),
                ("deployment.server", ("client", "client.platform.windows.devices")),
                ("client.session.headless", ("server", "deployment", "client.app", "inference")),
                ("client.app.approval", ("server", "deployment", "inference")),
                ("client.app.preferences", ("server", "deployment", "inference"))]:
            with self.subTest(module=entry):
                blocked += ("tkinter", "client.app.windows", "client.platform.windows", "av")
                cmd = f"import sys, {entry}; print(sorted(set({blocked!r}) & sys.modules.keys()))"
                result = subprocess.run([sys.executable, "-c", cmd], cwd=ROOT, capture_output=True,
                                        timeout=15, check=True, text=True)
                self.assertEqual(result.stdout.strip(), "[]")

    def test_role_commands_and_bundled_windows_icon(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            project = tomllib.load(handle)
        packages = project["tool"]["setuptools"]["package-data"]
        self.assertIn("skydivelight.png", packages["client.app.windows"])
        self.assertTrue((ROOT / "client/app/windows/skydivelight.png").is_file())
        self.assertEqual(project["project"]["scripts"]["skydivelight-x11"], "deployment.x11:main")
        result = subprocess.run([sys.executable, "-m", "deployment.x11", "--help"], cwd=ROOT,
                                timeout=15, capture_output=True, check=True, text=True)
        for flag in ("--share-video", "--allow-input", "--display", "--control-fd"):
            self.assertIn(flag, result.stdout)
        for role in ("client", "server"):
            self.assertEqual(project["project"]["scripts"]["skydivelight-" + role],
                             f"deployment.{role}:main")
            result = subprocess.run([sys.executable, "-m", f"deployment.{role}", "--help"], cwd=ROOT,
                                    timeout=15, capture_output=True, check=True, text=True)
            self.assertIn("--url", result.stdout)
        from deployment import client, server
        self.assertTrue(callable(client.launch))
        self.assertTrue(callable(server.serve_peer))

    def test_external_application_must_match_the_local_platform(self):
        from deployment.client import DesktopApplication, launch
        config = dict(client=dict(platform="macos", preflight=False), network={"host": "localhost"})
        devices, panel = Mock(), Mock()
        devices.return_value.initial_microphone.return_value = (), None
        devices.return_value.labels = ("测试目标", "Test display")
        app = DesktopApplication("macos", devices, panel)
        with patch("deployment.client.transport", return_value={}) as setup:
            with self.assertRaisesRegex(ValueError, "platform"):
                launch(config, application=DesktopApplication("linux", devices, panel))
            devices.assert_not_called()
            setup.assert_not_called()
            launch(config, application=app)
        panel.assert_called_once()
        self.assertIn(panel.call_args.kwargs["target_name"], devices.return_value.labels)
        devices.return_value.backend.assert_not_called()

    def test_local_registration_does_not_change_the_next_invocation(self):
        from deployment.client import DesktopApplication, launch
        from client.application import resolve_application
        mac = DesktopApplication("macos", Mock(), Mock())
        other = DesktopApplication("linux", Mock(), Mock())
        config = dict(client=dict(platform="macos", preflight=False), network={"host": "localhost"})
        with patch("deployment.client.transport", return_value={}), \
                patch("client.app.run_panel", side_effect=AssertionError):
            mac.devices.return_value.initial_microphone.return_value = (), None
            mac.devices.return_value.labels = ("测试目标", "Test display")
            launch(config, applications=(other, mac))
            mac.run_panel.assert_called_once()
            other.devices.assert_not_called()
            with self.assertRaisesRegex(ValueError, "native panel"):
                launch(config)
        for items in ((mac, mac), (DesktopApplication("windows", Mock(), Mock()),)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                resolve_application("macos", applications=items)
        with self.assertRaises(TypeError):
            resolve_application("macos", applications=("untrusted.path",))
        with self.assertRaises(ValueError):
            resolve_application("macos", application=mac, applications=(other,))
        with self.assertRaises(ValueError):
            DesktopApplication("untrusted.path", Mock(), Mock())

    def test_application_callbacks_cannot_cross_grants_or_enable_unapproved_sinks(self):
        from dataclasses import replace
        from client.app import callbacks_for, SessionView
        from tests.server.fakes import GRANT
        grant = replace(GRANT, overlay=False, audio=False)
        view = SessionView(grant)
        callbacks = callbacks_for(grant, view)
        self.assertIsNone(callbacks.speech_ack)
        self.assertIsNone(callbacks.show)
        self.assertIsNone(callbacks.bind_annotations)
        with self.assertRaises(PermissionError):
            callbacks_for(replace(grant, audio=True), view)

    def test_package_imports(self):
        allowed = {
            "client": {"shared"}, "server": {"shared", "inference"},
            "inference": set(), "shared": set(), "transport": {"shared"},
        }
        private = {"deployment", "evaluation", "benchmarks", "tests", "skydivelight_inference"}
        for owner, peers in allowed.items():
            for path in (ROOT / owner).rglob("*.py"):
                if "build" in path.parts:
                    continue
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.level == 0:
                        imports = [node.module]
                    elif isinstance(node, ast.Import):
                        imports = [it.name for it in node.names]
                    else:
                        continue
                    for name in imports:
                        package = name.split(".")[0]
                        self.assertNotIn(package, private, path)
                        if package in allowed and package != owner:
                            self.assertIn(package, peers, path)
                            if package == "inference":
                                self.assertEqual(name, "inference.api", path)
                        if package == "vllm":
                            self.assertEqual(path.parent, ROOT / "inference/vllm_backend", path)

    def test_ports_are_types_not_silent_success(self):
        for port in (Runtime, DesktopSession, ClientLink, ServerLink):
            with self.assertRaises(TypeError):
                port()
        self.assertIs(get_type_hints(Runtime.serve)["harness"], Harness)
        self.assertEqual(set(get_type_hints(Runtime.serve)),
                         {"grant", "link", "harness", "observer", "speech", "return"})
        self.assertIs(get_type_hints(DesktopSession.connect)["return"], ClientLink)
        for package in ("client.platform", "inference.runtime.cache",
                        "inference.runtime.history"):
            import_module(package)

    def test_action_keeps_original_scope_and_capture(self):
        frame = FrameRef(Scope("session", 4), 91, "capture", 800, 1920, 1080)
        action = Action("click1", 7, Basis("request", 3, frame), "click", "{}")
        with self.assertRaises(FrozenInstanceError):
            frame.seq = 92
        self.assertEqual(action.basis.frame.seq, 91)
        self.assertEqual((action.generation, action.basis.revision), (7, 3))


class Contracts(unittest.IsolatedAsyncioTestCase):
    async def test_public_api_one_turn_per_profile(self):
        for model in Model:
            backend = Controlled(model)
            engine = LocalEngine(backend)
            self.assertIsInstance(engine, Engine)
            cap = engine.capabilities
            self.assertTrue(cap.append_while_thinking)
            self.assertFalse(cap.reset_on_frame)
            self.assertFalse(cap.parsed_events or cap.interrupt_public_output or cap.prefill_handoff)
            self.assertFalse(cap.early_tool_commit or cap.stream_type or cap.stream_say)
            session = engine.session(SessionOptions(thinking=64))
            self.assertIsInstance(session, InferenceSession)
            async with session.turn([]) as turn:
                self.assertIsInstance(turn, Generation)
                update = turn.append("new instruction")
                backend.send("send", output([44], "stop", "skydivelight:continue:1"),
                             output([45], "stop"))
                events = [event async for event in turn]
                self.assertEqual([(e.revision, e.token_ids) for e in events],
                                 [(0, (44,)), (1, (45,))])
                self.assertEqual(update.status, "applied")
                self.assertTrue(turn.closed)
