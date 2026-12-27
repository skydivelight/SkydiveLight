"""Unauthenticated peers cannot query settings or negotiate rights via preferences."""
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import Mock, patch

from client.app.windows._panel import Panel
from client.app.preferences import ProfileSettings, threshold_choices
from client.session.offer import desktop_offer
from deployment.profiles import Profiles
from transport import Connection, RtcConfig, inspect_service, listen
from inference.api import Sampling
from inference.models import Model
from server.memory.window import Forecast, K, LongContext
from shared.protocol.desktop import DesktopCatalog, DesktopSupport
from shared.protocol.preferences import Preferences
from shared.wire import encode, decode
from tests.integration.test_deployment import SETTINGS, assemble
from tests.integration.test_windows_session import BOUNDS, GRANT, OPTIONS
from tests.rtc.credentials import contexts
from tests.server.fakes import MockEngine
from tests.windows_controls.test_app import Variable

DEFAULT = Preferences("QWEN", "zh", 1.5, True, "fixed", 128)
CATALOG = DesktopCatalog(DEFAULT, ("language", "early", "scale", "thinking"),
                  512, True, True, False, DesktopSupport(("windows",), ("short_js",)))
OFFER = desktop_offer(GRANT, (BOUNDS,), OPTIONS, voice_receipts=True)


class PreferencesTest(IsolatedAsyncioTestCase):
    def test_read_preferences_from_current_settings_directory(self):
        from client.app._store import ProfileStore
        with TemporaryDirectory() as tmp, patch.dict(os.environ, LOCALAPPDATA=tmp):
            current = Path(tmp) / "skydivelight" / "settings"
            self.assertEqual(str(ProfileStore(None).directory), str(current))
            current.mkdir(parents=True)
            (current / "public-local.json").write_text('{"language":"zh","game_mode":false}')
            from client.app.windows.options import WindowsOptions
            local, language = ProfileStore(None).read_local(WindowsOptions(game_mode=True), "en")
            self.assertEqual((local.game_mode, language), (False, "zh"))
            self.assertEqual(ProfileStore(tmp).directory, Path(tmp))

    def test_valid_saved_fields_apply_in_batches_and_invalid_values_are_independent(self):
        from client.app._store import ProfileStore
        from client.app.windows.options import WindowsOptions
        with TemporaryDirectory() as tmp:
            store = ProfileStore(tmp)
            store.local_path.write_text('{"manual_priority":false,"mapping":"vk","type_paste":false}')
            store.model_path(DEFAULT.model).write_text('{"hz":4,"scale":"1/2","early":false,"thinking":256}')
            with patch("client.app._store.replace", wraps=replace) as build:
                local, _ = store.read_local(WindowsOptions(), "zh")
                self.assertEqual(build.call_count, 1)
                saved = store.read_model(DEFAULT)
                self.assertEqual(build.call_count, 2)
            self.assertEqual((local.manual_priority, local.mapping, local.type_paste), (False, "vk", False))
            self.assertEqual(saved, {"scale": "1/2", "early": False, "thinking": 256})
            store.local_path.write_text('{"manual_priority":0,"mapping":"scan","type_paste":false}')
            store.model_path(DEFAULT.model).write_text('{"hz":4,"scale":"1/2","early":false,"thinking":0}')
            local, _ = store.read_local(WindowsOptions(), "zh")
            self.assertEqual((local.manual_priority, local.mapping, local.type_paste), (False, "scan", False))
            self.assertEqual(store.read_model(DEFAULT), {"scale": "1/2", "early": False})

    def test_observation_target_cannot_be_edited_or_overridden(self):
        with self.assertRaises(ValueError):
            replace(CATALOG, editable=CATALOG.editable + ("hz",))
        with TemporaryDirectory() as tmp:
            app = ProfileSettings(None, tmp, "zh")
            app.load(CATALOG)
            for hz in (0.5, 8.5):
                with self.subTest(hz=hz), self.assertRaises(PermissionError):
                    app.save(hz=hz)
                with self.assertRaises(PermissionError):
                    CATALOG.check(replace(DEFAULT, hz=hz))
            self.assertEqual(app.selected, DEFAULT)
            self.assertFalse(app.store.model_path(DEFAULT.model).exists())

    def test_device_and_policy_edit_validates_all_before_changing_any_choice(self):
        from types import SimpleNamespace
        first = SimpleNamespace(endpoint_id="a", name="first")
        second = SimpleNamespace(endpoint_id="b", name="second")
        with TemporaryDirectory() as tmp:
            p = ProfileSettings(None, tmp, "zh", devices=(first, second), microphone=first)
            p.load(CATALOG)
            with self.assertRaises(PermissionError):
                p.save(microphone=second, manual_priority=True, thinking=CATALOG.max_thinking + 1)
            self.assertIs(p.microphone, first)
            self.assertFalse(p.local.manual_priority)
            self.assertEqual(p.selected, DEFAULT)
            self.assertFalse(p.store.local_path.exists())
            p.save(microphone=second, manual_priority=True, thinking=320)
            self.assertEqual((p.microphone_key, p.local.manual_priority, p.selected.thinking), ("b", True, 320))
            p.microphone_key = "default"
            p.save(microphone=second)
            self.assertEqual(p.microphone_key, "b")
            p.devices = (first,)
            with self.assertRaises(ValueError):
                p.save(microphone=second)
            self.assertNotIn("microphone", p.store.local_path.read_text())
            self.assertEqual(json.loads(p.store.model_path(DEFAULT.model).read_text()), {"thinking": 320})

    def test_saved_language_survives_new_english_default(self):
        with TemporaryDirectory() as tmp:
            profile = ProfileSettings(None, tmp, "en")
            profile.load(CATALOG)
            self.assertEqual(profile.selected.language, "en")
            profile.save(language="zh")
            reopened = ProfileSettings(None, tmp, "en")
            self.assertEqual(reopened.language, "zh")
            reopened.load(replace(CATALOG, defaults=replace(DEFAULT, language="en")))
            self.assertEqual(reopened.selected.language, "zh")
            reopened.save(language="en")
            self.assertEqual(ProfileSettings(None, tmp, "zh").language, "en")

    def test_same_model_addresses_share_overrides_not_limits_or_other_defaults(self):
        with TemporaryDirectory() as tmp:
            routes = {"alpha": "QWEN", "beta": "QWEN"}
            app = ProfileSettings(None, tmp, "en", deployments=routes, deployment="alpha")
            app.load(CATALOG)
            app.save(thinking=448)
            self.assertEqual(json.loads(app.store.model_path(app.selected.model).read_text()), {"thinking": 448})
            second = replace(CATALOG, defaults=replace(DEFAULT, hz=1., thinking=320), max_thinking=384)
            app.switch("beta")
            app.load(second)
            self.assertEqual((app.selected.hz, app.selected.thinking), (1., 320))
            app.save(early=False)
            self.assertEqual(json.loads(app.store.model_path(app.selected.model).read_text()),
                             {"thinking": 448, "early": False})
            app.load(replace(second, defaults=replace(second.defaults, thinking=256)), keep_current=True)
            self.assertEqual((app.selected.hz, app.selected.thinking), (1., 256))
            app.switch("alpha")
            app.load(CATALOG)
            self.assertEqual((app.selected.hz, app.selected.thinking, app.selected.early), (DEFAULT.hz, 448, False))
            self.assertEqual(app.validate().endpoint, ("alpha", None))

    def test_reject_invalid_saved_settings_without_conversion(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "QWEN.json"
            path.write_text(json.dumps(dict(hz=4, thinking=-1, early="false", scale="legacy",
                                            language="zh", stream_type=False, unknown=True)))
            app = ProfileSettings(None, tmp, "en")
            app.load(replace(CATALOG, defaults=replace(DEFAULT, scale="auto")))
            self.assertEqual(app.selected, replace(DEFAULT, language="en", scale="auto"))
            app.save(thinking=256)
            self.assertEqual(json.loads(path.read_text()), {"thinking": 256})
            app.load(CATALOG)
            self.assertEqual(app.selected, replace(DEFAULT, language="en", thinking=256))

    def test_locked_preferences_and_layout_fallback_do_not_clobber_explicit_values(self):
        with TemporaryDirectory() as tmp:
            screen = ((0, 0, 1280, 720),)
            app = ProfileSettings(None, tmp, "en", layout=lambda: screen)
            app.load(CATALOG)
            app.save(early=DEFAULT.early, scale="1/1")
            screen = ((0, 0, 7680, 2160),)
            limited = replace(CATALOG, defaults=replace(DEFAULT, hz=2., early=False), editable=("scale", "thinking"))
            app.load(limited, keep_current=True)
            self.assertTrue(app.scale_changed)
            self.assertEqual(app.selected.hz, 2.)
            self.assertFalse(app.selected.early)
            app.save(thinking=256)
            with self.assertRaises(PermissionError):
                app.save(early=True)
            screen = ((0, 0, 1280, 720),)
            app.load(replace(CATALOG, defaults=replace(DEFAULT, hz=3., early=False)))
            self.assertEqual((app.selected.early, app.selected.scale), (DEFAULT.early, "1/1"))
            self.assertEqual(app.selected.hz, 3.)
            app.save(scale="fixed")
            app.load(replace(CATALOG, defaults=replace(DEFAULT, scale="auto")))
            self.assertEqual(app.selected.scale, "fixed")

    def test_offline_edits_never_touch_model_defaults_or_reenable_access(self):
        with TemporaryDirectory() as tmp:
            prefs = ProfileSettings(None, tmp, "en")
            prefs.save(mapping="vk", language="zh", action_protocol="short_js")
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["public-local.json"])
            with self.assertRaises(PermissionError):
                prefs.save(mapping="scan", thinking=384)
            self.assertEqual(prefs.local.mapping, "vk")
            with self.assertRaises(PermissionError):
                prefs.validate()
            prefs.load(CATALOG)
            prefs.save(thinking=320)
            before = prefs.store.model_path(prefs.selected.model).read_bytes()
            prefs.refresh()
            prefs.save(language="en", manual_priority=False)
            self.assertEqual(prefs.store.model_path(prefs.selected.model).read_bytes(), before)
            self.assertIsNone(prefs.catalog)
            prefs.load(CATALOG, keep_current=True)
            self.assertEqual((prefs.selected.thinking, prefs.selected.language), (320, "en"))
            self.assertFalse(prefs.validate().local.manual_priority)

    def test_local_language_is_independent_of_locked_model_language(self):
        with TemporaryDirectory() as tmp:
            prefs = ProfileSettings(None, tmp, "zh")
            prefs.load(replace(CATALOG, editable=()))
            prefs.save(language="en")
            self.assertEqual(prefs.language, "en")
            self.assertEqual(prefs.validate().selected.language, "zh")
            self.assertFalse(prefs.store.model_path(prefs.selected.model).exists())

    def test_streaming_comes_from_capabilities_not_old_user_files(self):
        with TemporaryDirectory() as tmp:
            app = ProfileSettings(None, tmp, "en")
            path = Path(tmp) / "QWEN.json"
            path.write_text('{"stream_type":false,"thinking":320}', encoding="utf8")
            old = replace(CATALOG, editable=CATALOG.editable + ("stream_type",))
            app.load(old)
            self.assertTrue(app.validate().selected.stream_type)
            self.assertEqual(app.selected.thinking, 320)
            app.save(type_paste=False, thinking=256)
            self.assertFalse(app.local.type_paste)
            self.assertNotIn("stream_type", path.read_text())
            with self.assertRaises(PermissionError):
                app.save(stream_type=False)
            app.load(replace(old, defaults=replace(DEFAULT, stream_type=False)))
            self.assertFalse(app.catalog.input)
            self.assertFalse(app.selected.stream_type)

    def test_extension_model_requires_pin_and_cannot_replace_local_settings(self):
        with TemporaryDirectory() as tmp:
            extra = replace(CATALOG, defaults=replace(DEFAULT, model="LOCAL"))
            app = ProfileSettings(None, tmp, "en")
            app.load(CATALOG)
            with self.assertRaises(PermissionError):
                app.load(extra)
            with self.assertRaises(PermissionError):
                app.validate()
            app = ProfileSettings(None, tmp, "en", deployments={"lab": "LOCAL"}, deployment="lab")
            app.load(extra)
            app.save(mapping="scan", thinking=256)
            self.assertEqual(app.store.model_path(app.selected.model).name, "model-LOCAL.json")
            self.assertFalse(app.store.local_path.samefile(app.store.model_path(app.selected.model)))
            self.assertEqual(app.validate().selected.model, "LOCAL")
            self.assertEqual(ProfileSettings(None, tmp, "en").local.mapping, "scan")
            with self.assertRaises(PermissionError):
                app.load(replace(extra, defaults=replace(DEFAULT, model="OTHER")))

    def test_auto_scale_follows_the_layout_and_preserves_manual_ratios(self):
        automatic = replace(CATALOG, defaults=replace(DEFAULT, scale="auto"))
        with TemporaryDirectory() as root:
            screen = ((0, 0, 3440, 1440),)
            app = ProfileSettings(None, root, "zh", layout=lambda: screen)
            app.load(CATALOG)
            self.assertNotIn("auto", app.scales)
            app.store.model_path(app.selected.model).write_text('{"scale":"legacy","thinking":256}')
            app.load(automatic)
            self.assertEqual((app.selected.scale, app.selected.thinking), ("auto", 256))
            self.assertIn("1472×616", app.scale_preview)
            app.save(scale="fixed")
            app.load(automatic)
            self.assertEqual(app.selected.scale, "fixed")
            app.save(scale="1/2")
            app.load(automatic)
            self.assertEqual(app.selected.scale, "1/2")
            app.save(scale="auto")
            screen = ((0, 0, 1080, 1920),)
            app.load(automatic)
            self.assertIn("720×1280", app.scale_preview)
            app.load(CATALOG)
            self.assertEqual(app.selected.scale, "fixed")
            self.assertNotIn("auto", app.scales)
            app.load(automatic)
            self.assertEqual(app.selected.scale, "auto")
            locked = replace(CATALOG, editable=())
            app.load(locked)
            self.assertEqual(app.selected, DEFAULT)

    async def test_compaction_settings_are_checked_per_model_and_per_grant(self):
        with TemporaryDirectory() as tmp:
            app = ProfileSettings(None, tmp, "zh")
            for model in Model:
                engine = MockEngine(model.value)
                engine.defaults = Sampling(reset_on_frame=False)

                @asynccontextmanager
                async def connector(target):
                    yield engine

                options = dict(settings=replace(SETTINGS, model=model), foreground=1,
                               background=1, scale="fixed")
                policy = dict(editable=["compaction"], compaction_thresholds=[64*K, 96*K, 128*K])
                profiles = Profiles(options, policy, {b"test"}, connector=connector)
                catalog = await profiles.probe(b"test")
                app.load(decode(encode(catalog)))
                self.assertIsNone(app.selected.compaction)
                self.assertEqual(threshold_choices(catalog, lambda zh, en: zh)["64K"], 64*K)
                self.assertIsNone(threshold_choices(catalog, lambda zh, en: en)["Default (384K)"])
                for rejected in (True, 0, -1, 64.0, "64K"):
                    with self.assertRaises(ValueError):
                        app.save(compaction=rejected)
                with self.assertRaises(PermissionError):
                    app.save(compaction=512*K)
                for n in catalog.thresholds:
                    app.save(compaction=n)
                    offer = decode(encode(replace(OFFER, preferences=app.selected)))
                    settings = profiles.resolve(offer)["settings"]
                    live = assemble(settings, engine=engine, bg=engine)
                    memory = live.harness.memory
                    self.assertEqual(memory.policy.threshold, n)
                    self.assertEqual(memory.policy.reserve, LongContext().reserve)
                    forecast = Forecast(memory.policy, clock=lambda: 0)
                    self.assertFalse(forecast.due(1, n-1))
                    self.assertTrue(forecast.due(2, n))
                    self.assertTrue(forecast.permits(memory.policy.handover))
                    self.assertFalse(forecast.permits(n))
                saved = ProfileSettings(None, tmp, "en")
                saved.load(catalog)
                self.assertEqual(saved.selected.compaction, 128*K)
                self.assertEqual(profiles.resolve(OFFER)["settings"].memory, LongContext())
                locked = replace(catalog, thresholds=(), editable=tuple(
                    key for key in catalog.editable if key != "compaction"))
                self.assertNotIn(b"compaction", encode(locked))
                self.assertNotIn(b"thresholds", encode(locked))
                with self.assertRaises(PermissionError):
                    locked.check(saved.selected)
                saved.load(locked)
                self.assertIsNone(saved.selected.compaction)
                saved.load(catalog)
                saved.save(compaction=None)
                self.assertNotIn(b"compaction", encode(replace(OFFER, preferences=saved.selected)))
                self.assertIs(profiles.resolve(replace(OFFER, preferences=saved.selected))["settings"].memory,
                              options["settings"].memory)
                app.save(compaction=64*K)
                disabled = Profiles(dict(options, background=None), policy, {b"test"}, connector=connector)
                self.assertNotIn("compaction", (await disabled.probe(b"test")).editable)
                with self.assertRaises(PermissionError):
                    disabled.resolve(replace(OFFER, preferences=app.selected))

    def test_compaction_cannot_exceed_configured_limits_or_weaken_wire_schema(self):
        import json
        for n in (False, 8*K, 512*K):
            with self.assertRaises(ValueError):
                LongContext().with_threshold(n)
        for key in ("thinking", "language", "model", "hz"):
            packet = json.loads(encode(CATALOG))
            del packet[2]["defaults"][key]
            with self.assertRaises(ValueError):
                decode(json.dumps(packet).encode())

    async def test_display_limits_match_preferences_and_offer(self):
        large = ((0, 0, 7680, 2160),)
        with TemporaryDirectory() as tmp:
            prefs = ProfileSettings(None, tmp, "zh", layout=lambda: large)
            prefs.load(CATALOG)
            self.assertNotIn("1/1", prefs.scales)
            self.assertIn("1/2", prefs.scales)
            with self.assertRaises(ValueError):
                prefs.save(scale="1/1")
            prefs.store.model_path(prefs.selected.model).write_text('{"scale":"1/1"}')
            prefs.load(CATALOG)
            self.assertTrue(prefs.scale_changed)
            self.assertEqual(prefs.selected.scale, "fixed")
            prefs.save(scale="1/2")
            self.assertFalse(prefs.scale_changed)
            catalog = replace(CATALOG, defaults=replace(DEFAULT, scale="1/1"), editable=())
            with self.assertRaises(ValueError):
                prefs.load(catalog)
        @asynccontextmanager
        async def connector(target):
            engine = MockEngine(SETTINGS.model.value)
            engine.defaults = Sampling(reset_on_frame=False)
            yield engine

        profiles = Profiles(dict(settings=SETTINGS, foreground=1, background=None, scale="fixed"),
                            dict(editable=["scale"], allow_input=True), {b"checked"}, connector=connector)
        checked = await profiles.probe(b"checked")
        offer = desktop_offer(replace(GRANT, audio=False), large, OPTIONS)
        with self.assertRaises(ValueError):
            profiles.validate(replace(offer, preferences=replace(checked.defaults, scale="1/1")))
        profiles.validate(replace(offer, preferences=replace(checked.defaults, scale="1/2")))

    async def test_refresh_failure_invalidates_both_catalog_and_stream_permissions(self):
        reachable = True

        @asynccontextmanager
        async def connector(target):
            if not reachable:
                raise ConnectionError("resident offline")
            engine = MockEngine(SETTINGS.model.value)
            engine.defaults = Sampling(reset_on_frame=False)
            yield engine

        profiles = Profiles(dict(settings=SETTINGS, foreground=1, background=None, scale="fixed"),
                            dict(allow_input=True), {b"checked"}, connector=connector)
        offer = replace(OFFER, grant=replace(GRANT, audio=False), voice_receipts=False)
        await profiles.probe(b"checked")
        profiles.validate(offer)
        reachable = False
        with self.assertRaises(ConnectionError):
            await profiles.probe(b"checked", refresh=True)
        with self.assertRaises(PermissionError):
            profiles.validate(offer)
        with self.assertRaises(ConnectionError):
            await profiles.probe(b"checked")
        reachable = True
        await profiles.probe(b"checked")
        profiles.validate(offer)

    async def test_missing_dependencies_are_not_advertised(self):
        profiles = Profiles(dict(cli=Mock(executable="nonexistent-skydivelight-codex")),
                            {"asr_socket": __file__}, {b"listed"}, connector=None)
        with self.assertRaises(FileNotFoundError):
            await profiles.probe(b"listed")
        self.assertFalse(profiles.audio_available())
        with self.assertRaises(PermissionError):
            profiles.validate(OFFER)

    def test_separate_models_locks_fallback_and_bilingual_selection(self):
        with TemporaryDirectory() as root:
            app = ProfileSettings(None, root, "zh")
            app.load(CATALOG)
            app.save(language="en", early=False, scale="1/2", thinking=320)
            expected = app.selected
            with self.assertRaises(PermissionError):
                app.save(thinking=CATALOG.max_thinking + 1)
            app.load(replace(CATALOG, defaults=replace(DEFAULT, model="DEEPSEEK")))
            self.assertEqual(app.selected.language, "en")
            self.assertEqual(app.selected.thinking, DEFAULT.thinking)
            app.save(thinking=256)
            opened = ProfileSettings(None, root, "zh")
            opened.load(CATALOG)
            self.assertEqual(opened.selected, expected)
            opened.load(replace(CATALOG, editable=("language",)))
            self.assertEqual(opened.selected, replace(DEFAULT, language="en"))
            with self.assertRaises(PermissionError):
                opened.save(early=False)
            (Path(root) / "QWEN.json").write_text("invalid")
            opened.load(CATALOG)
            self.assertEqual(opened.selected, replace(DEFAULT, language="en"))
            for value in (CATALOG, replace(OFFER, preferences=expected)):
                self.assertEqual(decode(encode(value)), value)

    def test_interrupted_local_replace_keeps_previous_choices_and_no_partial_file(self):
        with TemporaryDirectory() as tmp:
            settings = ProfileSettings(None, tmp, "en")
            settings.save(language="zh")
            with patch.object(Path, "replace", side_effect=PermissionError):
                settings.save(language="en")
            self.assertTrue(settings.unsaved)
            self.assertEqual(ProfileSettings(None, tmp, "en").language, "zh")
            self.assertEqual(list(Path(tmp).iterdir()), [settings.store.local_path])

    def test_closed_probe_loop_cannot_leave_a_pending_check(self):
        with TemporaryDirectory() as tmp:
            loop = asyncio.new_event_loop()
            loop.close()
            probe = Mock()
            settings = ProfileSettings(probe, tmp, "en", loop=loop)
            self.assertTrue(settings.poll())
            self.assertTrue(settings.failed)
            self.assertFalse(settings.pending)
            self.assertFalse(settings.warm)
            self.assertIsNone(settings.catalog)
            probe.assert_not_called()

    async def test_switch_and_cancel_interrupt_an_independent_probe_thread(self):
        from threading import Event
        entered, cancelled = Event(), Event()

        async def probe(endpoint, *, warm):
            if endpoint[0] == "first":
                entered.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.set()
                    return CATALOG  # a late success must never validate the new route
            return replace(CATALOG, defaults=replace(DEFAULT, model="DEEPSEEK"))

        with TemporaryDirectory() as tmp:
            settings = ProfileSettings(probe, tmp, "en", deployment="first",
                                       deployments={"first": "QWEN", "second": "DEEPSEEK"})
            self.addCleanup(settings.cancel_probe)
            settings.poll()
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            settings.switch("second")
            self.assertTrue(await asyncio.to_thread(cancelled.wait, 2))
            async with asyncio.timeout(3):
                while not settings.poll():
                    await asyncio.sleep(.01)
            self.assertEqual(settings.validate().selected.model, "DEEPSEEK")
            self.assertFalse(settings.pending)

    async def test_panel_preflight_never_grants_or_carries_rights(self):
        results = [None, CATALOG]
        async def probe(endpoint, *, warm):
            return results.pop(0)
        with TemporaryDirectory() as tmp:
            prefs = ProfileSettings(probe, tmp, "zh")
            tk, windows, start = Mock(), Mock(), Mock()
            tk.BooleanVar = Variable
            windows.wake_requested.return_value = False
            panel = Panel(Mock(), tk, Mock(), windows, start, "Test", "Example", None, "zh",
                          settings=prefs)
            panel.authorize()
            self.assertIsNone(panel.view)
            async with asyncio.timeout(3):
                while not prefs.failed:
                    panel.tick()
                    await asyncio.sleep(.01)
                prefs.refresh()
                while not prefs.catalog:
                    panel.tick()
                    await asyncio.sleep(.01)
            self.assertEqual(prefs.selected, DEFAULT)
            self.assertEqual(panel.page, "home")
            self.assertNotIn("permission", panel.pages)
            panel._navigate("settings")
            prefs.load(replace(CATALOG, input=False))
            panel._navigate("home")
            self.assertFalse(panel._available_features()["input"])
            panel._navigate("settings")
            panel._change("language", "en")
            self.assertFalse(panel.zh or panel._available_features()["input"])
            start.assert_not_called()

    def test_invalid_server_menu_is_not_coerced_to_valid_hints(self):
        from server.runtime.policy import _thinking_choices
        self.assertEqual(_thinking_choices({"suggested_thinking": [256, 512]}, 128, 64), (64,))
        for bad in ([True], [float("nan")], [], [1.2], [False], [0], [1] * 65):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _thinking_choices({"suggested_thinking": bad}, 128, 1)

    async def test_probe_is_cached_never_starts_inference_and_changes_only_one_grant(self):
        engine = MockEngine(SETTINGS.model.value)
        engine.defaults = Sampling(reset_on_frame=False)
        probes = []
        @asynccontextmanager
        async def connector(target):
            probes.append(target)
            yield engine
        options = dict(foreground="selected", background=None, settings=SETTINGS, scale="fixed")
        policy = dict(editable=["language", "early", "scale", "thinking"],
                      max_thinking=512, allow_input=True,
                      suggested_thinking=[128, 32, 2048])
        cases = Profiles(options, policy, {b"selected"}, connector=connector)
        with self.assertRaises(PermissionError):
            await cases.probe(b"other")
        self.assertFalse(probes)
        first, second = await asyncio.gather(*(cases.probe(b"selected") for _ in range(2)))
        self.assertEqual(probes, ["selected"])
        self.assertEqual(first, second)
        self.assertNotIn("hz", first.editable)
        self.assertEqual(first.suggested_thinking, (32, 128))
        self.assertFalse(engine.sessions)
        self.assertEqual(first.defaults, replace(DEFAULT, language="en"))
        self.assertFalse(first.audio or first.overlay)
        prefs = replace(DEFAULT, language="zh", early=False, scale="1/2", thinking=320)
        changed = cases.resolve(replace(OFFER, preferences=prefs))
        self.assertEqual(changed["settings"].language, "zh")
        self.assertEqual(changed["settings"].cadence.hz, SETTINGS.cadence.hz)
        self.assertFalse(changed["settings"].cadence.early)
        self.assertEqual(changed["settings"].sampling.thinking, 320)
        self.assertEqual(changed["scale"], "1/2")
        self.assertEqual(cases.resolve(OFFER)["settings"], SETTINGS)
        for bad in (replace(DEFAULT, hz=1.), replace(DEFAULT, hz=6.), replace(DEFAULT, thinking=600),
                    replace(DEFAULT, model="DEEPSEEK")):
            with self.assertRaises(PermissionError):
                cases.resolve(replace(OFFER, preferences=bad))

    @skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY"), "requires RTC")
    async def test_mtls_inspection_requires_identity_and_never_creates_peer(self):
        tls, server, identity, _ = contexts(self)
        config = RtcConfig(os.environ["SKYDIVELIGHT_RTC_LIBRARY"], bind_address="127.0.0.1", timeout=6)
        inspected = []
        async def check(der):
            if der != identity or not inspected:
                raise PermissionError
            return CATALOG
        offer = replace(OFFER, preferences=DEFAULT)
        listener = await listen(host="127.0.0.1", port=0, tls=server, config=config, inspect=check,
                                authorize=lambda cert, item: item == offer and cert == identity)
        self.addAsyncCleanup(listener.close)
        params = dict(host="127.0.0.1", port=listener.port, tls=tls,
                      server_hostname="localhost", config=config)
        with self.assertRaises(PermissionError):
            await inspect_service(**params)
        inspected.append(True)
        self.assertEqual(await inspect_service(**params), CATALOG)
        self.assertFalse(listener._epochs or listener._active or listener._peers)
        warm = Connection(**params)
        self.addAsyncCleanup(warm.close)
        self.assertEqual(await warm.inspect(warm=True), CATALOG)
        self.assertFalse(listener._epochs or listener._active or listener._peers)
        prepared = warm._prepared[1]
        self.assertEqual(await warm.inspect(warm=True), CATALOG)
        self.assertIs(warm._prepared[1], prepared)
        client = await warm.connect(offer)
        self.assertIs(client._control, prepared)
        self.assertIsNone(warm._prepared)
        self.addAsyncCleanup(client.close)
        accepted, peer = await listener.accept()
        self.addAsyncCleanup(peer.close)
        self.assertEqual(accepted, offer)

    def test_microphone_follows_default_only_before_consent(self):
        from client.platform.windows.capture.device import Microphone
        from client.session.options import check_microphone
        one = Microphone("one", "Desk", True)
        two = Microphone("two", "USB", False)
        devices = [one, two]
        with TemporaryDirectory() as tmp:
            app = ProfileSettings(None, tmp, "zh", list_devices=lambda: devices,
                                  microphone_key="default")
            self.assertTrue(app.refresh_devices())
            self.assertEqual(app.microphone, one)
            devices[:] = [replace(one, default=False), replace(two, default=True)]
            self.assertTrue(app.refresh_devices())
            self.assertEqual(app.microphone.endpoint_id, "two")
            app.save(microphone=devices[0])
            consent = app.microphone
            devices[:] = [devices[1]]
            with self.assertRaises(PermissionError):
                check_microphone(consent, devices)
            self.assertTrue(app.refresh_devices())
            self.assertIsNone(app.microphone)
            devices.append(one)
            self.assertTrue(app.refresh_devices())
            self.assertEqual(app.microphone, one)
            check_microphone(app.microphone, devices)

    def test_device_preferences_are_local_and_grants_are_never_stored(self):
        from client.platform.windows.capture.device import Microphone
        one, two = Microphone("secret1", "mic", False), Microphone("secret2", "mic", True)
        with TemporaryDirectory() as tmp:
            app = ProfileSettings(None, tmp, "zh", devices=(one, two))
            app.load(CATALOG)
            self.assertIsNone(app.microphone)
            app.save(microphone=one)
            app.save(mapping="scan", manual_priority=False, type_paste=False,
                     warm_check=False, transport="source")
            self.assertIs(app.microphone, one)
            with self.assertRaises(ValueError):
                app.save(microphone=replace(two, endpoint_id="other"))
            with self.assertRaises(ValueError):
                app.save(mapping="unsafe")
            other = ProfileSettings(None, tmp, "zh", devices=(two,))
            other.load(CATALOG)
            self.assertEqual(other.local, app.local)
            self.assertIsNone(other.microphone)
            self.assertNotIn("secret", other.store.local_path.read_text())
            self.assertFalse(other.store.model_path(other.selected.model).exists())
            other.save(thinking=256)
            self.assertNotIn("mapping", other.store.model_path(other.selected.model).read_text())
            self.assertNotIn(b"manual_priority", encode(replace(CATALOG, defaults=other.selected)))

    async def test_input_capability_accounts_for_stream_name_and_kind_filters(self):
        @asynccontextmanager
        async def connector(target):
            engine = MockEngine()
            engine.defaults = Sampling(reset_on_frame=False)
            yield engine

        for protocols, names, kinds, allowed in (
                (["short_js"], ("js",), ("action",), False),
                (["short_js"], ("js",), ("type",), True),
                (["short_js"], (), None, False),
                (["short_js"], ("js",), None, True)):
            settings = replace(SETTINGS, sampling=replace(
                SETTINGS.sampling, stream_names=names, stream_kinds=kinds))
            opts = dict(settings=settings, foreground=1, background=None, scale="fixed")
            policy = dict(allow_input=True, action_protocols=protocols)
            profiles = Profiles(opts, policy, {b"fixture"}, connector=connector)
            catalog = await profiles.probe(b"fixture")
            self.assertEqual((catalog.input, catalog.defaults.stream_type), (allowed, allowed))

    async def test_switches_are_negotiated_and_per_grant(self):
        from inference.models import Model
        for model in Model:
            engine = MockEngine(model.name.lower())
            engine.defaults = Sampling(reset_on_frame=False)

            @asynccontextmanager
            async def connector(target):
                yield engine

            opts = dict(settings=replace(SETTINGS, model=model), foreground=1,
                        background=None, scale="fixed")
            policy = dict(editable=["stream_type", "early_voice", "show_progress", "reset_on_frame"])
            profiles = Profiles(opts, policy, {b"test"}, connector=connector)
            caps = await profiles.probe(b"test")
            self.assertNotIn("reset_on_frame", caps.editable)
            self.assertFalse(caps.defaults.reset_on_frame)
            self.assertNotIn("stream_type", caps.editable)
            with self.assertRaises(PermissionError):
                profiles.resolve(replace(OFFER, preferences=replace(caps.defaults, stream_type=False)))
            prefs = replace(caps.defaults, show_progress=False, early_voice=False)
            chosen = profiles.resolve(replace(OFFER, preferences=prefs))["settings"]
            self.assertTrue(chosen.actions.stream_type)
            self.assertEqual(chosen.actions.type_paste, SETTINGS.actions.type_paste)
            self.assertFalse(chosen.actions.show_progress or chosen.early_voice)
            self.assertFalse(chosen.sampling.reset_on_frame)
            self.assertTrue(profiles.resolve(OFFER)["settings"].actions.stream_type)
            with self.assertRaises(PermissionError):
                caps.check(replace(prefs, reset_on_frame=True))
            with self.assertRaises(ValueError):
                replace(prefs, stream_type=1)
