"""skydivelight. AppKit owns the main loop and the only path to a new grant."""
import asyncio
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path

import AppKit as A
import Quartz as Q
import objc

from client.app import desktop_worker
from client.app._status import _end_message
from client.app.approval import Pending
from client.app.preferences import speech_choices, threshold_choices
from client.input.contract import TargetChanged
from client.platform.macos.bridge import library_path, microphones, native
from client.platform.macos.geometry import Target, displays, windows
from shared.protocol.failures import HandshakeRejected
from shared.protocol.geometry import valid_scales
from shared.protocol.preferences import MODELS, model_label
from .access import AccessWindow, request_control
from .choices import DIRECT, Choices, restore_preferences, target_key
from .language import LANGUAGES, Interface, preference, resolve, save_preference
from .overlay import Overlay
from .session import MacController, focus_selected_window


class Background(A.NSView):
    def drawRect_(self, rect):
        A.NSColor.windowBackgroundColor().set()
        A.NSRectFill(rect)
        A.NSColor.controlBackgroundColor().set()
        A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            ((16, 77), (458, 122)), 12, 12).fill()
        A.NSColor.separatorColor().set()
        for y in (562, 358):
            A.NSRectFill(((24, y), (442, .5)))


def put(menu, title, action, owner, key=""):
    item = menu.addItemWithTitle_action_keyEquivalent_(title, action, key)
    item.setTarget_(owner)
    return item


class Panel(A.NSObject):
    target_missing = False

    @objc.python_method
    def setup(self, loop, config, factory, reader, path=None):
        self.factory, self.reader = factory, reader
        self.saved = Choices()
        self.defaults = A.NSUserDefaults.standardUserDefaults()
        self.language_choice = preference(self.defaults)
        self.ui = Interface(resolve(self.language_choice, A.NSLocale.preferredLanguages()))
        self.config_path = None
        self.loop, self.view, self.layer = loop, None, None
        self.manager = self.probe = self.catalog = None
        self.quitting = False
        self.stop_requested = False
        self.preferences = None
        self.controller = MacController(loop, self.saved.path.parent)
        self.choices = []
        self.access_window = None
        self.window = win = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((0, 0), (490, 644)), A.NSWindowStyleMaskTitled | A.NSWindowStyleMaskClosable |
            A.NSWindowStyleMaskMiniaturizable, A.NSBackingStoreBuffered, False)
        win.setTitle_("skydivelight")
        win.setContentView_(Background.alloc().initWithFrame_(((0, 0), (490, 644))))
        win.setReleasedWhenClosed_(False)
        win.center()
        win.setDelegate_(self)
        icon = A.NSImageView.alloc().init()
        source = A.NSImage.alloc().initWithContentsOfFile_(str(library_path("skydivelight.icns")))
        icon.setImage_(source or A.NSApp.applicationIconImage())
        icon.setImageScaling_(A.NSImageScaleProportionallyUpOrDown)
        self.add(icon, 18, 13, 56, 56)
        self.label("skydivelight", "skydivelight", 80, 15, 136, 21, True)
        self.label("macOS", "macOS", 81, 47, 130, 12)
        self.languageButton = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            ((0, 0), (52, 30)), True)
        self.add(self.languageButton, 218, 26, 50, 30)
        self.ui.bind(self.languageButton.setToolTip_, "界面语言", "Interface language")
        self.ui.bind(self.languageButton.setAccessibilityLabel_, "界面语言", "Interface language")
        self.openButton = self.button("打开配置…", "Open Config…", "choose:", 350, 26, 118)
        self.directButton = self.button("直接输入", "Direct", "direct:", 268, 26, 82)
        self.ui.bind(self.directButton.setToolTip_, "退出当前配置，直接输入服务器地址。",
                     "Leave this configuration and enter the server address directly.")
        self.choices.append(self.directButton)
        self.label("服务器", "Server", 25, 101, 100)
        self.route = self.popup(128, 95, 224, "changed:")
        self.address = self.add(A.NSTextField.alloc().init(), 130, 98, 217, 24)
        self.ui.bind(self.address.setPlaceholderString_, "主机名或 IP，默认端口 7443", "Host or IP (default port 7443)")
        self.address.setBezelStyle_(A.NSTextFieldRoundedBezel)
        self.address.setDelegate_(self)
        self.address.setTarget_(self)
        self.address.setAction_("inspect:")
        self.address.cell().setUsesSingleLineMode_(True)
        self.ui.bind(self.address.setToolTip_, "输入桌面服务地址，例如 desktop.example.org:7443。默认端口为 7443。",
                     "Enter a server address such as desktop.example.org:7443. The default port is 7443.")
        self.choices.append(self.address)
        self.inspectButton = self.button("检查连接", "Check", "inspect:", 352, 94, 115)
        self.label("模型", "Model", 25, 141, 95)
        self.model = self.popup(128, 135, 224, "modelChanged:")
        self.options = self.button("会话设置…", "Settings…", "settings:", 352, 134, 115)
        self.info = self.label("", "", 25, 171, 442, 12)
        self.label("共享范围", "Share", 25, 213, 95)
        self.target = self.popup(128, 207, 263, "targetChanged:")
        self.refresh = self.button("刷新", "Refresh", "refresh:", 389, 206, 79)
        self.label("缩放", "Scale", 25, 253, 95)
        self.scale = self.popup(128, 247, 339, "selection:")
        self.label("会话选项", "Options", 25, 298, 88, 15, True)
        self.button("系统权限…", "Permissions…", "showAccess:", 115, 289, 113)
        self.remember = self.check("保存连接与设置", "Save connection and settings", 238, 296, 220)
        self.ui.bind(self.remember.setToolTip_, "下次检查连接并恢复设置和目标。不保存设备权限。取消勾选会清除已保存的设置。",
                     "Restore connection, settings and target on launch. No permissions are saved. Uncheck to clear.")
        self.label("开始即共享所选画面", "Start shares this target", 25, 335, 200, 12)
        self.input = self.check("键盘与鼠标控制", "Keyboard and mouse control", 238, 335, 230)
        self.mic = self.check("麦克风", "Microphone", 25, 372, 120)
        self.device = self.popup(132, 365, 335, "selection:")
        self.overlay = self.check("模型字幕与批注", "Captions and annotations", 25, 409, 195)
        self.paste = self.check("允许长文本使用剪贴板", "Use clipboard for long text", 238, 409, 230)
        self.status = self.label("", "", 30, 455, 432, 14, True)
        self.detail = self.label("", "", 30, 483, 432, 12)
        self.keys = self.label("", "", 30, 511, 432, 12)
        self.voice = self.label("", "", 30, 535, 432, 12)
        self.start = self.button("开始会话", "Start Session", "begin:", 17, 585, 147)
        self.start.setBezelColor_(A.NSColor.controlAccentColor())
        self.pause = self.button("暂停输入", "Pause Input", "pause:", 170, 585, 145)
        self.stop = self.button("停止", "Stop", "stop:", 321, 585, 149)
        self.stop.setBezelColor_(A.NSColor.systemRedColor())
        self.tray = A.NSStatusBar.systemStatusBar().statusItemWithLength_(A.NSVariableStatusItemLength)
        self.tray.button().setTitle_("skydivelight")
        self.build_menus()
        A.NSNotificationCenter.defaultCenter().addObserver_selector_name_object_(
            self, "localeChanged:", A.NSCurrentLocaleDidChangeNotification, None)
        self.targets, self.mics = [], ()
        self.configure(config, path)
        if self.remember.state() and self.manager:
            self.inspect_(None)
        self.timer = A.NSTimer.timerWithTimeInterval_target_selector_userInfo_repeats_(
            .08, self, "tick:", None, True)
        A.NSRunLoop.mainRunLoop().addTimer_forMode_(self.timer, A.NSRunLoopCommonModes)
        self.show_(None)

    @objc.python_method
    def build_menus(self):
        tr = self.ui
        languages = A.NSMenu.alloc().initWithTitle_(tr("界面语言", "Interface Language"))
        for index, name in enumerate((tr("跟随系统", "Use System Language"), "简体中文", "English")):
            entry = put(languages, name, "changeLanguage:", self)
            entry.setTag_(index)
            entry.setState_(int(LANGUAGES[index] == self.language_choice))
        popup = languages.copy()
        icon = popup.insertItemWithTitle_action_keyEquivalent_atIndex_("", None, "", 0)
        icon.setImage_(A.NSImage.imageWithSystemSymbolName_accessibilityDescription_("globe", languages.title()))
        self.languageButton.setMenu_(popup)
        menu = A.NSMenu.alloc().init()
        put(menu, tr("显示 skydivelight", "Show skydivelight"), "show:", self)
        put(menu, tr("系统权限…", "Permissions…"), "showAccess:", self)
        menu.addItemWithTitle_action_keyEquivalent_(languages.title(), None, "").setSubmenu_(languages)
        put(menu, tr("暂停或恢复输入", "Pause or Resume Input"), "pause:", self)
        put(menu, tr("取消待确认的语音改令", "Discard Pending Voice Edit"), "cancelEdit:", self)
        put(menu, tr("切换麦克风", "Toggle Microphone"), "audio:", self)
        put(menu, tr("停止", "Stop"), "stop:", self)
        put(menu, tr("退出 skydivelight", "Quit skydivelight"), "quit:", self, "q")
        self.tray.setMenu_(menu)
        bar = A.NSMenu.alloc().init()
        bar.addItemWithTitle_action_keyEquivalent_("skydivelight", None, "").setSubmenu_(menu.copy())
        edit = A.NSMenu.alloc().initWithTitle_(tr("编辑", "Edit"))
        for title, selector, key in ((tr("剪切", "Cut"), "cut:", "x"), (tr("复制", "Copy"), "copy:", "c"),
                                     (tr("粘贴", "Paste"), "paste:", "v"), (tr("全选", "Select All"), "selectAll:", "a")):
            put(edit, title, selector, None, key)
        bar.addItemWithTitle_action_keyEquivalent_(tr("编辑", "Edit"), None, "").setSubmenu_(edit)
        A.NSApp.setMainMenu_(bar)

    def changeLanguage_(self, sender):
        self.language_choice = LANGUAGES[sender.tag()]
        save_preference(self.defaults, self.language_choice)
        self.apply_language()

    def localeChanged_(self, notification):
        if self.language_choice == "system" and self.ui.language != resolve("system", A.NSLocale.preferredLanguages()):
            self.apply_language()

    @objc.python_method
    def apply_language(self):
        language = resolve(self.language_choice, A.NSLocale.preferredLanguages())
        if language != self.ui.language:
            self.ui.switch(language)
            if None in self.model_ids:
                self.model.itemAtIndex_(self.model_ids.index(None)).setTitle_(self.ui("服务端默认", "Server default"))
            for index, target in enumerate(self.targets):
                self.target.itemAtIndex_(index).setTitle_(self.target_title(index, target))
            if self.view:
                self.render_session(self.view.snapshot())
        self.build_menus()

    @objc.python_method
    def add(self, item, x, y, width, height):
        item.setFrame_(((x, 644-y-height), (width, height)))
        self.window.contentView().addSubview_(item)
        return item

    @objc.python_method
    def label(self, zh, en, x, y, width, size=13, bold=False):
        item = A.NSTextField.labelWithString_("")
        if zh:
            self.ui.bind(item.setStringValue_, zh, en)
        item.setFont_((A.NSFont.boldSystemFontOfSize_ if bold else A.NSFont.systemFontOfSize_)(size))
        if size <= 12:
            item.setTextColor_(A.NSColor.secondaryLabelColor())
        item.setLineBreakMode_(A.NSLineBreakByTruncatingTail)
        return self.add(item, x, y, width, size+9)

    @objc.python_method
    def button(self, zh, en, action, x, y, width):
        item = A.NSButton.buttonWithTitle_target_action_("", self, action)
        self.ui.bind(item.setTitle_, zh, en)
        return self.add(item, x, y, width, 32)

    @objc.python_method
    def check(self, zh, en, x, y, width):
        item = A.NSButton.checkboxWithTitle_target_action_("", self, "permission:")
        self.ui.bind(item.setTitle_, zh, en)
        self.choices.append(item)
        return self.add(item, x, y, width, 20)

    @objc.python_method
    def popup(self, x, y, width, action=None):
        item = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(((0, 0), (width, 30)), False)
        if action:
            item.setTarget_(self)
            item.setAction_(action)
        self.choices.append(item)
        return self.add(item, x, y, width, 30)

    @objc.python_method
    def set_busy(self, active):
        for choice in [*self.choices, self.openButton, self.refresh]:
            choice.setEnabled_(not active)
        self.remember.setEnabled_(not active and bool(self.config_path or self.direct_mode or self.saved.data))
        self.model.setEnabled_(not active and len(self.model_ids) > 1)
        self.stop.setEnabled_(active)
        self.pause.setEnabled_(active)
        self.start.setEnabled_(not active and bool(self.catalog and self.targets and self.scale.numberOfItems()))
        self.inspectButton.setEnabled_(not active and self.manager is not None)
        self.options.setEnabled_(not active and self.catalog is not None)
        if not active:
            for box in [self.input, self.mic, self.overlay, self.paste]:
                box.setState_(0)
                box.setEnabled_(False)
            self.ui.bind(self.pause.setTitle_, "暂停输入", "Pause Input")
            self.tray.button().setTitle_("skydivelight")
            self.ui.bind(self.keys.setStringValue_, "停止快捷键将在会话启动时注册。",
                         "Stop shortcuts become available when the session starts.")

    def choose_(self, sender):
        if self.view:
            return
        panel = A.NSOpenPanel.openPanel()
        panel.setAllowedFileTypes_(["toml"])
        if panel.runModal() == A.NSModalResponseOK:
            try:
                path = Path(panel.URL().path()).resolve()
                self.configure(None, path)
            except Exception:
                self.ui.bind(self.info.setStringValue_, "无法读取配置文件，请检查路径和格式。",
                             "Cannot read the configuration. Check the file path and format.")

    def direct_(self, sender):
        if self.view:
            return
        self.configure(None, restore=False)
        self.window.makeFirstResponder_(self.address)

    @objc.python_method
    def configure(self, config, path=None, *, restore=True):
        self.direct_mode = config is None and path is None
        self.model_ids = ()
        self.changed_(None)
        self.route.removeAllItems()
        self.manager = self.config_path = self.requested_model = None
        self.remember.setState_(0)
        self.directButton.setHidden_(self.direct_mode)
        try:
            if config is None and path is not None:
                config = self.reader(path)
            if self.direct_mode:
                manager = self.factory.direct(self.saved.path.parent)
            else:
                manager = self.factory(config)
            self.routes = list(manager.routes)
            named = None not in manager.routes
            self.route.setHidden_(not named)
            self.address.setHidden_(named)
            self.address.setEditable_(not named)
            for name, dest in manager.routes.items():
                self.route.addItemWithTitle_(name or dest.location.authority)
            self.route.selectItemAtIndex_(self.routes.index(manager.app.get("deployment")))
            if path:
                self.config_digest = sha256(path.read_bytes()).hexdigest()
                self.config_path = path
            elif self.direct_mode:
                self.config_digest = DIRECT
            previous = self.saved.data
            resume = restore and self.saved.matches(path, self.direct_mode)
            if resume and previous.get("route") in self.routes:
                self.route.selectItemAtIndex_(self.routes.index(previous["route"]))
                self.remember.setState_(1)
            destination = manager.routes[self.routes[self.route.indexOfSelectedItem()]]
            address = "" if self.direct_mode else destination.location.authority
            if self.remember.state():
                if not named and isinstance(previous.get("address"), str):
                    address = previous["address"]
                if not destination.model and previous.get("requested_model") in MODELS:
                    self.requested_model = previous["requested_model"]
            self.address.setStringValue_(address)
            self.manager = manager
            self.show_models((), self.requested_model or destination.model)
            self.refresh_(None)
            if self.direct_mode:
                self.ui.bind(self.info.setStringValue_, "输入服务器地址，检查连接。",
                             "Enter the server address and check the connection.")
            else:
                self.ui.bind(self.info.setStringValue_, "配置已载入，请检查连接。",
                             "Configuration loaded. Click Check to test the connection.")
        except Exception as exc:
            self.manager = self.config_path = None
            self.directButton.setHidden_(False)
            self.remember.setState_(0)
            self.routes, self.targets, self.mics = [], [], ()
            self.model_ids = ()
            for menu in (self.route, self.model, self.target, self.device):
                menu.removeAllItems()
            self.address.setStringValue_("")
            self.set_busy(False)
            for item in (self.route, self.address, self.refresh, self.target, self.device, self.scale):
                item.setEnabled_(False)
            if self.direct_mode:
                self.ui.bind(self.info.setStringValue_, "无法恢复连接。请选「直接输入」填写地址，或打开配置文件。",
                             "Cannot restore connection. Choose Direct to enter an address or open a configuration file.")
            elif isinstance(exc, OSError):
                self.ui.bind(self.info.setStringValue_, "无法读取配置，请检查文件路径和访问权限。",
                             "Cannot read configuration. Check the file path and permissions.")
            else:
                self.ui.bind(self.info.setStringValue_, "配置无效，请检查 TOML 格式和设置。",
                             "Invalid configuration. Check the TOML syntax and settings.")
            self.ui.bind(self.detail.setStringValue_, "请重新打开配置，或点「直接输入」使用默认设置。",
                         "Open a configuration or choose Direct to use defaults.")
            return
        self.set_busy(False)

    @objc.python_method
    def show_models(self, models, selected):
        self.model.removeAllItems()
        self.model_ids = tuple(models)
        if selected and selected not in models:
            self.model_ids += (selected,)
        if not selected or (self.requested_model and not models and not self.catalog):
            self.model_ids = (None, *self.model_ids)
        for item in self.model_ids:
            self.model.addItemWithTitle_(model_label(item) if item else self.ui("服务端默认", "Server default"))
        self.model.selectItemAtIndex_(self.model_ids.index(selected))
        self.model.setEnabled_(len(self.model_ids) > 1 and not self.view)

    def modelChanged_(self, sender):
        if self.view or not self.manager:
            return
        self.requested_model = self.model_ids[self.model.indexOfSelectedItem()]
        self.inspect_(sender)

    def controlTextDidChange_(self, notification):
        if notification.object() is self.address and not self.view and self.manager:
            self.changed_(self.address)

    def changed_(self, sender):
        if self.probe:
            self.probe.cancel()
        if self.manager and (self.catalog or self.probe):
            asyncio.run_coroutine_threadsafe(self.manager.close(), self.loop)
        self.catalog = self.probe = self.preferences = self.connection = None
        self.overlay_choice = None
        if sender is self.address or sender is self.route:
            self.requested_model = None
            route = self.routes[self.route.indexOfSelectedItem()]
            self.show_models((), self.manager.routes[route].model)
        self.ui.bind(self.status.setStringValue_, "未连接",
                     "Disconnected")
        self.ui.bind(self.detail.setStringValue_, "连接前会再次核对模型、共享范围和权限。",
                     "skydivelight will recheck the model, sharing scope and permissions.")
        self.ui.bind(self.info.setStringValue_, "请检查所选连接。",
                     "Check the selected server.")
        self.scale.removeAllItems()
        self.set_busy(False)

    def showAccess_(self, sender):
        if self.access_window is None:
            self.access_window = AccessWindow.alloc().init()
            self.access_window.setup(self)
        self.access_window.show()

    def applicationDidBecomeActive_(self, notification):
        self.localeChanged_(notification)
        if self.access_window and self.access_window.window.isVisible():
            self.access_window.recheck_(None)

    @objc.python_method
    def refresh_access_devices(self):
        if self.view or not self.manager:
            return
        # Keep unsaved selections only when the same target and device are still present.
        selected = self.target.indexOfSelectedItem()
        target = self.targets[selected] if 0 <= selected < len(self.targets) else None
        index = self.device.indexOfSelectedItem()
        mic = self.mics[index] if 0 <= index < len(self.mics) else None
        scale = self.scale.titleOfSelectedItem()
        boxes = (self.input, self.paste, self.overlay, self.mic)
        before = [box.state() for box in boxes]
        self.refresh_(None)
        if target not in self.targets:
            return
        self.target.selectItemAtIndex_(self.targets.index(target))
        self.targetChanged_(None)
        if scale:
            self.scale.selectItemWithTitle_(scale)
        if mic in self.mics:
            self.device.selectItemAtIndex_(self.mics.index(mic))
        else:
            before[-1] = 0
        for box, value in zip(boxes, before):
            box.setState_(value if box.isEnabled() else 0)

    def refresh_(self, sender):
        if self.view:
            return
        index = self.target.indexOfSelectedItem()
        previous = self.targets[index] if 0 <= index < len(self.targets) else None
        self.target.removeAllItems()
        self.device.removeAllItems()
        self.targets, self.mics = [], ()
        kind = self.manager.target if self.manager else None
        try:
            if kind != "window":
                screens = displays()
                if kind != "desktop":
                    for s in screens:
                        self.add_target("display", (s,))
                if kind != "display":
                    self.add_target("desktop", screens)
            if kind in (None, "window") and Q.CGPreflightScreenCaptureAccess():
                for w in windows():
                    if w.pid != os.getpid() and w.bounds[2]-w.bounds[0] >= 128 and w.bounds[3]-w.bounds[1] >= 100:
                        self.add_target("window", (w,))
        except Exception as exc:
            self.ui.bind(self.status.setStringValue_, f"共享目标枚举失败 · {type(exc).__name__}",
                         f"Cannot list sharing targets · {type(exc).__name__}")
        try:
            self.mics = microphones()
            for i, (_, name) in enumerate(self.mics):
                self.device.addItemWithTitle_(f"{i+1} · {name}")
        except Exception as exc:
            self.ui.bind(self.status.setStringValue_, f"麦克风枚举失败 · {type(exc).__name__}",
                         f"Cannot list microphones · {type(exc).__name__}")
        self.mic.setState_(0)
        if previous in self.targets:
            self.target.selectItemAtIndex_(self.targets.index(previous))
        elif previous is not None or self.target_missing:
            # Never silently replace a missing window with the full desktop, even on repeated refresh.
            self.target.selectItem_(None)
            self.target_missing = True
        self.targetChanged_(None)
        if self.catalog and previous is None and not self.target_missing:
            self.restore_choices()

    @objc.python_method
    def target_title(self, index, target):
        surface = target.surfaces[0]
        if target.kind == "desktop":
            name = (self.ui("全部显示器", "All displays") if len(target.surfaces) > 1
                    else self.ui("完整桌面", "Entire desktop"))
        elif target.kind == "display":
            name = (self.ui("主显示器", "Main display") if surface.main
                    else self.ui("显示器", "Display") + f" {surface.identifier}")
            x, y, right, bottom = surface.bounds
            name += f"  ·  {right-x} × {bottom-y}"
        else:
            name = surface.name
        return f"{index+1} · {name}"

    @objc.python_method
    def add_target(self, kind, surfaces):
        try:
            target = Target(kind, surfaces)
        except ValueError:
            # An unsupported raster or mirrored desktop cannot disable a separate window.
            return
        self.targets.append(target)
        self.target.addItemWithTitle_(self.target_title(len(self.targets)-1, target))

    def targetChanged_(self, sender):
        self.input.setState_(0)
        self.paste.setState_(0)
        if sender is not None:
            self.mic.setState_(0)
        self.scale.removeAllItems()
        selected = self.target.indexOfSelectedItem()
        if sender is not None and 0 <= selected < len(self.targets):
            self.target_missing = False
        if self.catalog and not self.target_missing and 0 <= selected < len(self.targets):
            target = self.targets[selected]
            editable = "scale" in self.catalog.editable
            scales = [s for s in valid_scales(tuple(m.source for m in target.maps))
                      if (s != "auto" or self.catalog.defaults.scale == "auto")
                      and (editable or s == self.catalog.defaults.scale)]
            self.scale.addItemsWithTitles_(scales)
            if self.preferences.scale in scales:
                self.scale.selectItemWithTitle_(self.preferences.scale)
            self.scale.setEnabled_(editable and bool(scales))
            if not scales:
                self.ui.bind(self.status.setStringValue_, "共享范围与服务端缩放设置不兼容。",
                             "This target does not support the server’s scale.")
        ready = bool(self.catalog and self.scale.numberOfItems())
        self.start.setEnabled_(ready)
        self.mic.setEnabled_(bool(ready and self.catalog.audio and self.mics))
        self.input.setEnabled_(bool(ready and self.catalog.input and self.catalog.defaults.stream_type))
        allowed = bool(ready and self.catalog.overlay and self.manager.app["allow_overlay"])
        self.overlay.setEnabled_(allowed)
        self.overlay.setState_(int(allowed and self.overlay_choice is not False))
        self.paste.setEnabled_(bool(self.input.isEnabled() and self.manager.local.type_paste))
        if self.catalog and self.targets and (self.target_missing or selected < 0):
            self.ui.bind(self.status.setStringValue_, "上次的共享目标已变化，请重新选择。",
                         "The sharing target changed. Select a target again.")
        if self.catalog and not self.targets:
            self.ui.bind(self.status.setStringValue_, "未找到符合配置的共享目标，请检查系统权限并刷新。",
                         "No matching target. Check permissions and refresh.")
        if sender is not None:
            self.save_choices()

    def selection_(self, sender):
        self.save_choices()

    @objc.python_method
    def saved_address(self):
        route, location, _, _ = self.connection
        if self.direct_mode or location != self.manager.routes[route].location:
            return location.authority

    @objc.python_method
    def save_choices(self, *, connection_only=False):
        if not self.remember.state() or not self.catalog or not (self.config_path or self.direct_mode):
            return
        try:
            route, _, protocol, _ = self.connection
            args = self.config_path, self.config_digest, route, protocol
            endpoint = dict(address=self.saved_address(), requested_model=self.requested_model)
            if connection_only or not self.targets or not self.scale.numberOfItems():
                self.saved.save(*args, **endpoint)
                return
            prefs = self.catalog.check(replace(self.preferences, scale=str(self.scale.titleOfSelectedItem())))
            selected = self.target.indexOfSelectedItem()
            if 0 <= selected < len(self.targets):
                self.saved.save(*args, prefs, **endpoint, target=target_key(self.targets[selected]))
        except (OSError, ValueError, TypeError):
            self.ui.bind(self.status.setStringValue_, "无法保存本机选择，请检查配置和本机目录。",
                         "Cannot save choices. Check the config and folder.")

    @objc.python_method
    def restore_choices(self):
        cat = self.catalog
        if not self.remember.state() or not self.saved.matches(self.config_path, self.direct_mode):
            return
        route, _, protocol, _ = self.connection
        row = self.saved.profile(route, protocol, cat.defaults.model, address=self.saved_address())
        if not row:
            return
        self.preferences = restore_preferences(cat, row)
        for box in (self.input, self.mic, self.paste):
            box.setState_(0)
        key = row.get("target")
        match = next((i for i, t in enumerate(self.targets) if key and target_key(t) == key), None)
        self.target_missing = match is None
        if self.target_missing:
            self.target.selectItem_(None)
        else:
            self.target.selectItemAtIndex_(match)
        self.targetChanged_(None)
        if match is None:
            self.ui.bind(self.detail.setStringValue_, "上次的共享目标不可用，请重新选择。",
                         "Previous target unavailable. Select another.")
            return
        self.ui.bind(self.detail.setStringValue_, "已恢复设置和目标。点「开始会话」后才会共享。",
                     "Settings and target restored. Click Start Session to share.")

    def permission_(self, sender):
        if sender is self.overlay:
            # Keep a manual choice through picker changes and refreshes until the next check.
            self.overlay_choice = bool(sender.state())
        if sender is self.remember:
            if not sender.state():
                try:
                    self.saved.forget()
                    self.ui.bind(self.detail.setStringValue_, "已清除本机保存的选择。",
                                 "Saved choices cleared.")
                except OSError:
                    sender.setState_(1)
                    self.ui.bind(self.status.setStringValue_, "无法清除本机选择，请检查目录权限。",
                                 "Cannot clear choices. Check folder permissions.")
            elif not self.config_path and not self.direct_mode:
                sender.setState_(0)
                self.ui.bind(self.status.setStringValue_, "请先打开配置文件。",
                             "Open a configuration file first.")
            else:
                self.save_choices()
                self.ui.bind(self.detail.setStringValue_, "仅保存连接、会话设置和共享目标。",
                             "Only the connection, settings and sharing target are saved.")
            return
        if not sender.state():
            if sender is self.input:
                self.paste.setState_(0)
            self.save_choices()
            return
        if sender is self.paste and not self.input.state():
            sender.setState_(0)
            self.ui.bind(self.status.setStringValue_, "请先勾选键盘与鼠标控制。",
                         "Enable keyboard and mouse control first.")
            return
        self.save_choices()
        if sender is self.input:
            # Keep clipboard consent visible and independently revocable before Start.
            self.paste.setState_(int(self.paste.isEnabled()))
            index = self.target.indexOfSelectedItem()
            if 0 <= index < len(self.targets) and self.targets[index].requires_focus:
                request_control()
            elif not Q.CGPreflightPostEventAccess():
                Q.CGRequestPostEventAccess()
            if (not self.manager or self.manager.local.manual_priority) and not Q.CGPreflightListenEventAccess():
                Q.CGRequestListenEventAccess()
        if sender is self.mic and not native().skydivelight_audio_permission(1):
            self.ui.bind(self.status.setStringValue_, "请允许麦克风访问后刷新设备。",
                         "Allow microphone access and refresh the device list.")

    def inspect_(self, sender):
        if not self.manager or self.view or (self.probe and sender is not self.model):
            return
        self.changed_(None)
        route = self.routes[self.route.indexOfSelectedItem()]
        try:
            location = self.manager.location(route, str(self.address.stringValue()))
        except (ValueError, PermissionError):
            self.ui.bind(self.info.setStringValue_, "请输入有效的主机名或 IP 地址和端口，例如 desktop.example.org:7443。",
                         "Enter a valid host or IP and port, such as desktop.example.org:7443.")
            return
        self.address.setStringValue_(location.authority)
        protocol = self.manager.local.action_protocol
        self.connection = route, location, protocol, self.requested_model
        self.ui.bind(self.info.setStringValue_, "正在检查连接、模型和编码器…",
                     "Checking connection, model and encoder…")
        self.inspectButton.setEnabled_(False)
        self.probe = asyncio.run_coroutine_threadsafe(self.manager.inspect(
            route, protocol, location=location, model=self.requested_model), self.loop)

    @objc.python_method
    def ready(self):
        probe, self.probe = self.probe, None
        self.inspectButton.setEnabled_(True)
        route, _, _, requested = self.connection
        pin = self.manager.routes[route].model
        self.show_models(self.manager.models, requested or pin)
        try:
            self.catalog = probe.result()
        except HandshakeRejected as exc:
            self.ui.bind(self.info.setStringValue_, f"服务拒绝连接 · {exc.reason.value}",
                         f"Connection rejected · {exc.reason.value}")
            return
        except (asyncio.IncompleteReadError, ConnectionResetError):
            self.ui.bind(self.info.setStringValue_, "未收到服务目录，请检查远端引擎和桌面服务。",
                         "No catalog received. Check the remote engine and desktop service.")
            return
        except FileNotFoundError:
            self.ui.bind(self.info.setStringValue_, "找不到连接文件，请检查配置中的证书、私钥和媒体库路径。",
                         "Missing file. Check certificate, private key and media library paths.")
            return
        except PermissionError:
            if requested and self.manager.models:
                self.ui.bind(self.info.setStringValue_, "所选模型不可用，请重新选择模型。",
                             "Selected model unavailable. Choose another model.")
            else:
                self.ui.bind(self.info.setStringValue_, "请核对服务器地址、连接方式和模型。",
                             "Check the server address, connection mode and model.")
            return
        except Exception as exc:
            self.ui.bind(self.info.setStringValue_, f"连接失败 · {type(exc).__name__}",
                         f"Connection failed · {type(exc).__name__}")
            return
        cat = self.catalog
        self.show_models(self.manager.models, cat.defaults.model)
        if self.manager.models:
            self.requested_model = cat.defaults.model
        self.preferences = cat.defaults
        if "language" in cat.editable and self.manager.app.get("language") in ("zh", "en"):
            self.preferences = replace(cat.defaults, language=self.manager.app["language"])
        self.ui.bind(self.status.setStringValue_, "连接检查通过",
                     "Connection verified")
        self.ui.bind(self.detail.setStringValue_, "请选择共享目标和功能，开始后可从菜单栏打开面板。",
                     "Choose what to share. Reopen skydivelight from the menu bar at any time.")
        self.options.setEnabled_(True)
        self.targetChanged_(None)
        self.restore_choices()
        self.save_choices(connection_only=True)
        rate = f"  ·  {self.preferences.hz:g} Hz  ·  "
        self.ui.bind(self.info.setStringValue_,
                     "已连接，尚未共享" + rate + ("支持语音" if cat.audio else "服务端未配置语音"),
                     "Connected, not sharing" + rate + ("Voice available" if cat.audio else "Voice unavailable"))

    def settings_(self, sender):
        if not self.catalog or self.view:
            return
        dialog = A.NSAlert.alloc().init()
        tr = self.ui
        dialog.setMessageText_(tr("本次会话设置", "Session Settings"))
        cat, prefs = self.catalog, self.preferences
        dialog.setInformativeText_(tr(f"思考上限 {cat.max_thinking} tokens。",
                                      f"Thinking limit: {cat.max_thinking} tokens."))
        budgets = cat.thinking_choices(prefs)
        menus = {"language": {tr("中文", "Chinese"): "zh", tr("英文", "English"): "en"}}
        rows = [("language", tr("会话语言", "Session language")),
                ("thinking", tr("思考上限 (tokens)", "Thinking limit (tokens)"))]
        if "asr_language" in cat.editable:
            menus["asr_language"] = speech_choices(tr)
            rows.insert(1, ("asr_language", tr("语音识别语言", "Speech recognition language")))
        if cat.thresholds:
            menus["compaction"] = threshold_choices(cat, tr)
            rows.append(("compaction", tr("上下文压缩阈值", "Compaction threshold")))
        height = 33 * len(rows) + 12
        form = A.NSView.alloc().initWithFrame_(((0, 0), (345, height)))
        fields = {}
        for i, (key, label) in enumerate(rows):
            y = height - 33*(i+1)
            value = getattr(prefs, key)
            title = A.NSTextField.labelWithString_(label)
            title.setFrame_(((0, y), (177, 24)))
            form.addSubview_(title)
            rect = ((180, y), (160, 26))
            if key in menus:
                item = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(rect, False)
                item.addItemsWithTitles_(list(menus[key]))
                item.selectItemAtIndex_(list(menus[key].values()).index(value))
            else:
                item = A.NSComboBox.alloc().initWithFrame_(rect)
                item.addItemsWithObjectValues_([str(n) for n in budgets])
                item.setStringValue_(str(value))
            item.setEnabled_(key in cat.editable)
            fields[key] = item
            form.addSubview_(item)
        dialog.setAccessoryView_(form)
        dialog.addButtonWithTitle_(tr("应用", "Apply"))
        dialog.addButtonWithTitle_(tr("取消", "Cancel"))
        if dialog.runModal() != A.NSAlertFirstButtonReturn:
            return
        try:
            values = dict(thinking=int(fields["thinking"].stringValue()))
            for key, menu in menus.items():
                values[key] = menu[fields[key].titleOfSelectedItem()]
            self.preferences = cat.check(replace(prefs, **values))
        except (ValueError, PermissionError, KeyError, OverflowError):
            self.ui.bind(self.status.setStringValue_, "设置超出服务端允许范围，已保留原值。",
                         "Outside server limits. Previous settings retained.")
            return
        self.ui.bind(self.info.setStringValue_,
                     f"{model_label(prefs.model)}  ·  {self.preferences.hz:g} Hz  ·  {self.preferences.thinking} tokens")
        self.save_choices()

    def begin_(self, sender):
        if not self.catalog or self.view:
            return
        try:
            route, location, protocol, model = self.connection
            route_index = self.route.indexOfSelectedItem()
            model_index = self.model.indexOfSelectedItem()
            if (not 0 <= route_index < len(self.routes) or route != self.routes[route_index]
                    or location.authority != self.address.stringValue()
                    or protocol != self.manager.local.action_protocol
                    or not 0 <= model_index < len(self.model_ids)
                    or self.model_ids[model_index] != self.catalog.defaults.model):
                self.changed_(None)
                return
            index = self.target.indexOfSelectedItem()
            if not self.start.isEnabled() or self.target_missing or not 0 <= index < len(self.targets):
                self.ui.bind(self.status.setStringValue_, "请重新选择共享目标。", "Select a sharing target.")
                return
            if not Q.CGPreflightScreenCaptureAccess():
                self.ui.bind(self.status.setStringValue_, "请在「系统权限」中允许屏幕录制。",
                             "Allow Screen Recording in Permissions.")
                return
            target = self.targets[index]
            try:
                target.validate()
            except TargetChanged:
                self.ui.bind(self.status.setStringValue_, "共享目标已变化，请刷新并重新选择。",
                             "Sharing target changed. Refresh and select it again.")
                return
            if self.input.state() and (not Q.CGPreflightPostEventAccess() or
                    self.manager.local.manual_priority and not Q.CGPreflightListenEventAccess()):
                self.ui.bind(self.status.setStringValue_, "请点「系统权限」检查辅助功能和输入监控。",
                             "Check Accessibility and Input Monitoring in Permissions.")
                return
            if self.input.state() and target.requires_focus and not native().skydivelight_accessibility(0):
                self.ui.bind(self.status.setStringValue_, "无法确认窗口焦点，请在「辅助功能」中重新添加 skydivelight。",
                             "Focus check failed. Re-add skydivelight in Accessibility.")
                return
            microphone = None
            if self.mic.state():
                device_index = self.device.indexOfSelectedItem()
                if not 0 <= device_index < len(self.mics) or not native().skydivelight_audio_permission(0):
                    self.ui.bind(self.status.setStringValue_, "请选定设备并在「系统权限」中允许麦克风。",
                                 "Select a device and allow the microphone in Permissions.")
                    return
                microphone = self.mics[device_index]
            prefs = self.catalog.check(replace(self.preferences, scale=str(self.scale.titleOfSelectedItem())))
            self.save_choices()

            def attach(mapping):
                self.layer = Overlay(mapping)

            def show(view, downgraded):
                self.view, self.control = view, view.control
                self.controlled_window = target if view.grant.input and target.kind == "window" else None
                self.ui.bind(self.info.setStringValue_,
                             f"{model_label(prefs.model)}  ·  {prefs.hz:g} Hz  ·  {prefs.thinking} tokens")
                self.set_busy(True)
                if downgraded:
                    self.overlay.setState_(0)
                    self.ui.bind(self.detail.setStringValue_, "无法创建批注层，本次未授权模型展示。",
                                 "Overlay unavailable. Captions and annotations are off for this session.")

            result = self.controller.begin(
                self.manager, self.catalog, target=target, route=route, location=location, model=model,
                protocol=protocol, preferences=prefs,
                microphone=microphone,
                input=bool(self.input.state()), overlay=bool(self.overlay.state()), paste=bool(self.paste.state()),
                attach=attach, show=show)
            if isinstance(result, Pending):
                self.ui.bind(self.status.setStringValue_, "当前选择不符合设备或服务端能力，请检查连接和权限。",
                             "Unsupported choices. Check connection and permissions.")
        except Exception as exc:
            if self.view:
                self.view.stop()
            self.finish((f"启动失败 · {type(exc).__name__}", f"Start failed · {type(exc).__name__}"))

    def pause_(self, sender):
        if self.view:
            self.control.send("resume" if self.view.snapshot().paused else "pause")

    def cancelEdit_(self, sender):
        if self.view and self.view.snapshot().paused:
            self.control.send("cancel")

    def audio_(self, sender):
        if self.view and self.view.grant.audio:
            self.control.send("toggle_audio")

    def stop_(self, sender):
        if self.view:
            self.stop_requested = True
            self.view.stop()

    @objc.python_method
    def finish(self, reason, *, recheck=False):
        if self.layer:
            self.layer.close()
        self.controller.retire(self.view)
        self.layer = self.view = self.control = None
        self.stop_requested = False
        if recheck and not self.quitting:
            self.inspect_(None)
            if self.remember.state():
                self.refresh_(None)
        else:
            self.changed_(None)
        self.ui.bind(self.status.setStringValue_, *reason)
        if self.probe:
            self.ui.bind(self.detail.setStringValue_, "会话已结束。点击「开始会话」后才会再次共享。",
                         "Session ended. Click Start Session to share again.")
        else:
            self.ui.bind(self.detail.setStringValue_, "会话已结束。检查连接后可恢复已保存的选择。",
                         "Session ended. Check the connection to restore saved choices.")
        self.voice.setStringValue_("")
        if self.quitting:
            A.NSApp.replyToApplicationShouldTerminate_(True)
        else:
            self.show_(None)

    def tick_(self, timer):
        if self.probe and self.probe.done():
            self.ready()
        if not self.view:
            return
        s = self.view.snapshot()
        if s.done:
            # A click during startup can stop the worker before it reports a local end reason.
            recheck = (self.stop_requested or s.end_reason == "local") and s.error != "RevokeError"
            self.finish(_end_message(s, lambda zh, en: (zh, en)), recheck=recheck)
            return
        if self.view.should_hide_panel(s):
            # Do not take focus back if the user switched apps during startup.
            if self.controlled_window and A.NSApp.isActive():
                focus_selected_window(self.controlled_window)
            self.window.orderOut_(None)
            if A.NSApp.isActive():
                A.NSApp.deactivate()
        self.render_session(s)
        if self.layer:
            try:
                self.view.annotations(self.layer.refresh(self.view.display))
            except Exception:
                self.layer.close()
                self.layer = None
                self.view.annotations(())
                self.view.stop()

    @objc.python_method
    def render_session(self, s):
        tr = self.ui
        failed = s.video in ("error", "ended")
        stalled = s.video == "stalled"
        if s.stopping:
            mode = tr("停止中", "Stopping")
        elif failed:
            mode = tr("视频失败", "Video failed")
        elif stalled:
            mode = tr("等待画面确认", "Waiting for video")
        elif s.paused:
            mode = tr("暂停", "Paused")
        elif s.manual:
            mode = tr("手动接管", "Manual control")
        elif s.video == "starting":
            mode = tr("连接中", "Connecting")
        else:
            mode = tr("共享中", "Sharing")
            if self.controlled_window:
                active = A.NSWorkspace.sharedWorkspace().frontmostApplication()
                if not active or active.processIdentifier() != self.controlled_window.surfaces[0].pid:
                    mode = tr("请切回所选窗口", "Return to selected window")
        mic = tr("麦克风", "Mic")
        self.tray.button().setTitle_(f"skydivelight · {mode}" + (f" · {mic}" if s.audio == "live" else ""))
        self.pause.setTitle_(tr("恢复输入", "Resume Input") if s.paused else tr("暂停输入", "Pause Input"))
        media = {"live": "传输中", "off": "关闭", "starting": "启动中", "sent": "已发送", "ended": "已中断",
                 "unavailable": "不可用", "recovering": "恢复中", "minimized": "已最小化", "error": "异常", "stalled": "停滞"}
        video = "" if failed or stalled else tr(f"   视频 {media.get(s.video, s.video)}", f"   Video {s.video}")
        audio = tr(media.get(s.audio, s.audio), s.audio)
        self.status.setStringValue_(f"{mode}{video}   {mic} {audio} {s.level or 0}%")
        if failed:
            detail = self.view.video_message(tr)
        elif stalled:
            detail = tr(f"已接收 {s.received or 0} 帧 · 正在等待服务端解码，请检查网络或降低缩放后重试",
                        f"{s.received or 0} frames received. Check the network or lower the scale.")
        else:
            issue = self.view.input_detail(s, tr)
            detail = tr(f"已接收 {s.received or 0}   模型观察 {s.observed or 0}   动作 {s.completed}",
                        f"Received {s.received or 0}   Observed {s.observed or 0}   Actions {s.completed}")
            if issue:
                detail = issue + "   " + detail
        self.detail.setStringValue_(detail)
        notice = {"saved": tr("待确认", "Pending"), "incomplete": tr("语音不完整", "Speech cut out"),
                  "listening": tr("识别中", "Listening"), "final": tr("已听到", "Heard")}.get(s.voice_notice, "")
        self.voice.setStringValue_(f"{notice} {s.speech_tail}   {tr('语音回执', 'Voice receipts')} {len(s.speech_ack)}")
        if self.control.mask:
            keys = tr(("F8 暂停", "F9 恢复", "F10 停止", "⌃⌥F8 麦克风", "⌃⌥S 停止"),
                      ("F8 Pause", "F9 Resume", "F10 Stop", "⌃⌥F8 Mic", "⌃⌥S Stop"))
            self.keys.setStringValue_("   ".join(k for i, k in enumerate(keys) if self.control.mask & (1 << i)))

    def show_(self, sender):
        if self.view:
            self.view.waiting_for_frame = False
        A.NSApp.unhide_(None)
        A.NSApp.activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)

    def windowShouldClose_(self, window):
        self.stop_(None)
        window.orderOut_(None)
        return False

    def applicationShouldHandleReopen_hasVisibleWindows_(self, app, visible):
        self.show_(None)
        return True

    def quit_(self, sender):
        A.NSApp.terminate_(None)

    def applicationShouldTerminate_(self, app):
        if not self.view:
            if self.probe:
                self.probe.cancel()
            self.controller.close()
            return A.NSTerminateNow
        self.quitting = True
        self.stop_(None)
        return A.NSTerminateLater


def run(config, factory, reader, path=None):
    app = A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyRegular)
    owner = Panel.alloc().init()
    app.setDelegate_(owner)
    with desktop_worker() as loop:
        owner.setup(loop, config, factory, reader, path)
        try:
            app.run()
        finally:
            if owner.manager:
                asyncio.run_coroutine_threadsafe(owner.manager.close(), loop).result()
