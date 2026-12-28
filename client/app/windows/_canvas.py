"""Local, physical-pixel drawing. Tk objects are created and used on the UI thread."""

from ...input.contract import points_allowed
from ...platform.windows.capture.geometry import (
    FullDesktop, Monitor, Window, current_rect, monitors, window_owner,
)

from .._captions import tail
from .._display import Picture


_KEY = "#010203"  # transparent color key, never a drawing color
_DARK = "#10202e"
_CAPTION_FONT = ("Microsoft YaHei UI", 13, "bold")


class TargetArea:
    """Do not reinterpret source pixels when the authorized surface changes."""

    def __init__(self, target):
        self.target = target
        self.owner = window_owner(target) if isinstance(target, Window) else None
        if isinstance(target, FullDesktop):
            self.layout = monitors()
            left, top, right, bottom = zip(*(rect for _, rect in self.layout))
            self.bounds = min(left), min(top), max(right), max(bottom)
        elif isinstance(target, (Window, Monitor)):
            self.bounds = current_rect(target)
        else:
            raise ValueError("A local overlay requires an explicit capture target")
        x, y, r, b = self.bounds
        self.size = r - x, b - y
        if min(self.size) <= 0:
            raise ValueError("Invalid overlay dimensions")
        rects = [rect for _, rect in self.layout] if isinstance(target, FullDesktop) else [self.bounds]
        self.regions = tuple((a - x, t - y, c - x, d - y) for a, t, c, d in rects)
        self.caption_region = self.regions[0]
        self.cross_screen = False

    def choose_screen(self, windows):
        if len(self.regions) < 2:
            return False
        handle = windows.foreground_monitor()
        for (monitor, _), region in zip(self.layout, self.regions):
            if monitor.hmonitor == handle and region != self.caption_region:
                self.caption_region = region
                return True
        return False

    def locate(self, windows):
        if isinstance(self.target, FullDesktop):
            if monitors() != self.layout:
                raise OSError("Display layout changed")
            return self.bounds
        if self.owner:
            if window_owner(self.target) != self.owner:
                raise OSError("Window identity changed")
            if not windows.active_window(self.target.hwnd):
                return None
        x, y, r, b = rect = current_rect(self.target)
        if self.size != (r - x, b - y) or not self.owner and rect != self.bounds:
            raise OSError("Display geometry changed")
        return rect

    def contains(self, point):
        x, y = point
        return any(l <= x < r and t <= y < b for l, t, r, b in self.regions)

    def allows(self, points):
        return points_allowed(self.regions, points, cross_screen=self.cross_screen)


def _label(canvas, x, y, text, color, bounds, *, caption=False):
    left, top, right, bottom = bounds
    pad = 6
    width = min(920 if caption else 420, max(1, right - left - 4 * pad))
    tag = "caption" if caption else "mark"
    item = canvas.create_text(x, y, text=text, fill=color, width=width, tags=tag,
                              font=_CAPTION_FONT if caption else ("Microsoft YaHei UI", 11, "bold"),
                              anchor="s" if caption else "nw", justify="center" if caption else "left")
    l, t, r, b = canvas.bbox(item)
    dx = min(max(0, left + pad - l), right - pad - r)
    dy = min(max(0, top + pad - t), bottom - pad - b)
    canvas.move(item, dx, dy)
    backing = canvas.create_rectangle(l + dx - pad, t + dy - pad, r + dx + pad, b + dy + pad,
                                      fill=_DARK, width=0, tags=tag)
    canvas.tag_lower(backing, item)
    return t + dy - pad


def paint(canvas, area, picture, *, zh=False):
    canvas.delete("all")
    visible = []
    for mark in picture.marks:
        if mark.size != area.size or not area.allows(mark.points):
            continue
        visible.append(mark.uid)
        coords = [v for point in mark.points for v in point]
        shape = mark.shape
        if shape != "label":
            # Dark edge keeps strokes legible on both light and dark backgrounds.
            for color, width in ((_DARK, 7), (mark.color, 4)):
                if shape in ("line", "arrow"):
                    canvas.create_line(*coords, fill=color, width=width, joinstyle="round",
                                       arrow="last" if shape == "arrow" else "none",
                                       arrowshape=(16, 19, 7))
                else:
                    draw = canvas.create_rectangle if shape == "box" else canvas.create_oval
                    draw(*coords, outline=color, width=width)
        if mark.text:
            x, y = mark.points[0]
            region = next(rect for rect in area.regions
                          if rect[0] <= x < rect[2] and rect[1] <= y < rect[3])
            _label(canvas, x + 8, y + 8, mark.text, mark.color, region)
    _captions(canvas, area, picture, zh=zh)
    return tuple(visible)


def _captions(canvas, area, picture, *, zh=False):
    # Keep captions on one real monitor even if the virtual desktop has holes.
    region = area.caption_region
    l, top, r, b = region
    y = b - 24
    for text in reversed(picture.captions):
        if y <= top + 20:
            break
        y = _label(canvas, (l + r) // 2, y, text, "white", (l, top, r, y + 6), caption=True) - 12
    if picture.pin_full:
        message = "长时批注已满 16/16" if zh else "Pinned marks full (16/16)"
        _label(canvas, (l + r) // 2, max(top + 12, y), message,
               "#ffe45b", region, caption=True)


class CanvasLayer:
    def __init__(self, tk, root, windows, target, *, cross_screen=False, zh=False):
        self.zh = zh
        self.windows = windows
        self.area = TargetArea(target)
        self.area.cross_screen = cross_screen
        self._moved = False
        self.bounds = self.area.bounds
        self.picture = Picture()
        self.visible = ()
        self._font = self._width = None
        self.window = window = tk.Toplevel(root)
        try:
            window.withdraw()
            window.overrideredirect(True)
            window.configure(background=_KEY)
            window.attributes("-topmost", True, "-disabled", True, "-transparentcolor", _KEY)
            width, height = self.area.size
            window.geometry(f"{width}x{height}+0+0")
            self.canvas = tk.Canvas(window, bg=_KEY, borderwidth=0, highlightthickness=0)
            self.canvas.pack(fill="both", expand=True)
            window.deiconify()
            window.update_idletasks()
            self.hwnd = windows.exclude(window, passive=True)
            windows.place(window, self.bounds)
            if len(self.area.regions) > 1:
                windows.clip(window, self.area.regions)
        except Exception:
            window.destroy()
            raise

    def _layout(self):
        """Called only by the main thread, with no display state lock held."""
        if self._font is None:
            from tkinter.font import Font
            self._font = Font(root=self.canvas, font=_CAPTION_FONT)
        left, top, right, bottom = self.area.caption_region
        width = min(690, max(60, right - left - 96), max(1, right - left - 24))
        lines = max(1, min(3, (bottom - top - 40) // self._font.metrics("linespace")))
        self._width, self._lines = width, lines

    def fit(self, text):
        if self._width is None:
            self._layout()
        return tail(text, self._font.measure, self._width, self._lines)

    def read(self, display):
        self._moved = self.area.choose_screen(self.windows)
        if self._moved or self._width is None:
            self._layout()
        return display.read(self.fit, resized=self._moved, lines=self._lines)

    def render(self, picture):
        if picture.marks or picture.captions:
            bounds = self.area.locate(self.windows)
            if bounds is None:
                picture = Picture()
            elif bounds != self.bounds:
                self.windows.place(self.window, bounds)
                self.bounds = bounds
        if self.picture != picture or self._moved:
            if self.picture.marks != picture.marks:
                self.visible = paint(self.canvas, self.area, picture, zh=self.zh)
            else:
                # A new token never needs to rebuild unrelated strokes.
                self.canvas.delete("caption")
                _captions(self.canvas, self.area, picture, zh=self.zh)
            self.picture = picture
            self._moved = False
        return self.visible

    def close(self):
        self.window.destroy()
