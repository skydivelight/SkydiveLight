"""Pass-through annotation surface. Source pixels are relative to this grant."""
from math import atan2, ceil, cos, sin

import AppKit as A
from client.app._captions import tail
from client.app._display import Picture
from .session import project_picture


class Captions:
    """Use the same AppKit metrics for wrapping and painting in surface points."""

    def __init__(self, width, height):
        self.attrs = {A.NSForegroundColorAttributeName: A.NSColor.whiteColor(),
                      A.NSFontAttributeName: A.NSFont.systemFontOfSize_(18)}
        self.width = max(1, min(760, width - 16) - 28)
        gutter = ceil(self.size("…").width)
        self.marker = "…" if self.width >= 2 * gutter else ""
        self.text_width = self.width - gutter if self.marker else self.width
        self.pitch = ceil(self.size("Ag国").height) + 2
        self.lines = max(1, int((height * .4 - 18) // self.pitch))

    def size(self, text):
        return A.NSString.stringWithString_(text).sizeWithAttributes_(self.attrs)

    def fit(self, text):
        return tail(text, lambda s: self.size(s).width, self.text_width, self.lines)

    def read(self, display):
        return display.read(self.fit, lines=self.lines, marker=self.marker)

    def draw(self, captions, w, h):
        rows = "\n".join(captions).split("\n")
        width = min(w, self.width + 28)
        height = min(h * .4, 18 + len(rows) * self.pitch)
        x, y = (w - width) / 2, max(0, h - 26 - height)
        rect = ((x, y), (width, height))
        A.NSColor.colorWithWhite_alpha_(.08, .87).set()
        A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(rect, 14, 14).fill()
        padding = max(0, (height - len(rows) * self.pitch) / 2)
        for index, row in enumerate(rows):
            line = ((x + 14, y + padding + index * self.pitch), (self.width, min(self.pitch, height)))
            A.NSString.stringWithString_(row).drawInRect_withAttributes_(line, self.attrs)


class Ink(A.NSView):
    def isFlipped(self):
        return True

    def drawRect_(self, dirty):
        A.NSColor.clearColor().set()
        A.NSRectFillUsingOperation(dirty, A.NSCompositingOperationCopy)
        w, h = self.bounds().size
        for mark in self.picture.marks:
            color = A.NSColor.colorWithSRGBRed_green_blue_alpha_(
                *(int(mark.color[i:i+2], 16)/255 for i in (1, 3, 5)), .96)
            color.set()
            pts = mark.points
            x, y = pts[0]
            u, v = pts[-1]
            box = ((min(x, u), min(y, v)), (abs(u-x), abs(v-y)))
            if mark.shape == "box":
                path = A.NSBezierPath.bezierPathWithRect_(box)
            elif mark.shape == "circle":
                path = A.NSBezierPath.bezierPathWithOvalInRect_(box)
            else:
                path = A.NSBezierPath.bezierPath()
                path.moveToPoint_(pts[0])
                for pt in pts[1:]:
                    path.lineToPoint_(pt)
                if mark.shape == "arrow":
                    angle = atan2(v-y, u-x)
                    for a in (angle-.5, angle+.5):
                        path.moveToPoint_((u, v))
                        path.lineToPoint_((u-14*cos(a), v-14*sin(a)))
            path.setLineWidth_(3)
            path.stroke()
            if mark.text:
                A.NSString.stringWithString_(mark.text).drawAtPoint_withAttributes_(
                    (x, max(y-23, 0)), {A.NSForegroundColorAttributeName: color,
                                        A.NSBackgroundColorAttributeName: A.NSColor.blackColor(),
                                        A.NSFontAttributeName: A.NSFont.boldSystemFontOfSize_(16)})
        if self.picture.captions:
            self.captions.draw(self.picture.captions, w, h)


class Overlay:
    def __init__(self, mapping):
        self.mapping, self.layers = mapping, []
        height = A.NSScreen.screens()[0].frame().size.height
        try:
            for surface in mapping.target.surfaces:
                self._add(surface.bounds, height)
        except Exception:
            self.close()
            raise

    def _add(self, bounds, height):
        x, y, right, bottom = bounds
        w, h = right-x, bottom-y
        win = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            ((x, height-bottom), (w, h)), A.NSWindowStyleMaskBorderless, A.NSBackingStoreBuffered, False)
        win.setReleasedWhenClosed_(False)
        win.setOpaque_(False)
        win.setBackgroundColor_(A.NSColor.clearColor())
        win.setIgnoresMouseEvents_(True)
        win.setHasShadow_(False)
        win.setLevel_(A.NSStatusWindowLevel)
        win.setCollectionBehavior_(A.NSWindowCollectionBehaviorCanJoinAllSpaces |
                                   A.NSWindowCollectionBehaviorFullScreenAuxiliary)
        ink = Ink.alloc().initWithFrame_(((0, 0), (w, h)))
        ink.picture = Picture()
        ink.captions = Captions(w, h)
        win.setContentView_(ink)
        self.layers.append((win, ink))

    def refresh(self, display):
        # project_picture assigns captions only to the first authorized surface.
        captions = self.layers[0][1].captions
        picture = captions.read(display)
        visible = []
        for (window, ink), layer in zip(self.layers, project_picture(self.mapping, picture)):
            if ink.picture != layer:
                ink.picture = layer
                ink.setNeedsDisplay_(True)
                if layer.marks or layer.captions:
                    window.orderFrontRegardless()
                    window.displayIfNeeded()
                else:
                    window.orderOut_(None)
            if window.isVisible() and window.occlusionState() & A.NSWindowOcclusionStateVisible:
                visible.extend(mark.uid for mark in layer.marks)
        return tuple(visible)

    def close(self):
        for window, _ in self.layers:
            window.close()
        self.layers.clear()
