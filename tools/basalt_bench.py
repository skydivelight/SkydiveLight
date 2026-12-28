"""Time local Basalt on synthetic 4K frames. Never captures or controls a desktop.

Run from the checkout with python -m tools.basalt_bench. Requires Pillow >=10.1 and av==16.1.0.
Set BASALT_API_KEY or enter the key at the prompt if the server needs one.
"""

import argparse
import asyncio
import base64
from getpass import getpass
from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
from math import ceil, dist
import os
from random import Random
import re
from secrets import randbits
from statistics import median
from time import perf_counter_ns

from PIL import Image, ImageDraw, ImageFont

from client.capture import BgraFrame
from client.media.av import AvEncoder
from inference.api import ToolFragment
from server.actions.desktop import Desktop
from server.actions.protocol import unique
from server.harness.guidance import grid, instruction_for
from server.media.av import VideoDecoder
from server.observation.display import Display
from shared.events import FrameRef, Grant, Scope
from shared.protocol.desktop import DesktopProfile


SOURCE = (3840, 2160)
RADIUS = 48
WARMUP = 2
GRANT = Grant(Scope("synthetic", 1), video=True, audio=False, input=True, overlay=False)
PROFILE = DesktopProfile("windows", "display")
LABELS = ("Search", "Settings", "Files", "Help", "Home", "History", "Tools", "Projects",
          "Downloads", "Photos", "Music", "Calendar", "Notes", "Themes", "Account", "Tasks")


def request(conn, key, body=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    if body is None:
        conn.request("GET", "/v1/models", headers=headers)
    else:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
    response = conn.getresponse()
    data = response.read()
    if response.status in (401, 403):
        raise PermissionError("Check BASALT_API_KEY")
    if response.status != 200:
        raise RuntimeError(f"Basalt HTTP {response.status} {response.reason}")
    return json.loads(data)


def synthetic(scene, seq, seed, *, target_label=None):
    """Return the same fixture at both scales. The correct point stays local."""
    rng = Random(seed + seq)
    if scene == "circle":
        x, y = (rng.randrange(RADIUS, n - RADIUS) for n in SOURCE)
        source = Image.new("RGBA", SOURCE, "#3388cc")
        ImageDraw.Draw(source).ellipse((x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS), fill="white")
        return source, "the white circle", (x, y)

    source = Image.new("RGBA", SOURCE, "#eef2f6")
    draw = ImageDraw.Draw(source)
    font = ImageFont.load_default(size=36)
    labels = rng.sample(LABELS, len(LABELS))
    points = []
    for i, label in enumerate(labels):
        x = 840 + (i % 4) * 720 + rng.randint(-110, 110)
        y = 480 + (i // 4) * 400 + rng.randint(-100, 100)
        points.append((x, y))
        draw.rectangle((x - 160, y - 48, x + 160, y + 48), fill="#2358a1")
        draw.text((x, y), label, font=font, fill="white", anchor="mm")
    target = labels.index(target_label) if target_label is not None else rng.randrange(len(labels))
    return source, f"the button labeled '{labels[target]}'", points[target]


async def frames(scene, count, targets, seed):
    for seq in range(1, count + 1):
        source, name, point = synthetic(scene, seq, seed)
        targets[seq] = name, point
        raw = BgraFrame(source.tobytes("raw", "BGRA"), (0, 0, *SOURCE))
        yield FrameRef(GRANT.scope, seq, "synthetic", perf_counter_ns(), *SOURCE), raw


def image_url(image):
    frame = Image.frombytes("RGB", (image.width, image.height), image.pixels)
    buffer = BytesIO()
    frame.save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def payload(model, mode, name, desktop, view):
    body = {
        "model": model, "temperature": 0, "max_tokens": 64,
        "enable_thinking": False, "reasoning_effort": "none", "messages": [],
    }
    if mode == "tool":
        body["tools"] = desktop.declarations(GRANT)
        body["messages"].append({"role": "system", "content": instruction_for(GRANT, desktop, "zh")})
        prompt = (grid(view) + f" Click the center of {name}. "
                  "Use js with only click(x,y) in image pixels. No other calls or text.")
    else:
        prompt = (f"Locate the center of {name}. Return only click(x,y) with integer "
                  "coordinates normalized to 0-1000 in each axis, origin top left.")
    body["messages"].append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_url(view.image)}},
        {"type": "text", "text": prompt},
    ]})
    return body


def coordinates(content, mode):
    if not isinstance(content, str):
        raise ValueError("expected text")
    if mode == "json":
        obj = json.loads(content, object_pairs_hook=unique)
        if (not isinstance(obj, dict) or set(obj) != {"action", "x", "y"}
                or obj["action"] != "click" or not all(
                    type(obj[k]) is int and 0 <= obj[k] <= 1000 for k in ("x", "y"))):
            raise ValueError("expected one normalized click")
        return obj["x"], obj["y"]
    # Never search for a valid-looking substring in a longer answer.
    fenced = re.fullmatch(r"\s*```[ \t]*\r?\n([^\r\n]+)\r?\n```\s*", content)
    match = re.fullmatch(r"\s*click\(\s*([0-9]{1,4})\s*,\s*([0-9]{1,4})\s*\);?\s*",
                         fenced[1] if fenced else content)
    if not match or max(map(int, match.groups())) > 1000:
        raise ValueError("invalid normalized coordinates")
    return int(match[1]), int(match[2])


def planned_click(reply, desktop, view, mode):
    """Stop at the server's action plan. There is no transport or input executor."""
    choice, = reply["choices"]
    message = choice["message"]
    if mode == "tool":
        if choice["finish_reason"] != "tool_calls":
            raise ValueError("incomplete tool call")
        call, = message["tool_calls"]
        fn = call["function"]
        if call["type"] != "function" or fn["name"] != "js":
            raise ValueError("unexpected tool")
        call_id, arguments = call["id"], fn["arguments"]
    else:
        if choice["finish_reason"] != "stop" or message.get("tool_calls"):
            raise ValueError("expected a complete coordinate pair")
        nx, ny = coordinates(message["content"], mode)
        # Scale against the padded image the model saw. Desktop rejects padding.
        x = round(nx * (view.image.width - 1) / 1000)
        y = round(ny * (view.image.height - 1) / 1000)
        call_id, arguments = "point", json.dumps({"code": f"click({x},{y})"})
    event = ToolFragment(reply["id"], 0, view.source.seq, call_id, "js",
                         "commit", 0, arguments_json=arguments)
    route, = desktop.routes(event, view, GRANT)
    action, = desktop.plan(route, view, GRANT, desktop.generation)
    if action.name != "click":
        raise ValueError("expected a single click")
    args = json.loads(action.arguments_json)
    return args["x"], args["y"]


async def benchmark(conn, key, model, scale, rounds, scene, mode, seed):
    display = Display(((0, 0, *SOURCE),), scale)
    print(f"{scene}  {scale}  {display.grid[0]}x{display.grid[1]}  {rounds} trials", flush=True)
    # Windows single-monitor sharing sends source-size H.264 to the server.
    decoder = VideoDecoder(GRANT, display, transport="source")
    targets = {}
    stream = frames(scene, rounds + WARMUP, targets, seed)
    statuses = []
    times = []
    hits = fast_hits = valid = 0
    async for packet in AvEncoder().video(stream, status=statuses.append):
        seq = packet.frame.seq
        name, (x, y) = targets.pop(seq)
        desktop = Desktop(GRANT.scope, profile=PROFILE)
        view = display.bind(packet.frame, await decoder(packet))
        body = payload(model, mode, name, desktop, view)
        reply = await asyncio.to_thread(request, conn, key, body)
        try:
            point = planned_click(reply, desktop, view, mode)
        except (ValueError, KeyError, TypeError):
            point = None
        ms = (perf_counter_ns() - packet.frame.captured_ns) / 1e6
        hit = point is not None and (
            dist(point, (x, y)) <= RADIUS if scene == "circle" else
            abs(point[0] - x) <= 160 and abs(point[1] - y) <= 48)
        label = "warmup" if seq <= WARMUP else f"#{seq - WARMUP:02}"
        print(f"  {label} {ms:6.1f} ms  target={(x, y)}  plan={point}  "
              f"{'hit' if hit else 'MISS'}", flush=True)
        if seq > WARMUP:
            times.append(ms)
            valid += point is not None
            hits += hit
            fast_hits += hit and ms < 1000
    p95 = sorted(times)[ceil(0.95 * rounds) - 1]
    print(f"  {statuses[-1].codec}  p50={median(times):.1f} ms  p95={p95:.1f} ms  max={max(times):.1f} ms  "
          f"valid={valid}/{rounds}  hits={hits}/{rounds}  hits<1s={fast_hits}/{rounds}")


def connect_model(conn, model):
    key = os.environ.get("BASALT_API_KEY")
    try:
        models = request(conn, key)["data"]
    except PermissionError:
        if key:
            raise
        key = getpass("Basalt API key: ")
        models = request(conn, key)["data"]
    if not model and len(models) != 1:
        raise ValueError("select one of the available models with --model")
    return key, model or models[0]["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8149)
    parser.add_argument("--model", help="Basalt alias (auto-detected for a single model)")
    parser.add_argument("--mode", choices=("tool", "point"), default="tool",
                        help="project js tool with pixel coordinates or a short normalized point prompt")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=randbits(32),
                        help="random by default to avoid cached images across runs")
    parser.add_argument("--scale", choices=("auto", "1/4"), nargs="+", default=["auto", "1/4"])
    parser.add_argument("--scene", choices=("circle", "buttons"), nargs="+", default=["circle", "buttons"])
    args = parser.parse_args()
    if args.rounds < 1 or not 1 <= args.port <= 65535:
        parser.error("expected positive rounds and a valid port")
    conn = HTTPConnection("127.0.0.1", args.port, timeout=60)
    try:
        key, model = connect_model(conn, args.model)
        print(f"Model: {model} ({args.mode}). Synthetic 4K H.264 through plan validation, no device input.")
        print(f"Seed {args.seed}. Excluding {WARMUP} warmups per group. Times include misses.")
        for scene in args.scene:
            for scale in args.scale:
                asyncio.run(benchmark(conn, key, model, scale, args.rounds, scene, args.mode, args.seed))
    except (OSError, HTTPException, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Local Basalt on port {args.port}: {exc}\n")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
