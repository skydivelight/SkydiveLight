"""Probe image history and replacing a stale Basalt request. No capture or input."""

import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
from math import dist
from time import perf_counter
from uuid import uuid4

from PIL import Image, ImageDraw

from inference.api import RGB
from server.actions.desktop import Desktop
from server.observation.display import Display
from shared.events import FrameRef
from . import basalt_bench as bench


def picture(seq, color, xy):
    display = Display(((0, 0, 960, 544),), "auto")
    frame = Image.new("RGB", display.grid, "#334455")
    x, y = xy
    ImageDraw.Draw(frame).ellipse((x-35, y-35, x+35, y+35), fill=color)
    ref = FrameRef(bench.GRANT.scope, seq, "synthetic", seq, *frame.size)
    return display.bind(ref, RGB(seq, *frame.size, frame.tobytes()))


def history(conn, key, model):
    messages = []
    body = dict(model=model, temperature=0, max_tokens=32, session_id=uuid4().hex,
                reasoning_effort="none", enable_thinking=False, messages=messages)
    for seq, (color, question, expected) in enumerate([
        ("red", "What color is the disk? Answer with a single uppercase color word.", "RED"),
        ("lime", "What were the colors of the first disk and this new disk, in order? "
                 "Reply with only two uppercase color words separated by a space.", "RED GREEN")
    ], 1):
        url = bench.image_url(picture(seq, color, (480, 272)).image)
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": question}]})
        reply = bench.request(conn, key, body)
        answer = reply["choices"][0]["message"]["content"]
        usage = reply.get("usage", {})
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
        print(f"Turn {seq}  {answer!r} expected={expected!r}  "
              f"cached={cached}/{usage.get('prompt_tokens')}", flush=True)
        messages.append({"role": "assistant", "content": answer})


def read_call(lines, *, supersede=False):
    """Discard a superseded call at its first argument. Never dispatch partial output."""
    call = finish = None
    chunks = 0
    times = {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if not call or not chunks or finish != "tool_calls" or supersede:
                raise ValueError("expected a complete tool call")
            times["done"] = perf_counter()
            return call, chunks, times
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("server returned an SSE error")
        for choice in event["choices"]:
            if choice.get("index", 0) != 0 or finish:
                raise ValueError("unexpected choice")
            finish = choice.get("finish_reason")
            for part in choice["delta"].get("tool_calls", []):
                fn = part["function"]
                if part["index"] != 0:
                    raise ValueError("unexpected second tool call")
                if part.get("id"):
                    if call:
                        raise ValueError("duplicate tool call")
                    call = {"id": part["id"], "type": part["type"],
                            "function": {"name": fn["name"], "arguments": ""}}
                if fn.get("arguments"):
                    if not call or fn.get("name", call["function"]["name"]) != call["function"]["name"]:
                        raise ValueError("unbound arguments")
                    times.setdefault("first", perf_counter())
                    chunks += 1
                    if supersede:
                        return None, chunks, times
                    call["function"]["arguments"] += fn["arguments"]
                    times["last"] = perf_counter()
    raise ValueError("missing SSE terminal")


def replace_frame(port, key, model):
    session = uuid4().hex
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    start = perf_counter()
    for seq, target in enumerate(((352, 218), (704, 384)), 1):
        view = picture(seq, "white", target)
        desktop = Desktop(bench.GRANT.scope, profile=bench.PROFILE)
        body = bench.payload(model, "tool", "the white circle", desktop, view)
        body.update(stream=True, session_id=session)
        # A new synthetic frame arrives as the old request starts emitting arguments.
        with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"Basalt HTTP {response.status}")
                call, chunks, times = read_call(response, supersede=seq == 1)
        if call is None:
            changed = times["first"]
            print(f"Discarded frame 1 at {(changed-start)*1000:.1f} ms, submitting frame 2.")
            continue
        reply = {"id": session, "choices": [
            {"finish_reason": "tool_calls", "message": {"tool_calls": [call]}}]}
        point = bench.planned_click(reply, desktop, view, "tool")
        end = perf_counter()
        print(f"Frame 2  target={target} plan={point} hit={dist(point, target) <= 35}  "
              f"argument chunks={chunks} last argument to DONE={(times['done']-times['last'])*1000:.1f} ms  "
              f"from change={(end-changed)*1000:.1f} ms  overall={(end-start)*1000:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8149)
    parser.add_argument("--model")
    args = parser.parse_args()
    try:
        with closing(HTTPConnection("127.0.0.1", args.port, timeout=60)) as conn:
            key, model = bench.connect_model(conn, args.model)
            history(conn, key, model)
        replace_frame(args.port, key, model)
    except (OSError, HTTPException, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Basalt stream probe: {exc}\n")


if __name__ == "__main__":
    main()
