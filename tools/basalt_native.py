"""Local Qwen4 probe using Basalt's native stdin/stdout client. No HTTP, capture or input."""

import argparse
import base64
from contextlib import contextmanager
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from threading import Event
from time import perf_counter

from PIL import Image, ImageDraw


def ms(start, end=None):
    return round(((perf_counter() if end is None else end) - start) * 1000, 2)


def report(**fields):
    print(json.dumps(fields, ensure_ascii=False), flush=True)


@contextmanager
def native(args):
    # Reuse the release's tokenizer, model pack reader, image encoder and pipe client.
    # No serve.server.main, HTTP listener, user API key or installation changes.
    root, config = args.root.resolve(), args.config.resolve(strict=True)
    exe = (root / "bin" / "basalt.exe").resolve(strict=True)
    sys.path.insert(0, str(root))
    from serve import server

    words = ["--config", config.name, "--engine-bin", str(exe), "--totals-file", "off"]
    if args.direct:
        words += ["--ple-io", "direct"]
    previous = Path.cwd()
    os.chdir(config.parent)
    try:
        (options, used, file_args, extra), = server.model_settings(server.build_parser(), words)
        if options.vision != "dynamic" or options.max_running != 1 or options.mock_engine:
            raise ValueError("expected one real Qwen4 model with dynamic vision and max-running=1")
        known = server.engine_flags_of(str(exe))
        plan = server.plan_of(options, file_args, extra)
        cfg = server.check_model(options, file_args, extra, used, known, plan)
        srv = server.build_model(options, cfg, server.LogBuffer(), False, known)
        try:
            srv.ensure_loaded()
            engine = srv.engine
            report(exe=exe.name, model=srv.model, context=engine.max_context,
                   can_stop=engine.can_stop, batch=engine.batch, pid=engine.proc.pid,
                   flags={k: engine.info.get(k) for k in ("continuous", "solo_any_slot", "slot0_solo")})
            if engine.batch > 1 or not engine.can_stop:
                raise ValueError("probe requires one slot with STOP")
            yield srv
        finally:
            srv.drop_embeddings()
            srv.vision.close()
            srv.engine.close()
    finally:
        os.chdir(previous)


def frame(color, pos, question, size=(960, 544), other=None):
    image = Image.new("RGB", size, "#343a46")
    x, y = pos
    ImageDraw.Draw(image).ellipse((x-85, y-85, x+85, y+85), fill=color)
    if other:
        x = size[0]-x
        ImageDraw.Draw(image).ellipse((x-85, y-85, x+85, y+85), fill=other)
    data = BytesIO()
    image.save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return {"role": "user", "content": [
        {"type": "image", "source": url},
        {"type": "text", "text": question}]}


def suffix(tok, rendered):
    # Same update envelope as inference/models/base.py and qwen4/template.py.
    # Keep the original token IDs and append only the latest expanded user message.
    marker = tok.encode("<|im_start|>user\n", parse_special=True)
    starts = [i for i, t in enumerate(rendered)
              if t == marker[0] and rendered[i:i+len(marker)] == marker]
    if len(starts) < 2:
        raise ValueError("missing update in Qwen4 template")
    return tok.encode("</think><|im_end|>\n", parse_special=True) + rendered[starts[-1]:]


def generate(srv, ids, cap, cut=0):
    engine = srv.engine
    stop = Event()
    output = []
    start = perf_counter()
    first = changed = None
    try:
        if not isinstance(ids, list) or srv.embeddings.path is None:
            raise ValueError("expected an expanded multimodal prompt")
        if cap + len(ids) > engine.max_context:
            raise ValueError("not enough context for continuation")
        for token in engine.generate(ids, cap, {"temperature": 0}, Event(),
                                     embeddings=srv.embeddings.path, stop_soon=stop):
            if token is None:
                continue
            first = first or perf_counter()
            output.append(int(token))
            if len(output) == cut:
                changed = perf_counter()
                stop.set()  # Keep draining through BDONE, including in-flight MTP tokens.
        end = perf_counter()
        if first is None or len(output) != engine.last.get("generated"):
            raise ValueError("incomplete native stream")
        stats = {k: engine.last.get(k) for k in ("prompt_tokens", "reused", "prompt_read", "generated",
                 "finish", "prompt_ms", "drafts_accepted", "drafts_offered")}
        stats.update(resume=engine.prompt_progress().get("cache"), first_ms=ms(start, first),
                     total_ms=ms(start, end))
        if cut:
            if changed is None or len(output) >= cap or stats["finish"] != "cancel":
                raise ValueError("no early stop")
            for control in ("</think>", "<|im_end|>"):
                special, = srv.tok.encode(control, parse_special=True)
                if special in output:
                    raise ValueError("first phase ended before the frame change")
            stats.update(cut=cut, drain_ms=ms(changed, end), extra=len(output)-cut)
        return output, stats, changed
    finally:
        srv.drop_embeddings()


WORK = ("Remember the disk color. Calculate the sum of the squares of the first 37 "
        "positive primes. Check the calculation carefully before giving the final answer.")


def cache_match(stats, previous, emitted, added):
    expected = previous + emitted - 1
    return (stats["reused"] == stats["resume"] == expected
            and stats["prompt_tokens"] == previous + emitted + added
            and stats["prompt_read"] == added + 1)


def trial(srv, index, cuts, colors, size=(960, 544), control=False):
    """Interrupt during thinking, adding frames and retaining exact sampled IDs."""
    question = ("New screen. Stop calculating. Report the colors of the first disk and the "
                "latest disk in order. Only two uppercase English color words, separated by a space."
                if len(colors) == 2 else
                f"Stop calculating. Report all {len(colors)} disk colors in chronological order "
                f"from the first screenshot to this one. Only {len(colors)} uppercase English "
                "color words separated by spaces, no punctuation.")
    # Only the current and previous PNGs are passed to the engine. No color names
    # are present in the instructions. Synthetic frames are ready before timing.
    images = [frame(color, (160 + (index*137 + j*269) % (size[0]-320),
                            160 + (index*41 + j*71) % (size[1]-320)),
                    question if j == len(cuts) else WORK, size)
              for j, color in enumerate(colors)]
    expected = " ".join(colors).upper()
    return sequence(srv, index, cuts, images, expected, size, colors[0] if control else None)


def sequence(srv, index, cuts, images, expected, size, control=None):
    """The next image and all prior images travel with an exact token prefix."""
    ids, result = [], []
    changed = None
    budget = 512
    matches = 0
    for j, cut in enumerate((*cuts, 0)):
        t = perf_counter()
        kwargs = {"enable_thinking": bool(cut)}
        rendered, thinking, cap = srv.prepare(images[:j+1], None, kwargs, max_new=budget if cut else 36)
        if thinking != bool(cut):
            raise ValueError("unexpected thinking mode")
        previous, emitted = len(ids), len(result)
        update = suffix(srv.tok, rendered) if j else rendered
        ids = [*ids, *result, *update]
        prepared = perf_counter()
        result, stats, next_change = generate(srv, ids, cap, cut)
        completed = perf_counter()
        budget -= len(result)
        if j:
            matched = cache_match(stats, previous, emitted, len(update))
            matches += int(matched)
            stats.update(expected_cache=previous + emitted - 1, cache_match=matched,
                         previous=previous, emitted=emitted, added=len(update),
                         change_to_first_ms=round(ms(changed, prepared) + stats["first_ms"], 2))
        if not cut:
            text = srv.tok.decode(result).split("<|im_end|>")[0].strip()
            hit = text == expected and stats["finish"] == "stop"
            # Only report public task answers. Never log generated reasoning or raw IDs.
            label = text if re.fullmatch(r"(?:(?:RED|GREEN|BLUE|YELLOW|LEFT|RIGHT)\s*)+", text) else "other"
            stats.update(expected=expected, answer=label, hit=hit,
                         change_ms=ms(changed, completed))
        report(trial=index, phase="thinking" if cut else "answer", frame=j+1,
               size=size, media_ms=ms(t, prepared), **stats)
        changed = next_change
    if control:
        # Same exact token prompt and image shapes, only the first image moves.
        # This forces a mismatched visual prefix without evicting user caches.
        images[0] = frame(control, (111, 111), WORK, size)
        t = perf_counter()
        altered, _, _ = srv.prepare(images, None, kwargs, max_new=36)
        if rendered != altered:
            raise ValueError("control changed the text or image grid")
        output, check, _ = generate(srv, ids, 36)
        check_hit = srv.tok.decode(output).split("<|im_end|>")[0].strip() == expected
        report(trial=index, phase="changed_first_image", hit=check_hit, elapsed_ms=ms(t), **check)
    return matches, hit


def tracking(srv):
    """Paired controls: invert only the first image. The final screen is identical."""
    size = (1280, 736)
    question = ("New screen. Stop calculating. Find the disk that matches the color "
                "of the disk in the first screenshot. Which side of this new screen "
                "is it on? Respond with only LEFT or RIGHT.")
    pairs = [("red", "blue"), ("yellow", "red"), ("blue", "yellow"),
             ("red", "yellow"), ("blue", "red"), ("yellow", "blue")]
    matched = hits = both = 0
    for k, pair in enumerate(pairs):
        latest = frame(pair[0], (220+k*17, 350+k*12), question, size, other=pair[1])
        correct = 0
        for i in range(2):
            target = (i+k) % 2
            first = frame(pair[target], (640, 145+k*71), WORK, size)
            kept, hit = sequence(srv, 8+2*k+i, [32], [first, latest],
                                 ("LEFT", "RIGHT")[target], size)
            matched += kept
            hits += hit
            correct += hit
        both += correct == 2
    report(phase="tracking", exact_cache=matched, updates=2*len(pairs),
           correct=hits, pairs_correct=both, pairs=len(pairs))


def busy_slot(srv):
    """Try a new image request on a running slot, BEFORE asking for any stop."""
    engine = srv.engine
    if engine.batch != 1 or not engine.info.get("continuous"):
        raise ValueError("busy slot probe requires one continuous batch slot")
    first = frame("orange", (171, 158), "List every prime below 10000. Work in order.")
    second = frame("purple", (564, 291), "What color is the newest disk? One uppercase word.")
    ids, _, cap = srv.prepare([first], None, {"enable_thinking": True}, max_new=512)
    media = srv.embeddings.path
    srv.embeddings.path = None
    stop = Event()
    tokens = []
    response = None
    try:
        for token in engine.generate(ids, cap, {}, Event(), embeddings=media, stop_soon=stop):
            if token is None:
                continue
            tokens.append(int(token))
            if len(tokens) != 24:
                continue
            # The first admission has released the control pipe. Slot 0 still
            # generates BT lines on its own queue while ENC and BGENI use control.
            start = perf_counter()
            rendered, _, _ = srv.prepare([first, second], None, {"enable_thinking": False}, max_new=32)
            update = suffix(srv.tok, rendered)
            context = [*ids, *tokens, *update]
            ready = perf_counter()
            command = f"BGENI 0 32 {srv.embeddings.path} " + ",".join(map(str, context))
            engine._send(command)
            response = engine.lines.get(timeout=10)
            report(phase="busy", sent_after=len(tokens), media_ms=ms(start, ready),
                   reply=response.strip() if response else None, command_ms=ms(ready))
            if not response or not response.startswith("ERR "):
                raise RuntimeError("unexpected response to simultaneous slot request")
            stop.set()
        report(phase="busy_end", drained=len(tokens), finish=engine.last["finish"])
        if not response or engine.last["finish"] != "cancel":
            raise ValueError("slot did not stop as expected")
        # Positive control. Re-send the identical native command once the slot
        # is idle. Run this last: raw slot commands bypass Python slot accounting.
        engine._send(command)
        while True:
            line = engine.lines.get(timeout=10)
            if not line or line.startswith(("ERR", "BWAIT")):
                raise ValueError(f"idle control failed: {line}")
            if line.startswith("BADM "):
                break
        report(phase="idle_same_command", reply=line.strip())
        if line.split()[2] != "0":
            while True:
                line = engine.slot_q[0].get(timeout=10)
                if not line:
                    raise ValueError("missing BDONE")
                if line.startswith("BDONE "):
                    report(phase="idle_end", finish=line.split()[3])
                    break
    finally:
        srv.drop_embeddings()
        srv.embeddings.path = media
        srv.drop_embeddings()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--direct", action="store_true", help="override --ple-io direct for this run only")
    parser.add_argument("--busy", action="store_true", help="also probe a second BGENI while slot 0 is busy")
    parser.add_argument("--chains", action="store_true", help="include five-frame chains and a changed-image control")
    parser.add_argument("--tracking", action="store_true", help="locate the old target on a different screen")
    args = parser.parse_args()
    with native(args) as srv:
        tests = [((24,), ("red", "blue")), ((57,), ("yellow", "red")), ((96,), ("blue", "yellow"))]
        if args.chains:
            tests += [((24, 40, 32, 56), palette.split()) for palette in [
                "blue red yellow green red", "green blue red blue yellow",
                "yellow red green blue green", "red green blue yellow blue",
                "blue yellow green red yellow"]]
        matches = hits = 0
        for i, (cuts, colors) in enumerate(tests):
            size = (960, 544) if len(cuts) == 1 else (1280, 736)
            kept, correct = trial(srv, i, cuts, colors, size, control=len(cuts) > 1)
            matches += kept
            hits += int(correct)
        report(phase="summary", exact_cache=matches, updates=sum(len(c) for c, _ in tests),
               correct=hits, trials=len(tests))
        if args.tracking:
            tracking(srv)
        if args.busy:
            busy_slot(srv)


if __name__ == "__main__":
    main()
