"""Measure speech end to validated click on synthetic 4K buttons. No desktop input."""

import argparse
import asyncio
from contextlib import aclosing, asynccontextmanager, closing
from dataclasses import dataclass, replace
from http.client import HTTPConnection, HTTPException
from math import ceil
from pathlib import Path
import re
from secrets import randbits
from statistics import median
import subprocess
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from client.capture import BgraFrame, BLOCK_NS
from client.media.av import AvEncoder
from deployment.sensevoice_gateway import make_decoder
from deployment.services import ExternalService
from server.actions.desktop import Desktop
from server.media.av import Receiver, VideoDecoder
from server.observation.display import Display
from server.runtime.audio import DecodedPCM
from server.speech.asr import SocketRecognizer, SpeechSettings
from server.speech.gateway import stream
from shared.events import FrameRef
from . import basalt_bench as bench
from .voice_samples import microphone, replay, synthesize


VOICE = replace(bench.GRANT, audio=True)
ZH = dict(zip(bench.LABELS, ("搜索", "设置", "文件", "帮助", "主页", "历史记录", "工具", "项目",
                             "下载", "照片", "音乐", "日历", "笔记", "主题", "账户", "任务"), strict=True))


@asynccontextmanager
async def speech_service(args, settings):
    """Use the project's PCM protocol with either a running gateway or a private one."""
    service = ExternalService("127.0.0.1", args.asr_port or 0, "asr")
    if args.asr_port:
        yield service.open
        return
    decode = make_decoder(args.weights, args.threads)
    await decode(bytes(16000), lambda _: None)

    async def accept(reader, writer):
        await stream(reader, writer, decode, settings, partial_blocks=10)

    async with service.listen(accept) as server:
        port = server.sockets[0].getsockname()[1]
        yield ExternalService("127.0.0.1", port, "asr").open


@dataclass
class Speech:
    first: int = 0
    last: int = 0
    final: int = 0
    text: str = ""

    async def track(self, samples, dbfs):
        threshold = 32768 ** 2 * 10 ** (dbfs / 10)
        async for end, block in samples:
            pcm = np.frombuffer(block, dtype="<i2").astype(np.float32)
            if np.mean(pcm * pcm) > threshold:
                self.first = self.first or end - BLOCK_NS
                self.last = end
            yield end, block


async def recognize(samples, recognizer, settings, display):
    result = Speech()
    encoded = AvEncoder().audio(VOICE.scope, result.track(samples, settings.voice_dbfs))
    decoded = Receiver(VOICE, SimpleNamespace(audio=lambda: encoded), display).audio()
    # Closing in reverse order releases the pending microphone read even on timeout.
    async with (aclosing(samples), aclosing(encoded), aclosing(decoded),
                aclosing(DecodedPCM(recognizer).recognize(decoded)) as events):
        async for event in events:
            if event.kind == "final":
                result.final = perf_counter_ns()
                result.text = event.text
                break
    return result


def instruction(lang, label):
    return f"请点击{ZH[label]}按钮。" if lang == "zh" else f"Click the {label} button."


def normalized(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def spoken_request(model, text, image, mode="json"):
    # Neither the reference transcript nor the expected label is provided to Qwen.
    prompt = f"Voice command: {text}\nFind the requested button in this screenshot. "
    options = {}
    if mode == "json":
        prompt += ("Use action click with the button center x and y normalized to 0-1000 "
                   "in each axis, origin top left. Use action wait if unclear.")
        axis = {"type": "integer", "minimum": 0, "maximum": 1000}
        schema = {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["click", "wait"]}, "x": axis, "y": axis},
            "required": ["action", "x", "y"], "additionalProperties": False}
        options["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "decision", "strict": True, "schema": schema}}
    else:
        prompt += ("Return only click(x,y) with integer coordinates normalized to 0-1000 "
                   "in each axis, origin top left. If unclear return wait().")
    return dict(model=model, temperature=0, max_tokens=48, **options,
                enable_thinking=False, reasoning_effort="none",
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": bench.image_url(image)}},
                    {"type": "text", "text": prompt},
                ]}])


def report(lang, rows):
    n = len(rows)
    print(f"{lang}  exact={sum(r[0] for r in rows)}/{n}  hits={sum(r[1] for r in rows)}/{n}  "
          f"hits<1s={sum(r[1] and r[4] < 1000 for r in rows)}/{n}")
    for i, label in enumerate(("speech end -> final", "final -> plan", "speech end -> plan",
                               "speech start -> plan"), 2):
        values = sorted(row[i] for row in rows if row[i] is not None)
        if values:
            p95 = values[ceil(.95 * len(values)) - 1]
            print(f"  {label}: p50={median(values):.1f} p95={p95:.1f} max={max(values):.1f} ms "
                  f"(n={len(values)})")


async def evaluate(args, lang, conn, key, model, recognizer, settings):
    warmup = 0 if args.mic else 1
    labels = [bench.LABELS[i % len(bench.LABELS)] for i in range(-warmup, args.rounds)]
    phrases = [(lang, instruction(lang, label)) for label in labels]
    clips = [None] * len(labels) if args.mic else await asyncio.to_thread(synthesize, phrases)
    display = Display(((0, 0, *bench.SOURCE),), args.scale)
    decoder = VideoDecoder(VOICE, display, transport="source")
    rows = []
    results = {}

    async def frames():
        # Give each language a distinct layout so a preceding trial cannot prime the image cache.
        seed = args.seed + (1000 if lang == "en" else 0)
        for seq, (label, (_, text), clip) in enumerate(zip(labels, phrases, clips), 1):
            source, _, target = bench.synthetic("buttons", seq, seed, target_label=label)
            raw = BgraFrame(source.tobytes("raw", "BGRA"), (0, 0, *bench.SOURCE))
            if args.mic:
                input(f"Press Enter, then say: {text} ")
            samples = microphone() if args.mic else replay(clip, settings.silence_ms)
            try:
                async with asyncio.timeout(12):
                    speech = await recognize(samples, recognizer, settings, display)
            except TimeoutError:
                speech = Speech()
            if not speech.text or not speech.last:
                print(f"{lang} #{seq-warmup} {text}  no final speech  MISS", flush=True)
                if seq > warmup:
                    rows.append((False, False, None, None, None, None))
                continue
            results[seq] = speech, target, text
            yield FrameRef(VOICE.scope, seq, "synthetic", perf_counter_ns(), *bench.SOURCE), raw

    async for packet in AvEncoder().video(frames()):
        seq = packet.frame.seq
        speech, (x, y), text = results.pop(seq)
        view = display.bind(packet.frame, await decoder(packet))
        body = spoken_request(model, speech.text, view.image, args.mode)
        reply = await asyncio.to_thread(bench.request, conn, key, body)
        desktop = Desktop(VOICE.scope, profile=bench.PROFILE)
        try:
            point = bench.planned_click(reply, desktop, view, args.mode)
        except (ValueError, TypeError, KeyError):
            point = None
        end = perf_counter_ns()
        exact = normalized(text) == normalized(speech.text)
        hit = point is not None and abs(point[0] - x) <= 160 and abs(point[1] - y) <= 48
        asr = (speech.final - speech.last) / 1e6
        plan = (end - speech.final) / 1e6
        total = (end - speech.last) / 1e6
        start = (end - speech.first) / 1e6
        sample = "warmup" if seq <= warmup else f"#{seq - warmup:02}"
        print(f"{lang} {sample}  {text} -> {speech.text}  exact={exact}  ASR={asr:.1f} "
              f"plan={plan:.1f} total={total:.1f} from_start={start:.1f} ms  "
              f"target={(x, y)} plan={point} {'hit' if hit else 'MISS'}", flush=True)
        if seq > warmup:
            rows.append((exact, hit, asr, plan, total, start))
    report(lang, rows)


async def run(args):
    settings = SpeechSettings(silence_ms=args.silence_ms)
    with closing(HTTPConnection("127.0.0.1", args.port, timeout=60)) as conn:
        key, model = bench.connect_model(conn, args.model)
        print(f"{model}  mode={args.mode} seed={args.seed} scale={args.scale} silence={settings.silence_ms}ms "
              f"source={'microphone' if args.mic else 'Windows TTS'}", flush=True)
        async with speech_service(args, settings) as connect:
            recognizer = SocketRecognizer(VOICE.scope, connect=connect, settings=settings)
            await recognizer.probe()
            for lang in args.language:
                await evaluate(args, lang, conn, key, model, recognizer, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8149)
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=("json", "point"), default="json")
    parser.add_argument("--asr-port", type=int, help="existing local SkydiveLight speech gateway")
    parser.add_argument("--weights", type=Path, default=Path("models/sensevoice"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--silence-ms", type=int, default=300, help="multiple of 20 ms")
    parser.add_argument("--seed", type=int, default=randbits(32))
    parser.add_argument("--scale", choices=("auto", "1/4"), default="auto")
    parser.add_argument("--language", nargs="+", choices=("zh", "en"), default=["zh"])
    parser.add_argument("--rounds", type=int, default=16, help="trials per language")
    parser.add_argument("--mic", action="store_true", help="prompt for real speech instead of Windows TTS")
    args = parser.parse_args()
    if not (1 <= args.rounds <= 100 and 20 <= args.silence_ms <= 2000 and not args.silence_ms % 20
            and all(1 <= p <= 65535 for p in (args.port, args.asr_port) if p is not None)):
        parser.error("check rounds (1..100), silence (20..2000 ms in 20 ms steps) and local ports")
    try:
        asyncio.run(run(args))
    except (OSError, HTTPException, RuntimeError, ValueError, subprocess.SubprocessError, ImportError) as exc:
        parser.exit(1, f"Voice benchmark: {exc}\n")


if __name__ == "__main__":
    main()
