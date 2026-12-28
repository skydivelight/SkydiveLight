"""Start one skydivelight role, without importing other roles' backends."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from .cuda import memory_fraction, runtime_env
from .settings import public

SWITCH = argparse.BooleanOptionalAction


def common(p):
    p.add_argument("--config", type=Path, help="optional role TOML, explicit flags win")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--print-config", action="store_true", help="preview without files, network or GPUs")
    mode.add_argument("--dry-run", action="store_true", help="check the local installation and configuration")


def listen(p, port):
    p.add_argument("--host", help="listen address (default 127.0.0.1)")
    p.add_argument("--port", type=int, help=f"listen port (default {port})")


def gpu(p):
    p.add_argument("weights", nargs="?", type=Path, help="local model directory")
    p.add_argument("--tensor-parallel-size", "--tp", dest="tp", type=int)
    p.add_argument("--gpu-memory-utilization", type=memory_fraction)


def identity(p):
    p.add_argument("--preset", choices=("daily", "simple"),
                   help="daily (default, 1M) or simple (128K). TOML values and explicit flags override the preset")
    p.add_argument("--model", choices=("qwen", "deepseek"), type=str.lower)
    from .settings import DAILY_VERSION
    build = p.add_mutually_exclusive_group()
    build.add_argument("--engine-version", help="exact verified vLLM version (default pinned wheel)")
    build.add_argument("--daily-image", dest="engine_version", action="store_const", const=DAILY_VERSION,
                       help="select the tested Docker build. Use sky.py serve to launch it")
    p.add_argument("--lease-file", type=Path, help="private shared lease for remote inference")
    p.add_argument("--thinking-budget", type=int, help="thinking tokens (engine default 512, Harness inherits)")


def engine(p):
    common(p)
    listen(p, 9000)
    p.add_argument("--socket", help="listen on an absolute Unix socket path instead of TCP")
    gpu(p)
    identity(p)
    p.add_argument("--data-parallel-size", "--dp", dest="dp", type=int)
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument("--max-num-batched-tokens", type=int)
    p.add_argument("--graph-policy", choices=("auto", "desktop", "vllm"),
                   help="The daily preset uses auto. Choose desktop to pin visual buckets or vllm for native sizing.")
    p.add_argument("--trust-remote-code", "--trust-local-tokenizer", action=SWITCH,
                   help="allow the reviewed local Qwen4 tokenizer only")
    p.add_argument("--speculative", choices=("mtp", "dspark", "off"),
                   help="defaults to MTP for Qwen4 and DSpark for DeepSeek in daily")
    p.add_argument("--kv-cache-dtype", choices=("auto", "nvfp4"),
                   help="daily Qwen4 uses NVFP4 KV, auto restores the vLLM default")
    p.add_argument("--draft-tokens", type=int)
    p.add_argument("--enforce-eager", action=SWITCH)
    p.add_argument("--continuous-idle-s", type=float, help="0 disables continuous decoding and its defaults")
    p.add_argument("--vision-prefetch", choices=("off", "processor", "encoder"))
    p.add_argument("--incremental-worker", action=SWITCH)


def desktop(p):
    common(p)
    p.add_argument("--language", choices=("zh", "en"))
    p.add_argument("--rtc-library", type=Path)
    p.add_argument("--access", choices=("external", "trusted", "manual"),
                   help="external network protection, built-in pinned TLS or mutual TLS")


def runtime(p):
    desktop(p)
    listen(p, 7443)
    identity(p)
    p.add_argument("--engine", help="inference host:port (default 127.0.0.1:9000), TLS or Unix URL")
    p.add_argument("--engine-rank", type=int)
    p.add_argument("--background", help="shared (default, same instance), host:port, URL or off")
    p.add_argument("--background-rank", type=int)
    p.add_argument("--background-lease-file", type=Path)
    p.add_argument("--asr", help="speech gateway host:port, URL or off")
    p.add_argument("--asr-en", help="optional English gateway")
    p.add_argument("--context-window", type=int)
    p.add_argument("--codex", help="path to the native Codex executable")
    p.add_argument("--hz", type=float, help="server observation target in Hz (default from model policy)")
    p.add_argument("--max-thinking", type=int)
    p.add_argument("--allow-input", action=SWITCH, help="offer control, subject to local consent")
    p.add_argument("--allow-overlay", action=SWITCH)
    p.add_argument("--continuous-task", action=SWITCH,
                   help="override the server default for following a task across turns")
    p.add_argument("--compact-threshold", type=int, help="trigger in tokens")
    p.add_argument("--compact-reserve", type=int)
    p.add_argument("--compact-timeout", type=float)
    p.add_argument("--summary-words", type=int)
    p.add_argument("--prefill-import", action=SWITCH)


def client(p):
    desktop(p)
    p.add_argument("--server", help="desktop Harness host:port")
    p.add_argument("--monitor-handle", type=int, help="Windows HMONITOR for this launch only")
    p.add_argument("--model", choices=("qwen", "deepseek"), type=str.lower, help="pin the expected model")
    p.add_argument("--headless", action="store_true", help="use a dedicated X11 allocation")
    x11 = p.add_argument_group("X11 only")
    x11.add_argument("--display")
    for key in ("width", "height", "control-fd", "virtual-audio-fd"):
        x11.add_argument("--" + key, type=int)
    for key in ("share-video", "allow-input", "no-shm"):
        x11.add_argument("--" + key, action="store_true")


def asr(p):
    common(p)
    listen(p, 9100)
    gpu(p)
    p.add_argument("--backend", choices=("vllm", "nemotron", "sensevoice"),
                   help="vLLM (default), English Nemotron or multilingual SenseVoice on CPU")
    p.add_argument("--upstream", type=Path, help="existing vLLM HTTP Unix socket, gateway only")
    p.add_argument("--served-model-name")
    p.add_argument("--startup-timeout", type=float)
    p.add_argument("--voice-dbfs", type=float)
    for key in ("partial-blocks", "silent-blocks", "connections", "threads"):
        p.add_argument("--" + key, type=int)


def parser():
    root = argparse.ArgumentParser(prog="skydivelight", description=__doc__, allow_abbrev=False)
    roles = root.add_subparsers(dest="role", required=True)
    fetch = roles.add_parser("download", help="fetch weights or reuse a local directory")
    fetch.add_argument("repo", help="qwen, deepseek, asr, a Hub repository or an existing path")
    fetch.add_argument("--revision")
    fetch.add_argument("--output-dir", type=Path)
    fetch.add_argument("--offline", action="store_true")
    fetch.add_argument("--dry-run", action="store_true")
    checks = roles.add_parser("doctor", help="check a role without starting it")
    doctors = checks.add_subparsers(dest="role", required=True)
    for name, build, help_text in (
            ("serve", engine, "run a streaming inference resident"),
            ("runtime", runtime, "host the desktop Harness"),
            ("asr", asr, "start a speech recognizer and its gateway"),
            ("client", client, "open a desktop client")):
        command = "harness" if name == "runtime" else name
        aliases = ["runtime"] if name == "runtime" else []
        role = roles.add_parser(command, aliases=aliases, help=help_text, allow_abbrev=False)
        build(role)
        role.set_defaults(role=name)
        check = doctors.add_parser("engine" if name == "serve" else command, aliases=aliases,
                                   allow_abbrev=False)
        build(check)
        check.set_defaults(role=name, doctor=True)
        if name in ("runtime", "client"):
            check.add_argument("--online", action="store_true", help="probe dependencies without a desktop grant")
        if name == "client":
            check.add_argument("--local-media", action="store_true")
    return root


def config(args):
    from . import roles, speech
    build = {"serve": roles.engine, "runtime": roles.runtime, "client": roles.client, "asr": speech.settings}
    if getattr(args, "local_media", False) and args.online:
        raise ValueError("--local-media is an offline check and cannot use --online")
    if args.role == "client" and not args.headless and (
            args.share_video or args.allow_input or args.no_shm or any(v is not None for v in (
                args.display, args.control_fd, args.virtual_audio_fd, args.width, args.height))):
        raise ValueError("X11 grants and allocation parameters require --headless")
    return build[args.role](args)


async def check(args, cfg):
    from deployment.doctor import check as probe
    from .models import check_snapshot
    if args.role == "serve":
        check_snapshot(Path(cfg["model"]["weights"]))
    if args.role == "asr":
        if "upstream" in cfg:
            from .speech import ready
            await ready(cfg["upstream"], cfg["served_model_name"], 5.)
        elif cfg["backend"] == "sensevoice":
            from deployment.sensevoice_gateway import make_decoder
            make_decoder(cfg["weights"], cfg["threads"])
        else:
            if not cfg["weights"].is_dir():
                raise ValueError("ASR weights directory required")
            check_snapshot(cfg["weights"])
            if cfg["backend"] == "nemotron":
                from transformers import Nemotron3_5AsrForRNNT
            elif not (Path(sys.executable).parent / "vllm").is_file():
                raise ValueError("vLLM executable not found in the ASR environment")
        return {"role": "asr", "mode": "probe" if "upstream" in cfg else "offline", "backend": cfg["backend"]}
    role = {"serve": "engine", "runtime": "server"}.get(args.role, args.role)
    result = await probe(role, cfg, online=getattr(args, "online", False),
                         local_media=getattr(args, "local_media", False))
    if result.get("mode") == "probe":
        require_speech(result)
    return result


def require_speech(report):
    for route, state in report.get("asr_status", {}).items():
        if state != "gateway_ready":
            raise RuntimeError(f"ASR route {route} is {state}. Check --asr/--asr-en or omit speech.")


async def start_runtime(cfg):
    from deployment.doctor import check
    from deployment.server import host
    report = await check("server", cfg, online=True)
    require_speech(report)
    await host(cfg)


def run(args):
    if args.role == "download":
        from .models import download
        return download(args)
    cfg = config(args)
    if args.print_config:
        return public(cfg)
    if args.role == "serve":
        os.environ.update(runtime_env(sys.executable, os.environ))
    if args.dry_run or getattr(args, "doctor", False):
        return asyncio.run(check(args, cfg))
    if args.role == "serve":
        from deployment.engine import options, serve
        asyncio.run(serve(**options(cfg)))
    elif args.role == "runtime":
        asyncio.run(start_runtime(cfg))
    elif args.role == "asr":
        from .speech import launch
        asyncio.run(launch(cfg))
    elif args.headless:
        from deployment.addresses import destinations
        args.model = destinations(cfg)[cfg["client"].get("deployment")].model
        if not all((args.display, args.width, args.height, args.model, args.share_video)) or args.control_fd is None:
            raise ValueError("X11 needs --display --width --height --control-fd --share-video and a model pin")
        from deployment.x11 import _launch
        asyncio.run(_launch(args, cfg))
    else:
        from deployment.client import launch
        launch(cfg, prefer_config=bool(args.server or (not args.config and os.getenv("SKYDIVELIGHT_SERVER"))),
               language_override=args.language)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        result = run(args)
    except (KeyboardInterrupt, asyncio.CancelledError):
        return
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TimeoutError) as exc:
        cli.error(str(exc) or type(exc).__name__)
    if result is not None:
        print(json.dumps(result, default=str, indent=2, ensure_ascii=False))
