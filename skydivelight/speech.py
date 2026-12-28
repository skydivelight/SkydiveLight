"""Own exactly one optional vLLM child. External recognition sockets remain external."""
import argparse
import asyncio
import os
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory

from .cuda import runtime_env
from .settings import bind, source


def settings(args):
    cfg = source(args)
    if cfg.keys() - {"asr"}:
        raise ValueError("use an [asr] table for the speech launcher")
    data = cfg.get("asr", {})
    names = ("weights", "host", "port", "upstream", "served_model_name", "backend", "tp",
             "gpu_memory_utilization", "startup_timeout", "voice_dbfs", "connections",
             "silent_blocks", "partial_blocks", "threads")
    if not isinstance(data, dict) or set(data) - set(names):
        raise ValueError("invalid [asr] configuration")
    for name in names:
        if (value := getattr(args, name)) is not None:
            data[name] = value
    for key in ("weights", "upstream"):
        if key in data:
            data[key] = Path(data[key]).expanduser().resolve()
    if ("weights" in data) == ("upstream" in data):
        raise ValueError("choose one local ASR model directory or --upstream /path/to/socket")
    listener = {}
    bind(listener, data.pop("host", None), data.pop("port", None), 9100)
    from server.speech.asr import SpeechSettings
    opts = dict(listen=listener["url"], backend="vllm", tp=1, startup_timeout=600.,
                voice_dbfs=SpeechSettings().voice_dbfs, connections=4,
                served_model_name="speech", silent_blocks=100, partial_blocks=10, threads=4) | data
    if opts["backend"] not in ("nemotron", "sensevoice", "vllm"):
        raise ValueError("unsupported ASR backend")
    if opts["backend"] == "sensevoice" and set(data) & {
            "upstream", "tp", "gpu_memory_utilization", "served_model_name", "startup_timeout"}:
        raise ValueError("SenseVoice requires local ONNX weights and CPU settings")
    if opts["backend"] == "nemotron" and set(data) & {
            "upstream", "tp", "gpu_memory_utilization", "served_model_name", "partial_blocks",
            "silent_blocks", "startup_timeout"}:
        raise ValueError("Nemotron is a local CPU streaming recognizer")
    if opts["backend"] == "vllm" and "threads" in data:
        raise ValueError("--threads applies to CPU speech backends")
    if "upstream" in opts and set(data) & {"tp", "gpu_memory_utilization", "startup_timeout"}:
        raise ValueError("external upstream owns model startup and GPU settings")
    if not 0 < opts["startup_timeout"] <= 86400 or any(
            type(opts[k]) is not int or opts[k] < 1
            for k in ("tp", "connections", "partial_blocks", "silent_blocks", "threads")):
        raise ValueError("invalid ASR limits")
    SpeechSettings(voice_dbfs=opts["voice_dbfs"])
    return opts


async def ready(path, name, timeout):
    import httpx
    async with asyncio.timeout(timeout):
        while True:
            if path.is_socket():
                try:
                    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(path)),
                                                 trust_env=False, timeout=2.) as client:
                        response = await client.get("http://localhost/v1/models")
                        if response.is_success:
                            if name not in {model["id"] for model in response.json()["data"]}:
                                raise ValueError("ASR model name mismatch")
                            return
                except httpx.TransportError:
                    pass
            await asyncio.sleep(.25)


async def supervise(command, env, gateway):
    """Terminate the private process group on interrupt, startup failure or gateway exit."""
    loop = asyncio.get_running_loop()
    parent = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, parent.cancel)
    try:
        child = await asyncio.create_subprocess_exec(*command, env=env, start_new_session=True)
        stopped = asyncio.create_task(child.wait())
        serving = asyncio.create_task(gateway())
        try:
            await asyncio.wait((stopped, serving), return_when=asyncio.FIRST_COMPLETED)
            if stopped.done():
                raise RuntimeError(f"ASR worker exited unexpectedly ({stopped.result()})")
            await serving
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(child.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    await asyncio.wait_for(asyncio.shield(stopped), timeout=10)
                    break
                except TimeoutError:
                    continue
            await stopped
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


async def launch(opts):
    from deployment.speech_gateway import serve
    from .cuda import memory_fraction
    args = argparse.Namespace(**opts, model=opts["served_model_name"])
    if "upstream" in opts:
        return await serve(args)
    if not args.weights.is_dir():
        raise ValueError("ASR weights directory is missing")
    if args.backend == "sensevoice":
        from deployment.sensevoice_gateway import run
        return await run(args)
    if args.backend == "nemotron":
        from deployment.nemotron_gateway import run
        args.model = args.weights
        return await run(args)
    exe = Path(sys.executable).parent / "vllm"
    if not exe.is_file():
        raise ValueError("install the speech backend in this environment or use --upstream")
    with TemporaryDirectory(prefix="sky-asr-") as tmp:
        args.upstream = Path(tmp) / "speech.sock"
        command = [str(exe), "serve", str(args.weights), "--served-model-name", args.model,
                   "--tensor-parallel-size", str(args.tp), "--uds", str(args.upstream)]
        if "gpu_memory_utilization" in opts:
            command.extend(["--gpu-memory-utilization", str(memory_fraction(args.gpu_memory_utilization))])

        async def gateway():
            await ready(args.upstream, args.model, args.startup_timeout)
            await serve(args)

        await supervise(command, runtime_env(exe, os.environ), gateway)
