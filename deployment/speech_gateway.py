"""Device-independent streaming PCM gateway to a local transcription service."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import os
from pathlib import Path
import signal

from server.speech.asr import SpeechSettings
from server.speech.gateway import Transcriber, stream
from transport.endpoints import TCP, address
from .services import listener as network_listener


@asynccontextmanager
async def listener(target, accept, credentials):
    if isinstance(target, (TCP, tuple)):
        network = network_listener(target, credentials, "asr")
        if not isinstance(network, tuple):
            async with network.listen(accept) as server:
                yield server
            return
        async with await asyncio.start_server(accept, *target, ssl=network[2],
                                               ssl_handshake_timeout=8, limit=2048) as server:
            yield server
        return
    import socket
    if {"ca", "certificate", "key", "server_name"} & credentials.keys():
        raise ValueError("Unix endpoint does not use TLS credentials")
    if not target.is_absolute():
        raise ValueError("expected an absolute ASR socket path")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(str(target))
        inode = target.stat().st_ino
        try:
            async with await asyncio.start_unix_server(accept, sock=sock, limit=2048) as server:
                yield server
        finally:
            if target.is_socket() and target.stat().st_ino == inode:
                target.unlink()


async def serve_local(path, factory, settings, new_sentences, *, partial_blocks, connections,
                      silent_blocks=100):
    tasks = set()

    async def accept(reader, writer):
        task = asyncio.current_task()
        try:
            if len(tasks) >= connections:
                return
            tasks.add(task)
            await stream(reader, writer, factory, settings, partial_blocks, silent_blocks,
                         sentence_factory=new_sentences())
        except (ValueError, KeyError, TypeError, OSError, TimeoutError):
            pass
        finally:
            tasks.discard(task)
            writer.close()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), settings.close_timeout)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    # Windows asyncio.run handles Ctrl+C by cancelling the main task.
    signals = () if os.name == "nt" else (signal.SIGTERM, signal.SIGINT)
    for sig in signals:
        loop.add_signal_handler(sig, stop.set)
    try:
        async with listener(resolve(path), accept, {}):
            print("ready", flush=True)
            await stop.wait()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for sig in signals:
            loop.remove_signal_handler(sig)


def resolve(value):
    return address(value) if "://" in str(value) else Path(value)


async def serve(args):
    import httpx

    path = resolve(args.listen)
    if not args.upstream.is_socket():
        raise ValueError("require a local transcription socket")
    if min(args.partial_blocks, args.silent_blocks, args.connections) < 1:
        raise ValueError("invalid recognition limits")
    settings = SpeechSettings(voice_dbfs=args.voice_dbfs)
    os.umask(0o077)

    def client():
        transport = httpx.AsyncHTTPTransport(uds=str(args.upstream), limits=httpx.Limits(max_connections=1))
        return httpx.AsyncClient(transport=transport, base_url="http://localhost", trust_env=False,
                                 timeout=settings.final_timeout)

    async with client() as probe:
        response = await probe.get("/v1/models")
        response.raise_for_status()
        if args.model not in {m["id"] for m in response.json()["data"]}:
            raise ValueError("ASR model unavailable")

    tasks = set()

    async def accept(reader, writer):
        task = asyncio.current_task()
        try:
            if len(tasks) >= args.connections:
                return
            tasks.add(task)
            # No response, credentials, or pooled connection can outlive its stream.
            async with client() as http:
                await stream(reader, writer, Transcriber(http, args.model), settings,
                             args.partial_blocks, args.silent_blocks)
        except (ValueError, KeyError, TypeError, OSError, TimeoutError, httpx.HTTPError):
            pass
        finally:
            tasks.discard(task)
            writer.close()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), settings.close_timeout)

    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    try:
        credentials = {k: v for k, v in vars(args).items()
                       if k in ("ca", "certificate", "key", "server_name") and v is not None}
        async with listener(path, accept, credentials):
            print("ready", args.model, flush=True)
            await stop.wait()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", required=True, help="Unix socket path, tcp://host:port or tls://host:port")
    parser.add_argument("--server-name", help="name used by the TLS listener")
    parser.add_argument("--ca")
    parser.add_argument("--key")
    parser.add_argument("--certificate")
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--voice-dbfs", type=float, default=SpeechSettings().voice_dbfs)
    parser.add_argument("--partial-blocks", type=int, default=10)
    parser.add_argument("--silent-blocks", type=int, default=100)
    parser.add_argument("--connections", type=int, default=4)
    args = parser.parse_args()
    if any(k is not None for k in (args.ca, args.key, args.certificate)) and not all(
            (args.ca, args.key, args.certificate)):
        parser.error("mutual TLS requires --ca, --certificate and --key")
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
