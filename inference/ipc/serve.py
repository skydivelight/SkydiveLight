"""Resource lifecycle shared by the standalone engine and deployment CLI."""
import asyncio
from contextlib import AsyncExitStack
from inspect import isawaitable
import json
from pathlib import Path
import signal

from ..api import SessionOptions
from .identity import fingerprint, require_identity, runtime_digest
from .resident import Resident


def _signals(stack, stop):
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows ProactorEventLoop
            previous = signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
            stack.callback(signal.signal, sig, previous)
        else:
            stack.callback(loop.remove_signal_handler, sig)


async def serve(model, weights, version, lease, options, *, path=None, network=None,
                stop=None, loader=None, ready=None):
    require_identity(lease, version)
    if path is None and network is None:
        raise ValueError("at least one engine listener required")
    options = dict(options)
    implementation = options.pop("backend", "vllm")
    if implementation == "basalt":
        from ..basalt_backend.loader import check_listener, load
        check_listener(path, network)
        if loader is None:
            loader = load
    elif implementation != "vllm":
        raise ValueError("unsupported inference backend")
    elif loader is None:
        from ..vllm_backend.engine import VLLM
        loader = VLLM.load
    defaults = SessionOptions(**options.pop("sampling", {}))
    backend = await loader(model, Path(weights), version=version, **options)
    try:
        resident = Resident(backend, lease=lease, version=version, defaults=defaults)
        async with AsyncExitStack() as stack:
            if stop is None:
                stop = asyncio.Event()
                _signals(stack, stop)
            if path is not None:
                await stack.enter_async_context(resident.listen(path))
            endpoint = {}
            if isinstance(network, tuple):
                await stack.enter_async_context(resident.listen_tls(*network))
                endpoint["tls"] = network[:2]
            elif network is not None:
                stack.push_async_callback(resident.close)
                await stack.enter_async_context(network.listen(resident.accept_network))
                endpoint["tls" if network.tls_required else "tcp"] = (network.host, network.port)
            runtime = getattr(backend, "runtime", {})
            print(json.dumps(dict(model=model.value, socket=str(path) if path else None,
                                  **endpoint, ranks=backend.ranks,
                                  version=version, digest=fingerprint(), runtime=runtime,
                                  runtime_digest=runtime_digest(runtime))), flush=True)
            if ready is not None:
                ready.set()
            await stop.wait()
    finally:
        closing = backend.close()
        if isawaitable(closing):
            await closing
