"""Opt-in local IPC deployment for one trusted user's Basalt model."""

import asyncio
from hashlib import file_digest
from ipaddress import ip_address
from pathlib import Path

from ..models import Model
from .engine import BasaltBackend
from .native import _release_paths


def check_listener(path, network):
    """Check both the configured address and the concrete listener before loading."""
    host = network[0] if isinstance(network, tuple) else getattr(network, "host", None)
    if path is None and isinstance(host, str):
        try:
            if ip_address(host).is_loopback:
                return
        except ValueError:
            pass
    raise ValueError("Basalt IPC requires one literal loopback address, e.g. tcp://127.0.0.1:19001")


def check_settings(model, version, root, direct, stats=False):
    if model is not Model.QWEN or version != "0.11.0":
        raise ValueError("Basalt requires the Qwen4 adapter and engine version 0.11.0")
    if not isinstance(root, (str, Path)) or not Path(root).is_absolute():
        raise ValueError("set engine.root to the absolute Basalt release directory")
    if type(direct) is not bool:
        raise ValueError("engine.direct must be a boolean")
    if type(stats) is not bool:
        raise ValueError("engine.stats must be a boolean")


def _profile(root, config, version):
    # Query the same binary the native driver will open. The release parses --version.
    exe = (root / "bin" / "basalt.exe").resolve(strict=True)
    with _release_paths(root):
        from serve.config import engine_build_of
        build = engine_build_of(str(exe))
    if not build or build["version"] != version:
        raise ValueError("installed Basalt engine version does not match model.version")
    with config.open("rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    return dict(backend="basalt", version=version, commit=build.get("commit"),
                weights_config=digest)


async def load(model, weights, *, version, root, direct=False, stats=False):
    """For Basalt, model.weights points to the existing single-model .basalt.config."""
    check_settings(model, version, root, direct, stats)
    root, config = Path(root).resolve(), Path(weights).resolve(strict=True)
    runtime = await asyncio.to_thread(_profile, root, config, version)
    backend = BasaltBackend(root, config, direct=direct, **({"stats": True} if stats else {}))
    await backend.__aenter__()
    try:
        backend.runtime = dict(runtime, direct=direct, context=backend._driver.max_context,
                               dp=backend.ranks, max_seqs=1)
        return backend
    except BaseException:
        await backend.close()
        raise
