"""Explicitly start one model. Device allocation belongs to the process launcher."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

from inference.ipc.identity import require_identity
from inference.ipc.serve import serve
from inference.models import Model
from .config import load
from transport.endpoints import address
from .services import listener, deployment_lease


DEFAULT_THINKING = 512


def sampling_options(config):
    """Merge independent sampling fields, never silently discard conflicting sources."""
    nested = config.get("engine", {}).get("sampling", {})
    direct = config.get("sampling", {})
    if not isinstance(direct, dict) or not isinstance(nested, dict):
        raise ValueError("sampling requires a table")
    if duplicate := nested.keys() & direct.keys():
        raise ValueError(f"duplicate sampling fields: {sorted(duplicate)}")
    return {"thinking": DEFAULT_THINKING} | nested | direct


def options(config):
    unexpected = config.keys() - {"service", "model", "engine", "sampling"}
    if unexpected:
        raise ValueError(f"unknown configuration sections: {sorted(unexpected)}")
    service, model = config["service"], config["model"]
    if (service.keys() - {"url", "lease", "ca", "key", "certificate", "socket", "server_name"}
            or model.keys() - {"adapter", "weights", "version", "profile"}):
        raise ValueError("invalid service or model configuration")
    path = Path(service["socket"]) if "socket" in service else None
    network = None
    if "url" in service:
        url = address(service["url"])
        if isinstance(url, Path):
            if path:
                raise ValueError("duplicate Unix listener")
            path = url
        else:
            network = url
    if path is None and network is None:
        raise ValueError("select an inference listener")
    if network is None and {"ca", "certificate", "key", "server_name"} & service.keys():
        raise ValueError("Unix endpoint does not use TLS credentials")
    try:
        adapter = Model[model["adapter"].upper()]
    except KeyError as exc:
        raise ValueError("unsupported model adapter") from exc
    opts = dict(config.get("engine", {}))
    if "profile" in model:
        if opts or "sampling" in config:
            raise ValueError("select either a complete JSON profile or inline configuration")
        opts = json.loads(Path(model["profile"]).read_text(encoding="utf8"))
        if not isinstance(opts, dict):
            raise ValueError("engine profile must be an object")
    opts["sampling"] = sampling_options({"engine": opts} if "profile" in model else config)
    if opts.get("backend") == "basalt":
        from inference.basalt_backend.loader import check_listener, check_settings
        check_listener(path, network)
        check_settings(adapter, model.get("version"), opts.get("root"), opts.get("direct", False),
                       opts.get("stats", False))
        allowed = {"backend", "root", "direct", "sampling", "stats"}
        opts["sampling"].setdefault("max_tokens", 2048)
    else:
        allowed = {"ranks", "tp", "speculative", "max_model_len", "draft_tokens", "tuning",
                   "trust_local_tokenizer", "reasoning_effort", "append_reserve_tokens", "sampling",
                   "continuous_idle_s", "vision_prefetch", "incremental_worker", "graph_policy"}
    if bad := opts.keys() - allowed:
        raise ValueError(f"unknown engine settings: {sorted(bad)}")
    lease = deployment_lease(service, network or path, model.get("version"))
    require_identity(lease, model.get("version"))
    if network:
        network = listener(network, service, "inference")
    return dict(model=adapter, weights=Path(model["weights"]), version=model["version"],
                lease=lease, options=opts, path=path, network=network)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    settings = options(load(args.config))
    print("Loading weights and preparing kernels. First-run compilation may take minutes. "
          "Wait for the ready JSON with runtime_digest.", file=sys.stderr, flush=True)
    asyncio.run(serve(**settings))


if __name__ == "__main__":
    main()
