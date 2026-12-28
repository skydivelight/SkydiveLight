"""Thin adapters for the existing engine, server and client configuration schemas."""
import os
from pathlib import Path
import sys

from transport.endpoints import tls_url

from .presets import DAILY_CONTEXT, SIMPLE_CONTEXT, daily, engine_defaults
from .settings import (ENGINE_VERSION, bind, credential, defaults, desktop,
                       home, location, set_values, source)


def engine(args):
    cfg = source(args)
    service = cfg.setdefault("service", {})
    if args.socket is not None:
        from transport.endpoints import address
        if "url" in service or "socket" in service:
            raise ValueError("choose --socket or a configured service endpoint")
        if not args.socket.startswith("/"):
            raise ValueError("--socket requires an absolute Unix path")
        address("unix://" + args.socket)
        service["socket"] = args.socket
    bind(service, args.host, args.port, 9000)
    model = cfg.setdefault("model", {})
    if args.weights:
        model["weights"] = str(args.weights.expanduser().resolve())
    if not model.get("weights"):
        raise ValueError("provide a weights directory or [model].weights")
    set_values(model, version=args.engine_version, adapter=args.model)
    name = Path(model["weights"]).name.lower()
    model.setdefault("adapter", "deepseek" if "deepseek" in name else "qwen")
    adapter = model["adapter"].lower()
    if adapter not in ("qwen", "deepseek"):
        raise ValueError("adapter must be qwen or deepseek")
    if not model.get("version"):
        model["version"] = ENGINE_VERSION
    overrides = dict(tp=args.tp, ranks=args.dp, max_model_len=args.max_model_len,
                     trust_local_tokenizer=args.trust_remote_code,
                     continuous_idle_s=args.continuous_idle_s, vision_prefetch=args.vision_prefetch,
                     incremental_worker=args.incremental_worker, speculative=args.speculative,
                     draft_tokens=args.draft_tokens, graph_policy=args.graph_policy)
    tuning = dict(kv_cache_dtype=args.kv_cache_dtype,
                  gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=args.enforce_eager,
                  max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens)
    if "profile" in model:
        if args.preset or any(v is not None for v in (*overrides.values(), *tuning.values(), args.thinking_budget)):
            raise ValueError("a complete JSON profile cannot use inline tuning")
    else:
        opts = cfg.setdefault("engine", {})
        set_values(opts, **overrides)
        set_values(opts.setdefault("tuning", {}), **tuning)
        engine_defaults(adapter, opts, args)
        if any(type(opts[k]) is not int or opts[k] <= 0 for k in ("tp", "ranks", "max_model_len")):
            raise ValueError("parallel sizes and context must be positive")
        if opts.get("continuous_idle_s") == 0 and (opts.get("incremental_worker") or
                                                  opts.get("vision_prefetch", "off") != "off"):
            raise ValueError("streaming options require a positive continuous idle time")
        from deployment.engine import sampling_options
        sampling = cfg["sampling"] = sampling_options(cfg)
        opts.pop("sampling", None)
        set_values(sampling, thinking=args.thinking_budget)
        if type(sampling["thinking"]) is not int or sampling["thinking"] <= 0:
            raise ValueError("thinking budget must be a positive integer")
    credential(service, args.lease_file, preview=args.print_config)
    return cfg


def _target(section, endpoint, rank, version, file, preview):
    if endpoint:
        dest = location(endpoint)
        if tls_url(section.get("url")) and not tls_url(dest):
            raise ValueError("refusing to downgrade a TLS inference endpoint")
        if section.get("lease") and section.get("url") != dest and not file:
            raise ValueError("provide a new lease file when overriding a pinned inference endpoint")
        section.pop("socket", None)
        section["url"] = dest
    if "socket" not in section:
        section.setdefault("url", "tcp://127.0.0.1:9000")
    set_values(section, rank=rank, version=version)
    if not section.get("version"):
        section["version"] = ENGINE_VERSION
    defaults(section, rank=0, transfer="auto")
    credential(section, file, preview=preview)


def runtime(args):
    cfg = source(args)
    use_daily = daily(args)
    bind(cfg.setdefault("network", {}), args.host, args.port, 7443, desktop=True)
    app = cfg.setdefault("server", {})
    defaults(app, model="QWEN")
    custom_edits = "editable" in app
    defaults(app, language="en", scale="auto",
             editable=["language", "asr_language", "scale", "thinking"],
             allow_overlay=True, allow_input=False)
    set_values(app, model=args.model.upper() if args.model else None, language=args.language,
               allow_input=args.allow_input, allow_overlay=args.allow_overlay,
               continuous_task=args.continuous_task, max_thinking=args.max_thinking)
    native = home() / "native"
    rtc = cfg.setdefault("rtc", {})
    defaults(rtc, library=str(native / "libdatachannel.so"))
    defaults(rtc, reorder_video=True, port_range=[50000, 50100])
    for section, value in (("asr", args.asr), ("asr_en", args.asr_en)):
        if value is None and section not in cfg and not args.config:
            value = os.getenv("SKYDIVELIGHT_" + section.upper())
        if value is None:
            continue
        if value == "off":
            cfg.pop(section, None)
        else:
            dest = cfg.setdefault(section, {})
            dest.pop("socket", None)
            if tls_url(dest.get("url")) and not tls_url(value):
                raise ValueError("refusing to downgrade a TLS speech endpoint")
            dest["url"] = location(value)
    if "models" in cfg:
        specific = (args.engine, args.engine_rank, args.lease_file, args.background_rank,
                    args.background_lease_file, args.context_window, args.hz, args.thinking_budget,
                    args.codex, *compact_options(args))
        if args.background not in (None, "shared", "off") or any(v is not None for v in specific):
            raise ValueError("configure individual model routes inside [models] in the TOML")
        if app["model"] in cfg["models"]:
            raise ValueError("the primary model must be distinct from each named route")

    routes = [cfg, *cfg.get("models", {}).values()]
    for route in routes:
        if "models" in cfg and "foreground" not in route:
            raise ValueError("each model needs a foreground")
        _route(args, route, cfg.get("cli", {}), use_daily)

    budgets = [route.get("sampling", {}).get("thinking", 0) for route in routes]
    # With no local override, derive the ceiling from the connected engines.
    # A fixed ceiling here would reject a larger, explicitly tuned resident.
    if any(budgets):
        from deployment.engine import DEFAULT_THINKING
        app.setdefault("max_thinking", max(DEFAULT_THINKING, *budgets))
    maximum = app.get("max_thinking", 1)
    if type(maximum) is not int or maximum <= 0 or maximum < max(budgets):
        raise ValueError("max_thinking must cover the configured thinking budget")
    thresholds = [route["memory"]["threshold"] for route in routes if "memory" in route]
    if thresholds and use_daily:
        choices = [k * 1024 for k in (64, 96, 128, 192, 256, 320) if k * 1024 < min(thresholds)]
        app.setdefault("compaction_thresholds", choices)
        if app["compaction_thresholds"] and not custom_edits:
            app["editable"].append("compaction")
    return desktop(cfg, args)


def _route(args, cfg, inherited, use_daily):
    """Resolve each model independently. Only the primary CLI settings are inherited."""
    from deployment.compaction import configure

    front = cfg.setdefault("foreground", {})
    endpoint = args.engine or (None if args.config else os.getenv("SKYDIVELIGHT_ENGINE"))
    _target(front, endpoint, args.engine_rank, args.engine_version, args.lease_file, args.print_config)
    cli = cfg.setdefault("cli", dict(inherited))
    defaults(cli, executable=str(home() / "native" / "codex"),
             context_window=DAILY_CONTEXT if use_daily else SIMPLE_CONTEXT)
    set_values(cli, executable=args.codex, context_window=args.context_window)
    size = cli["context_window"]
    if type(size) is not int or size <= 0:
        raise ValueError("invalid context window")
    limit = cli.setdefault("auto_compact_token_limit",
                           850_000 if use_daily and size == DAILY_CONTEXT else size * 13 // 16)
    if type(limit) is not int or not 0 < limit <= size:
        raise ValueError("auto_compact_token_limit must fit the selected context window")
    cadence = cfg.setdefault("observation", {})
    set_values(cadence, hz=args.hz)
    if args.thinking_budget is not None:
        cfg.setdefault("sampling", {})["thinking"] = args.thinking_budget
    if "thinking" in cfg.get("sampling", {}):
        budget = cfg["sampling"]["thinking"]
        if type(budget) is not int or budget <= 0:
            raise ValueError("thinking budget must be a positive integer")
    back = args.background or (None if args.config else os.getenv("SKYDIVELIGHT_BACKGROUND"))
    if back == "off":
        cfg["background"] = False
        cfg.pop("memory", None)
    elif back == "shared":
        cfg["background"] = "shared"
    elif back or isinstance(cfg.get("background"), dict):
        if not isinstance(cfg.get("background"), dict):
            cfg["background"] = {}
        target = cfg["background"]
        _target(target, back, args.background_rank,
                front["version"] if args.engine_version or not target.get("version") else None,
                args.background_lease_file, args.print_config)
    if not isinstance(cfg.get("background"), dict):
        if args.background_lease_file:
            raise ValueError("a separate lease requires a background endpoint")
        if cfg.get("background") is False and args.background_rank is not None:
            raise ValueError("cannot select a background rank with compaction off")
    overrides = {}
    set_values(overrides, timeout=args.compact_timeout, reserve=args.compact_reserve,
               prefill_import=args.prefill_import, summary_words=args.summary_words)
    configure(cfg, size, threshold=args.compact_threshold, **overrides)
    if "background" in cfg:
        set_values(cfg["background"], rank=args.background_rank)


def compact_options(args):
    return (args.compact_threshold, args.compact_reserve, args.compact_timeout,
            args.prefill_import, args.summary_words)


def client(args):
    cfg = source(args)
    app = cfg.setdefault("client", {})
    network = cfg.setdefault("network", {})
    server = args.server or (None if args.config else os.getenv("SKYDIVELIGHT_SERVER"))
    if server:
        if "deployments" in cfg:
            raise ValueError("use the configured named deployment")
        if tls_url(network.get("url")) and not tls_url(server):
            raise ValueError("refusing to downgrade a TLS desktop endpoint")
        network.pop("host", None)
        network.pop("port", None)
        network["url"] = server
    elif not network and "deployments" not in cfg:
        network["url"] = "127.0.0.1:7443"
    platform = "linux" if args.headless else ("macos" if sys.platform == "darwin" else "windows")
    defaults(app, platform=platform)
    if (handle := args.monitor_handle) is not None:
        if app["platform"] != "windows" or args.headless or not 0 < handle < (1 << 64):
            raise ValueError("expected a valid Windows monitor handle")
        app.pop("hwnd", None)
        app.update(target="monitor", monitor=handle)
    native = home() / "native"
    rtc = cfg.setdefault("rtc", {})
    if app["platform"] == "windows":
        defaults(app, target="desktop", capture_library=str(native / "skydivelight_capture.dll"))
        defaults(rtc, library=str(native / "datachannel.dll"))
    elif app["platform"] == "linux":
        defaults(app, target="display")
        defaults(rtc, library=str(native / "libdatachannel.so"))
    if args.headless != (app["platform"] == "linux"):
        raise ValueError("X11 requires --headless and a Linux client configuration")
    set_values(app, language=args.language)
    if args.model:
        if "deployments" in cfg:
            from deployment.addresses import destinations
            if not args.headless or destinations(cfg)[app["deployment"]].model != args.model.upper():
                raise ValueError("use the model pinned by the selected deployment")
        else:
            app["expected_model"] = args.model.upper()
    return desktop(cfg, args)
