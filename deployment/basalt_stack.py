"""Start the stock Windows client, Harness, speech gateway and one Basalt resident.

This is a process launcher only. Desktop permissions, WebRTC, inference scheduling,
tool validation, receipts and memory all belong to the normal SkyDiveLight roles.
"""

import argparse
import asyncio
from contextlib import suppress
from pathlib import Path
import secrets
import sys

from skydivelight import cli, speech
from . import doctor, engine, server
from .compaction import configure
from .config import read_config


ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".skydivelight"
NATIVE = HOME / "native"
VERSION = "0.11.0"
HOST = "127.0.0.1"


def parser():
    p = argparse.ArgumentParser(description="启动 SkyDiveLight 原版 Windows 客户端和本机 Basalt 服务")
    p.add_argument("--root", type=Path,
                   help="Basalt 发行目录，默认读取 .skydivelight/basalt.toml 的 [engine] root")
    p.add_argument("--config", type=Path,
                   help="Qwen4 的 .basalt.config 文件，默认读取 .skydivelight/basalt.toml 的 [model] weights")
    p.add_argument("--weights", type=Path, default=ROOT / "models" / "sensevoice",
                   help="SenseVoice 语音识别模型目录")
    p.add_argument("--codex", type=Path, default=NATIVE / "codex-0.150.1" / "codex.exe",
                   help="处理动作回执的 Codex CLI 可执行文件")
    p.add_argument("--direct", action="store_true", help="仅覆盖 Basalt 的 PLE I/O")
    p.add_argument("--thinking", type=int, default=engine.DEFAULT_THINKING,
                   help="思考预算，默认 %(default)s tokens")
    p.add_argument("--hz", type=float, default=2)
    p.add_argument("--port", type=int, default=7443)
    p.add_argument("--engine-port", type=int, default=19001)
    p.add_argument("--asr-port", type=int, default=9100)
    p.add_argument("--stats", action="store_true", help="在终端输出耗时、缓存和历史轮数，不记录内容")
    screen = p.add_mutually_exclusive_group()
    screen.add_argument("--list-monitors", action="store_true", help="列出当前显示器后退出，不加载模型")
    screen.add_argument("--monitor", metavar="primary|N", help="仅本次共享主屏或列表中的第 N 块屏")
    p.add_argument("--dry-run", action="store_true", help="只检查配置和文件，不启动设备或推理")
    return p


def screens():
    from client.platform.windows.capture import monitors
    return monitors()


def monitor_label(index, rect):
    left, top, right, bottom = rect
    primary = " 主屏" if (left, top) == (0, 0) else ""
    return f"{index}{primary}  {right - left}×{bottom - top}  左上角 ({left}, {top})"


def select_monitor(value):
    for index, (monitor, rect) in enumerate(screens(), 1):
        if value == str(index) or (value == "primary" and rect[:2] == (0, 0)):
            print("本次只共享显示器", monitor_label(index, rect))
            return monitor.hmonitor
    raise ValueError("显示器不存在，请用 --list-monitors 查看当前编号，或指定 --monitor primary")


def model_paths(args):
    """Explicit paths use the working directory. Saved paths use the TOML directory."""
    root, config = args.root, args.config
    path = HOME / "basalt.toml"
    if (root is None or config is None) and path.is_file():
        saved = read_config(path)
        if root is None:
            value = saved.get("engine", {}).get("root")
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{path} 中的 [engine] root 必须是非空路径")
                root = path.parent / value
        if config is None and "weights" in saved.get("model", {}):
            # read_config already resolves model.weights relative to the file.
            config = Path(saved["model"]["weights"])
    if root is None or config is None:
        raise ValueError(f"请指定 --root <Basalt 目录> 和 --config <模型.basalt.config>，"
                         f"或在 {path} 中设置 [engine] root 和 [model] weights")
    return root.resolve(), config.resolve()


def roles(args):
    """Build the same dictionaries accepted by deployment.engine/server/client."""
    ports = {args.port, args.engine_port, args.asr_port}
    if len(ports) != 3 or not all(1 <= port <= 65535 for port in ports):
        raise ValueError("三个本机服务需要不同的有效端口")
    if not 1 <= args.thinking <= 1024:
        raise ValueError("思考预算需要在 1 到 1024 之间")
    root, config = model_paths(args)
    address = f"{HOST}:{args.port}"
    # A fresh in-memory lease shared by the resident and its two logical roles.
    service = dict(url=f"tcp://{HOST}:{args.engine_port}", lease=secrets.token_hex(32))
    resident = dict(service=service, model=dict(adapter="qwen", version=VERSION,
                                                weights=str(config)),
                    engine=dict(backend="basalt", root=str(root), direct=args.direct,
                                stats=args.stats),
                    sampling=dict(max_tokens=2048, thinking=args.thinking, temperature=0.0))
    asr_args = cli.parser().parse_args(["asr", str(args.weights), "--backend", "sensevoice",
                                        "--host", HOST, "--port", str(args.asr_port)])
    asr = cli.config(asr_args)
    harness = dict(
        network=dict(host=HOST, port=args.port), access=dict(mode="external"),
        rtc=dict(library=str(NATIVE / "datachannel.dll"), reorder_video=True),
        server=dict(model="QWEN", language="zh", scale="auto", continuous_task=True,
                    editable=["language", "scale", "thinking"], max_thinking=1024,
                    allow_input=True, allow_overlay=True),
        foreground=dict(**service, version=VERSION, rank=0, transfer="raw"),
        cli=dict(executable=str(args.codex.resolve()), context_window=131072,
                 auto_compact_token_limit=106496),
        observation=dict(hz=args.hz, voice_standby=True),
        speech=dict(silence_ms=240, voice_dbfs=asr["voice_dbfs"]),
        asr=dict(url=asr["listen"]),
    )
    # Leave the full capacity available for unusual inputs, but keep the hot
    # transcript short. Batch changes to avoid invalidating KV on every frame.
    configure(harness, harness["cli"]["context_window"], threshold=24 * 1024,
              rolling_turns=24, keep=8, rolling_images=4, receipt_limit=64, trace_turns=args.stats)
    client = ["client", "--config", str(HOME / "client.toml"), "--server", address,
              "--access", "external", "--language", "zh", "--model", "qwen"]
    if args.monitor is not None:
        # Resolve before loading weights. A layout change must not silently pick a new index.
        client.extend(["--monitor-handle", str(select_monitor(args.monitor))])
    return resident, asr, harness, client


async def preflight(args, resident, asr, harness, client):
    root = Path(resident["engine"]["root"])
    for path in (Path(resident["model"]["weights"]), root / "bin" / "basalt.exe", root / "serve" / "server.py",
                 asr["weights"] / "model.int8.onnx", asr["weights"] / "tokens.txt", args.codex):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"缺少文件 {path}")
    engine.options(resident)
    await doctor.check("server", harness)
    config = cli.config(cli.parser().parse_args(client))
    await doctor.check("client", config)
    return config


async def run_client(command):
    # Keep Tk on its process's main thread, independent of the resident's DLLs.
    process = await asyncio.create_subprocess_exec(sys.executable, "-X", "utf8", "-m",
                                                   "skydivelight", *command, cwd=ROOT)
    try:
        if code := await process.wait():
            raise RuntimeError(f"Windows 客户端退出，状态码 {code}")
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()


async def start(args):
    if args.list_monitors:
        for index, (_, rect) in enumerate(screens(), 1):
            print(monitor_label(index, rect))
        return
    resident, asr, harness, client = roles(args)
    client_config = await preflight(args, resident, asr, harness, client)
    if args.dry_run:
        print("配置检查通过。Windows 客户端、Harness、SenseVoice 和 Basalt 文件就绪。")
        return

    print("正在加载本机 Basalt 和 SenseVoice，准备好后会打开 SkyDiveLight 窗口。", flush=True)
    ready = asyncio.Event()
    async with asyncio.TaskGroup() as group:
        jobs = [group.create_task(engine.serve(**engine.options(resident), stop=asyncio.Event(), ready=ready)),
                group.create_task(speech.launch(asr))]
        try:
            await ready.wait()
            async with asyncio.timeout(30):
                # Bind the local Harness while its existing health probes run.
                jobs.append(group.create_task(server.host(harness)))
                while True:
                    report = await doctor.check("server", harness, online=True)
                    if report["asr_status"].get("default") == "gateway_ready":
                        try:
                            # Windows can stall a connection started before listen().
                            async with asyncio.timeout(3):
                                await doctor.check("client", client_config, online=True)
                            break
                        except (ConnectionRefusedError, TimeoutError):
                            pass
                    await asyncio.sleep(.25)
            print("已连接本机 Qwen。请在客户端确认桌面和麦克风，点击「开始」共享并允许键鼠控制。"
                  "F8 暂停，F9 恢复，F10 停止共享。", flush=True)
            await run_client(client)
        finally:
            for job in reversed(jobs):
                job.cancel()


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        asyncio.run(start(args))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        while isinstance(exc, ExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        raise SystemExit(f"启动失败  {type(exc).__name__}  {exc}") from exc
