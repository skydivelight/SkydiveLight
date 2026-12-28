# 在 Windows 上用 Basalt 部署 skydivelight

[English](basalt-local.md) · [简体中文](basalt-local.zh-CN.md) · [快速开始](../README.zh-CN.md#quick-start)

在一台 Windows 电脑上，用一张 GPU 运行 Qwen4-35B-A3B，CPU 负责中英文语音识别。`sky.py basalt` 同时启动引擎、语音服务、Harness 和原版 Windows 客户端。无需另装 Linux 服务端或启动 Basalt HTTP 服务。

首次部署从[准备环境](#install)开始。已有可用的 Basalt 模型配置时，可以跳过模型下载，直接[核对视觉配置](#vision)。已安装全部组件时，跳到[检查并启动](#start)。运行中遇到问题可查[延迟统计](#stats)和[排障表](#troubleshooting)。

## 连接关系

```text
Windows 客户端
  │  TCP 7443 控制与信令 · WebRTC 屏幕与麦克风
  ▼
Harness
  ├── TCP 19001 ──► Basalt ──► Qwen4（GPU）
  ├── TCP  9100 ──► SenseVoice（CPU）
  └── 本地 Codex CLI（动作回执）
```

三个服务端口均绑定 `127.0.0.1`，适用于受信任的单用户电脑。客户端通过 WebRTC 传输屏幕和音频。Harness 将画面和语音转写交给 Qwen4，接收流式动作，再把执行结果交给模型。

<a id="install"></a>

## 1. 准备环境

| 组件 | 要求 |
|---|---|
| 系统与 GPU | Windows x64，NVIDIA Blackwell（计算能力 12.0）。参考机器使用 RTX 5090 D 32 GB。其他显卡先核对 [Basalt 平台要求](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/platforms.md)。 |
| 驱动与运行库 | NVIDIA R580 或更新驱动、CUDA 13 的 cuBLAS、[Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。 |
| Python | 使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和带 Tk 的 x64 Python 3.12。Basalt 和本项目各用一个 `.venv`。 |
| 存储 | 示例 [NVFP4 模型文件](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main) 约 34.4 GB。还需为环境、下载缓存和语音模型留出空间。 |

**先检查，再安装。** 在仓库根目录打开 PowerShell。首次创建环境时加 `--seed`，因为原版客户端安装器会调用 pip。已有 `.venv` 时跳过创建命令。

```powershell
uv --version
uv venv --python 3.12 --seed .venv
$env:SKYDIVELIGHT_HOME = Join-Path $PWD '.skydivelight'
.\.venv\Scripts\python.exe -X utf8 sky.py doctor client --preflight
```

处理所有 `FAIL` 并检查 `WARN` 后，在同一窗口继续。`SKYDIVELIGHT_HOME` 让安装器把客户端配置和 DLL 放进启动器使用的仓库目录。重新打开 PowerShell 后再次安装时，需要重设这个变量。

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py install client --current
uv pip install --python .\.venv\Scripts\python.exe -e ./inference -e ".[basalt]"
```

安装器会在 `.skydivelight/` 下生成缺失的 `client.toml`，并准备 `native/datachannel.dll` 和 `native/skydivelight_capture.dll`。启动器会传入本机地址，保留模板中的服务器地址即可。下载受限或需要本地编译时，见 [Windows 客户端安装](deployment.zh-CN.md#client)。

<a id="engine"></a>

## 2. 准备 Basalt 和 Qwen4

[当前适配器](../inference/basalt_backend/loader.py)检查引擎版本。下载 [Basalt 0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) 的 `basalt-v0.11.0-windows-x64.zip`，解压完整目录。以下示例假设解压到 `C:\Apps\Basalt`，该目录下应同时有 `bin`、`serve`、`tools`、`pyproject.toml` 和 `uv.lock`。

**另开一个 PowerShell 窗口**，在 Basalt 目录中运行本节命令。已有配套的 Python 3.12 环境时，可跳过 `uv sync`。

```powershell
Set-Location 'C:\Apps\Basalt'
uv sync --python 3.12
.\bin\basalt.exe doctor
```

先解决 `doctor` 报告的环境问题。需要下载视觉模型时，在同一目录运行以下命令。已有带视觉投影器的 Qwen4 模型包时跳过。

```powershell
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

<a id="vision"></a>

### 核对视觉配置

已有启动脚本时，找到脚本传给 Basalt 的 `--config` 文件。检查 `models` 中只有一个 Qwen4 模型，并设置 `"vision": "dynamic"` 和 `"max-running": 1`。保留已验证的显存和缓存设置。

新建配置时，将下例保存到 Basalt 目录下的 `qwen4.basalt.config`。这是 [Basalt v2 JSON](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/configuration/index.md)。`model` 相对于这个 JSON 文件解析。

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "gpu": 0,
      "vision": "dynamic",
      "max-running": 1,
      "kv": "int8",
      "max-context": 131072
    }
  ]
}
```

示例使用 GPU 0，最大上下文与本机 Harness 的 128K 预算对齐。通过以下命令检查配置语法。它不加载权重，实际显存占用取决于模型、上下文和同时运行的应用。

```powershell
.\bin\basalt.exe config check .\qwen4.basalt.config
```

检查通过后，**回到第一个 PowerShell 窗口**。后续命令均从 skydivelight 仓库根目录运行。启动器直接管理 `basalt.exe`。如果已用 BAT 或 `basalt serve` 加载同一模型，请先停止该实例以释放显存。

<a id="codex"></a>

## 3. 安装本地 Codex CLI

Harness 使用 [Codex CLI 0.150.1](https://github.com/openai/codex/releases/tag/rust-v0.150.1) 处理计划和动作回执。Windows 客户端安装器不会下载它。以下命令从官方发布页下载 x64 可执行文件，核对 SHA-256 后复制到项目目录。已有同版文件时可直接用 `--codex` 指定它的路径。

```powershell
$dir = '.\.skydivelight\native\codex-0.150.1'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$exe = Join-Path $dir 'codex.exe'
$url = 'https://github.com/openai/codex/releases/download/rust-v0.150.1/codex-x86_64-pc-windows-msvc.exe'
$sha = 'cbd657ddfe151d1a6ebad660beffdbd3265dc5aff4b3a6095124d3e2f0156f2f'
if (!(Test-Path -LiteralPath $exe)) {
    $part = "$exe.download"
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $part -ErrorAction Stop
    if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $sha) { throw 'Codex SHA-256 mismatch' }
    Move-Item -LiteralPath $part -Destination $exe
}
& $exe --version
```

确认版本输出包含 `0.150.1`。使用项目内的副本即可，无需替换全局 CLI。

<a id="speech"></a>

## 4. 准备中英文语音识别

下载 [SenseVoice INT8 模型包](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)。已有 `models\sensevoice\model.int8.onnx` 和 `models\sensevoice\tokens.txt` 时，可以直接执行本节最后的检查命令。

```powershell
$name = 'sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2'
$archive = Join-Path '.\.skydivelight' $name
$url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$name"
if (!(Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archive -ErrorAction Stop
}
$sha = '7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e'
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $sha) { throw 'SenseVoice SHA-256 mismatch' }
New-Item -ItemType Directory -Force -Path .\models\sensevoice | Out-Null
tar.exe -xf $archive -C .\models\sensevoice --strip-components=1
.\.venv\Scripts\python.exe -X utf8 sky.py doctor asr .\models\sensevoice --backend sensevoice
```

检查会在 CPU 上创建识别器，不打开麦克风。输出中的 `backend` 应为 `sensevoice`。中英文共用同一识别器，启动桌面时无需手动运行 ASR 服务。

<a id="paths"></a>

## 5. 告诉 skydivelight 模型在哪里

在仓库根目录下新建 `.skydivelight\basalt.toml`，保存为 UTF-8（无 BOM）。将下面两个路径换成自己的路径。这个文件由 Git 忽略，更新代码时可以保留。

```toml
[engine]
root = 'C:/Apps/Basalt'

[model]
weights = 'C:/Apps/Basalt/qwen4.basalt.config'
```

| 要指定的路径 | 配置文件中的位置 | 命令行覆盖 |
|---|---|---|
| Basalt 发行目录，下面能找到 `bin\basalt.exe` 和 `serve\server.py` | `basalt.toml` 的 `[engine] root` | `--root` |
| Basalt 读取的 JSON 配置文件 | `basalt.toml` 的 `[model] weights` | `--config` |
| Qwen4 的 `.basalt` 权重文件 | JSON 的 `models[0].model` | 在 JSON 中修改 |
| SenseVoice 的 ONNX 模型和词表目录 | 默认 `models\sensevoice` | `--weights` |

**特别注意**，`--config` 指向 Qwen4 的 JSON 配置，`--weights` 指向语音模型目录。TOML 内的相对路径以 TOML 所在目录为准，命令行路径以当前目录为准。命令行只覆盖本次指定的项。

**临时换模型**时可以只给 `--config`。同时给出 `--root` 和 `--config` 时，无需创建 TOML。以下命令只检查配置。

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --root "C:\Apps\Basalt" --config "C:\Apps\Basalt\qwen4.basalt.config" --dry-run
```

<details>
<summary>核对目录结构</summary>

使用默认路径时，下面这些文件应已就位。Basalt 的安装目录和权重可以放在其他磁盘。

```text
skydivelight/
├── sky.py
├── .venv/Scripts/python.exe
├── .skydivelight/
│   ├── basalt.toml
│   ├── client.toml
│   └── native/
│       ├── datachannel.dll
│       ├── skydivelight_capture.dll
│       └── codex-0.150.1/codex.exe
└── models/sensevoice/
    ├── model.int8.onnx
    └── tokens.txt
```

</details>

<a id="start"></a>

## 6. 检查并启动

下列命令使用第 5 节的 TOML。若选择命令行配置，请在 `--dry-run` 和启动命令中都带上路径参数。

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --dry-run
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --list-monitors
```

- `--dry-run` 检查启动配置、所需文件和本机客户端设置。看到「配置检查通过」后再启动。引擎版本、模型加载、显存和在线握手还需在实际启动时确认。
- `--list-monitors` 只读取显示器布局，无需配置模型。`primary` 指主屏，数字从 1 开始，以本次列表为准。改变显示器布局后请重新列出。

**只共享主屏**

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --monitor primary --stats
```

要共享列表中的第 2 块屏，将 `--monitor primary` 换成 `--monitor 2`。省略 `--monitor` 时沿用 `client.toml` 中的目标，原版模板的 `desktop` 会共享所有显示器。单屏模式下可在同一显示器上切换应用。

**第一次连接**

1. 等待终端显示「已连接本机 Qwen」并出现客户端窗口。此时尚未共享。检查共享范围、麦克风和字幕状态，再点击「**开始**」。这会共享所选画面和可用的麦克风，并允许键鼠控制。
2. 在共享屏上打开一个空白记事本窗口。先说“只用字幕描述当前窗口，不要点击”，再说“在空白文档里输入 hello，不要保存”。两步分别检查画面与语音理解、键盘执行。无需唤醒词。
3. 按 **F10** 停止共享。再次点击「开始」会建立新会话。关闭客户端窗口后，启动器会停止本次启动的服务。

客户端在顶部显示状态，模型调用 `say(...)` 时会显示底部字幕。普通文本回复可能只留在会话里。播放视频时建议戴耳机，避免扬声器声音触发新指令。

| 快捷键 | 作用 |
|---|---|
| **F8** | 暂停键鼠控制，继续传输音视频。需要立即接管时按此键，语音指令仍需模型处理。 |
| **F9** | 恢复键鼠控制，保留当前会话。 |
| **Ctrl+Alt+F8** | 切换麦克风。 |
| **F10** | 停止共享并结束当前会话。 |

<a id="settings"></a>

## 7. 调整观察、推理和长会话

运行 `.\.venv\Scripts\python.exe -X utf8 sky.py basalt --help` 查看全部参数。先用默认值完成一个任务，再一次只改一项，比较相同任务的耗时和错误次数。

| 参数 | 默认值 | 使用场景 |
|---|---|---|
| `--thinking` | 512 tokens | 可设 1–1024。简单定位可试较低值。涉及相似标题、连续纠错或多步规划时，先用默认值。 |
| `--hz` | 2 | 观察频率，单位 Hz。提高频率会增加处理新画面的机会，也可能增加换帧和预填充开销。 |
| `--stats` | 关闭 | 在终端输出下文的数值指标。排查结束后可省略。 |
| `--port`、`--engine-port`、`--asr-port` | 7443、19001、9100 | 分别为 Harness、推理、语音端口。选择三个互不相同的空闲端口。 |

客户端会恢复保存的模型偏好。连接后在「设置 → 观察与推理」核对实际思考预算和画面比例。多屏上看不清小字时，先只共享目标屏，选「自动」并放大应用内容。

<a id="memory"></a>

### 画面追加与历史续接

推理期间收到新画面时，[Basalt 后端](../inference/basalt_backend/engine.py)在允许中断的位置发送 STOP，收完已接受的 token，再带上新画面续推。同一轮决策可能分成多段。历史画面可以按引用复用，实际复用了多少 KV 缓存以引擎统计为准。

[本机启动器](../deployment/basalt_stack.py)让单卡专注于当前决策，在本地整理旧记录。达到 24 轮、24 张画面或约 24,576 个输入 token 时，会等待合适的轮次结束再整理。待确认的语音、工具反馈或中断的调用可能推迟整理。

- 通常保留最近 8 轮对话、动作与回执，以及最近 4 张画面。较早的已确认语音和已接受计划在 12 KiB 内按优先级保留。早期画面细节可能丢失。整理后的第一轮需要重建前缀。
- 约 64 条工具回执后，Harness 尝试切换到已预热的 CLI 会话，保留计划和已用调用编号。切换不需要重载模型或重新授权桌面。

<a id="stats"></a>

### 看懂 `--stats`

优先比较同类任务中 `segment=1`、`prefill=0` 的行。`-1` 表示缺少该项数据。

| 输出 | 如何解读 |
|---|---|
| `[basalt] turn`、`segment`、`images` | 一轮推理可能多次换帧。按 `turn` 分组，检查每轮有几段、每段带了多少张图。 |
| `prompt_tokens`、`reused`、`prompt_read` | 分别观察提示总长度、复用的前缀和本段读取的输入 token 数。 |
| `first_ms`、`total_ms` | 从工作线程开始处理本段到首个 token、到本段结束的时间，包含图片准备。首个 token 可能仍在思考。 |
| `[live] context`、`rounds`、`rebuild_next` | 当前上下文、保留的完整轮数、下一轮是否重建前缀。 |
| `receipt_wait_ms`、`renew_ms`、`renewed` | 推理结束后等待回执的时间、检查或切换 CLI 会话的时间、是否已切换。 |

若操作逐渐变慢，先看 `prompt_read` 是否持续增加，再对照 `rebuild_next=1` 后的几轮。若 `first_ms` 稳定而实际动作变慢，检查每轮分段数、`receipt_wait_ms` 以及是否反复重试。语音断句、屏幕采集、键鼠执行和应用刷新也会影响用户感受到的延迟。

<a id="troubleshooting"></a>

## 8. 升级和排障

升级前保留可用的 Basalt 目录和模型配置。更换发行包时解压到新目录，先检查引擎版本和依赖。不要混用不同版本的 `bin` 和 `serve`。更新 skydivelight 后，按[第 1 节](#install)重新安装匹配的客户端组件和 Python 依赖，再运行 `--dry-run`。

| 现象 | 先检查 |
|---|---|
| `No module named pip` | 已有 uv 环境可先执行 `uv pip install --python .\.venv\Scripts\python.exe pip`，再运行客户端安装命令。 |
| 预检提示 `Private release?` 或下载 DLL 返回 404 | 该提示涉及采集组件的下载权限。公开发布无需登录。私有发布需要有权限的 GitHub 账号，也可按[手动安装说明](deployment.zh-CN.md#client)准备匹配的 DLL。 |
| 找不到 `client.toml` 或 DLL | 检查安装时的 `SKYDIVELIGHT_HOME` 是否指向本仓库的 `.skydivelight`。按第 1 节在同一窗口重新安装。 |
| `缺少文件` 或路径解析错误 | 检查文件扩展名、TOML 编码和[路径对应表](#paths)。`root` 指向 `bin` 的上一级。 |
| `installed Basalt engine version does not match model.version` | 执行 `& 'C:\Apps\Basalt\bin\basalt.exe' --version`，确认选中 0.11.0 的完整发行包。 |
| `expected dynamic vision` 或 `expected a Qwen4 vision model` | 确认权重支持视觉、配置只列一个模型、`vision` 为 `dynamic` 且 `max-running` 为 1。 |
| `Basalt context exceeded after image expansion` | 图片展开后输入和输出预留量超出引擎容量。核对实际的 `max-context`，在显存允许时增大它。按 F10 重开可清空本次历史。 |
| 启动时端口被占用或握手超时 | 检查是否已有启动器在运行。引擎就绪后，启动器最多等待 30 秒完成语音与客户端检查。分别检查语音模型和端口。 |
| 能看到画面但没有语音响应 | 先运行[语音检查](#speech)，再检查 Windows 麦克风权限、客户端所选设备和静音状态。 |
| 能识别目标但输入被拒绝 | 确认没有按 F8 暂停。将目标窗口完整移入共享屏并使其获得焦点。单屏授权会限制锁鼠游戏常用的相对移动。 |

**单独检查客户端媒体组件**。下面的命令使用合成视频和音频检查本机库及编解码器，不采集桌面或麦克风。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m deployment.doctor client .\.skydivelight\client.toml --local-media
```

<details>
<summary>高级部署 · 单独启动 Basalt 推理服务</summary>

仅在自行管理 Harness 和语音服务时使用此方式。先关闭一键启动器，在仓库根目录新建私有文件 `basalt.local.toml`。它和 `.skydivelight/basalt.toml` 用途不同。替换示例路径和 `lease`，将同一个随机生成的私有 `lease` 填入 Harness 的 `[foreground]` 配置。占位值会被拒绝。

```toml
[service]
url = "tcp://127.0.0.1:19001"
lease = "replace-locally"

[model]
adapter = "qwen"
version = "0.11.0"
weights = 'C:/Apps/Basalt/qwen4.basalt.config'

[engine]
backend = "basalt"
root = 'C:/Apps/Basalt'

[sampling]
max_tokens = 2048
thinking = 512
temperature = 0.0
```

```powershell
.\.venv\Scripts\python.exe -X utf8 -m deployment.engine basalt.local.toml
```

在 Harness 的 `[foreground]` 中使用相同的 `url`、`lease` 和 `version`，设置 `rank = 0`，移除 `socket`。单卡首次联调时可在第一个表之前写 `background = false` 并移除 `[background]` 和 `[memory]`。单独启动引擎不会启用本机启动器的滚动历史策略、语音服务或桌面客户端。参阅[通用部署指南](deployment.zh-CN.md#network)。

</details>
