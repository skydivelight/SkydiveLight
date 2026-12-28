# Deploying skydivelight with Basalt on Windows

[English](basalt-local.md) · [简体中文](basalt-local.zh-CN.md) · [Quick start](../README.md#quick-start)

Run Qwen4-35B-A3B on one GPU and recognize English and Chinese speech on the CPU, all on one Windows PC. `sky.py basalt` starts the engine, speech service, Harness and stock Windows client together. You can skip the Linux server installation and the Basalt HTTP server.

For a new installation, start with [the prerequisites](#install). If you already run Qwen4 in Basalt, skip the model download and [check your vision settings](#vision). If everything is installed, go to [Check and start](#start). For a running session, see [latency metrics](#stats) and [troubleshooting](#troubleshooting).

## What connects to what

```text
Windows client
  │  TCP 7443 control and signaling · WebRTC screen and microphone
  ▼
Harness
  ├── TCP 19001 ──► Basalt ──► Qwen4 (GPU)
  ├── TCP  9100 ──► SenseVoice (CPU)
  └── local Codex CLI (action receipts)
```

All three service ports bind to `127.0.0.1`. Use this setup on a trusted, single-user PC. The client sends screen video and audio over WebRTC. The Harness passes frames and transcripts to Qwen4, streams actions to the client and returns the results to the model.

<a id="install"></a>

## 1. Prepare the environment

| Component | Requirements |
|---|---|
| OS and GPU | Windows x64 with an NVIDIA Blackwell GPU (compute capability 12.0). The reference PC uses an RTX 5090 D 32 GB. Check the [Basalt platform requirements](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/platforms.md) for other hardware. |
| Driver and libraries | NVIDIA R580 or later, cuBLAS for CUDA 13 and the [Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). |
| Python | Use [uv](https://docs.astral.sh/uv/getting-started/installation/) and 64-bit Python 3.12 with Tk. Basalt and skydivelight each have their own `.venv`. |
| Storage | The example [NVFP4 model file](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main) is about 34.4 GB. Allow additional space for the environments, download cache and speech model. |

**Check before installing.** Open PowerShell at the repository root. Use `--seed` for a new environment because the client installer calls pip. Skip the environment creation command if `.venv` already exists.

```powershell
uv --version
uv venv --python 3.12 --seed .venv
$env:SKYDIVELIGHT_HOME = Join-Path $PWD '.skydivelight'
.\.venv\Scripts\python.exe -X utf8 sky.py doctor client --preflight
```

Resolve any `FAIL` results and review warnings before continuing in the same window. `SKYDIVELIGHT_HOME` directs the installer to the project directory the launcher uses for the client configuration and DLLs. Set it again if you reinstall from a new PowerShell session.

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py install client --current
uv pip install --python .\.venv\Scripts\python.exe -e ./inference -e ".[basalt]"
```

The installer creates `.skydivelight/client.toml` if missing and prepares `native/datachannel.dll` and `native/skydivelight_capture.dll` under the same directory. Leave the template’s server address in place. The launcher supplies the local address. For restricted downloads or a local build, see [Windows client installation](deployment.md#client).

<a id="engine"></a>

## 2. Prepare Basalt and Qwen4

The [adapter](../inference/basalt_backend/loader.py) checks the engine version. Download `basalt-v0.11.0-windows-x64.zip` from the [Basalt 0.11.0 release](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) and extract the entire archive. The example uses `C:\Apps\Basalt` for the directory containing `bin`, `serve`, `tools`, `pyproject.toml` and `uv.lock`.

**Open a second PowerShell window** in the Basalt directory for this section. Skip `uv sync` if the matching Python 3.12 environment is already in place.

```powershell
Set-Location 'C:\Apps\Basalt'
uv sync --python 3.12
.\bin\basalt.exe doctor
```

Resolve any failures reported by `doctor`. To download the vision model, run the following command in the same directory. Skip it if you already have a Qwen4 pack with a vision projector.

```powershell
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

<a id="vision"></a>

### Check your vision settings

If you already launch Basalt with a script, find the file it passes to `--config`. Keep a single Qwen4 entry in `models` and set `"vision": "dynamic"` and `"max-running": 1`. Keep any memory and cache settings that already work on your machine.

For a new setup, save the example below as `qwen4.basalt.config` in the Basalt directory. It uses [Basalt v2 JSON](https://github.com/jesdga95/basalt/blob/v0.11.0/docs/configuration/index.md). The `model` path is relative to this JSON file.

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

The example uses GPU 0 and matches the local Harness budget of 128K tokens. Check the configuration syntax below. This check does not load the weights. Actual VRAM use depends on the model, context and other running applications.

```powershell
.\bin\basalt.exe config check .\qwen4.basalt.config
```

Once the check passes, **return to the first PowerShell window** at the skydivelight repository root for all remaining commands. The launcher manages `basalt.exe` directly. If a batch file or `basalt serve` already loaded the same model, stop that instance to free its VRAM.

<a id="codex"></a>

## 3. Install the local Codex CLI

The Harness uses [Codex CLI 0.150.1](https://github.com/openai/codex/releases/tag/rust-v0.150.1) for plans and action receipts. The Windows client installer leaves this step to you. The commands below download the x64 executable, check its SHA-256 against the release and copy it into the project. If you have this version elsewhere, pass its path with `--codex`.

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

Check that the output includes `0.150.1`. The project uses this local copy, so you can leave your global CLI unchanged.

<a id="speech"></a>

## 4. Set up English and Chinese speech recognition

Download the [SenseVoice INT8 model](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html). If you already have `models\sensevoice\model.int8.onnx` and `models\sensevoice\tokens.txt`, skip to the last command in this section.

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

The check creates a recognizer on the CPU without opening the microphone. Look for `sensevoice` in the `backend` field. Both languages share one recognizer. The desktop launcher starts the speech service for you.

<a id="paths"></a>

## 5. Point skydivelight at the model

Create `.skydivelight\basalt.toml` under the repository root. Save it as UTF-8 without a BOM and substitute your own paths below. Git ignores this file, so your settings can stay in place across updates.

```toml
[engine]
root = 'C:/Apps/Basalt'

[model]
weights = 'C:/Apps/Basalt/qwen4.basalt.config'
```

| Path | Configuration | Command-line override |
|---|---|---|
| Basalt directory containing `bin\basalt.exe` and `serve\server.py` | `[engine] root` in `basalt.toml` | `--root` |
| JSON configuration read by Basalt | `[model] weights` in `basalt.toml` | `--config` |
| Qwen4 `.basalt` model file | `models[0].model` in the JSON file | Edit the JSON file |
| Directory with the SenseVoice ONNX model and vocabulary | Defaults to `models\sensevoice` | `--weights` |

**Watch the option names.** `--config` selects the Qwen4 JSON file. `--weights` selects the speech model directory. Relative paths in TOML start at the TOML directory. Command-line paths start at the current directory. Flags override individual settings for one launch.

**To try another model**, pass just `--config`. Supplying both `--root` and `--config` lets you skip the TOML file entirely. The following command only checks the setup.

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --root "C:\Apps\Basalt" --config "C:\Apps\Basalt\qwen4.basalt.config" --dry-run
```

<details>
<summary>Check the directory layout</summary>

With the default paths, the following files should be in place. The Basalt installation and model pack can live on another drive.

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

## 6. Check and start

These commands use the TOML from section 5. If you chose command-line configuration, add the path flags to both the dry run and the launch command.

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --dry-run
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --list-monitors
```

- `--dry-run` checks the launch configuration, required files and local client settings. Look for `配置检查通过` (configuration check passed). The actual launch checks the engine version, loads the model, allocates VRAM and performs the online handshake.
- `--list-monitors` reads the display layout and works without model settings. Use `primary` for the primary display or a number starting at 1 from this list. List the displays again after changing the layout.

**Share only the primary display**

```powershell
.\.venv\Scripts\python.exe -X utf8 sky.py basalt --monitor primary --stats
```

To share the second display in the list, replace `--monitor primary` with `--monitor 2`. Omitting `--monitor` uses the target in `client.toml`. The stock `desktop` target shares all displays. A single display can contain several applications.

**First connection**

1. Wait for `已连接本机 Qwen` (connected to local Qwen) and the client window. The launcher opens the UI in Chinese. Sharing has not started yet. Check the display, microphone and captions, then select **开始** (Start). This shares the selected screen and available microphone and allows keyboard and mouse control.
2. Open a blank Notepad window on the shared display. Say “Describe this window in a caption without clicking.” Then say “Type hello in the blank document without saving.” The first request checks vision and speech. The second checks keyboard input. No wake word is required.
3. Press **F10** to stop sharing. Selecting **开始** again opens a fresh session. Closing the client window shuts down the services started by the launcher.

The client shows status at the top. A `say(...)` call displays a caption at the bottom. Other text may remain in the session. Use headphones during video playback to keep speaker audio out of the microphone.

| Shortcut | Action |
|---|---|
| **F8** | Pause keyboard and mouse control while audio and video continue. Use this for immediate takeover. Spoken instructions still go through the model. |
| **F9** | Resume control in the same session. |
| **Ctrl+Alt+F8** | Toggle the microphone. |
| **F10** | Stop sharing and end the current session. |

<a id="settings"></a>

## 7. Tune observation, inference and session history

Run `.\.venv\Scripts\python.exe -X utf8 sky.py basalt --help` for all flags. Complete a task with the defaults, then change one setting at a time. Compare elapsed time and errors on the same task.

| Flag | Default | When to change it |
|---|---|---|
| `--thinking` | 512 tokens | Range 1–1024. Try a lower budget for simple pointing tasks. Start with the default when comparing similar titles, correcting mistakes or planning multiple steps. |
| `--hz` | 2 | Observation rate in Hz. More frequent observations give the model more chances to see changes and can also increase interruptions and prefill work. |
| `--stats` | Off | Print the numeric metrics below to the terminal. Omit it after troubleshooting. |
| `--port`, `--engine-port`, `--asr-port` | 7443, 19001, 9100 | Harness, inference and speech ports respectively. Choose three distinct free ports. |

The client can restore saved model preferences. After connecting, check the effective thinking budget and image scale under **Settings → Observation** (设置 → 观察与推理). If small text is hard to read, share just the relevant display, select **Auto** and zoom in within the application.

<a id="memory"></a>

### New frames and session history

When a new frame arrives during inference, the [Basalt backend](../inference/basalt_backend/engine.py) sends STOP at a permitted boundary, collects the remaining accepted tokens and continues with the new frame. One decision may span several segments. The engine can reference earlier images separately from its KV cache. Use the engine metrics to measure actual token reuse.

The [local launcher](../deployment/basalt_stack.py) keeps the GPU available for live decisions by trimming older records locally. At 24 turns, 24 frames or roughly 24,576 input tokens, the Harness looks for a completed turn where it can trim history. Pending speech, tool feedback or an interrupted call can delay the change.

- A typical trim keeps the latest eight turns of dialogue, actions and receipts plus four recent images. Earlier confirmed speech and accepted plans share a 12 KiB budget. Older visual details may be lost. The next turn rebuilds the prompt prefix.
- After about 64 tool receipts, the Harness attempts to switch to a warmed CLI session while retaining the plan and used call IDs. The model stays loaded and desktop authorization stays in place.

<a id="stats"></a>

### Read the `--stats` output

Start by comparing rows with `segment=1` and `prefill=0` for similar tasks. A value of `-1` means the metric was unavailable.

| Output | Interpretation |
|---|---|
| `[basalt] turn`, `segment`, `images` | Group rows by `turn` to see how often a decision was interrupted and how many images each segment used. |
| `prompt_tokens`, `reused`, `prompt_read` | Total prompt size, reused prefix tokens and input tokens read for this segment. |
| `first_ms`, `total_ms` | Time from the start of work on this segment to the first token and to the end of the segment, including image preparation. The first token may be part of reasoning. |
| `[live] context`, `rounds`, `rebuild_next` | Current context size, complete turns retained and whether the next turn will rebuild the prefix. |
| `receipt_wait_ms`, `renew_ms`, `renewed` | Time spent waiting for receipts after inference, time spent checking or switching CLI sessions and whether a switch occurred. |

If the session slows down, check whether `prompt_read` keeps growing and compare the turns after `rebuild_next=1`. If `first_ms` stays steady while actions slow down, check the number of segments per turn, `receipt_wait_ms` and repeated attempts. Speech endpoint detection, screen capture, input delivery and application redraws also affect perceived latency.

<a id="troubleshooting"></a>

## 8. Upgrades and troubleshooting

Keep a working Basalt directory and model configuration before upgrading. Extract each release into a separate directory and check its version and dependencies. Keep `bin` and `serve` from the same release. After updating skydivelight, repeat the client and Python package installation in [section 1](#install), then run `--dry-run`.

| Symptom | First checks |
|---|---|
| `No module named pip` | In an existing uv environment, run `uv pip install --python .\.venv\Scripts\python.exe pip` and retry the client installation. |
| Preflight reports `Private release?` or the DLL download returns 404 | This warning concerns access to the capture library download. Public releases require no login. For a private release, sign in with a GitHub account that has access or [supply matching DLLs](deployment.md#client). |
| Missing `client.toml` or DLL | Check that `SKYDIVELIGHT_HOME` pointed to this repository’s `.skydivelight` during installation. Repeat the install in one window as shown in section 1. |
| `缺少文件` (missing file) or incorrect path | Check file extensions, TOML encoding and the [path table](#paths). Set `root` to the parent of `bin`. |
| `installed Basalt engine version does not match model.version` | Run `& 'C:\Apps\Basalt\bin\basalt.exe' --version` and check that you selected the complete 0.11.0 release. |
| `expected dynamic vision` or `expected a Qwen4 vision model` | Check for one vision-capable Qwen4 pack, `vision` set to `dynamic` and `max-running` set to 1. |
| `Basalt context exceeded after image expansion` | Expanded image tokens and reserved output exceed engine capacity. Check the actual `max-context` and increase it if VRAM allows. F10 followed by a new session clears the current history. |
| Port in use or handshake timeout | Check for a second launcher. After the engine is ready, the launcher allows up to 30 seconds for speech and client checks. Verify the speech model and service ports separately. |
| Screen works but speech gets no response | Run the [speech check](#speech), then check Windows microphone permissions, the selected device and mute status. |
| Target recognized but input refused | Check for an F8 pause. Move the entire window onto the shared display and give it focus. Single-display authorization limits relative movement used by mouse-lock games. |

**Check client media components separately.** This command tests the local libraries and codecs with synthetic video and audio. It does not capture your desktop or microphone.

```powershell
.\.venv\Scripts\python.exe -X utf8 -m deployment.doctor client .\.skydivelight\client.toml --local-media
```

<details>
<summary>Advanced deployment · Run the Basalt inference service separately</summary>

Use this only if you manage the Harness and speech service yourself. Close the combined launcher and create a private `basalt.local.toml` in the repository root. Keep it separate from `.skydivelight/basalt.toml`. Replace the example paths and `lease`. Use the same randomly generated private lease in the Harness `[foreground]` configuration. The placeholder is rejected.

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

In the Harness `[foreground]` table, match `url`, `lease` and `version`, set `rank = 0` and remove `socket`. For an initial single-GPU check, put `background = false` before the first table and omit `[background]` and `[memory]`. Starting the engine alone leaves the launcher’s rolling history policy, speech service and desktop client to you. See the [general deployment guide](deployment.md#network).

</details>
