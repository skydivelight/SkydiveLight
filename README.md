<h1 align="center"><img src="assets/showcase/pulse/banner.svg" alt="SkydiveLight · Not Just Fast." width="100%"></h1>

<div align="center">

A fully open-source computer use agent framework with real-time, full-duplex audio and video.<br>
It reasons continuously, responds quickly, and runs indefinitely. Inspired by Skydive.

Windows · macOS　 /　 DeepSeek · Qwen4

[English](README.md) · [简体中文](README.zh-CN.md)　|　[Demos](#demo) · [Design](#how-it-works) · [Start](#quick-start)

</div>

<picture>
  <source media="(max-width: 600px)" srcset="assets/showcase/pulse/metrics-mobile.svg">
  <img src="assets/showcase/pulse/metrics.svg" alt="278 ms end-to-end reaction latency · 5 Hz observation rate · &gt;5 Hz action rate · &lt;100 ms foreground switch during memory compaction" width="100%">
</picture>

<a id="demo"></a>
<a id="main-demo"></a>
<a id="showcase"></a>

<table>
<tr>
  <td width="50%" align="center"><strong>Aim Trainer</strong> · 278 ms</td>
  <td width="50%" align="center"><strong>Sequence Memory</strong> · 22 steps</td>
</tr>
<tr>
  <td width="50%" valign="top"><img src="assets/demos/aim.gif" alt="SkydiveLight clicks 30 targets in Aim Trainer. The final result is 278 ms." width="100%"></td>
  <td width="50%" valign="top"><img src="assets/demos/sequence.gif" alt="SkydiveLight repeats a 22-step sequence and reaches level 23." width="100%"></td>
</tr>
<tr>
  <td width="50%" align="center"><strong>Live voice steering</strong></td>
  <td width="50%" align="center"><strong>Across desktop apps</strong></td>
</tr>
<tr>
  <td width="50%" valign="top">

https://github.com/user-attachments/assets/c986d823-9808-464f-a338-9f8e08ee6311

  </td>
  <td width="50%" valign="top">

https://github.com/user-attachments/assets/424892d5-4990-4fa5-af77-1572f0cd6622

  </td>
</tr>
</table>

<p align="center"><sub>All demos are shown at 1× speed.</sub></p>

<a id="highlights"></a>

## Highlights

<picture>
  <source media="(max-width: 600px)" srcset="assets/showcase/pulse/features-mobile.svg">
  <img src="assets/showcase/pulse/features.svg" alt="Full-duplex audio and video · Adaptive reasoning and observation rate · Indefinite operation · Long-term memory · Fully open source" width="100%">
</picture>

<a id="how-it-works"></a>

## Technical design

<picture>
  <source media="(max-width: 600px)" srcset="assets/showcase/pulse/duplex-mobile.svg">
  <img src="assets/showcase/pulse/duplex.svg" alt="The model receives screen and speech updates while a 250 ms action batch runs. Execution feedback returns independently. The foreground session stays active while a background session prepares a shorter context." width="100%">
</picture>

**Continuous observation during reasoning**<br>
New frames and speech transcripts enter the active request while the model is still generating.

**Streaming actions**
- **Execution** — Each validated action can start before the enclosing tool call closes.
- **Batching** — Start offsets and durations let a single call schedule sequential or overlapping actions.
- **Feedback** — New observations report pending actions, time since completion and reasons for failure.

**Asynchronous memory compaction**<br>
While the foreground task continues, a background session summarizes earlier turns, prefills the KV cache and incorporates new turns. The **&lt;100 ms** target covers only the switch to the prepared session.

**Session cache reuse**<br>
The engine reuses shared KV prefixes and visual features across turns.

**Low-latency audio and video**<br>
WebRTC carries screen video and microphone audio. A separate control channel carries actions and receipts.

<a id="quick-start"></a>
<a id="choose-your-path"></a>
<a id="audience"></a>

## Quick start

**Use an existing server** → [Install the client](#clients)　·　**Run your own** → [Deploy the server](#self-host)

[DeepSeek](#deepseek) is the recommended setup. [Qwen4](#qwen4) uses fewer GPUs. See the [deployment guide](docs/deployment.md) for prerequisites.

### Qwen4 · Single-GPU Basalt deployment on Windows

Run the stock client, Harness and Basalt 0.11.0 on one Windows PC. The backend accepts new frames during inference, streams actions and resumes from session history. SenseVoice handles Chinese and English speech on the CPU.

| Vision model          | Inference GPU           | Observed total VRAM use |  Suggested VRAM | System RAM for model data |
| --------------------- | ----------------------- | ----------------------: | --------------: | ------------------------: |
| Qwen4-35B-A3B (NVFP4) | 1 × RTX 5090 D (32 GB) |                 ~23 GiB | **32 GB** |                 ~20.7 GiB |

Basalt split model data between VRAM and system RAM. With `"ple-io": "ram"`, the n-gram table used about 20.2 GiB of system RAM and other model data used another 0.5 GiB. Windows, speech recognition and desktop applications need additional RAM.

The VRAM figure comes from a vision inference test. We recommend 32 GB to leave room for the KV cache and other desktop applications.

**Aim Trainer** · This single-GPU setup averaged **about 680 ms per target** in one run.

Follow the [local setup guide](docs/basalt-local.md) and set the Basalt directory and model configuration path in `.skydivelight/basalt.toml`. Run this command from the repository root, confirm the primary display, then select **开始** (Start). You can skip the server and client setup below.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\sky.py basalt --monitor primary --stats
```

<a id="self-host"></a>
<a id="linux-server"></a>
<a id="requirements"></a>

### 1. Install the server

| Vision model | Inference and async compaction | Suggested VRAM at 1M | Suggested VRAM at 128K |
|---|---|---:|---:|
| **DeepSeek-V4.1-Flash-1214** (recommended) | 8 × H200, two TP 4 instances | **960 GiB** (8 × 120) | **960 GiB** (8 × 120) |
| Qwen4-35B-A3B | 2 × H200, separate instances | **192 GiB** (2 × 96) | **176 GiB** (2 × 88) |

For a community-optimized Windows setup that runs SkydiveLight with Qwen4-35B-A3B (NVFP4) on a single RTX 5090 D (32 GB), see [PR #1](https://github.com/skydivelight/SkydiveLight/pull/1).

The recommended deployment uses separate inference instances for the live session and asynchronous memory compaction. [VRAM estimates](docs/deployment.md#vram) include at least 15% headroom for peak usage. Automatic speech recognition (ASR) requires one additional GPU.

<details>
<summary>Local weights and quantized models</summary>

To reuse existing weights, omit the corresponding `download` command and pass the local weights directory to `serve` or `asr`. Quantized models can reduce VRAM requirements. Verify compatibility, inference speed and task accuracy separately.

</details>

Use the same revision on each host. Run the commands from the repository root. [Prerequisites and troubleshooting](docs/deployment.md#install)

**Inference host** · Docker runs the inference engines. The installer sets up the Harness on the host. For Qwen4, change `deepseek` to `qwen` in the preflight check. Add `--shared` for a single instance.

```bash
python3 sky.py doctor server --preflight --model deepseek
python3 sky.py install server --daily-image
```

**ASR host** · The DeepSeek example uses a separate host. The Qwen4 example runs ASR on the inference host.

```bash
python3 sky.py doctor asr --preflight
python3 sky.py install asr
python3 sky.py download asr --output-dir ./models/asr
```

### 2. Start the services

Choose one model. The default **1M-token** preset enables DSpark 5 on DeepSeek and MTP 3 with NVFP4 KV caching on Qwen4. Both select CUDA Graph sizes automatically. [GPU settings](docs/deployment.md#gpu-tuning)

- Replace `SERVER_IP` with the Harness address reachable from the client. For view-only sessions, omit `--allow-input` from the `harness` command.
- Run each service in a separate terminal. Start the Harness once every inference instance reports `runtime_digest` and ASR reports `ready speech`.

<a id="deepseek"></a>

#### DeepSeek · 8 inference GPUs + 1 ASR GPU

GPUs 0–3 serve the live session and GPUs 4–7 handle compaction. Run `asr` on GPU 0 of a separate host. Replace `ASR_IP` with its address as seen from the inference host.

```bash
python3 sky.py download deepseek --output-dir ./models/deepseek
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --port 9001 --daily-image
CUDA_VISIBLE_DEVICES=0 python3 sky.py asr ./models/asr --host ASR_IP
python3 sky.py harness --model deepseek --host SERVER_IP --engine 127.0.0.1:9000 --asr ASR_IP:9100 --background 127.0.0.1:9001 --allow-input --daily-image
```

<a id="qwen4"></a>

#### Qwen4 · 2 inference GPUs + 1 ASR GPU

On a single host, GPU 0 serves the live session, GPU 1 runs ASR and GPU 2 handles compaction.

```bash
python3 sky.py download qwen --output-dir ./models/qwen
CUDA_VISIBLE_DEVICES=0 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --daily-image
CUDA_VISIBLE_DEVICES=2 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --port 9001 --daily-image
CUDA_VISIBLE_DEVICES=1 python3 sky.py asr ./models/asr
python3 sky.py harness --model qwen --host SERVER_IP --engine 127.0.0.1:9000 --asr 127.0.0.1:9100 --background 127.0.0.1:9001 --allow-input --daily-image
```

<details>
<summary><strong>Single-instance deployment</strong> · 4 inference GPUs for DeepSeek or 1 for Qwen4</summary>

Run the foreground instance on port `9000` and the ASR service. Omit the background instance on port `9001`. Replace the original `harness` command with the corresponding command below. ASR still requires one additional GPU.

**DeepSeek**

```bash
python3 sky.py harness --model deepseek --host SERVER_IP --engine 127.0.0.1:9000 --asr ASR_IP:9100 --background shared --allow-input --daily-image
```

**Qwen4**

```bash
python3 sky.py harness --model qwen --host SERVER_IP --engine 127.0.0.1:9000 --asr 127.0.0.1:9100 --background shared --allow-input --daily-image
```

The Harness defaults to [shared mode](docs/deployment.md#memory) when no background is configured. Compaction remains asynchronous. Summarization and prefill share compute and KV cache with the live session, which can increase latency and reduce throughput.

</details>

<details>
<summary><strong>128K context</strong> · The <code>simple</code> preset</summary>

The `simple` preset disables speculative decoding and restores Qwen4’s default KV cache format. For a dual-instance deployment, replace both `serve` commands and the `harness` command with the corresponding set below. Model downloads, ASR and client commands are unchanged.

**DeepSeek**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image --preset simple
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --port 9001 --daily-image --preset simple
python3 sky.py harness --model deepseek --host SERVER_IP --engine 127.0.0.1:9000 --asr ASR_IP:9100 --background 127.0.0.1:9001 --allow-input --daily-image --preset simple
```

**Qwen4**

```bash
CUDA_VISIBLE_DEVICES=0 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --daily-image --preset simple
CUDA_VISIBLE_DEVICES=2 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --port 9001 --daily-image --preset simple
python3 sky.py harness --model qwen --host SERVER_IP --engine 127.0.0.1:9000 --asr 127.0.0.1:9100 --background 127.0.0.1:9001 --allow-input --daily-image --preset simple
```

For a single instance, add `--preset simple` to the foreground `serve` command and the matching `harness` command with `--background shared`.

</details>

<a id="clients"></a>
<a id="windows-client"></a>

### 3. Install and start the client

Once the Harness reports `ready server`, install the client from the same revision on the computer sharing its desktop. See [prerequisites and Linux/X11 setup](docs/deployment.md#client).

**Windows** · The installer downloads and verifies the prebuilt capture library. [Windows requirements and manual installation](docs/deployment.md#client)

```powershell
py sky.py doctor client --preflight
py sky.py install client
py sky.py client --server SERVER_IP:7443
```

By default, the client shares all displays and enables microphone, keyboard and mouse access when available. Review the sharing settings and select **Start**.

**macOS** (Apple Silicon) · Replace `/path/to/openssl` with the OpenSSL installation prefix.

```bash
python3 sky.py install client --openssl /path/to/openssl
open dist/skydivelight.app
```

Enter `SERVER_IP:7443`, select **Check** and choose the sharing scope. Enable **Microphone** for voice input. For desktop control, enable **Keyboard and mouse control** and grant Accessibility access. Select **Start Session**.

<a id="first-task"></a>

**Voice check** · Once the microphone is ready, say “Describe the current window.”

<a id="lab-cert"></a>

**Session controls** · On Windows, **F8** pauses keyboard and mouse control while audio and video continue, **F9** resumes control and **F10** stops sharing. On macOS, select **Stop** to end sharing.

See the [deployment guide](docs/deployment.md) for installation options, GPU allocation and troubleshooting.

<details>
<summary>Local checks</summary>

The full suite requires additional dependencies and some tests require device access.

<a id="smoke"></a>

```sh
python -m pip install ./inference ".[test]"
python -B -m unittest discover -s tests -t . -v
```

</details>

## Acknowledgements

Thanks to the OpenAI Skydive team for the inspiration and to the teams behind Codex, vLLM, Qwen, and DeepSeek.

## Citation

If you use SkydiveLight in your research, please cite the project.

```bibtex
@misc{SkydiveLight2026,
  author = {Tianyuan Qu and Longxiang Tang},
  title  = {{SkydiveLight}},
  year   = {2026},
  url    = {https://github.com/taintaintainu/skydivelight}
}
```

## License

[Apache 2.0](LICENSE)
