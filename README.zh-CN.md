<h1 align="center"><img src="assets/showcase/pulse/banner.zh-CN.svg" alt="SkydiveLight · 不只是快。" width="100%"></h1>

<div align="center">

一个完全开源的实时音视频全双工电脑操作智能体框架，<br>
持续思考、快速响应、无限续航，inspired by skydive。

Windows · macOS　 /　 DeepSeek · Qwen4

[English](README.md) · [简体中文](README.zh-CN.md)　|　[演示](#demo) · [设计](#how-it-works) · [快速开始](#quick-start)

</div>

<picture>
  <source media="(max-width: 600px)" srcset="assets/showcase/pulse/metrics-mobile.zh-CN.svg">
  <img src="assets/showcase/pulse/metrics.zh-CN.svg" alt="端到端反应延迟 278 ms · 观察频率 5 Hz · 动作频率 &gt;5 Hz · 记忆压缩时前台切换开销 &lt;100 ms" width="100%">
</picture>

<a id="demo"></a>
<a id="main-demo"></a>
<a id="showcase"></a>

<table>
<tr>
  <td width="50%" align="center"><strong>目标点击</strong> · 278 ms</td>
  <td width="50%" align="center"><strong>序列记忆</strong> · 22 步</td>
</tr>
<tr>
  <td width="50%" valign="top"><img src="assets/demos/aim.gif" alt="SkydiveLight 在 Aim Trainer 中点击 30 个目标，最终成绩为 278 ms。" width="100%"></td>
  <td width="50%" valign="top"><img src="assets/demos/sequence.gif" alt="SkydiveLight 按顺序复现 22 次闪烁，进入第 23 关。" width="100%"></td>
</tr>
<tr>
  <td width="50%" align="center"><strong>实时语音协作</strong></td>
  <td width="50%" align="center"><strong>跨应用操作</strong></td>
</tr>
<tr>
  <td width="50%" valign="top">

https://github.com/user-attachments/assets/b102aab9-ba35-49a0-b990-f6ca47d64d27

  </td>
  <td width="50%" valign="top">

https://github.com/user-attachments/assets/424892d5-4990-4fa5-af77-1572f0cd6622

  </td>
</tr>
</table>

<p align="center"><sub>所有演示均以 1× 原速播放。</sub></p>

<a id="highlights"></a>

## 核心优势

<picture>
  <source media="(max-width: 600px)" srcset="assets/showcase/pulse/features-mobile.zh-CN.svg">
  <img src="assets/showcase/pulse/features.zh-CN.svg" alt="音视频全双工 · 自适应思考强度与观察频率 · 无限期持续工作 · 长期记忆 · 完全开源" width="100%">
</picture>

<a id="how-it-works"></a>

## 技术设计

<picture>
  <source media="(max-width: 600px)" srcset="assets/showcase/pulse/duplex-mobile.zh-CN.svg">
  <img src="assets/showcase/pulse/duplex.zh-CN.svg" alt="在 250 毫秒的动作组执行期间，模型继续接收画面与语音更新，执行状态独立反馈。后台会话压缩上下文时，前台任务持续运行。" width="100%">
</picture>

**思考中持续观察**<br>
模型推理期间，最新画面和增量语音转写可以直接进入当前请求。

**流式动作系统**
- **流式执行**　单个动作生成完整并通过校验后即可异步执行，无需等待外层工具调用闭合。
- **批量动作**　模型通过相对起始时间和持续时长，在一次调用内编排串行和并行动作。
- **动作反馈**　每次观察都报告未完成的动作、距动作完成的时长及失败原因。

**异步记忆压缩**<br>
前台任务持续运行，后台会话同时汇总较早的轮次、预填充 KV 缓存并补齐新增轮次。**&lt;100 ms** 的时延目标仅指后台就绪后的前台切换。

**会话缓存复用**<br>
跨轮复用相同上下文前缀的 KV 缓存和已编码的视觉特征，减少重复计算。

**低延迟音视频传输**<br>
WebRTC 实时传输屏幕视频和麦克风音频。动作指令和执行回执通过独立控制通道传输。

<a id="quick-start"></a>
<a id="choose-your-path"></a>
<a id="audience"></a>

## 快速开始

**已有服务端** → [安装客户端](#clients)　·　**自行部署** → [安装服务端](#self-host)

推荐使用 [DeepSeek](#deepseek)。[Qwen4](#qwen4) 所需的 GPU 更少。环境要求见[部署指南](docs/deployment.zh-CN.md)。

### Qwen4 · Windows 单卡 Basalt 部署

一台 Windows 电脑即可运行原版客户端、Harness 和 Basalt 0.11.0，支持推理中追加画面、流式执行动作和历史续接。SenseVoice 在 CPU 上识别中英文语音。

| 视觉模型               | 推理显卡                 | 实测整卡显存占用 |        建议显存 | 模型占用的系统内存 |
| ---------------------- | ------------------------ | ---------------: | --------------: | -----------------: |
| Qwen4-35B-A3B（NVFP4） | 1 × RTX 5090 D（32 GB） |        约 23 GiB | **32 GB** |        约 20.7 GiB |

Basalt 将模型数据分放在显存和系统内存中。启用 `"ple-io": "ram"` 后，n-gram 表占用约 20.2 GiB 系统内存，其他模型数据再占约 0.5 GiB。Windows、语音识别和桌面应用还需额外内存。

表中显存占用来自视觉推理测试。建议使用 32 GB 显存，为 KV 缓存和其他桌面应用留出空间。

**目标点击（Aim Trainer）** · 在一轮测试中，这套单卡配置点击每个目标平均用时约 **680 ms**。

按[本机部署指南](docs/basalt-local.zh-CN.md)准备环境，在 `.skydivelight/basalt.toml` 中填写 Basalt 目录和模型配置路径。然后在仓库根目录运行以下命令，确认主屏后点击「开始」。本机部署可跳过下方的多机安装步骤。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\sky.py basalt --monitor primary --stats
```

<a id="self-host"></a>
<a id="linux-server"></a>
<a id="requirements"></a>

### 1. 安装服务端

| 视觉模型 | 推理与异步压缩 | 1M 建议显存 | 128K 建议显存 |
|---|---|---:|---:|
| **DeepSeek-V4.1-Flash-1214**（推荐） | 8 × H200，前后台各用 4 张 | **960 GiB**（8 × 120） | **960 GiB**（8 × 120） |
| Qwen4-35B-A3B | 2 × H200，前后台各用 1 张 | **192 GiB**（2 × 96） | **176 GiB**（2 × 88） |

社区贡献者已在 Windows 上用单张 RTX 5090 D（32 GB）跑通 SkydiveLight（Qwen4-35B-A3B，NVFP4），优化方案可参考 [PR #1](https://github.com/skydivelight/SkydiveLight/pull/1)。

推荐部署两个独立推理实例，分别用于前台会话和后台异步记忆压缩。[显存预算](docs/deployment.zh-CN.md#vram)包含至少 15% 的峰值余量。语音识别（ASR）另需一张 GPU。

<details>
<summary>本地权重与量化模型</summary>

已有模型权重时，可省略对应的 `download` 命令，并将 `serve` 或 `asr` 的模型路径替换为本地权重目录。量化模型可降低显存需求，兼容性、推理速度和任务准确率需单独验证。

</details>

各主机使用同一版代码，在仓库根目录运行命令。[环境准备与排障](docs/deployment.zh-CN.md#install)

**推理主机** · 推理引擎运行在 Docker 中，Harness 安装在宿主机。使用 Qwen4 时，将预检命令中的 `deepseek` 换成 `qwen`。部署单实例时加 `--shared`。

```bash
python3 sky.py doctor server --preflight --model deepseek
python3 sky.py install server --daily-image
```

**ASR 主机** · DeepSeek 示例使用独立主机，Qwen4 示例与推理服务共用主机。

```bash
python3 sky.py doctor asr --preflight
python3 sky.py install asr
python3 sky.py download asr --output-dir ./models/asr
```

### 2. 启动服务

选择一种模型。默认上下文长度为 **1M tokens**。DeepSeek 启用 DSpark 5，Qwen4 启用 MTP 3 和 NVFP4 KV 缓存。两者都会自动选择 CUDA Graph 分桶。[GPU 配置](docs/deployment.zh-CN.md#gpu-tuning)

- 将 `SERVER_IP` 替换为客户端可访问的 Harness 地址。仅需观察时，省略 `harness` 命令中的 `--allow-input`。
- 每个服务在独立终端中运行。各推理实例输出 `runtime_digest` 且 ASR 输出 `ready speech` 后，启动 Harness。

<a id="deepseek"></a>

#### DeepSeek · 8 张推理卡 + 1 张 ASR 卡

前台使用 GPU 0–3，后台使用 GPU 4–7。`asr` 在独立主机的 GPU 0 上运行，`ASR_IP` 为推理主机可访问的 ASR 地址。

```bash
python3 sky.py download deepseek --output-dir ./models/deepseek
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --port 9001 --daily-image
CUDA_VISIBLE_DEVICES=0 python3 sky.py asr ./models/asr --host ASR_IP
python3 sky.py harness --language zh --model deepseek --host SERVER_IP --engine 127.0.0.1:9000 --asr ASR_IP:9100 --background 127.0.0.1:9001 --allow-input --daily-image
```

<a id="qwen4"></a>

#### Qwen4 · 2 张推理卡 + 1 张 ASR 卡

同一主机上，GPU 0 用于前台推理，GPU 1 用于 ASR，GPU 2 用于后台记忆压缩。

```bash
python3 sky.py download qwen --output-dir ./models/qwen
CUDA_VISIBLE_DEVICES=0 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --daily-image
CUDA_VISIBLE_DEVICES=2 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --port 9001 --daily-image
CUDA_VISIBLE_DEVICES=1 python3 sky.py asr ./models/asr
python3 sky.py harness --language zh --model qwen --host SERVER_IP --engine 127.0.0.1:9000 --asr 127.0.0.1:9100 --background 127.0.0.1:9001 --allow-input --daily-image
```

<details>
<summary><strong>单实例部署</strong> · DeepSeek 4 张推理卡，Qwen4 1 张推理卡</summary>

保留前台推理实例（端口 `9000`）和 ASR 服务，省略端口 `9001` 的后台实例。按模型使用以下命令替换原 `harness` 命令。ASR 仍需一张 GPU。

**DeepSeek**

```bash
python3 sky.py harness --language zh --model deepseek --host SERVER_IP --engine 127.0.0.1:9000 --asr ASR_IP:9100 --background shared --allow-input --daily-image
```

**Qwen4**

```bash
python3 sky.py harness --language zh --model qwen --host SERVER_IP --engine 127.0.0.1:9000 --asr 127.0.0.1:9100 --background shared --allow-input --daily-image
```

未配置后台时，Harness 默认采用[共享模式](docs/deployment.zh-CN.md#memory)。记忆压缩仍异步执行，但摘要生成和预填充与前台推理共用算力和 KV 缓存，可能增加响应延迟、降低吞吐量。

</details>

<details>
<summary><strong>128K 上下文</strong> · 使用 <code>simple</code> 预设</summary>

`simple` 预设关闭推测解码，Qwen4 使用模型默认的 KV 缓存格式。双实例部署时，使用以下对应模型的命令替换两条 `serve` 命令和一条 `harness` 命令。模型下载、ASR 和客户端命令保持不变。

**DeepSeek**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --daily-image --preset simple
CUDA_VISIBLE_DEVICES=4,5,6,7 python3 sky.py serve ./models/deepseek --model deepseek --tp 4 --port 9001 --daily-image --preset simple
python3 sky.py harness --language zh --model deepseek --host SERVER_IP --engine 127.0.0.1:9000 --asr ASR_IP:9100 --background 127.0.0.1:9001 --allow-input --daily-image --preset simple
```

**Qwen4**

```bash
CUDA_VISIBLE_DEVICES=0 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --daily-image --preset simple
CUDA_VISIBLE_DEVICES=2 python3 sky.py serve ./models/qwen --model qwen --trust-local-tokenizer --port 9001 --daily-image --preset simple
python3 sky.py harness --language zh --model qwen --host SERVER_IP --engine 127.0.0.1:9000 --asr 127.0.0.1:9100 --background 127.0.0.1:9001 --allow-input --daily-image --preset simple
```

单实例部署时，仅在前台 `serve` 命令和对应的 `--background shared` 命令中添加 `--preset simple`。

</details>

<a id="clients"></a>
<a id="windows-client"></a>

### 3. 安装并启动客户端

Harness 输出 `ready server` 后，在共享桌面的计算机上使用同一版本的代码安装客户端。[安装要求与 Linux/X11 配置](docs/deployment.zh-CN.md#client)

**Windows** · 安装器自动下载并校验预编译的采集组件。[Windows 环境要求与手动安装](docs/deployment.zh-CN.md#client)

```powershell
py sky.py doctor client --preflight
py sky.py install client
py sky.py client --server SERVER_IP:7443 --language zh
```

默认共享所有显示器，并在可用时启用麦克风和键鼠控制。确认共享范围后，选择「**开始**」。

**macOS**（Apple Silicon）· 将 `/path/to/openssl` 替换为 OpenSSL 安装目录。

```bash
python3 sky.py install client --openssl /path/to/openssl
open dist/skydivelight.app
```

输入 `SERVER_IP:7443`，选择「**检查连接**」并指定共享范围。语音输入需启用「**麦克风**」，键鼠操作需启用「**键盘与鼠标控制**」并授予辅助功能权限。配置完成后选择「**开始会话**」。

<a id="first-task"></a>

**语音验证** · 麦克风就绪后，发送语音指令“描述一下当前窗口”。

<a id="lab-cert"></a>

**会话控制** · Windows 使用 **F8** 暂停键鼠控制（音视频继续传输）、**F9** 恢复控制、**F10** 结束共享。macOS 选择「**停止**」结束共享。

安装选项、GPU 分配和故障排查详见[部署指南](docs/deployment.zh-CN.md)。

<details>
<summary>本地自检</summary>

完整测试需要额外依赖，部分测试还需要设备授权。

<a id="smoke"></a>

```sh
python -m pip install ./inference ".[test]"
python -B -m unittest discover -s tests -t . -v
```

</details>

## 致谢

感谢 OpenAI Skydive 团队带来的灵感，也感谢 Codex、vLLM、Qwen 和 DeepSeek 团队。

## 引用

如果你在研究中使用了 SkydiveLight，欢迎引用本项目。

```bibtex
@misc{SkydiveLight2026,
  author = {Tianyuan Qu and Longxiang Tang},
  title  = {{SkydiveLight}},
  year   = {2026},
  url    = {https://github.com/taintaintainu/skydivelight}
}
```

## 许可证

[Apache 2.0](LICENSE)
