# BertVITS2pp · ONNX Runtime 推理

父项目 [BertVITS2pp](https://github.com/KdaiP/BertVITS2pp) 的纯 ONNX Runtime 推理实现：**运行时不依赖 PyTorch / transformers**，只保留 `numpy`、`onnxruntime` 和轻量 G2P 前端；默认固定随机种子，相同输入逐样本可复现；支持上传或从 `references/` 选择参考音频克隆声线。

| 目录 | 内容 |
|---|---|
| `models/` | 导出的 ONNX 与配置（`.onnx` / `.npy` 不进 git） |
| `ttscore/` | 纯推理核心：会话管理、说话人查表、参考音频预处理与声纹编码、前端（G2P + BERT 特征）、`BertVITS2ppCore`、切分规划 |
| `ttscli/` | 命令行合成（自行负责分句、逐句推理、停顿拼接、流式写 WAV） |
| `ttswebui/` | 单页 WebUI + 标准库 HTTP 服务（零新增 Web 依赖） |
| `start_webui.bat` | Windows 一键启动 WebUI（可选传入端口，默认 `18080`） |
| `exporter/` | 仅旧 torch 环境运行的导出 / 对齐验证脚本 |
| `references/` | 本地参考音频目录：放入的音频文件被 `.gitignore` 忽略，仅 `README.md` 入库；WebUI 可从下拉框选择 |
| `workspace/` | 输出音频等临时产物（不进 git） |

## 快速开始

### 1. 环境

仓库自带内嵌 Python 3.13.10（`python-3.13.10-embed-amd64/`，不进 git；其 `python313._pth` 已把 `.`、`..`、`Lib\site-packages` 加入导入路径并启用 `import site`）。按需重装依赖：

```bash
python-3.13.10-embed-amd64/python.exe -m pip install -r requirements.txt
```

> `tokenizers` 锁定 `>=0.21,<1`：1.x 移除了 `Encoding.offsets` / `special_tokens_mask`，token→音素对齐依赖它们。

#### 语言识别模型（`auto` 模式）

完整版 fastText 语言检测模型 `lid.176.bin`（约 125 MB）超过 GitHub 单文件 100 MB 限制，**不纳入 git 仓库**（已在 `.gitignore` 中忽略，含下载过程中的 `.part` / `.lock` / `.last-failure` 文件）。`language=auto` 时按以下顺序处理：

1. 若 `ttscore/frontend/tokenizer/gpt_sovits_tokenizer/resources/fast_langdetect/lid.176.bin` 已存在且 SHA-256 正确，直接使用；
2. 否则首次使用时后台自动从 `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin` 下载并做 SHA-256 校验，保存到上述路径（设置环境变量 `BERTVITS2PP_LID_OFFLINE=1` 可禁用自动下载）；
3. 下载失败或尚未完成时，回退到 `fast_langdetect` 自带的轻量版 `lid.176.ftz`（约 0.9 MB），不影响中/英/日/韩基本识别，只是精度略低。

也可手动下载 `lid.176.bin` 放到上述路径后重启进程；`chinese` / `english` / `japanese` / `korean` 等显式语言模式不需要该模型。

### 2. 模型文件

`models/*.onnx` 与 `models/*.npy` 被 `.gitignore` 忽略，克隆后需在父项目（有 torch）中重新导出：

```bash
cd E:/AIengine/BertVITS2pp
runtime/python/python.exe bertVITS2pponnx/exporter/export_all.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_bert.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_reference.py
```

产物：`enc_p.onnx`、`dp.onnx`、`flow.onnx`、`dec.onnx`、`bert.onnx`、`reference_encoder.onnx`，以及 `model_config.json`、`audio_config.json`、`speakers.json`、`speaker_embeddings.npy`、`bert_config.json`、`bert_tokenizer.json`、`reference_config.json`。

### 3. WebUI

直接双击 `start_webui.bat`（也可从命令行运行，第一参数为可选端口，默认 `18080`；若该端口也被占用，可换一个端口，例如 `start_webui.bat 18081`）：

```bat
start_webui.bat
start_webui.bat 18081
```

> 默认不用 `8080`：若浏览器以前访问过 `http://127.0.0.1:8080` 上的其他 WebUI（如 llama.cpp），其 Service Worker 会从缓存拦截该源，导致看到旧界面并不断请求 `/props`、`/tools` 等接口。可在浏览器开发者工具「应用 → 存储」中清除该源的站点数据，或直接使用脚本默认的 `18080`；另外本服务对未知路径的 404 响应会带 `Clear-Site-Data`，浏览器的旧 Service Worker 在下一次请求后会被自动清理并重载。

等价的手动命令：

```bash
python-3.13.10-embed-amd64/python.exe ttswebui/server.py --host 127.0.0.1 --port 18080
```

打开 `http://127.0.0.1:18080`：一个文本框、参考音频克隆控件、speaker / language / 输出模式及噪声、语速、seed、切分、停顿参数、合成按钮。

- 输出模式：**流式播放**（逐段 NDJSON，边生成边用 Web Audio 播放）或 **全量合成**（一次返回 WAV 后播放）。
- **声线克隆**：选择一段参考音频（建议 3~10 秒清晰单人语音，最长 30 秒），浏览器解码并重采样为 44.1kHz 单声道后随请求发送 PCM16；合成时使用参考音频声纹。不选择时使用 `speaker` 编号；点击「清除」可恢复为 speaker 编号。支持浏览器能解码的格式（WAV / MP3 / FLAC 等）。
  - 两种来源：本地文件选择框上传，或在下方下拉框直接选择 `references/` 目录里的已有音频（如 `Colombia.wav`）；新增/删除文件后点「刷新列表」更新。
- 合成完成后下方显示**波形**：已播放部分高亮、带进度游标；可直接点击波形任意位置跳转。
- **播放控制**：播放/暂停按钮、进度条（可拖动跳转）、`mm:ss.s / mm:ss.s` 时间标签；播放结束自动复位，再点播放从头重播。
- **合成计时与实时因子**：点击合成即开始计时，状态栏实时显示已用秒数（流式模式同时显示已生成音频时长）；完成后波形下方显示「合成耗时 / 音频时长 / RTF / 相对实时倍速」，其中 `RTF = 合成耗时 ÷ 音频时长`，越小越快。
- 可下载完整 WAV。

### 4. CLI

```bash
# 全量合成
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，欢迎使用语音合成。" -o workspace/out.wav
# 流式：每段合成完立即写入 WAV
python-3.13.10-embed-amd64/python.exe ttscli/main.py "很长的文本…" --stream -o workspace/out.wav
# 参考音频克隆（PCM WAV，最长 30 秒）
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，欢迎使用语音合成。" \
  --reference-audio references/Colombia.wav -o workspace/clone.wav
```

输出末尾附带耗时与实时因子，例如：

```
Wrote workspace/out.wav: 166528 samples (3.78s audio) in 1.34s, RTF 0.35 (2.82x realtime)
```

`RTF = 合成耗时 ÷ 音频时长`（越小越快），`--stream` 时末尾带 `(streamed)`。

| 参数 | 默认 | 说明 |
|---|---|---|
| `text`（位置参数） | — | 待合成文本；省略时需给 `--features` |
| `-o, --output` | `workspace/output.wav` | 输出 WAV 路径 |
| `--speaker` | `0` | 说话人 ID 或名字（查 `speakers.json` / `speaker_embeddings.npy`） |
| `--language` | `chinese` | `chinese` / `english` / `japanese` / `korean` / `auto` |
| `--exclude-languages` | 空 | `auto` 模式下排除的语言 |
| `--dictionary` | — | 可选自定义词典 JSONL |
| `--model-dir` | `models` | ONNX 与配置目录 |
| `--features` | — | `.npz`（含 `phone_ids`、`bert_features`）跳过前端直接推理 |
| `--reference-audio` | — | 参考音频 WAV 路径（PCM 8/16/24/32-bit，最长 30 秒），用于声线克隆 |
| `--stream` | 关 | 边合成边写 WAV |
| `--noise-scale` | 0.6 | z_p 采样噪声强度 |
| `--noise-scale-w` | 0.8 | 时长 SDP 采样噪声强度 |
| `--length-scale` | 1.0 | 语速（越大越慢） |
| `--sdp-ratio` | 0.5 | 随机时长分支比例 |
| `--seed` | `20261225` | 随机种子，默认固定 |
| `--max-chars` | `75` | 单段强制切分字数上限（1..75） |
| `--sentence-pause` | `0.2` | 句间停顿（秒） |
| `--clause-pause` | `0.1` | 分句停顿（秒） |

## HTTP 接口

| 方法与路径 | 说明 |
|---|---|
| `GET /` | 单页 WebUI |
| `GET /api/health` | `{"model_dir", "sample_rate", "max_segment_chars", "reference_audio_supported", "reference_dir", "notice"}`；存在 `reference_encoder.onnx` 时 `reference_audio_supported=true` |
| `GET /api/references` | `{"dir", "files": [{"name", "size"}]}`：列出 `references/` 目录下可用的参考音频（`.wav/.mp3/.flac/.ogg/.m4a/.aac/.opus`） |
| `GET /api/reference?name=<文件名>` | 返回 `references/` 中对应音频的原始字节；仅接受裸文件名，路径穿越或不存在返回 404 |
| `POST /api/synthesize` | JSON 请求体 → `200 audio/wav`（单声道 16-bit 44.1kHz）；错误返回 `{"error": ...}` |
| `POST /api/stream` | JSON 请求体 → `200 application/x-ndjson` 流 |

`POST` 请求字段（两种接口相同）：

```json
{
  "text": "你好",
  "speaker": 0,
  "language": "chinese",
  "noise_scale": 0.6,
  "noise_scale_w": 0.8,
  "length_scale": 1.0,
  "sdp_ratio": 0.5,
  "seed": 20261225,
  "max_chars": 75,
  "sentence_pause": 0.2,
  "clause_pause": 0.1,
  "reference_audio": "",
  "reference_pcm16": null,
  "reference_sample_rate": 44100
}
```

- `seed` 传 `null`（或空字符串）表示随机；省略时默认 `20261225`。
- 参考音频克隆：`reference_pcm16` 为单声道 16-bit little-endian PCM 的 base64 字符串，`reference_sample_rate` 为对应采样率（可省略，默认 44100）；最大 30 秒，请求体上限 16 MiB。`reference_audio` 仅作文件名/标签记录（WebUI 从 `references/` 选择时就是该文件名，由前端读取 `/api/reference` 后解码成 PCM 再提交，推理接口不变）。两者为空或不传时按 `speaker` 编号合成。
- `/api/stream` 每行一个 NDJSON：
  - `{"type":"chunk","index":0,"samples":22050,"pcm16_base64":"..."}`
  - `{"type":"done","sample_rate":44100,"samples":169000,"notice":"..."}`
  - 失败：`{"type":"error","message":"..."}`（HTTP 400 / 500）

## 推理链路

```
文本
 ├─ TextFrontend（G2P + tokenizers + bert.onnx，延迟加载）
 │    → phone_ids (N,) / bert_word2ph (N,)；BERT hidden_states[-3] 按 token→音素计数池化 → bert_features (N,1024)
 ├─ plan_segments：split_text_segments(max_chars ≤ 75) → 每段 (text, boundary_kind, pause_samples)
 ├─ 可选参考音频克隆：
 │    reference audio → log_linear_spectrogram（NumPy：reflect pad + Hann STFT + log clamp）
 │                    → [1,T,1025] + mask → reference_encoder.onnx → g (1,512,1)
 └─ 逐段 BertVITS2ppCore.synthesize_from_features：
      g = 参考音频声纹 embedding（若提供）否则 speaker_embeddings[speaker]   (1,512,1)
      x, m_p, logs_p, x_mask = enc_p(phone, phone_lengths, bert, g)
      durations  = dp(x, x_mask, g, noise_sdp, sdp_ratio, noise_scale_w, length_scale)
      attn, frame_mask = alignment_from_durations(durations, x_mask)   # 纯 numpy
      z_p = (m_p @ attn + noise_z * exp(logs_p @ attn) * noise_scale) * frame_mask
      z   = flow(z_p, frame_mask, g, reverse=True)
      audio = dec(z * frame_mask, g)
 └─ 段间插入停顿 → 拼接整段波形（float32，44100 Hz）
```

- `ttscore` 是纯能力层；**分句、停顿拼接、流式或全量策略由 `ttscli` / `ttswebui` 各自实现**（`plan_segments` 只做纯文本切分规划，不碰推理）。
- 长文本：`max_chars` 硬上限 `MAX_SEGMENT_CHARS = 75`（命令行/接口超过 75 直接报错），每段单独执行 `enc_p → dp → flow → dec`，不会把长文本一次性压进上下文。
- 前后段停顿：句末边界用 `sentence_pause`，逗号/分号等用 `clause_pause`，最后一段不补停顿。
- 随机性：`SynthOptions.seed` 默认 `20261225`，单次请求用一个 `np.random.default_rng(seed)` 依序生成 `noise_sdp` 与 `noise_z`；相同文本与参数输出逐样本一致，`seed=None` 退化为随机（Python API / HTTP / WebUI 可传 `null`）。

## 验证

`exporter/` 下的脚本在旧 torch 环境运行，与 PyTorch 逐段对齐：

| 脚本 | 验证内容 | 结果 |
|---|---|---|
| `verify_core.py` | `BertVITS2ppCore` vs PyTorch | 波形 `max_abs_err ≈ 3.4e-5`；固定种子逐样本一致；换种子输出变化 |
| `verify_frontend.py` | 前端 vs 旧 `TextFrontend` | `phone_ids`、`bert_word2ph` 完全一致；`bert_features` ≤ `4.6e-4` |
| `verify_service.py` | 端到端编排 vs 旧 `BertVITS2ppInference` | 同前端同噪声下 `max_abs_err ≈ 1e-4`；固定种子逐样本一致 |
| `export_reference.py` | 参考音频编码器导出 + 与 PyTorch 对齐 | `reference_encoder.onnx`（2.46 MB）；T=64/130 时 `g` 误差 ≤ `3e-7` |
| `verify_reference.py` | NumPy 参考音频谱 + 声纹 vs 旧 `SpecExtractor` / `SpeakerEncoder` | 谱 `max_abs_err ≈ 3e-3`（log 域），声纹 `max_abs_err ≈ 5.4e-7`，cosine=1.0 |

新环境侧另做过：CLI 全量 vs `--stream`、WebUI 全量 vs 流式、WebUI vs CLI 的 PCM 逐样本一致；接入参考音频后三者仍逐样本一致且固定种子可复现；无头浏览器交互验证覆盖波形绘制、暂停/恢复、波形与进度条跳转、播放结束与重播、参考音频上传/解码/清除；`compileall` 通过且运行时无 `import torch`。

## 已知限制

- **参考音频克隆**为单段参考音频（未做多段混合与区间裁剪）；建议 3~10 秒清晰单人语音，最长 30 秒；克隆效果取决于参考音频是否接近训练数据分布。WebUI 由浏览器解码并重采样为 44.1k 单声道（支持 WAV/MP3/FLAC 等浏览器格式），CLI 支持 PCM 8/16/24/32-bit WAV（其他格式需先转 WAV）；CLI 使用线性重采样，与旧版 torchaudio 重采样可能有细微差异。
- 内嵌 `onnxruntime 1.32` 仅提供 `CPUExecutionProvider`；GPU 加速需另装 `onnxruntime-gpu` / `onnxruntime-directml` 并传 `providers`。
- 声码器与 BERT 均为 FP32；量化 / FP16 尚未启用。
- `tokenizers` 必须 `<1`（见上）。

## 许可

沿用父项目 BertVITS2pp 的 MIT License（见父目录 `LICENSE`）。前端 G2P 词典资源复制自父项目 `tokenizer/`。
