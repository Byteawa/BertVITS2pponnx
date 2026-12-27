# BertVITS2pp · ONNX Runtime 推理

父项目 [BertVITS2pp](https://github.com/KdaiP/BertVITS2pp) 的纯 ONNX Runtime 推理实现：**运行时不依赖 PyTorch / transformers**，只保留 `numpy`、`onnxruntime`、轻量 G2P 前端与 `/v1` 服务音频编码用的 PyAV；默认固定随机种子，相同输入逐样本可复现；支持上传或从 `references/` 添加一段或多段 WAV 参考音频（按权重混合声纹）克隆声线；支持在基础模型与 `finetuned/` 下的微调模型之间切换；WebUI 提供页面任务队列（「加入队列」、已完成 / 合成中 / 排队中三个列表、生成结果预览 / 下载 / 删除），统一全量合成；服务端另带有界并发与同时推理调度（默认并发 2、同时推理 2、常驻模型 2；调大并发或调小同时推理数时，多出请求自动排队），并提供独立的 OpenAI 兼容 `/v1` 语音服务（`ttsserver/`）。

| 目录 | 内容 |
|---|---|
| `models/` | 导出的 ONNX 与配置（`.onnx` / `.npy` 不进 git） |
| `finetuned/` | 微调模型目录：每个模型一个子目录（ONNX 与配置被 `.gitignore` 忽略，仅 `README.md` 入库）；CLI 与 WebUI 自动识别 |
| `ttscore/` | 纯推理核心：会话管理、模型注册与校验、ONNX 完整性（SHA-256）校验、说话人查表、参考音频预处理与声纹编码、前端（G2P + BERT 特征）、`BertVITS2ppCore`、切分规划 |
| `ttscli/` | 命令行合成（自行负责分句、逐句推理、停顿拼接、全量写 WAV） |
| `ttswebui/` | 单页 WebUI + 标准库 HTTP 服务（零新增 Web 依赖）：全量 WAV 合成、页面任务队列（加入队列 / 三列表 / 预览下载删除）、并发与同时推理调度（`--concurrency` / `--workers` / `--resident-models`） |
| `ttsserver/` | OpenAI 兼容 `/v1` 语音服务（标准库 HTTP + PyAV 编码，复用 `WebUIModelManager` 调度与 ONNX 校验）：`GET /v1/models`、`POST /v1/audio/speech` |
| `start_webui.bat` | Windows 一键启动 WebUI（默认端口 `18080`、同时推理 2、并发 2，可选第 1/2/3 参数分别覆盖） |
| `start_api.bat` | Windows 一键启动 OpenAI 兼容 API（默认端口 `18000`、可选第 1/2/3/4 参数覆盖端口、API Key、同时推理数、并发数） |
| `exporter/` | 仅旧 torch 环境运行的导出 / 对齐验证脚本 |
| `references/` | 本地参考音频目录（仅 WAV）：放入的音频文件被 `.gitignore` 忽略，仅 `README.md` 入库；WebUI 可从下拉框添加 |
| `workspace/` | 输出音频等临时产物（不进 git） |

## 快速开始

### 1. 环境

仓库自带内嵌 Python 3.13.10（`python-3.13.10-embed-amd64/`，不进 git；其 `python313._pth` 已把 `.`、`..`、`Lib\site-packages` 加入导入路径并启用 `import site`）。按需重装依赖：

```bash
python-3.13.10-embed-amd64/python.exe -m pip install -r requirements.txt
```

> `tokenizers` 锁定 `>=0.21,<1`：1.x 移除了 `Encoding.offsets` / `special_tokens_mask`，token→音素对齐依赖它们。

#### 语言识别模型（`auto` 模式）

完整版 fastText 语言检测模型 `lid.176.bin`（约 125 MB）超过 GitHub 单文件 100 MB 限制，**不纳入 git 仓库**（已在 `.gitignore` 中忽略，下载临时文件 `lid.176.bin.part` 同样忽略）。`language=auto` 需要该文件位于 `ttscore/frontend/tokenizer/gpt_sovits_tokenizer/resources/fast_langdetect/lid.176.bin`，预期 SHA-256 为 `7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e`（来源 `https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin`）。**程序不会自动联网下载**；`language=auto` 时按以下顺序处理：

1. **文件存在且 SHA-256 一致**：直接使用完整版 `lid.176.bin`；
2. **文件不存在**：输出警告（`RuntimeWarning`，提示下载参数 `--download-language-model`）并回退到 `fast_langdetect` 随包附带的轻量版 `lid.176.ftz`（约 0.9 MB，识别效果略差），CLI 正常继续合成、不产生任何下载文件；
3. **SHA-256 不一致**：输出警告（同样提示下载参数），默认不使用该文件并回退到轻量版 `lid.176.ftz`；如确认文件可信，可显式传入 CLI 参数 `--allow-unverified-language-model` 强制使用原文件（此时仅输出 `RuntimeWarning` 警告后继续）。
4. `chinese` / `english` / `japanese` / `korean` 等显式语言模式不需要该模型，也不会回退或告警。

WebUI 服务启动时也会检查该文件：缺失或 SHA-256 不匹配时在启动终端输出**红色警告**，页面加载后还在顶部显示**红色错误提示条**（含文件路径与 `--download-language-model` 提示），但不会阻止服务启动，`language=auto` 仍按上述规则回退轻量版。

下载只能通过显式命令触发（不会在合成流程中自动发生）：

```bash
python-3.13.10-embed-amd64/python.exe ttscli/main.py --download-language-model
```

该命令先检查现有文件：已存在且校验通过则直接提示并退出；否则下载到 `lid.176.bin.part`，SHA-256 校验通过后原子替换到默认路径；下载失败或校验不通过会报错并清理临时文件。也可手动下载 `lid.176.bin` 放到上述路径。

### 2. 模型文件

`models/*.onnx` 与 `models/*.npy` 被 `.gitignore` 忽略，克隆后需在父项目（有 torch）中重新导出：

```bash
# 在父项目根目录（含 models/、wrappers/、tokenizer/ 的 BertVITS2pp 目录）下执行
runtime/python/python.exe bertVITS2pponnx/exporter/export_all.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_bert.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_reference.py
```

产物：`enc_p.onnx`、`dp.onnx`、`flow.onnx`、`dec.onnx`、`bert.onnx`、`reference_encoder.onnx`，以及 `model_config.json`、`audio_config.json`、`speakers.json`、`speaker_embeddings.npy`、`bert_config.json`、`bert_tokenizer.json`、`reference_config.json`。

#### 模型分片与配置文件（对照父项目）

| 文件 | 父项目来源 | 职责 |
|---|---|---|
| `enc_p.onnx` | `TextEncoder`（`models/text_encoder.py`） | 音素 embedding 与 BERT 特征融合，经 12 层 Transformer + 说话人条件 `g` 输出先验分布 `x, m_p, logs_p, x_mask`（192 维隐变量均值 / 对数方差） |
| `dp.onnx` | `MixedDurationPredictor`（`models/duration_predictor.py`） | 确定性分支 + 随机分支（2 层 flow，噪声由外部显式输入）按 `sdp_ratio` 融合，输出每个音素的帧数（乘 `length_scale` 后向上取整） |
| `flow.onnx` | `Flow`（`models/flow.py`） | 4 层 residual coupling 流的逆变换，在说话人 AdaLN-Zero 条件下把先验 `z_p` 还原为隐变量 `z` |
| `dec.onnx` | `Generator` / `OobleckDecoder`（`models/generator.py`、`modules/stable_audio.py`） | DAC / Oobleck 风格声码器，把隐变量 `z` 上采样解码为 44.1 kHz 单声道波形 |
| `bert.onnx` | `ModernBERT-CJE-large` | 文本语义编码器，导出 `hidden_states[-3]`（1024 维，按 token 与音素对齐池化） |
| `reference_encoder.onnx` | `SpeakerEncoder.reference_encoder`（`modules/speaker_encoder.py`） | 参考音频分支：1025 维对数幅度谱 → 512 维声纹向量 `g`，可替代 speaker embedding |
| `model_config.json` | checkpoint `model_config` | 文本编码器 / 时长预测器 / flow / 声码器 / 说话人编码器结构参数 |
| `audio_config.json` | checkpoint `audio_config` | 44.1 kHz、`n_fft=2048`、`hop_length=512`、reflect `pad=768` 等（参考音频 STFT 也使用它） |
| `speakers.json` | checkpoint `speakers` | speaker ID → 名称映射（可为空 `{}`） |
| `speaker_embeddings.npy` | `speaker_encoder.embedding.weight` | 说话人查表嵌入 `[num_speakers, 512]`（基础模型 1 个） |
| `bert_config.json` | 导出时生成 | `hidden_size=1024`、`max_position_embeddings=8192`、`hidden_state_index=-3` |
| `bert_tokenizer.json` | `ModernBERT-CJE-large` | BERT fast tokenizer（`tokenizers` 直接读取） |
| `reference_config.json` | 导出时生成 | `input_channels=1025`、`output_channels=512` |

> 父项目中仅训练阶段使用的 `PosteriorEncoder`（`enc_q`）与 `aligner`（MAS）未导出 ONNX；推理只需要上表分片。

#### ONNX 文件哈希校验（`ttscore/integrity.py`）

基础 `models/` 下的 6 个 ONNX 文件在 core 启动时做 SHA-256 校验，期望值内置在 `ttscore/integrity.py`：

| 文件 | 期望 SHA-256 |
|---|---|
| `enc_p.onnx` | `b9d5352a64236c2d8ae938fc4f078a793ba685655336aa3cd22e031b0c682994` |
| `dp.onnx` | `1320d5f67440aea7b7cc5886e0729399be68ca1fc790e3721be732110a464a22` |
| `flow.onnx` | `1e2e8e6938d9e498da8a6d37a95f6383e9e9ac6e8cfeec59156148acd788ee93` |
| `dec.onnx` | `e91a8366b5bc9c1c8d6b55ffa0ca9206d5ae0c24d912e645683bfc14af5db6f0` |
| `bert.onnx` | `58e5d9931c4fa00d228fe007d3e3c7af97b63b99d716d2fcf9921e54cc1d46a8` |
| `reference_encoder.onnx` | `25f33db322caa39edca3f3bede5ef59e1d7561e08fe382e8281a2fdb649dbe5e` |

- **文件不存在**：拒绝启动。基础 `models/` 中这 6 个 ONNX 全部必需；CLI 以非零退出码打印缺失文件名，WebUI 启动直接失败并打印缺失文件名（微调目录缺失的分片仍按既有规则回退基础 `models/`）。
- **SHA-256 不一致**：只警告，不拒绝启动、不阻止使用；**没有下载方案，也没有强行启动参数**。CLI 启动时在 stderr 输出红色警告，WebUI 启动终端输出红色警告并在页面顶部显示红色提示条（列出文件名、期望与实际哈希）；`--list-models` 与 `/api/models` 的 `warnings` 也会列出。
- 微调目录本地的分片由各自 checkpoint 导出，哈希不固定，不按基础哈希判定；回退到基础 `models/` 的共享文件（`bert.onnx`、`reference_encoder.onnx`）按基础哈希校验。

#### 微调模型（`finetuned/`）

每个微调后的模型放一个子目录，例如 `finetuned/my_voice/`：

- **必需文件**：`model_config.json`、`audio_config.json`、`speakers.json`、`speaker_embeddings.npy`、`enc_p.onnx`、`dp.onnx`、`flow.onnx`、`dec.onnx`；基础 `models/` 中还必需 6 个 ONNX 全部存在（含 `bert.onnx`、`reference_encoder.onnx`）。
- **可共享基础 `models/`**：`bert.onnx`、`bert_config.json`、`bert_tokenizer.json`、`reference_encoder.onnx`。微调不更新 BERT 时无需复制约 873MB 的 `bert.onnx`；微调目录自带同名文件时优先用自带的，缺失时才回退基础模型。
- **可选元数据 `finetune.json`**：`display_name`（或 `name`）、`description`、`base_model`、`source_checkpoint` 等，完整约定见 [`finetuned/README.md`](finetuned/README.md)。
- 以 `.` 或 `_` 开头的子文件夹会被忽略；每个目录会被校验必需文件、JSON/`.npy` 可解析性、speaker 表、BERT 与参考编码器资产可解析性及 `bert_channels == BERT hidden_size`，无效目录会在列表中标记 `invalid` 并给出原因，CLI/WebUI 不会选用。

```bash
# 查看基础模型与所有微调模型（ID、显示名、说话人数、是否支持参考音频、状态、路径）
python-3.13.10-embed-amd64/python.exe ttscli/main.py --list-models
# 使用微调模型（文件夹名或 finetune.json 中的 display_name）
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好" --model my_voice -o workspace/out.wav
# 手动下载并校验 language=auto 所需的完整版语言识别模型（不会自动下载）
python-3.13.10-embed-amd64/python.exe ttscli/main.py --download-language-model
```

> 本轮仅提供目录约定、校验/注册与 CLI/WebUI 识别；从微调 checkpoint 自动导出并打包到 `finetuned/` 的脚本尚未实现，需先自行导出所需 ONNX/配置到对应子目录。

### 3. WebUI

直接双击 `start_webui.bat`（默认以同时推理 2、并发 2 启动；可选第 1 参数为端口，默认 `18080`；可选第 2 参数为同时推理数；可选第 3 参数为并发数。若端口也被占用，可换一个端口）：

```bat
start_webui.bat
start_webui.bat 18081
start_webui.bat 18080 3
start_webui.bat 18080 4 64
```

> 默认不用 `8080`：若浏览器以前访问过 `http://127.0.0.1:8080` 上的其他 WebUI（如 llama.cpp），其 Service Worker 会从缓存拦截该源，导致看到旧界面并不断请求 `/props`、`/tools` 等接口。可在浏览器开发者工具「应用 → 存储」中清除该源的站点数据，或直接使用脚本默认的 `18080`；另外本服务对未知路径的 404 响应会带 `Clear-Site-Data`，浏览器的旧 Service Worker 在下一次请求后会被自动清理并重载。

等价的手动命令：

```bash
python-3.13.10-embed-amd64/python.exe ttswebui/server.py --host 127.0.0.1 --port 18080 \
  --concurrency 2 --workers 2 --resident-models 2
```

**并发与推理（启动参数）**

| 参数 | 默认 | 允许范围 | 说明 |
|---|---|---|---|
| `--concurrency` | `2` | `1..255` | 最大并发请求数（含正在推理与自动排队的请求）；须 ≥ `--workers`，超出范围或小于 workers 拒绝启动；超过并发数返回 HTTP 429 |
| `--workers` | `2` | `1..8` | 同时推理的数量（并行执行推理的槽位）；超出范围拒绝启动 |
| `--resident-models` | `2` | `1..8` | 同时常驻内存的模型数；超出范围拒绝启动 |

- 没有独立的等待队列参数：并发数大于同时推理数时，多出的请求**自动排队**，直到有推理槽位空出；例如 `--workers 1 --concurrency 8` 时 1 个请求推理、其余最多 7 个自动排队，第 9 个请求返回 429。
- 每个合成请求先校验模型并进入先进先出等待队列；有空闲推理槽位时按模型调度开始执行。
- 同一模型的请求可在多个槽位并行推理（最多 `--workers` 个）；每个合成请求会占用一个槽位直到响应结束。
- 多个模型同时有待处理请求时，优先调度**待处理请求数最多**的模型（并列时优先已常驻模型，其次先到者），尽量把该模型的当前队列跑完再换模型；`--resident-models 1` 即单模型批量切换模式。
- 常驻模型缓存按 LRU 管理：需要加载未常驻模型而缓存已满时，只驱逐当前**没有在途请求**的空闲模型（优先驱逐没有等待请求者），不会打断正在推理的请求；若常驻模型全部在途，请求排队等待。
- 首次切换到某模型需要加载 ONNX 会话，排队请求的等待时间会包含模型加载时间；并发已满时 `POST /api/synthesize` 返回 `429 {"error": ...}`。
- **启动预热**：服务在开始监听前会用默认模型内部跑一次短文本（`"你好"`）的完整前端+ONNX 推理，若模型支持还会用 0.5 秒合成音跑一次 `reference_encoder`，把默认模型加载进常驻缓存并初始化所有 ONNX 会话；启动日志会打印 `warmup=<秒数>`。预热失败则拒绝启动（打印红色错误）。

打开 `http://127.0.0.1:18080`：顶栏为品牌与主题切换（跟随系统 / 浅色 / 深色，选择会记入本机 `localStorage`）；主区域为双栏扁平布局——左栏依次是合成文本（含字数统计、`加入队列` 与 `合成` 按钮，`Ctrl+Enter` 可直接合成）、参考音频克隆列表、结果预览卡片（播放按钮、56px 高细条波形、进度、指标、下载）与「合成任务」卡片（左右两栏：左侧「已完成」结果列表，右侧「合成中」与「排队中」；窄屏折叠为上下排列）；右栏是模型选择（含刷新按钮）、speaker / language、合成参数（带「重置」按钮）与「参数说明」卡片；底部状态栏显示合成状态与当前服务配置（并发数 / 常驻模型数 / 同时推理数）。整体配色与父项目 WebUI 一致（靛紫强调色、细描边、8px 圆角，无阴影扁平风格），窄屏自动折叠为单列。

- **模型选择**：右栏顶部下拉框自动列出 `base` 与 `finetuned/` 中校验通过的微调模型（选项显示 `显示名（ID）`），下方提示显示说明与无效目录数量；切换后更新 speaker 可用范围与参考音频提示，下一次合成生效。服务端按 `--resident-models` 常驻模型（默认 2），超出时按上述 LRU 空闲驱逐规则释放旧 ONNX 会话；完成后指标末尾会标注所用模型。
- **启动检查**：页面加载后随 `/api/health` 读取语言识别模型状态与模型 ONNX 完整性；`lid.176.bin` 缺失或 SHA-256 不匹配时，在页面顶部显示红色提示条（包含文件路径、回退说明与 `--download-language-model` 命令），状态为 `ok` 时隐藏；基础 `models/` 的 6 个 ONNX 哈希不匹配时也在页面顶部显示另一条红色提示条（列出文件名、期望/实际哈希，仅警告并继续使用，无下载或强制参数），`ok` 时隐藏。
- **参数说明**：右栏「合成参数」下方显示「参数说明」卡片，**默认折叠**（点击标题展开/收起），展开后逐项说明四个核心参数的作用与默认值：`noise_scale`（默认 0.6，声学先验采样噪声，影响音色与语调起伏，过大会失真）、`noise_scale_w`（默认 0.8，时长 SDP 采样噪声，影响语速节奏波动）、`length_scale`（默认 1.0，整体语速缩放，大于 1 变慢、小于 1 变快）、`sdp_ratio`（默认 0.5，随机时长分支混合比例 0~1，越大节奏越随机多变）。
- **全量合成**：`合成` 与 `加入队列` 均走 `POST /api/synthesize`，服务端完成全部分段后一次返回 WAV，页面收到后播放、绘制波形；不再提供流式播放与 SSE 接口。
- **声线克隆（多段 WAV）**：点击「添加 WAV」可一次多选一段或多段参考音频（每段建议 3~10 秒清晰单人语音，最长 30 秒，**仅支持 WAV**），浏览器解码并重采样为 44.1kHz 单声道后随请求发送 PCM16；每段可填权重（默认 1，提交时按权重总和归一化，服务端按权重混合声纹）。未添加参考音频时使用 `speaker` 编号；点击「清空」或单段「移除」可调整列表。
  - 两种来源：「添加 WAV」从本地文件多选上传；或从右侧下拉框逐个添加 `references/` 目录里的已有 WAV（如 `Colombia.wav`，同名文件不会重复添加）；新增/删除文件后点「刷新」更新。
  - 权重必须是非负数字且总和大于 0，否则合成前即在页面提示错误；非 `.wav` 扩展名会被忽略并提示。
- 合成完成后显示结果卡片与**波形**：已播放部分高亮、带进度游标；可直接点击波形任意位置跳转。
- **播放控制**：播放/暂停按钮、进度条（可拖动跳转）、`mm:ss.s / mm:ss.s` 时间标签；播放结束自动复位，再点播放从头重播。
- **合成计时与实时因子**：点击合成按钮变「合成中…」并开始计时，底部状态栏实时显示已用秒数；完成后指标行显示「合成耗时 / 音频时长 / RTF / 相对实时倍速」，其中 `RTF = 合成耗时 ÷ 音频时长`，越小越快；每个完成的任务都保存自己的耗时与音频时长，点选历史结果时显示对应指标。
- 可下载完整 WAV（结果卡片右下角「下载 WAV」）。

**合成任务（加入队列）**

- `合成` 按钮旁新增 `加入队列`：按点击时的文本、模型、全部合成参数与参考音频列表生成一份任务快照并加入队列。`合成` 进行中按钮会禁用为「合成中…」，但 `加入队列` 保持可用，可连续添加多个任务；之后修改页面输入不会影响已入队任务的快照。
- 页面下方「合成任务」卡片分为左右两栏，左侧是结果、右侧是等待队列：
  - **已完成**（左栏）：已完成任务（最新在上），显示音频时长、耗时、RTF 与模型；每行提供 `下载`（`synthesis_<任务编号>.wav`）与 `删除`；点击任务行会在上方结果预览卡片显示该任务的波形与播放按钮，可试听、拖动进度或点击波形跳转；删除当前预览的任务会自动切换到下一个已完成任务，删除全部后预览卡片隐藏并释放 URL。失败的任务也会出现在此列表并以红色显示错误信息，可删除。
  - **合成中**（右栏上方）：当前已发出请求的任务（含前台 `合成` 任务），显示模型、状态「合成中…」与已用时。
  - **排队中**（右栏下方）：尚未取得推理槽位的任务，按先进先出显示并标注「等待空闲推理槽位」，每行可点 `取消` 直接移除（不发起请求）。
- 同时推理调度：页面读取 `/api/health` 的 `workers` 作为本页同时推理上限（`queue-hint` 会显示）。后台排队任务最多同时发起 `workers` 个全量请求，前台 `合成` 任务也占用其中一个名额（但始终立即发出，不排在页面队列之后）；因此默认 `workers=2` 时，前台合成进行中仍可并行推理 1 个后台任务，其余任务显示在「排队中」中；后台任务完成后自动依次开始。
- 前台 `合成` 与后台队列任务统一走 `/api/synthesize` 一次取回完整 WAV 保存，完成结果都进入「已完成」列表。队列、任务与生成结果仅保存在当前页面内存中，刷新或关闭页面即清空。

### 4. CLI

```bash
# 全量合成
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，欢迎使用语音合成。" -o workspace/out.wav
# 参考音频克隆（单段 PCM WAV，最长 30 秒）
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，欢迎使用语音合成。" \
  --reference-audio references/Colombia.wav -o workspace/clone.wav
# 多段参考音频按权重混合声纹（70% a.wav + 30% b.wav，仅 WAV）
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好，世界。" \
  --reference-audio references/a.wav references/b.wav --reference-weights 7 3 -o workspace/mix.wav
# 查看可选模型（基础模型 + finetuned/ 下的微调模型）
python-3.13.10-embed-amd64/python.exe ttscli/main.py --list-models
# 使用微调模型（文件夹名或 finetune.json 中的 display_name）
python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好" --model my_voice -o workspace/out.wav
```

输出末尾附带耗时、实时因子与所用模型，例如：

```
Wrote workspace/out.wav: 166528 samples (3.78s audio) in 1.34s, RTF 0.35 (2.82x realtime), model base
```

`RTF = 合成耗时 ÷ 音频时长`（越小越快）；使用 `--model-dir` 直接指定路径时 `model` 字段显示该路径。

**必选输入（`text` 与 `--features` 二选一）**

| 参数 | 说明 |
|---|---|
| `text`（位置参数） | 待合成文本（不能为空）；正常走文本前端：G2P → 按 `--max-chars` 切分 → 逐段推理。省略时必须提供 `--features` |
| `--features <file.npz>` | 读取预先算好的 `phone_ids` 与 `bert_features`，跳过文本前端与切分直接推理；与 `text` 同时给出时走此路径（`text` 及 `--language`、`--max-chars`、停顿等文本相关选项不生效） |
| 例外 | `--list-models` 与 `--download-language-model` 不需要输入，执行对应操作后直接退出；三者都未提供时报错 `Provide text or --features` 并以非零退出码结束 |

**可选参数与默认值**

| 参数 | 默认 | 说明 |
|---|---|---|
| `-o, --output` | `workspace/output.wav` | 输出 WAV 路径；父目录不存在时自动创建，同名文件直接覆盖 |
| `--speaker` | `0` | 说话人 ID 或名字（查 `speakers.json` / `speaker_embeddings.npy`）；提供参考音频时由参考声纹覆盖，本项不生效 |
| `--language` | `chinese` | `chinese` / `english` / `japanese` / `korean` / `auto` |
| `--exclude-languages` | 空 | 仅在 `--language auto` 下生效的排除语言列表（`nargs="*"`，可接多个值） |
| `--dictionary` | — | 可选自定义词典 JSONL；省略时使用内置词典 |
| `--list-models` | 关 | 打印基础模型与 `finetuned/` 下所有微调模型的状态（含无效目录及原因）后退出 |
| `--download-language-model` | 关 | 显式下载 `language=auto` 所需的完整版 `lid.176.bin` 并做 SHA-256 校验；已存在且校验通过时直接提示，不重复下载；不需要 `text` / `--features` |
| `--allow-unverified-language-model` | 关 | `language=auto` 时即使 `lid.176.bin` 的 SHA-256 不匹配也强制使用原文件（先输出警告）；默认不匹配时发出警告并回退到轻量版 `lid.176.ftz` |
| `--model` | `base` | 选择已注册模型：`base` 或 `finetuned/` 下的文件夹名 / `display_name`；与 `--model-dir` 互斥 |
| `--model-dir` | — | 直接指定导出的模型目录（与 `--model` 互斥）；两者都不给时使用基础 `models/` |
| `--finetuned-dir` | `finetuned/` | 微调模型父目录（每个子目录一个模型） |
| `--reference-audio` | — | 一个或多个参考 WAV 路径（`nargs="+"`，仅 PCM 8/16/24/32-bit WAV，每段最长 30 秒），用于声线克隆 / 多段混合；省略时按 `--speaker` 的 speaker 声纹合成 |
| `--reference-weights` | 等权 | 与 `--reference-audio` 顺序一一对应的相对权重（非负有限且总和 >0，自动归一化；未提供时各段等权）；必须同时提供 `--reference-audio`，数量不符或权重非法会报错退出 |
| `--noise-scale` | 0.6 | z_p 采样噪声强度 |
| `--noise-scale-w` | 0.8 | 时长 SDP 采样噪声强度 |
| `--length-scale` | 1.0 | 语速（越大越慢） |
| `--sdp-ratio` | 0.5 | 随机时长分支比例 |
| `--seed` | `20261225` | 随机种子，默认固定以保证相同输入可复现；需变化时显式传入整数 |
| `--max-chars` | `75` | 单段强制切分字数上限，合法范围 `1..75`，超出报错退出 |
| `--sentence-pause` | `0.2` | 句间停顿秒数（仅插在相邻段之间，最后一段后不追加；须为有限非负数） |
| `--clause-pause` | `0.1` | 分句停顿秒数（同上；无标点的硬切分处不插停顿） |

**默认处理方案小结**

1. 模型：未给 `--model` / `--model-dir` 时使用 `base`（`models/`）；`--model` 会在 `finetuned/` 中按文件夹名或 `display_name` 解析，无效模型直接报错退出；基础 `models/` 的 6 个 ONNX 缺失时拒绝启动，SHA-256 不匹配时仅在 stderr 输出红色警告并继续合成（无下载方案、无强制参数）。
2. 声线：未给 `--reference-audio` 时使用 `--speaker` 指定的 speaker 声纹；给了参考音频时按权重混合各段声纹并覆盖 speaker；`--reference-weights` 省略视为等权。
3. 文本与输出：文本按 `--language` 送入前端，按 `--max-chars` 硬上限切分（句末/逗号处插对应停顿）；逐段合成完成后拼接并一次性写入 `-o` 指定文件（默认 `workspace/output.wav`）；`--features` 模式不使用切分、停顿与语言选项。
4. 随机性：默认固定 `--seed 20261225`，同一输入、模型和参数输出逐样本可复现。
5. 错误处理：缺少输入、模型无效、权重数量/取值非法、非 WAV 参考音频、`--max-chars` 或停顿越界等都会打印错误信息并以非零退出码结束（argparse 参数形式错误为退出码 2）。
6. 语言识别模型：仅 `language=auto` 需要完整版 `lid.176.bin`；缺失时发出警告（提示 `--download-language-model`）并回退到轻量版 `lid.176.ftz` 继续合成，SHA-256 不匹配时同样警告并回退（可加 `--allow-unverified-language-model` 强制使用原文件）；程序不会自动下载，需要完整版时手动执行 `--download-language-model`。

## HTTP 接口

| 方法与路径 | 说明 |
|---|---|
| `GET /` | 单页 WebUI |
| `GET /api/health` | 可带 `?model=<ID>` 查询指定模型（不加载 ONNX）；返回 `{"model", "display_name", "model_dir", "sample_rate", "max_segment_chars", "reference_audio_supported", "reference_dir", "notice", "finetuned_dir", "available_models", "concurrency", "workers", "resident_models", "loaded_models", "language_model": {"path", "status": "ok" | "missing" | "mismatch"}, "model_integrity": {"dir", "status": "ok" | "missing" | "mismatch", "missing": [...], "mismatches": [{"file", "path", "expected", "actual"}]}}`；未知或无效模型返回 400 |
| `GET /api/models` | `{"dir", "base_dir", "default", "active", "models": [...]}`：列出基础模型与 `finetuned/` 下所有子目录。每项含 `id`、`display_name`、`description`、`path`、`builtin`、`valid`、`missing`、`errors`、`warnings`、`sample_rate`、`speaker_count`、`speakers`（ID→名称）、`reference_audio_supported`、`metadata`、`reference_notice`；`active` 为最近一次调度的模型（未处理过请求则为 `default`） |
| `GET /api/references` | `{"dir", "files": [{"name", "size"}]}`：列出 `references/` 目录下可用的参考音频（仅 `.wav`） |
| `GET /api/reference?name=<文件名>` | 返回 `references/` 中对应 `.wav` 的原始字节；仅接受裸文件名，非 `.wav`、路径穿越或不存在返回 404 |
| `POST /api/synthesize` | JSON 请求体 → `200 audio/wav`（单声道 16-bit；采样率见 `X-Sample-Rate` 与模型配置），响应头 `X-Model-Id` 为实际使用模型 ID 的 URL 编码；参数错误返回 `400 {"error": ...}`，并发已满返回 `429 {"error": ...}` |

`POST /api/synthesize` 请求字段：

```json
{
  "text": "你好",
  "model": "base",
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
  "reference_clips": [
    {"name": "a.wav", "pcm16": "<base64>", "sample_rate": 44100, "weight": 1.0},
    {"name": "b.wav", "pcm16": "<base64>", "sample_rate": 44100, "weight": 3.0}
  ]
}
```

- `seed` 传 `null`（或空字符串）表示随机；省略时默认 `20261225`。
- `model`：模型 ID 或 `display_name`（如 `"base"`、`"my_voice"`），省略/空字符串使用服务端当前默认模型；未知或校验不通过的模型返回 400。服务端按 `--workers` 同时推理，按 `--resident-models` 常驻模型（LRU 驱逐空闲模型）；多个模型同时有等待请求时优先处理待处理请求数最多的模型（并列时优先已常驻模型，其次先到者）；总并发上限 `--concurrency`（含自动排队的请求），满时返回 429。
- 参考音频克隆：`reference_clips` 为数组（仅 WAV；每项 `pcm16` 为单声道 16-bit little-endian PCM 的 base64，`sample_rate` 默认 44100，`weight` 默认 1 且须为非负有限数字、总和 >0，`name` 仅作标签）；每段最长 30 秒，服务端按权重总和归一化后加权混合声纹；请求体上限 64 MiB。`reference_clips` 为空数组/省略时按 `speaker` 编号合成。为兼容旧客户端仍接受单选字段 `reference_pcm16` + `reference_sample_rate`（可带 `reference_audio` 标签，等价于单段权重 1）。
- - WebUI 服务端只提供 `POST /api/synthesize`（全量 WAV）；已移除 `POST /api/stream`，请求该路径返回 404。
- WebUI 页面任务队列是前端调度：页面按 `/api/health` 的 `workers` 限制后台同时推理请求数，未排到槽位的任务留在浏览器端「排队中」列表，不占用服务端 `--concurrency`；如其它标签页/客户端占满服务端并发数，请求仍可能收到 429 并作为失败任务显示在「已完成」中。

## OpenAI 兼容 TTS 服务（`ttsserver/`）

独立服务，兼容 [OpenAI Speech API](https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create)，可直接接入 SillyTavern / Open WebUI / EchoBot / OpenAI Python SDK 等客户端。与 WebUI 一样用标准库 `ThreadingHTTPServer`，复用同一套 `WebUIModelManager`（多模型常驻与 LRU 驱逐、同时推理 workers、有界并发与自动排队、启动前 ONNX 预热、ONNX 缺失拒绝启动 / 哈希不符红色警告继续、语言识别模型警告回退）；音频编码与父项目一样使用 PyAV（`av`），不引入 FastAPI / uvicorn，也不依赖外部 ffmpeg 或 lameenc。

### 启动

```bash
python -m ttsserver --host 127.0.0.1 --port 8000
# 或 Windows 一键脚本：start_api.bat [端口] [API_KEY] [同时推理数] [并发数]
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8000` | 监听地址与端口；绑定非本机地址时必须提供 `--api-key`，否则拒绝启动 |
| `--api-key` | 空（免鉴权） | 设置后校验 `Authorization: Bearer <key>`（恒定时间比较），错误返回 401 `invalid_api_key` |
| `--default-model` | `base` | `model` 为 `tts-1` / `tts-1-hd` / `gpt-4o-mini-tts` / 空串时使用的默认模型 ID（也可填 `finetuned/` 中的模型 ID） |
| `--speaker` | `0` | `voice` 为 `alloy` / 空串时绑定的说话人 ID 或名称；其它值直接按说话人 ID/名称解析 |
| `--language` | `auto` | 默认语种；单次请求可用 `language` 覆盖，自动识别排除项可用 `exclude_languages` 覆盖（传 `[]` 重新启用全部语种） |
| `--concurrency` / `--workers` / `--resident-models` | `2` / `2` / `2` | 与 WebUI 相同的并发数、同时推理数与常驻模型数（范围 `1..255` / `1..8` / `1..8`，且并发数 ≥ 同时推理数）；并发超出推理数时自动排队 |
| `--model-dir` / `--finetuned-dir` | `models` / `finetuned` | 基础模型与微调模型目录 |

### 接口

| 方法与路径 | 说明 |
|---|---|
| `GET /v1/models` | `{"object":"list","data":[{"id","object":"model","created","owned_by":"local"}, ...]}`：包含 `tts-1` 别名和所有有效模型 ID |
| `POST /v1/audio/speech` | JSON 请求体，成功返回 `200` 原始音频字节与对应 `Content-Type`；仅全量合成，无流式 |

请求体字段与父项目对齐，未知字段一律拒绝：

| 字段 | 约束 / 默认 | 说明 |
|---|---|---|
| `model` | 必填 str | `tts-1` / `tts-1-hd` / `gpt-4o-mini-tts` / 空串使用默认模型；也可填有效模型 ID；`voice` 含 `:` 时按 `<model>:<speaker>` 覆盖模型 |
| `input` | 1–4096 字符 | 文本，切分与停顿策略同核心 |
| `voice` | 必填 str | `alloy` / 空串 → `--speaker`；否则按说话人 ID/名称解析；提供 `reference_audio` 时声纹覆盖 voice |
| `response_format` | `mp3`（默认，与父项目一致） | `mp3`（`audio/mpeg`）、`opus`（48k `audio/ogg`）、`aac`（`audio/aac`）、`flac`（`audio/flac`）、`wav`（44.1k 16-bit PCM `audio/wav`）、`pcm`（24k 16-bit 小端裸 PCM `application/octet-stream`）；均由 PyAV 进程内编码 |
| `speed` | 0.25–4.0，默认 1.0 | 转为 `length_scale = 1 / speed` |
| `stream_format` | 仅 `"audio"` | 占位兼容字段，无流式输出 |
| `language` | `str \| null` | 覆盖服务级默认语种 |
| `exclude_languages` | `list[str] \| null` | 覆盖服务级排除语种 |
| `reference_audio` | base64 字符串或数组 | 单段/多段 PCM WAV（解码后校验 WAV 格式，权重归一化混合声纹，需 `reference_encoder.onnx`） |
| `reference_weights` | `list[float] \| null` | 非负且总和 >0，数量须与 `reference_audio` 一致 |

错误统一为 OpenAI 风格 `{"error": {"message", "type": "invalid_request_error", "param", "code"}}`：`400` 参数/格式不支持、`401 invalid_api_key`、`404 model_not_found`、`429 concurrency_full`、`500 internal_error`。

客户端配置示例（Base URL 填 `http://127.0.0.1:8000/v1`，API Key 本地免鉴权时任填非空字符串如 `local`）：

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
speech = client.audio.speech.create(
    model="tts-1",
    voice="alloy",
    input="你好，世界。",
    response_format="wav",
)
Path("speech.wav").write_bytes(speech.content)
```

## 推理链路

```
文本
 ├─ TextFrontend（G2P + tokenizers + bert.onnx，延迟加载）
 │    → phone_ids (N,) / bert_word2ph (N,)；BERT hidden_states[-3] 按 token→音素计数池化 → bert_features (N,1024)
 ├─ plan_segments：split_text_segments(max_chars ≤ 75) → 每段 (text, boundary_kind, pause_samples)
 ├─ 可选参考音频克隆（1~N 段 WAV，按权重归一化混合）：
 │    每段 WAV → log_linear_spectrogram（NumPy：reflect pad + Hann STFT + log clamp）
 │             → [1,T,1025] + mask → reference_encoder.onnx → g_i (1,512,1)
 │    g = Σ (weight_i / Σ weight) * g_i → g (1,512,1)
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

- `ttscore` 是纯能力层；**分句、停顿拼接与输出策略由 `ttscli` / `ttswebui` 各自实现**（`plan_segments` 只做纯文本切分规划，不碰推理）。
- 长文本：`max_chars` 硬上限 `MAX_SEGMENT_CHARS = 75`（命令行/接口超过 75 直接报错），每段单独执行前端与 `enc_p → dp → flow → dec`，不会把长文本一次性压进上下文；各段按顺序逐段做前端与推理后再拼接，不会一次性预计算全部分段的前端特征。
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

新环境侧另做过：WebUI 与 CLI 输出的 PCM 逐样本一致；接入参考音频后仍逐样本一致且固定种子可复现；无头浏览器交互验证覆盖波形绘制、暂停/恢复、波形与进度条跳转、播放结束与重播、参考音频上传/解码/清除；`compileall` 通过且运行时无 `import torch`。

微调模型注册与切换另做过（用与基础权重相同的模拟微调目录：不含 `bert*` 与 `reference_encoder.onnx`，并另放一个缺文件的无效目录）：`--list-models` 正确列出并标记无效目录；CLI `base` / `--model smoke_voice` / 显示名 / `--features` / `--model-dir` 输出逐字节一致；回退基础 `reference_encoder.onnx` 后带参考音频同样逐字节一致；`/api/models` 元数据与校验正确；WebUI `/api/synthesize` 在 `base` 与微调模型间来回切换输出逐字节一致，`X-Model-Id` 正确；未知/无效模型返回 400；无头浏览器验证下拉框选项、模型说明、speaker 提示、参考音频提示、请求 `model` 字段与指标中的模型标签；模型切换时旧 ONNX 会话被释放、同模型复用。

多段参考音频与并行队列另做过（内嵌环境）：

- **CLI**：单段参考输出 == 同文件双段等权（`1 1`）== 权重 `1 0`；第二段单段输出 == 权重 `0 1`；`7 3` 混合输出与两段单段均不同；权重数量不匹配、缺 `--reference-audio`、负数/全零权重、非 WAV 输入均以非零退出码并给出明确错误信息（`Unsupported or invalid WAV file: ...`）。
- **WebUI / HTTP**：`reference_clips` 单段、双段同文件等权、权重 `1 0` / `0 1` 与对应单段输出逐字节一致；旧单段字段 `reference_pcm16` 与 `reference_clips` 单段等价；`7 3` 混合声纹与手算 `0.7*e_a + 0.3*e_b` 最大误差 `0.0`；负权重/全零权重/非法 base64/缺 `pcm16` 返回 400；超过 30 秒的参考段被拒绝；`/api/references` 与 `/api/reference` 只接受 `.wav`（临时 `.mp3` 不列出且 404，`../README.md` 等 404）。
- **队列与并发**（假合成器单测 + 真实 HTTP）：`--workers 2` 同模型两请求可同时推理；`--workers 1 --concurrency 2` 时第 2 个请求自动排队、第 3 个请求返回 429（JSON 错误体验证）；`--resident-models 1` 下按待处理数优先的实测顺序为 `A1 → B1 → B2 → A2`，模型加载顺序 `A → B → A`；`--resident-models 2` 允许两个不同模型请求同时运行；`--workers 0/9`、`--resident-models 0/9`、`--concurrency 0/256`、`--concurrency 1 --workers 2` 均以退出码 1 拒绝启动（`--workers abc` argparse 退出码 2）；`start_webui.bat` 默认传 `--concurrency 2 --workers 2`。
- **无头 Edge + CDP（WebUI）**：文件选择框 `multiple` 且 `accept=".wav,audio/wav"`；references 下拉框只列 `.wav`；逐个添加两段 WAV 后列表显示名称/时长/权重输入并提示总时长；权重 `7 3` 时请求体 `reference_clips` 为两段 44.1k PCM16 base64（`legacyFields=false`）；全零权重在页面提示且不发起合成；`7 3` 合成成功并显示 RTF 与模型标签；单段「移除」与「清空」后请求不再携带参考字段；`node --check` 通过。
- **WebUI 改版（扁平风格 + 主题切换）**：全部原元素 ID 保留；卡片 1px 描边、8px 圆角、无阴影；主题分段控件切换 `system / light / dark` 时 `--bg/--panel/--accent` 与波形画布颜色（`--wave-*`）同步变化并写入 `localStorage`，刷新后保持；`system` 模式下随 `prefers-color-scheme` 实时切换且不写死 `data-theme`，显式 `light`/`dark` 覆盖系统偏好；底部状态栏显示 `/api/health` 的并发数/常驻模型数/同时推理数，连接失败显示「服务未连接」；合成错误提示为红色错误样式；字数统计、`Ctrl+Enter` 合成、参数「重置」、720px 窄屏单列无横向溢出均验证通过；浅/深色界面截图核对。

页面任务队列另做过（内嵌环境 + 真实服务）：

- **逐段前端**：CLI 多段文本（`--max-chars 10`）全量输出与内部逐段前端改动前基线、以及移除流式前的全量输出 md5 一致。
- **无头 Edge + CDP（队列交互）**：初始三个列表均为空态且提示显示并行上限 2；点击 `合成` 后按钮禁用为「合成中…」而 `加入队列` 仍可点击；合成中连续添加两个任务后为「合成中 2（前台 + 1 个后台）/ 排队中 1」；点击排队行 `取消` 后该任务不再出现且未进入已完成列表；第一批完成后「已完成 2」，指标含模型与 RTF，下载名为 `synthesis_1.wav`；继续添加 3 个后台任务得到「合成中 2 / 排队中 1」，全部完成后进入「已完成」；点击已完成行后上方预览显示波形（画布有实际绘制像素）、指标与播放按钮，切换行后指标/时间刷新，点击播放后时间从 `00:00.0` 前进到 `00:00.3` 且按钮变「暂停」，再点暂停恢复；每行有 `下载`（blob URL、`synthesis_<id>.wav`）与 `删除`；删除非选中行不影响当前预览；删除当前选中行会自动切换到下一个已完成任务；删光后预览隐藏并回到空态；空文本点击 `加入队列` 显示红色错误提示且不入队；`node --check` 与 `compileall` 通过；浅/深色截图核对三列表布局与波形预览。
- **仅保留全量合成（移除流式）**：页面已无合成方式下拉框与 SSE/流式播放代码；`合成` 与 `加入队列` 均只请求 `/api/synthesize`，3 个队列任务实际只产生 3 次 `/api/synthesize`；`POST /api/stream` 返回 404；`ttswebui` 不再包含 `iter_chunks`。CLI 的 `--stream` 与 `StreamingWavWriter` 一并移除，`ttscli` 只保留全量合成写入 WAV（`--stream` 参数不再识别，argparse 报错退出码 2）。
- **WebUI 启动检查爆红**：隐藏 `lid.176.bin` 后启动 `ttswebui/server.py`，stderr 输出 `[WebUI] 语言识别模型缺失…`（终端下红色 ANSI）；无头 Edge 1600×900 加载页面顶部 `#language-warning` 显示红色错误条（含路径与 `--download-language-model`），`/api/health` 的 `language_model.status` 为 `missing`；替换为内容不符文件后状态变为 `mismatch`，页面提示改为「SHA-256 校验失败」，终端启动警告同步；恢复真实模型后状态为 `ok`、提示条隐藏；浅/深色截图核对红色提示条样式；`node --check`、`compileall` 通过。
- **语言识别模型改为显式下载与校验（保留警告回退）**：移除后台自动下载；`language=auto` 时文件缺失输出 `RuntimeWarning`（含 `falling back`、`--download-language-model`）并回退 `fast_langdetect` 随包轻量版 `lid.176.ftz`，CLI 退出码 0 且正常产出 WAV、不产生 `.part` 文件；文件 SHA-256 不匹配同样警告（含 `SHA-256 mismatch` 与下载参数）并回退轻量版；加 `--allow-unverified-language-model` 时仅输出警告并返回原文件路径。显式 `--language chinese` 不受影响；`--download-language-model` 在文件已校验通过时直接提示并退出 0，下载函数用本地 `file://` 源验证了成功写入、错误哈希报错且不留下 `.part` / 目标文件；恢复真实模型后 `model_status() == ok`。
- **ONNX 文件哈希校验**：`verify_base_onnx()` 对 6 个基础分片校验通过（约 0.8s，进程内按路径+mtime+size 缓存）；移动 `reference_encoder.onnx` 后 core 抛出 `FileNotFoundError`，CLI 退出码 1 且 stderr 列出 `reference_encoder.onnx` 缺失，WebUI 退出码 1 且 `Cannot start WebUI: Missing base ONNX shard(s)...` 拒绝启动、不监听端口；给该文件追加 1 字节后 `model_integrity.status == mismatch`，`inspect_model` 的 `valid` 仍为 `true` 并在 `warnings` 中给出哈希不符，CLI 合成退出码 0 并在 stderr 输出 `[CLI] Model ONNX SHA-256 mismatch (warning only, continuing)` 且不含 download / force 字样、正常产出 WAV；WebUI 启动终端输出 `[WebUI] 模型 ONNX 文件 SHA-256 校验失败（仅警告，继续使用）`（无下载提示），`/api/health` 返回 `mismatch` 与 `file/path/expected/actual`，无头 Edge 1600×900 页面顶部 `#model-integrity-warning` 显示红色提示条（含文件名、期望/实际哈希与「仅警告，服务继续使用这些文件」），`/api/models` 的 base `warnings` 同步列出；恢复原文件后 `status == ok`、页面提示隐藏。
- **波形重绘与任务区左右分栏**：修复结果卡片初始隐藏时波形画布按 0 尺寸初始化为 1×1、之后只点已完成行时被拉伸模糊的问题（`WaveformView.ensureSize()` 在每次绘制/尺寸变化时按可见 CSS 尺寸与 DPR 重建画布）；画布高度由 96px 调为 56px，峰值桶由 10ms 加密到 2ms，竖条改为 2px 宽 + 2px 间隔并保留圆角/高亮进度/游标。任务卡片改名「合成任务」，左栏「已完成」、右栏上「合成中」下「排队中」（窄屏上下堆叠），按钮改名「加入队列」；无头 Edge 实测仅用队列完成 3 个任务后点击已完成行：画布 742×56、细竖条像素左右半均 >4000、点击中点左半变高亮且时间跳到 00:02.1，浅色主题重绘正常，窄屏堆叠无横向溢出；截图核对深浅色效果。
- **启动 ONNX 预热**：真实启动 WebUI 与 API 服务时，监听前均完成一次内部短文本推理与 `reference_encoder` 预热（约 5.3~5.7s），启动日志含 `warmup=<秒数>`，WebUI `/api/health` 的 `loaded_models` 已包含 `base`（首个请求不再承担冷启动耗时）；模拟预热抛错时 WebUI 返回退出码 1 且不监听端口，红色提示「ONNX 预热失败，服务未启动」。
- **OpenAI 兼容 `/v1` 服务（`ttsserver/`）**：内嵌 Python 启动真实服务验证 `GET /v1/models` 返回 `tts-1` + `base`；`POST /v1/audio/speech` 不传 `response_format` 时默认返回 `mp3`（`audio/mpeg`，44.1k 约 2.36s）；PyAV 进程内编码的 `mp3`/`opus`（48k `audio/ogg`）/`aac`（`audio/aac`）/`flac`（`audio/flac`）/`wav`（44.1k `audio/wav`）/`pcm`（24k s16le `application/octet-stream`）六种格式时长一致、媒体类型正确；`wav` 固定种子两次逐字节一致、`speed=1.6` 输出变短、`voice="base:0"` + `language=english` 正常；单段与 `[7,3]` 双段不同频率 base64 WAV `reference_audio` 均成功且输出不同于 speaker 合成；8 组非法请求（多余字段、空文本、越界 speed/stream_format、非法 response_format、未知说话人、非法权重/参考音频）与未知模型 404 `model_not_found`、未知路由、`/api/synthesize` 均返回 OpenAI 风格错误；`--api-key` 无/错 key 返回 401 `invalid_api_key`、正确 key 成功；`--workers 1 --concurrency 2` 三并发返回 `[200, 200, 429 concurrency_full]`（第 2 个自动排队）；`--ffmpeg` 参数已移除（argparse 退出码 2）、非本机地址无 key 拒绝启动；隐藏 `reference_encoder.onnx` 退出码 1、探针修改 1 字节元数据导致哈希不符时启动 stderr 输出红色 SHA-256 仅警告且仍能合成 mp3，恢复后 `status == ok`；`compileall` 通过。

## 已知限制

- **参考音频克隆**支持 1~N 段 WAV 按权重混合（CLI `--reference-weights` / WebUI 每段权重），未做区间裁剪；每段建议 3~10 秒清晰单人语音，最长 30 秒；克隆效果取决于参考音频是否接近训练数据分布。仅支持 WAV：WebUI 上传与 `references/` 只接受 `.wav`（浏览器解码并重采样为 44.1k 单声道），CLI 支持 PCM 8/16/24/32-bit WAV（其他格式需先转 WAV）；CLI 使用线性重采样，与旧版 torchaudio 重采样可能有细微差异。WebUI 请求体上限 64 MiB（约 18 段 30 秒满长 PCM16）。
- 内嵌 `onnxruntime 1.32` 仅提供 `CPUExecutionProvider`；GPU 加速需另装 `onnxruntime-gpu` / `onnxruntime-directml` 并传 `providers`。
- 声码器与 BERT 均为 FP32；量化 / FP16 尚未启用。
- `tokenizers` 必须 `<1`（见上）。
- 微调模型需与基础模型架构兼容（`bert_channels` 与基础 BERT `hidden_size` 一致；采样率等以各自 `audio_config.json` 为准）；本轮未提供从微调 checkpoint 导出/打包到 `finetuned/` 的脚本。
- WebUI 服务端并发数 `--concurrency 1..255`（含正在推理与自动排队的请求）、同时推理数 `--workers 1..8`、常驻模型上限 `--resident-models 1..8`，须满足 `concurrency >= workers`，超出范围拒绝启动；多个不同模型同时请求时需要切换模型，只能等当前在途请求全部结束后才切换/加载，即使仍有空闲推理槽位；模型加载期间持有调度锁，新请求入队会短暂等待；并发满（在途 + 自动排队达到并发数）时返回 429，暂无排队超时或服务端主动取消已入队请求的机制；常驻模型越多内存占用越高。
- **页面任务队列**只在当前页面内存中维护（刷新/关闭即丢失，无跨标签同步）；「已完成」每条结果同时保留 Float32 波形（预览/波形绘制）与 WAV Blob（播放/下载），删除任务才会释放对应内存，累计大量长音频任务会占用较多浏览器内存。
- **页面同时推理调度**按 `/api/health` 的 `workers` 限制本页后台请求数；前台「合成」始终立即发起并占用一个名额，若服务端槽位已被其它标签页/客户端占满仍可能返回 429，此时该任务以红色失败行出现在「已完成」中；页面「排队中」任务可取消，已在请求中的任务不支持浏览器端中止（浏览器断开后服务端仍会完成当前合成）。
- **`ttsserver/` OpenAI 兼容服务**仅支持全量合成（无流式、无运行时配置接口，启动参数固定）；参考音频仅接受 base64 PCM WAV；六种 `response_format` 均由内嵌 PyAV 进程内编码，无需外部 ffmpeg 或 lameenc。

## 许可

沿用父项目 BertVITS2pp 的 MIT License（见 [LICENSE.md](LICENSE.md)，与父项目 `LICENSE` 一致，版权声明 `Copyright (c) 2026 KdaiP`）。前端 G2P 词典资源复制自父项目 `tokenizer/`。
