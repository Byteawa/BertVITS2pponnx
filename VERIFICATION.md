# 验证记录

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
