# 未来计划（Roadmap）

> 本文记录 BertVITS2pponnx 当前的已知缺口与后续优先级，依据代码现状整理；列出的都是**尚未实现**的事项。某项完成后，把验证记录补入 [VERIFICATION.md](VERIFICATION.md)，并同步 [README.md](README.md)。

## 起点：已完成的基础设施

- 纯 ONNX Runtime 推理链路、多段 WAV 参考音频克隆、基础/微调模型切换与注册校验
- ONNX 缺失拒绝启动 / SHA-256 不符红色警告继续；语言识别模型警告回退 + 显式下载参数
- 有界并发与同时推理调度（`--concurrency` / `--workers` / `--resident-models`）、启动前 ONNX 预热
- OpenAI 兼容 `/v1` 服务（PyAV 编码六格式，默认 mp3；非本机绑定强制 `--api-key`）
- 精确版本锁 [requirements.lock.txt](requirements.lock.txt)

## P1 · 稳定性与护栏

### 1. WebUI 非本机强制鉴权
- **现状**：`ttswebui` 无 `--api-key`、无请求鉴权；绑定 `0.0.0.0` 等非本机地址时只在启动终端打印红色警告（[README.md](README.md) 有安全提示），不阻止启动。
- **方案**：新增可选 `--api-key`，绑定非本机地址且未提供 key 时拒绝启动；所有页面与 `/api/*` 校验 `Authorization: Bearer <key>`（恒定时间比较）；前端提供密钥输入（URL `?key=` 或弹窗 + `sessionStorage`）并为所有 fetch 注入请求头，与 `ttsserver` 行为一致。
- **验收**：非本机无 key 拒绝启动；有 key 可正常打开页面并合成；无/错 key 返回 401；本机默认免鉴权行为不变。

### 2. 内嵌环境可跑的自动化回归测试
- **现状**：只有 [VERIFICATION.md](VERIFICATION.md) 记录的手工实测；内嵌环境无 pytest，也不含回归脚本。
- **方案**：新增 `tests/`，纯标准库 `unittest`，一条命令 `python-3.13.10-embed-amd64/python.exe -m unittest discover -s tests -v` 运行，不新增依赖。分层覆盖：
  - 完整性校验（临时目录造 6 个假 ONNX：缺失拒绝 / 单字节篡改仅警告 / 微调本地覆盖不按基础哈希判定）
  - `/v1` 协议字段（默认值、边界、未知字段拒绝、权重与参考音频校验、错误体结构）
  - PyAV 六格式编码（容器头、mime、采样率、时长近似）
  - 并发调度（注入假 synthesizer 绕过 ORT：并发上限、自动排队、LRU 驱逐、按待处理数优先、异常唤醒）
  - HTTP 集成（临时端口：health 字段、401 / 404 / 429、`/v1/models` 结构）
  - 真实推理慢测默认跳过，`-m slow` 显式开启
- **唯一生产代码改动**：给 `WebUIModelManager._dispatch_locked` 构造 `WebUISynthesizer` 处留可注入 factory（约 2–3 行）。
- **验收**：快速测试全绿、不联网、不触碰真实 `models/` 与 `references/`；完成后更新 [VERIFICATION.md](VERIFICATION.md)。

### 3. 排队超时与服务端取消
- **现状**：并发满直接 429；已入队请求无等待超时、无取消接口；浏览器断开后服务端仍会把当前合成跑完。
- **方案**：排队等待超时、服务端取消接口或客户端断开检测，及时释放推理槽位与并发计数。
- **验收**：超时/取消后计数归零、不死锁、不影响其它请求。

## P2 · 性能与可调优

### 4. 暴露 `providers` 与 `intra_op_num_threads`
- **现状**：`ttscore/sessions.py` 的 `OnnxSessions.__init__` **已支持**这两个参数（默认 `["CPUExecutionProvider"]` 与 ORT 自动线程数），但未从 CLI / WebUI / `/v1` 启动参数透传；内嵌 `onnxruntime 1.32` 仅提供 CPU 执行提供者。
- **方案**：增加启动参数 → 透传至 `BertVITS2ppCore` 与 `ttscore/frontend/bert.py` → 参数合法性校验 → README 说明。线程数需与 `--workers` 配合考虑（峰值约为 `workers × intra_op_num_threads`）。
- **验收**：`--intra-op-num-threads N` 生效；安装兼容 GPU 包后 `--providers` 可切换；默认值与现有行为一致。

### 5. FP16 / 量化 / GPU 后端
- **现状**：6 个 ONNX 均为 FP32，合计约 1.2 GB（其中 `bert.onnx` 873 MB）。
- **方案**：在父项目导出阶段产出 FP16 或量化分片，维护独立的哈希表与加载选项；配合 P2-4 的 providers 参数。
- **验收**：给出内存/显存与 RTF 对比数据，音质无显著退化。

## P3 · 工程化与分发

### 6. CI 与构建/发布流水线
- **现状**：依赖锁已就绪，尚无 CI 或打包流水线。
- **方案**：语法检查 + 回归测试 + 锁文件与 `requirements.txt` 一致性检查；Windows 一键打包脚本（内嵌 Python + 模型放置说明）。

### 7. 模型分发方案
- **现状**：基础 6 个 ONNX 哈希不符明确「无下载方案、无强制参数」；`lid.176.bin`（约 126 MB）超过 GitHub 单文件上限，需手动下载；换机只能从父项目重新导出或手工拷贝。
- **方案**：提供可选的分发清单/拷贝脚本，继续遵守「不自动联网下载」的既定约定。

### 8. 任务持久化与内存治理
- **现状**：WebUI 队列与「已完成」仅存页面内存，刷新即丢；每条结果同时保留 Float32 波形与 WAV Blob，长音频累积占用较多浏览器内存。
- **方案**：历史清单导出/落盘、结果数量或内存上限与自动清理、跨标签页同步（可选）。

## P4 · 能力扩展（按实际需求决定）

9. **微调模型一键导出/打包**：目前只有目录约定、校验与 CLI/WebUI 识别；补从 checkpoint 导出 4 个分片并写入 `finetune.json` 的脚本。
10. **参考音频增强**：区间裁剪、更多输入格式（现仅 WAV，单段 ≤30 秒）；`/v1` 目前仅接受 base64 PCM WAV。
11. **批量 / 工程 / 对话 / 自定义词典 / 模型池管理**：父项目 WebUI 有对应接口，子项目为保持轻量刻意未移植，确有需求时再评估。
12. **运行时配置与 `/v1` 健康探针**：`/v1` 启动参数目前固定，无运行时切换模型/说话人/语种，也无 `/v1/health`、CORS/TLS 配置说明。

## 明确不做（设计取舍）

- **流式合成**：已按要求删除 CLI `--stream`、WebUI `/api/stream` 与界面切换按钮；`/v1` 的 `stream_format` 仅保留 `"audio"` 占位，统一全量输出。
- **自动下载模型**：不会在合成流程中自动联网下载任何 ONNX 或语言识别模型；缺失/哈希不符一律拒绝启动、警告回退并给出显式命令。
- **PyTorch / transformers 运行时依赖**：保持纯 ONNX Runtime 推理；torch 仅留在父项目导出环境。

## 相关文档

- [README.md](README.md)（中文） · [en-README.md](en-README.md)（English）
- [VERIFICATION.md](VERIFICATION.md) · [LICENSE.md](LICENSE.md)
