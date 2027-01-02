# 未来计划（Roadmap）

> 本文记录 BertVITS2pponnx 当前的已知缺口与后续优先级，依据代码现状整理；列出的都是**尚未实现**的事项。某项完成后，把验证记录补入 [VERIFICATION.md](VERIFICATION.md)，并同步 [README.md](README.md)。

## 起点：已完成的基础设施

- 纯 ONNX Runtime 推理链路、多段 WAV 参考音频克隆、基础/微调模型切换与注册校验
- ONNX 缺失拒绝启动 / SHA-256 不符红色警告继续；语言识别模型警告回退 + 显式下载参数
- 有界并发与同时推理调度（`--concurrency` / `--workers` / `--resident-models`）、默认 FIFO 派发 + 可选 `--auto-schedule`、启动前 ONNX 预热
- OpenAI 兼容 `/v1` 服务（PyAV 编码六格式，默认 mp3；非本机绑定强制 `--api-key`；`--reference-mode d|a|strict` 参考音频模式，自动模式把 `references/` 合格 WAV 挂载为 `base-<名称>` 别名）
- WebUI 中英双语界面（顶栏 `中 / EN` 切换，选择持久化到 `localStorage`）
- 精确版本锁 [requirements.lock.txt](requirements.lock.txt)

## 推荐顺序

> 当前状态：推理链路、WebUI、`/v1` 服务、并发调度、ONNX 校验、参考音频模式（`d|a|strict`）与依赖锁都已完成，**功能上够用，缺的是自动化回归测试和性能余量**。以下按「收益 / 成本」排序，编号对应下文条目。

### 第一梯队 · 先做（成本低、立刻受益）

1. **内嵌回归测试（P1-2）**：目前只有 [VERIFICATION.md](VERIFICATION.md) 的手工记录，后续改量化、调度或协议都靠人肉回归。先补纯标准库 `unittest` 安全网（覆盖校验 / 协议 / 调度 / 参考模式），约 200–300 行；`WebUIModelManager` 只需留一个可注入 synthesizer 的 factory。
2. **线程数 / providers 透传（P2-4）**：`OnnxSessions` 已支持 `intra_op_num_threads`，只差启动参数与实测；在纯 CPU 环境这是**成本最低的 RTF 优化点**。需要给出 `workers × threads` 的推荐组合，避免 CPU 核心超售。
3. **量化预研（P2-5 第一步）**：只做两件事——`bert.onnx`（915 MB、占总权重约 77%）的 FP16 与动态 int8，以及 `dec.onnx` 的 weight-normalization 折叠；固定文本 + 种子对比输出/RTF/体积。确认无显著退化后再谈变体加载与哈希表。`enc_p`/`flow`/`dec` 的 int8 与 `dp`/`reference_encoder` 的量化不进入第一梯队。
4. **排队超时与取消（P1-3）**：长队列下浏览器断开或客户端超时会白占推理槽位；补等待超时与服务端取消，并用 P1-2 的假合成器测试兜底计数与 liveness。

### 第二梯队 · 按使用场景再做

5. **WebUI 非本机强制鉴权（P1-1）**：只本机自用可维持启动红色警告；一旦需要局域网/公网访问，按 `ttsserver` 的方式补 `--api-key` 与前端密钥头。
6. **微调模型参考音频挂载（P4-13）**：延续 `--reference-mode auto`，建议按 `finetuned/<ID>/references/` 归属挂载（避免「模型 × 音频」乘法与跨模型乱配），或加 `--reference-models` 显式选择。
7. **微调一键导出（P4-9）**：与上条构成「微调 → 导出 → 挂载别名」闭环。
8. **打包分发 + CI（P3-6 / P3-7）**：内嵌 Python + 模型的 Windows 打包脚本、离线分发清单（不联网下载）；CI 跑 `compileall`、`unittest` 与锁文件一致性检查。

### 第三梯队 · 暂缓 / 等条件成熟

- **GPU 与量化后端扩展（P2-5 后续）**：当前内嵌 `onnxruntime` 为纯 CPU 包，等有 GPU 环境再评估 `providers` 与 FP16 实际加速。
- **任务持久化与浏览器内存治理（P3-8）**、**参考音频裁剪与格式扩展（P4-10）**、**批量/工程/词典/模型池（P4-11）**：体验向，按实际需求触发。
- **运行时配置与 `/v1/health`（P4-12）**：有外部编排/监控需求再做。

### 建议节奏

- **M1**：P1-2 回归测试 → P2-4 线程数透传与基准 → P2-5 bert/dec 量化预研 → P1-3 排队超时取消。
- **M2**：P1-1 WebUI 鉴权 → P4-13 微调参考音频挂载 → P4-9 微调导出脚本。
- **M3**：P3-6 / P3-7 打包分发与 CI → 其余按需求。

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
  - 并发调度（注入假 synthesizer 绕过 ORT：并发上限、自动排队、LRU 驱逐、默认 FIFO 与队首阻塞跳过、`--auto-schedule` 的积压阈值/等待加权/liveness 回退、异常唤醒）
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

- **现状**：6 个 ONNX 全部为 FP32 权重、opset 20、纯标准算子，合计约 1.2 GB（其中 `bert.onnx` 915 MB、`flow.onnx` 158 MB、`dec.onnx` 101 MB、`enc_p.onnx` 52 MB、`dp.onnx` 16 MB、`reference_encoder.onnx` 2.5 MB）。`ttscore/integrity.py` 只内置这 6 个 FP32 文件的 SHA-256，量化后哈希必然不符（当前仅红色警告并继续，不会拒绝启动）。

- **理论量化抗性（从最抗到最不抗）**：

  | 分片 | 结构特征 | 抗性 | 原因 |
  |---|---|---|---|
  | `bert.onnx` | 14 层 Transformer，84 个 MatMul；`tok_embeddings` 239.5 MB（26%）+ 其余约 675 MB 线性权重 | **高** | 判别式语义特征，输出经 token→音素池化后只作为 1024 维条件；无采样/自回归放大，权重冗余大。主要风险是 embedding 与 `IsNaN`/`Where` 掩码边界 |
  | `enc_p.onnx` | 12 层 Transformer + 卷积 MLP，75 MatMul / 25 Conv | **中** | 输出先验 `m_p`、`logs_p`，其中 `logs_p` 经 `exp` 乘噪声，量化偏差会被指数放大，但模型小、无长链累积 |
  | `flow.onnx` | 4 层 residual coupling flow + AdaLN-Zero，168 MatMul / 56 Conv | **中偏低** | 逐层 affine 变换的误差直接叠加到隐变量 `z` 并送入声码器，无纠错机制；int8 易带来底噪与音色漂移 |
  | `dec.onnx` | DAC/Oobleck 风格上采样声码器，33 Conv + 5 ConvTranspose，37 组 `ReduceL2`/`Div`/`Sigmoid` 在线权重归一化 | **低** | 直接输出 44.1 kHz 波形且含大核转置卷积（最大单层 42.5 MB `[1152,576,16]`），高频细节对权重量化敏感，int8 容易出金属声/伪影；权重归一化叠加量化会进一步失真 |
  | `dp.onnx` | 确定性时长头 + 2 层随机分支 flow，含 `Exp`/`Ceil`，15.8 MB | **低（但无需量化）** | `exp` + `ceil` 把小误差放大为帧数跳变，直接改变音素时长与对齐节奏；体积仅 16 MB，量化收益可忽略 |
  | `reference_encoder.onnx` | 2 Conv + 7 MatMul，输出 512 维声纹 `g`，2.5 MB | **最低（禁止量化）** | `g` 作为全局条件注入全部下游 AdaLN/卷积，微小偏差会被整条链路放大；体积仅 2.5 MB，毫无收益 |

- **推荐落地路径（分层混合精度）**：
  1. **先做无损前置折叠**：`dec.onnx` 当前保留了 PyTorch weight normalization 的 `parametrizations.weight.original0/original1` + `ReduceL2`/`Div`。在父项目导出前用 `torch.nn.utils.parametrize.remove_parametrizations` 折叠为单一 Conv 权重，能同时改善 FP16/int8 的数值稳定性与 ORT 算子匹配。
  2. **`bert.onnx` 优先量化（收益最大、风险最低）**：
     - FP16 全图转换：915 MB → 约 458 MB，音质几乎无损；
     - 或 `onnxruntime.quantization.quantize_dynamic` 量化 MatMul 权重为 int8（约 675 MB → 170 MB），embedding 单独转 FP16（239.5 MB → 120 MB），合计约 290 MB，减重约 68%；注意 `quantize_dynamic` 不会处理 `Gather` 的 embedding 权重，需单独转换；
     - 更激进可只对 `bert` 做带校准集的静态 QDQ int8（权重+激活全 int8），CPU 上 MatMul 才有实际加速。
  3. **`enc_p` / `flow` / `dec` 只考虑 FP16，不做 int8**：体积减半，音质风险可控；纯 CPU（尤其无 AVX-512 FP16）上 FP16 可能只省内存而不加速，甚至因插入 `Cast` 变慢，收益需实测。若一定要 int8，须逐分片做 A/B 听测后再决定是否纳入。
  4. **`dp` / `reference_encoder` 保持 FP32**：合计 18 MB，不参与量化。
  5. **哈希与加载配套**：扩展 `ttscore/integrity.py` 与 `ttscore/sessions.py`，支持按量化变体命名/清单登记独立 SHA-256（例如 `bert.fp16.onnx` 或 `quantized/<variant>.json`），避免量化模型每次启动爆红；配合 P2-4 的 `providers` 参数，在 GPU 上启用 FP16 加速。

- **验收**：给出各分片的体积、加载耗时、RTF、内存/显存对比，以及固定文本 + 固定随机种子的 FP32 对照组 A/B 听测（重点检查长句、多音字、参考音频克隆与静音段底噪），音质无显著退化后方可设为可选加载项，默认仍用 FP32。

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
13. **微调模型的参考音频别名挂载**：当前 `--reference-mode auto` 只把合格 WAV 挂载为 `base-<名称>`（仅基础模型）；后续增加显式参数选择要挂载的微调模型（如 `--reference-models`），或约定 `finetuned/<ID>/references/` 按目录归属挂载，避免「模型数 × 音频数」别名乘法与跨模型乱配。

## 明确不做（设计取舍）

- **流式合成**：已按要求删除 CLI `--stream`、WebUI `/api/stream` 与界面切换按钮；`/v1` 的 `stream_format` 仅保留 `"audio"` 占位，统一全量输出。
- **自动下载模型**：不会在合成流程中自动联网下载任何 ONNX 或语言识别模型；缺失/哈希不符一律拒绝启动、警告回退并给出显式命令。
- **PyTorch / transformers 运行时依赖**：保持纯 ONNX Runtime 推理；torch 仅留在父项目导出环境。

## 相关文档

- [README.md](README.md)（中文） · [en-README.md](en-README.md)（English）
- [VERIFICATION.md](VERIFICATION.md) · [LICENSE.md](LICENSE.md)
