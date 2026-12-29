# models/

基础模型的导出产物目录：**13 个文件、约 1.2 GB**，其中 6 个 `.onnx` 占约 1.19 GB，其余是几 KB～1.3 MB 的配置与索引文件。本说明文件纳入 git，模型权重/配置（`.onnx`、`.npy`）由 `.gitignore` 忽略，克隆后需自行导出或拷贝。

> 相关文档：[主 README](../README.md) · [English](../en-README.md) · [微调模型目录](../finetuned/README.md) · [验证记录](../VERIFICATION.md) · [未来计划](../ROADMAP.md)

## 为什么保持平铺

文件名本身已按前缀自然成组（`bert.*`、`reference.*`、`speaker*`），且整套代码把「一个模型目录 = 同一层的裸文件名」当作契约：

- `ttscore/config.py` 的 `find_model_asset()` 只查 `模型目录/文件名` 与 `基础目录/文件名`；
- `ttscore/sessions.py` 的 `shard_path()` / `load()` 直接拼 `f"{name}.onnx"`；
- `ttscore/registry.py` 的 `REQUIRED_FILES` / `SHARED_BERT_FILES` 全是裸文件名；
- `ttscore/integrity.py` 按裸文件名查内置 SHA-256，并用 `path.parent == shared` 判定文件是否来自基础目录回退——拆成子目录会让该判定失效、静默跳过基础哈希校验。

微调模型目录 `finetuned/<ID>/` 沿用同一平铺约定，才能做到「自带文件优先、缺失时回退基础 `models/`」。因此**不要移动或重命名这些文件**。

## 文件清单

### 一、文本理解（BERT 分支）

| 文件 | 大小 | 用途 |
|---|---|---|
| `bert_tokenizer.json` | 1.3 MB | `ModernBERT-CJE-large` 的 fast tokenizer，由 `tokenizers` 直接加载，输出 `input_ids`、`offsets`、`special_tokens_mask`（后两项用于 token→音素对齐） |
| `bert.onnx` | 873 MB | 文本语义编码器；输入 `input_ids:int64, attention_mask:int64` → 输出 `hidden:float`。导出时已固化 `hidden_states[-3]`，运行时按 token→音素计数池化成 `(N, 1024)` 的 `bert_features` |
| `bert_config.json` | 120 B | `{"hidden_size": 1024, "max_position_embeddings": 8192, "num_hidden_layers": 16, "hidden_state_index": -3}`；运行时读 `hidden_size` 与 `max_position_embeddings`（用于超长拒绝），`hidden_state_index` 仅为导出元数据 |

### 二、声学生成（4 个生成器分片）

按顺序执行 `enc_p → dp →（numpy 对齐矩阵）→ flow → dec`，逐段推理后拼接整段波形。

| 文件 | 大小 | ONNX 输入 → 输出 | 作用 |
|---|---|---|---|
| `enc_p.onnx` | 50 MB | `phone:int64, phone_lengths:int64, bert:float, g:float` → `x, m_p, logs_p, x_mask` | 文本编码器：音素 embedding 与 BERT 特征融合，经 12 层 Transformer + 说话人条件 `g` 输出 192 维先验分布（均值 / 对数方差） |
| `dp.onnx` | 16 MB | `x, x_mask, g, noise, sdp_ratio, noise_scale, length_scale` → `durations:float` | 混合时长预测器：确定性分支与随机分支（2 层 flow）按 `sdp_ratio` 融合，输出每个音素的帧数（再乘 `length_scale` 向上取整） |
| `flow.onnx` | 151 MB | `z_p, spec_mask, g` → `z` | 4 层 residual coupling 流的逆变换，在说话人 AdaLN-Zero 条件下把先验 `z_p` 还原为隐变量 `z` |
| `dec.onnx` | 97 MB | `z, g` → `audio` | DAC / Oobleck 风格声码器，把隐变量 `z` 上采样解码为 44.1 kHz 单声道波形 |

### 三、说话人与参考音频克隆

| 文件 | 大小 | 用途 |
|---|---|---|
| `speaker_embeddings.npy` | 2.2 KB | 说话人查表嵌入，形状 `(1, 512)`、`float32`，即基础模型只有 1 个说话人（`speaker=0`）的 512 维向量 `g` |
| `speakers.json` | 2 B | 说话人 ID → 名称映射，当前为 `{}` |
| `reference_encoder.onnx` | 2.4 MB | 参考音频分支；输入 `spec:float（1025 维对数幅度谱）, mask:float` → 输出 `g`（512 维声纹向量），可替代 `speaker_embeddings`，支持多段参考音频按权重混合 |
| `reference_config.json` | 57 B | `{"input_channels": 1025, "output_channels": 512}`；**仅由 `exporter/export_reference.py` 导出时写入作元信息，运行时不读取** |

### 四、全局配置

| 文件 | 大小 | 用途 |
|---|---|---|
| `model_config.json` | 1.7 KB | 各模块结构参数：`text_encoder.bert_channels=1024`、`speaker_channels=512`、`out_channels=192`、`flow.n_flows=4`、`generator.strides=[2,2,4,4,8]` 等，也是模型注册校验的依据。其中的 `posterior_encoder`（`enc_q`）与 `aligner` 段来自父项目训练/对齐配置，**未导出 ONNX、推理不使用** |
| `audio_config.json` | 232 B | `sample_rate=44100`、`n_fft=2048`、`win_length=2048`、`hop_length=512`、`pad=768`、`pad_mode=reflect`；`sample_rate` 决定输出波形采样率，其余决定参考音频 STFT（1025 维频谱）的参数 |

## 一次合成里这些文件如何串起来

```text
文本 ── bert_tokenizer.json ──> input_ids / offsets / special_tokens_mask
       bert_config.json ──────> hidden_size / max_position_embeddings
       bert.onnx ─────────────> hidden (1024) ──按 token→音素池化──> bert_features

说话人 ── speaker_embeddings.npy + speakers.json ──> g (512)
或克隆 ── audio_config.json(STFT) ──> reference_encoder.onnx ──> g (512，多段按权重混合)

phone_ids + bert_features + g
  ├─ enc_p.onnx ──> x, m_p, logs_p, x_mask
  ├─ dp.onnx ─────> durations ──> numpy 对齐矩阵 attn, frame_mask
  ├─ flow.onnx ───> z_p → z
  └─ dec.onnx ────> z → audio (float32, 44100 Hz)
段间插入停顿 → 拼接为完整波形
```

`ttscore` 只负责单段推理能力；分句、停顿拼接与输出策略分别在 `ttscli/` 与 `ttswebui/` 实现。

## 必需性、共享与校验

- **基础目录必需**：上表 13 个文件中，只有 `reference_config.json` 不被运行时读取；其余 12 个都是基础 `models/` 正常运行所需。6 个 ONNX 在 core 启动时全部检查存在性，**缺失即拒绝启动**。
- **微调模型共享规则**：`finetuned/<ID>/` 必须自带 4 个生成器分片（`enc_p` / `dp` / `flow` / `dec`）、`model_config.json`、`audio_config.json`、`speakers.json`、`speaker_embeddings.npy`；`bert.onnx`、`bert_config.json`、`bert_tokenizer.json`、`reference_encoder.onnx` 可共用基础 `models/`，自带时优先。
- **ONNX SHA-256**：6 个 ONNX 的期望哈希内置在 [`ttscore/integrity.py`](../ttscore/integrity.py)（基础文件全部比对；哈希不符仅红色警告并继续使用，无下载方案、无强制参数；微调目录的本地分片不按基础哈希判定，回退到基础目录的共享文件仍比对）。

| 文件 | 期望 SHA-256 |
|---|---|
| `enc_p.onnx` | `b9d5352a64236c2d8ae938fc4f078a793ba685655336aa3cd22e031b0c682994` |
| `dp.onnx` | `1320d5f67440aea7b7cc5886e0729399be68ca1fc790e3721be732110a464a22` |
| `flow.onnx` | `1e2e8e6938d9e498da8a6d37a95f6383e9e9ac6e8cfeec59156148acd788ee93` |
| `dec.onnx` | `e91a8366b5bc9c1c8d6b55ffa0ca9206d5ae0c24d912e645683bfc14af5db6f0` |
| `bert.onnx` | `58e5d9931c4fa00d228fe007d3e3c7af97b63b99d716d2fcf9921e54cc1d46a8` |
| `reference_encoder.onnx` | `25f33db322caa39edca3f3bede5ef59e1d7561e08fe382e8281a2fdb649dbe5e` |

## 重新导出

`.gitignore` 忽略 `/models/*.onnx` 与 `/models/*.npy`，克隆后需在父项目（带 torch 的 `runtime/python`）下重新导出：

```bash
# 在父项目 BertVITS2pp 根目录执行
runtime/python/python.exe bertVITS2pponnx/exporter/export_all.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_bert.py
runtime/python/python.exe bertVITS2pponnx/exporter/export_reference.py
```

父项目仅训练使用的 `PosteriorEncoder`（`enc_q`）与 `aligner`（MAS）不导出；推理只需要上表文件。
