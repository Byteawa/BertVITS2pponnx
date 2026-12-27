# finetuned/

存放**微调后的 BertVITS2pp 模型**及其配套文件。目录本体不提交到 git（`.gitignore` 忽略 `/finetuned/*`，仅保留本说明），每个模型一个子文件夹：

```text
finetuned/
  README.md
  <模型ID>/                 # 例如 my_voice/
    finetune.json           # 可选元数据，见下
    model_config.json       # 微调 checkpoint 导出
    audio_config.json
    speakers.json
    speaker_embeddings.npy
    enc_p.onnx
    dp.onnx
    flow.onnx
    dec.onnx
    reference_encoder.onnx  # 可选；缺失时回退到基础 models/
    bert.onnx               # 可选；缺失时回退到基础 models/
    bert_config.json        # 可选；缺失时回退到基础 models/
    bert_tokenizer.json     # 可选；缺失时回退到基础 models/
```

## 必需与可共享文件

- **必需**：`model_config.json`、`audio_config.json`、`speakers.json`、`speaker_embeddings.npy`、`enc_p.onnx`、`dp.onnx`、`flow.onnx`、`dec.onnx`。
- **可回退到基础 `models/`**：`bert.onnx`、`bert_config.json`、`bert_tokenizer.json`、`reference_encoder.onnx`。
  - 微调通常不更新 BERT，所以一般无需在微调目录复制约 873MB 的 `bert.onnx`，直接共享基础模型即可。
  - 若微调 checkpoint 的 `speaker_encoder` 有更新，建议一并导出自己的 `reference_encoder.onnx`；否则会回退到基础模型，克隆声线可能不匹配。
- 目录名（模型 ID）建议使用 ASCII 字母、数字、下划线、连字符；中文显示名写在 `finetune.json`。
- 以 `.` 或 `_` 开头的子文件夹会被扫描忽略。

## finetune.json（可选）

```json
{
  "display_name": "我的声线",
  "description": "基于 dataset-x 微调，约 2000 步",
  "base_model": "BertVITS2pp",
  "source_checkpoint": "pretrained/BertVITS2pp/checkpoint.pt",
  "created_at": "2026-12-26"
}
```

- `display_name` / `name`：CLI 与 WebUI 显示的名称（未提供时用文件夹名）。
- `description`：WebUI 模型提示与 CLI 列表中的说明。
- 其余字段原样保留在 `/api/models` 的 `metadata` 中。

## 识别与使用

- **CLI**
  ```bash
  python-3.13.10-embed-amd64/python.exe ttscli/main.py --list-models
  python-3.13.10-embed-amd64/python.exe ttscli/main.py "你好" --model my_voice -o workspace/out.wav
  ```
  `--model base` 或省略为默认基础模型；`--model-dir` 可直接指定任意导出目录。
- **WebUI**：页面「模型」下拉框自动列出基础模型和所有校验通过的微调模型；切换后下次合成生效，服务端按 `--resident-models` 常驻模型（默认 2，超出时按 LRU 驱逐空闲模型），同一模型请求可同时推理（受 `--workers` 限制，总并发受 `--concurrency` 限制）。`GET /api/models` 可查看完整列表、无效目录原因与元数据。

## 校验

每个子目录会被检查：必需文件是否存在、JSON/`.npy` 能否解析、说话人表 ID 是否在范围内、BERT 与 `reference_encoder.onnx` 资产是否能在自身或基础 `models/` 中解析、BERT `hidden_size` 与 `model_config.json` 的 `bert_channels` 是否一致。无效目录会在 `--list-models` / `/api/models` 中标记为 invalid 并给出原因，CLI 与 WebUI 不会选用。

基础 `models/` 的 6 个 ONNX 由 `ttscore/integrity.py` 做 SHA-256 校验：缺失拒绝启动；不一致仅红色警告并继续使用（无下载方案、无强制参数）。微调目录本地的分片不按基础哈希判定，仅回退到基础 `models/` 的共享文件按基础哈希校验。
