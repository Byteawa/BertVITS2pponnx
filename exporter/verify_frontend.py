"""Compare the pure-numpy frontend with the original torch TextFrontend.

Run with the OLD project's Python (has torch/transformers/onnxruntime):
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_frontend.py
See README.md / README.zh-CN.md in this folder for the full workflow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import (  # noqa: E402
    DEFAULT_BERT_DIR,
    ONNX_ROOT,
    add_old_root_argument,
    pre_parse_old_root,
    require_dir,
    require_file,
    resolve_old_root,
)

OLD_ROOT = resolve_old_root(pre_parse_old_root())
if str(ONNX_ROOT) not in sys.path:
    sys.path.insert(0, str(ONNX_ROOT))

from wrappers.frontend import TextFrontend as OldTextFrontend  # noqa: E402
from ttscore.frontend.text import TextFrontend as NewTextFrontend  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_old_root_argument(parser)
    parser.add_argument("--bert-dir", default=str(OLD_ROOT / DEFAULT_BERT_DIR), help="Old ModernBERT-CJE-large directory")
    parser.add_argument("--model-dir", default=str(ONNX_ROOT / "models"), help="Exported ONNX models directory")
    args = parser.parse_args()

    bert_dir = require_dir(
        args.bert_dir, "ModernBERT model",
        "Download it with: hf download KdaiP/ModernBERT-CJE-large --local-dir pretrained/ModernBERT-CJE-large",
    )
    model_dir = Path(args.model_dir)
    for name in ("bert.onnx", "bert_tokenizer.json", "bert_config.json"):
        require_file(model_dir / name, "Frontend model file", "Run export_bert.py first or pass --model-dir.")

    old = OldTextFrontend(str(bert_dir), "cpu")
    new = NewTextFrontend(model_dir)
    texts = [
        "你好，欢迎使用语音合成。",
        "今天天气不错，我们去公园散步吧！",
        "Hello, this is a mixed language test with 2026 numbers.",
    ]
    languages = ["chinese", "chinese", "auto"]
    old_rows = old.encode_batch(texts, languages)
    new_rows = new.encode_batch(texts, languages)
    assert len(old_rows) == len(new_rows)
    for i, (a, b) in enumerate(zip(old_rows, new_rows, strict=True)):
        assert a["phone_ids"] == b["phone_ids"], f"phone_ids mismatch on row {i}"
        assert a["bert_word2ph"] == b["bert_word2ph"], f"bert_word2ph mismatch on row {i}"
        ref = a["bert_features"].detach().numpy()
        got = b["bert_features"]
        assert ref.shape == got.shape, f"bert_features shape mismatch on row {i}: {ref.shape} vs {got.shape}"
        err = float(np.abs(ref - got).max())
        assert err < 5e-3, f"bert_features parity failed on row {i}: {err}"
        print(f"[OK] row {i}: phones={len(a['phone_ids'])}, bert={got.shape}, max_abs_err={err:.3e}")


if __name__ == "__main__":
    main()
