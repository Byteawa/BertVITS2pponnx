"""Compare the pure-numpy frontend with the original torch TextFrontend.

Run with the OLD project's Python from the old repo root:
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_frontend.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

OLD_ROOT = Path("E:/AIengine/BertVITS2pp")
NEW_ROOT = OLD_ROOT / "bertVITS2pponnx"
sys.path.insert(0, str(OLD_ROOT))
sys.path.insert(0, str(NEW_ROOT))

from wrappers.frontend import TextFrontend as OldTextFrontend
from ttscore.frontend.text import TextFrontend as NewTextFrontend


def main():
    old = OldTextFrontend(str(OLD_ROOT / "pretrained/ModernBERT-CJE-large"), "cpu")
    new = NewTextFrontend(NEW_ROOT / "models")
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
