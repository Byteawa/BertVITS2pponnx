"""End-to-end service parity: new service vs old BertVITS2ppInference.

Both sides receive identical frontend rows and an identical numpy noise stream,
isolating the synthesis orchestration (splitting, repeat_interleave, pauses).

Run with the OLD project's Python from the old repo root:
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_service.py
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

from wrappers.inference import BertVITS2ppInference
from ttscli.engine import CLISynthesizer
from ttscore import SynthOptions
from ttscore.audio import write_wav


class _SharedFrontend:
    def __init__(self, rows, *, as_torch: bool):
        self.rows = rows
        self.as_torch = as_torch

    def encode_batch(self, texts, languages, *, exclude_languages=()):
        cast = torch.from_numpy if self.as_torch else (lambda x: x)
        return [
            {
                "phone_ids": cast(np.asarray(row["phone_ids"], dtype=np.int64)),
                "bert_word2ph": cast(np.asarray(row["bert_word2ph"], dtype=np.int64)),
                "bert_features": cast(np.asarray(row["bert_features"], dtype=np.float32)),
            }
            for row in self.rows
        ]


def main():
    text = "你好，欢迎使用语音合成。今天天气不错！"
    options = SynthOptions()
    old = BertVITS2ppInference(str(OLD_ROOT / "pretrained/BertVITS2pp/checkpoint.pt"), device="cpu")
    new = CLISynthesizer(NEW_ROOT / "models")

    rows = old.frontend.encode_batch([text], ["chinese"])
    old.frontend = _SharedFrontend(rows, as_torch=True)
    new._frontend = _SharedFrontend(rows, as_torch=False)

    rng = np.random.default_rng(options.seed)
    orig_randn_like = torch.randn_like

    def same_noise(inp, *args, **kwargs):
        return torch.from_numpy(rng.standard_normal(tuple(inp.shape), dtype=np.float32))

    with torch.no_grad():
        torch.randn_like = same_noise
        try:
            ref, rate = old.synthesize(
                text, speaker_id=0, language="chinese",
                noise_scale=options.noise_scale, length_scale=options.length_scale,
                noise_scale_w=options.noise_scale_w, sdp_ratio=options.sdp_ratio,
            )
        finally:
            torch.randn_like = orig_randn_like
    got = new.synthesize(text, speaker=0, language="chinese", options=options)
    ref = ref[0].numpy()
    err = float(np.abs(ref - got).max())
    assert ref.shape == got.shape, f"shape mismatch: {ref.shape} vs {got.shape}"
    assert err < 5e-4, f"service parity failed: max_abs_err={err}"
    print(f"[OK] service end-to-end: rate={rate}, shape={got.shape}, max_abs_err={err:.3e}")

    again = new.synthesize(text, speaker=0, language="chinese", options=options)
    assert np.array_equal(got, again), "fixed seed did not reproduce identical waveform"
    print("[OK] service reproducibility: bitwise identical")

    if "--write-wavs" in sys.argv:
        out = NEW_ROOT / "workspace"
        write_wav(out / "reference_old.wav", ref, rate)
        write_wav(out / "reference_new.wav", got, rate)
        print("[OK] wrote workspace/reference_old.wav and reference_new.wav for A/B listening")


if __name__ == "__main__":
    main()
