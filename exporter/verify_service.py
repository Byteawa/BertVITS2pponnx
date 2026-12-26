"""End-to-end service parity: new service vs old BertVITS2ppInference.

Both sides receive identical frontend rows and an identical numpy noise stream,
isolating the synthesis orchestration (splitting, repeat_interleave, pauses).

Run with the OLD project's Python (has torch/onnxruntime):
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_service.py
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_service.py --write-wavs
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
    DEFAULT_CHECKPOINT,
    ONNX_ROOT,
    add_old_root_argument,
    pre_parse_old_root,
    require_file,
    resolve_old_root,
)

OLD_ROOT = resolve_old_root(pre_parse_old_root())
if str(ONNX_ROOT) not in sys.path:
    sys.path.insert(0, str(ONNX_ROOT))

from wrappers.inference import BertVITS2ppInference  # noqa: E402
from ttscli.engine import CLISynthesizer  # noqa: E402
from ttscore import SynthOptions  # noqa: E402
from ttscore.audio import write_wav  # noqa: E402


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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_old_root_argument(parser)
    parser.add_argument("--checkpoint", default=str(OLD_ROOT / DEFAULT_CHECKPOINT))
    parser.add_argument("--model-dir", default=str(ONNX_ROOT / "models"))
    parser.add_argument("--write-wavs", action="store_true", help="Also write reference_old.wav/reference_new.wav under workspace/")
    args = parser.parse_args()

    checkpoint = require_file(
        args.checkpoint, "Checkpoint",
        "Download pretrained/BertVITS2pp/checkpoint.pt or pass --checkpoint <path>.",
    )
    model_dir = Path(args.model_dir)
    for shard in ("enc_p", "dp", "flow", "dec"):
        require_file(model_dir / f"{shard}.onnx", "ONNX shard", "Run export_all.py first or pass --model-dir.")

    text = "你好，欢迎使用语音合成。今天天气不错！"
    options = SynthOptions()
    old = BertVITS2ppInference(str(checkpoint), device="cpu")
    new = CLISynthesizer(model_dir)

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

    if args.write_wavs:
        out = ONNX_ROOT / "workspace"
        out.mkdir(parents=True, exist_ok=True)
        write_wav(out / "reference_old.wav", ref, rate)
        write_wav(out / "reference_new.wav", got, rate)
        print("[OK] wrote workspace/reference_old.wav and reference_new.wav for A/B listening")


if __name__ == "__main__":
    main()
