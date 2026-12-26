"""Verify ttscore pipeline against the original PyTorch model with identical noise.

Run with the OLD project's Python (has torch/onnxruntime):
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_core.py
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

from models.model import VITSModel  # noqa: E402
from wrappers._internal.checkpoint import prepare_inference_model  # noqa: E402
from wrappers._internal.config import model_config_from_dict  # noqa: E402
from ttscore import BertVITS2ppCore, SynthOptions  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_old_root_argument(parser)
    parser.add_argument("--checkpoint", default=str(OLD_ROOT / DEFAULT_CHECKPOINT))
    parser.add_argument("--model-dir", default=str(ONNX_ROOT / "models"))
    args = parser.parse_args()

    checkpoint = require_file(
        args.checkpoint, "Checkpoint",
        "Download pretrained/BertVITS2pp/checkpoint.pt or pass --checkpoint <path>.",
    )
    model_dir = Path(args.model_dir)
    for shard in ("enc_p", "dp", "flow", "dec"):
        require_file(model_dir / f"{shard}.onnx", "ONNX shard", "Run export_all.py first or pass --model-dir.")
    require_file(model_dir / "speaker_embeddings.npy", "Speaker embeddings", "Run export_all.py first.")

    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    cfg = model_config_from_dict(state["model_config"])
    model = VITSModel(cfg)
    prepare_inference_model(model, state["generator"])
    model.eval()

    core = BertVITS2ppCore(model_dir)
    options = SynthOptions()
    n = 23
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (1, n))
    phone_lengths = torch.tensor([n], dtype=torch.long)
    bert = torch.randn(1, n, cfg.text_encoder.bert_channels)
    g = torch.from_numpy(core.speakers.embedding(0))

    # Both sides draw from an identical numpy Generator in the same order:
    # first (1, 2, N) for SDP duration sampling, then (1, 192, T) for z_p.
    orig_randn_like = torch.randn_like
    rng_torch = np.random.default_rng(options.seed)
    calls = []

    def same_noise(inp, *args, **kwargs):
        calls.append(tuple(inp.shape))
        return torch.from_numpy(rng_torch.standard_normal(tuple(inp.shape), dtype=np.float32))

    with torch.no_grad():
        torch.randn_like = same_noise
        try:
            ref_audio, *_ = model.infer(
                phone, phone_lengths, bert, speaker_embedding=g,
                noise_scale=options.noise_scale, length_scale=options.length_scale,
                noise_scale_w=options.noise_scale_w, sdp_ratio=options.sdp_ratio,
            )
        finally:
            torch.randn_like = orig_randn_like

    got_audio = core.synthesize_from_features(
        phone.numpy()[0], bert.numpy()[0], speaker=0, options=options
    )
    ref = ref_audio.numpy()[0, 0]
    err = float(np.abs(ref - got_audio).max())
    assert ref.shape == got_audio.shape, f"shape mismatch: {ref.shape} vs {got_audio.shape}"
    # CPU threading can shift the last float32 bits between runs; 5e-4 keeps
    # the check meaningful while avoiding flaky failures (measured 3e-5..2e-4).
    assert err < 5e-4, f"parity failed: max_abs_err={err}"
    print(f"[OK] PyTorch vs ttscore: shape={ref.shape}, max_abs_err={err:.3e}, noise calls={calls}")

    again = core.synthesize_from_features(phone.numpy()[0], bert.numpy()[0], speaker=0)
    assert np.array_equal(got_audio, again), "fixed seed did not reproduce identical waveform"
    print("[OK] fixed seed reproducibility: bitwise identical")

    other = core.synthesize_from_features(
        phone.numpy()[0], bert.numpy()[0], speaker=0, options=SynthOptions(seed=options.seed + 1)
    )
    assert got_audio.shape != other.shape or not np.array_equal(got_audio, other), "different seed had no effect"
    print(f"[OK] seed sensitivity: len={got_audio.size} vs {other.size}")


if __name__ == "__main__":
    main()
