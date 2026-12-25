"""Verify ttscore pipeline against the original PyTorch model with identical noise.

Run with the OLD project's Python from the old repo root:
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_core.py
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

from models.model import VITSModel
from wrappers._internal.checkpoint import prepare_inference_model
from wrappers._internal.config import model_config_from_dict
from ttscore import BertVITS2ppCore, SynthOptions


def main():
    state = torch.load(OLD_ROOT / "pretrained/BertVITS2pp/checkpoint.pt", map_location="cpu", weights_only=True, mmap=True)
    cfg = model_config_from_dict(state["model_config"])
    model = VITSModel(cfg)
    prepare_inference_model(model, state["generator"])
    model.eval()

    core = BertVITS2ppCore(NEW_ROOT / "models")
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
    assert err < 1e-4, f"parity failed: max_abs_err={err}"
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
