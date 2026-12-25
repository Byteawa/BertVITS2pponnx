"""Export ReferenceEncoder to ONNX for voice cloning from reference audio.

The exported graph takes log-magnitude linear spectrogram features [B, T, 1025]
and a validity mask [B, T], and returns the [B, 512, 1] speaker conditioning
embedding expected by enc_p / dp / flow / dec.

Run with the OLD project's Python from the old repo root:
  runtime/python/python.exe bertVITS2pponnx/exporter/export_reference.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import onnx
import onnxruntime as ort

OLD_ROOT = Path("E:/AIengine/BertVITS2pp")
sys.path.insert(0, str(OLD_ROOT))

from models.model import VITSModel  # noqa: E402
from wrappers._internal.checkpoint import prepare_inference_model  # noqa: E402
from wrappers._internal.config import model_config_from_dict  # noqa: E402


def _rms_norm_forward(self, x):
    """Canonical decomposition so the legacy ONNX exporter can emit standard ops."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ReferenceEncoderExport(nn.Module):
    """Manual MultiheadAttention path so legacy torch.onnx.export stays supported."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, spec, mask):
        enc = self.encoder
        padding = ~mask.to(torch.bool)
        x = spec.masked_fill(padding[..., None], 0)
        x = enc.spectral(x)
        x = x.transpose(1, 2).masked_fill(padding[:, None], 0)
        for layer in enc.temporal:
            x = layer(x).masked_fill(padding[:, None], 0)
        x = enc.temporal_norm(x.transpose(1, 2))

        attn = enc.slf_attn
        batch, frames, channels = x.shape
        heads = attn.num_heads
        head_dim = channels // heads
        qkv = torch.nn.functional.linear(x, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(batch, frames, heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(batch, frames, heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(batch, frames, heads, head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        scores = scores.masked_fill(padding[:, None, None, :], -1.0e9)
        weights = torch.softmax(scores, dim=-1)
        x = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, frames, channels)
        x = attn.out_proj(x)

        x = enc.fc(enc.norm(x)).masked_fill(padding[..., None], 0)
        pooled = x.sum(1) / mask.sum(-1, keepdim=True).clamp_min(1)
        return pooled.unsqueeze(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(OLD_ROOT / "pretrained/BertVITS2pp/checkpoint.pt"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "models/reference_encoder.onnx"))
    args = parser.parse_args()

    torch.nn.RMSNorm.forward = _rms_norm_forward
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = model_config_from_dict(state["model_config"])
    model = VITSModel(cfg)
    prepare_inference_model(model, state["generator"])
    model.eval()

    wrapper = ReferenceEncoderExport(model.speaker_encoder.reference_encoder).eval()
    frames = 80
    spec = torch.randn(1, frames, cfg.speaker_encoder.input_channels)
    mask = torch.ones(1, frames, dtype=torch.float32)

    for folding in (True, False):
        try:
            with torch.no_grad():
                torch.onnx.export(
                    wrapper, (spec, mask), str(out_path),
                    dynamo=False, opset_version=20,
                    input_names=["spec", "mask"],
                    output_names=["g"],
                    dynamic_axes={"spec": {0: "B", 1: "T"}, "mask": {0: "B", 1: "T"}, "g": {0: "B"}},
                    do_constant_folding=folding,
                )
            proto = onnx.load(str(out_path))
            onnx.checker.check_model(proto)
            ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            print(f"reference_encoder.onnx: {len(proto.graph.node)} nodes, {out_path.stat().st_size / 1e6:.2f} MB (folding={folding})")
            break
        except Exception as exc:
            print(f"  retry folding={folding}: {type(exc).__name__}: {str(exc)[:200]}")
    else:
        raise RuntimeError("Failed to export reference encoder")

    model.eval()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)
    for length in (64, 130):
        spec = torch.randn(1, length, cfg.speaker_encoder.input_channels)
        mask = torch.ones(1, length, dtype=torch.float32)
        with torch.no_grad():
            ref = wrapper(spec, mask).numpy()
        got = sess.run(None, {"spec": spec.numpy(), "mask": mask.numpy()})[0]
        err = float(np.abs(ref - got).max())
        assert ref.shape == got.shape and err < 1e-4, f"reference encoder parity failed at T={length}: err={err}"
        print(f"  [OK] T={length}: shape={got.shape}, max_abs_err={err:.3e}")

    meta = {
        "input_channels": int(cfg.speaker_encoder.input_channels),
        "output_channels": int(cfg.speaker_encoder.output_channels),
    }
    (out_path.parent / "reference_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
