"""Verify NumPy reference preprocessing + ONNX ReferenceEncoder against PyTorch.

Run with the OLD project's Python (has torch/onnxruntime):
  runtime/python/python.exe bertVITS2pponnx/exporter/verify_reference.py \
      --reference bertVITS2pponnx/workspace/reference_new.wav
See README.md / README.zh-CN.md in this folder for the full workflow.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort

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
from models.modules.audio_utils import SpecExtractor  # noqa: E402
from wrappers._internal.checkpoint import prepare_inference_model  # noqa: E402
from wrappers._internal.config import audio_config_from_dict, model_config_from_dict  # noqa: E402

from ttscore.audio import read_wav, resample  # noqa: E402
from ttscore.reference import log_linear_spectrogram  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_old_root_argument(parser)
    parser.add_argument("--checkpoint", default=str(OLD_ROOT / DEFAULT_CHECKPOINT))
    parser.add_argument("--model-dir", default=str(ONNX_ROOT / "models"))
    parser.add_argument("--reference", required=True, help="PCM WAV file used as the reference audio")
    args = parser.parse_args()

    reference = require_file(args.reference, "Reference WAV")
    checkpoint = require_file(
        args.checkpoint, "Checkpoint",
        "Download pretrained/BertVITS2pp/checkpoint.pt or pass --checkpoint <path>.",
    )
    encoder_path = require_file(
        Path(args.model_dir) / "reference_encoder.onnx", "ONNX shard",
        "Run export_reference.py first or pass --model-dir.",
    )
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    cfg = model_config_from_dict(state["model_config"])
    audio = audio_config_from_dict(state["audio_config"])
    model = VITSModel(cfg)
    prepare_inference_model(model, state["generator"])
    model.eval()
    spec_extractor = SpecExtractor(audio).eval()

    wave_raw, rate_raw = read_wav(reference)
    wave_mono = resample(wave_raw, rate_raw, audio.sample_rate)

    wave_t = torch.from_numpy(wave_mono).unsqueeze(0)
    with torch.no_grad():
        spec_t = spec_extractor(wave_t)
        g_t = model.speaker_encoder.inference(reference=spec_t).numpy()

    wave_np = wave_mono
    rate_np = rate_raw
    spec_np = log_linear_spectrogram(wave_np, state["audio_config"])
    sess = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
    g_np = sess.run(None, {"spec": spec_np, "mask": np.ones((1, spec_np.shape[1]), dtype=np.float32)})[0]

    spec_err = float(np.abs(spec_np - spec_t.transpose(1, 2).numpy()).max())
    g_err = float(np.abs(g_np - g_t).max())
    g_cos = float(np.dot(g_np.ravel(), g_t.ravel()) / (np.linalg.norm(g_np) * np.linalg.norm(g_t)))
    print(f"reference={reference} sample_rate={rate_np} frames={spec_np.shape[1]}")
    print(f"  spectrogram shape: numpy={spec_np.shape} torch={tuple(spec_t.transpose(1, 2).shape)} max_abs_err={spec_err:.3e}")
    print(f"  speaker embedding shape: numpy={g_np.shape} torch={g_t.shape} max_abs_err={g_err:.3e} cosine={g_cos:.8f}")
    assert spec_np.shape[1] == spec_t.shape[2], "frame count mismatch"
    assert spec_err < 5e-3 and g_err < 1e-4, "reference encoder parity check failed"
    print("  [OK] reference encoder parity passed")


if __name__ == "__main__":
    main()
