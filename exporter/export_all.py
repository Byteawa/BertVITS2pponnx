"""Export BertVITS2pp generator shards to ONNX and verify numerical parity.

Run with the OLD project's Python (has torch/onnx/onnxruntime), from any cwd:
  E:/AIengine/BertVITS2pp/runtime/python/python.exe \
      E:/AIengine/BertVITS2pp/bertVITS2pponnx/exporter/export_all.py \
      --checkpoint E:/AIengine/BertVITS2pp/pretrained/BertVITS2pp/checkpoint.pt \
      --out E:/AIengine/BertVITS2pp/bertVITS2pponnx/models

The exported runtime needs only numpy + onnxruntime (no torch).
See README.md / README.zh-CN.md in this folder for the full workflow.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import onnx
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
sys.path.insert(0, str(OLD_ROOT))

from models.model import VITSModel, alignment_from_durations  # noqa: E402
from wrappers._internal.checkpoint import prepare_inference_model  # noqa: E402
from wrappers._internal.config import model_config_from_dict  # noqa: E402


def _rms_norm_forward(self, x):
    """Canonical decomposition so the legacy ONNX exporter can emit standard ops."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class EncP(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.enc_p = model.enc_p

    def forward(self, phone, phone_lengths, bert, g):
        return self.enc_p(phone, phone_lengths, bert, g)


class DP(torch.nn.Module):
    """Deterministic + stochastic duration prediction with externally supplied noise."""

    def __init__(self, model):
        super().__init__()
        self.dp = model.dp

    def forward(self, x, x_mask, g, noise, sdp_ratio, noise_scale, length_scale):
        mask = x_mask.to(dtype=torch.bool)
        logw_det = self.dp.dp(x, x_mask, speaker_embedding=g)
        h = self.dp.sdp.conditioner(x, mask, g)
        z = noise * noise_scale
        z_sdp, _ = self.dp.sdp.flows(z, mask, h, reverse=True)
        logw_sdp = z_sdp[:, :1]
        logw = (1.0 - sdp_ratio) * logw_det + sdp_ratio * logw_sdp
        return torch.ceil(torch.exp(logw.float()) * x_mask * length_scale)


class Flow(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.flow = model.flow

    def forward(self, z_p, spec_mask, g):
        return self.flow(z_p, spec_mask, g, reverse=True)


class Dec(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.dec = model.dec

    def forward(self, z, g):
        return self.dec(z, g)


def export_shard(module, args, input_names, output_names, dynamic_axes, out_path, opset=20):
    """Export, check, and verify ORT can load the model with dynamic shapes."""
    for folding in (True, False):
        try:
            with torch.no_grad():
                torch.onnx.export(
                    module,
                    args,
                    str(out_path),
                    dynamo=False,
                    opset_version=opset,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    do_constant_folding=folding,
                )
            model_proto = onnx.load(str(out_path))
            onnx.checker.check_model(model_proto)
            ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            return len(model_proto.graph.node), folding
        except Exception as exc:
            import traceback
            print(f"  retry {out_path.name} (folding={folding}): {type(exc).__name__}: {str(exc)[:200]}")
            traceback.print_exc()
    raise RuntimeError(f"Failed to export {out_path.name}")


def alignment_from_durations_np(durations, text_mask):
    durations = np.asarray(durations, dtype=np.float32)
    text_mask = np.asarray(text_mask, dtype=np.float32)
    durations = durations * text_mask
    frame_lengths = np.clip(durations.sum((1, 2)), 1, None).astype(np.int64)
    total = int(frame_lengths.max())
    frame_mask = (
        np.arange(total)[None, None, :] < frame_lengths[:, None, None]
    ).astype(text_mask.dtype)
    ends = np.expand_dims(np.cumsum(durations, axis=-1), 2)  # [B, 1, 1, N]
    frames = np.arange(total)[None, None, :, None]  # [1, 1, T, 1]
    alignment = (
        (frames < ends) & (frames >= ends - durations[:, :, None, :])
    ).astype(text_mask.dtype)
    alignment = alignment * frame_mask[:, :, :, None] * text_mask[:, :, None, :]
    return alignment, frame_mask


def parity(name, ref, got, atol=1e-4):
    ref = np.asarray(ref, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    err = float(np.abs(ref - got).max()) if ref.size else 0.0
    ok = err <= atol and ref.shape == got.shape
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: max_abs_err={err:.3e} shape={got.shape}")
    if not ok:
        idx = np.unravel_index(np.abs(ref - got).argmax(), ref.shape)
        raise AssertionError(f"Parity failed for {name}: ref={ref.shape} got={got.shape} err={err}, worst@{idx}: ref={ref[idx]} got={got[idx]}")
    return err


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_old_root_argument(parser)
    parser.add_argument("--checkpoint", default=str(OLD_ROOT / DEFAULT_CHECKPOINT), help="Inference or training checkpoint (.pt)")
    parser.add_argument("--out", default=str(ONNX_ROOT / "models"), help="Output directory for ONNX shards and configs")
    args = parser.parse_args()

    checkpoint = require_file(
        args.checkpoint, "Checkpoint",
        "Download pretrained/BertVITS2pp/checkpoint.pt from Hugging Face or pass --checkpoint <path>.",
    )
    torch.nn.RMSNorm.forward = _rms_norm_forward
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading checkpoint:", checkpoint)
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    if "generator" not in state or "model_config" not in state or "audio_config" not in state:
        raise SystemExit(f"Not a BertVITS2pp checkpoint (missing generator/model_config/audio_config): {checkpoint}")
    cfg = model_config_from_dict(state["model_config"])
    model = VITSModel(cfg)
    prepare_inference_model(model, state["generator"])
    model.eval()

    (out_dir / "model_config.json").write_text(json.dumps(state["model_config"], indent=2), encoding="utf-8")
    (out_dir / "audio_config.json").write_text(json.dumps(state["audio_config"], indent=2), encoding="utf-8")
    (out_dir / "speakers.json").write_text(
        json.dumps(state.get("speakers", {}), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    emb = model.speaker_encoder.embedding.weight.detach().cpu().numpy().astype(np.float32)
    np.save(out_dir / "speaker_embeddings.npy", emb)
    print("Saved configs and speaker embeddings:", emb.shape)

    n, t = 17, 100
    g = torch.randn(1, 512, 1)
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (1, n))
    phone_lengths = torch.tensor([n], dtype=torch.long)
    bert = torch.randn(1, n, cfg.text_encoder.bert_channels)
    noise_sdp = torch.randn(1, 2, n)
    sdp_ratio = torch.tensor([0.5])
    noise_scale = torch.tensor([0.8])
    length_scale = torch.tensor([1.0])

    print("Exporting shards...")
    enc_p, folding = export_shard(
        EncP(model), (phone, phone_lengths, bert, g),
        ["phone", "phone_lengths", "bert", "g"],
        ["x", "m_p", "logs_p", "x_mask"],
        {"phone": {1: "N"}, "bert": {1: "N"}, "x": {1: "N"}, "m_p": {2: "N"}, "logs_p": {2: "N"}, "x_mask": {2: "N"}},
        out_dir / "enc_p.onnx",
    )
    print(f"  enc_p.onnx: {enc_p} nodes (folding={folding})")

    dp_wrapper = DP(model)
    dp_nodes, folding = export_shard(
        dp_wrapper, (torch.randn(1, 192, n), torch.ones(1, 1, n), g, noise_sdp, sdp_ratio, noise_scale, length_scale),
        ["x", "x_mask", "g", "noise", "sdp_ratio", "noise_scale", "length_scale"],
        ["durations"],
        {"x": {2: "N"}, "x_mask": {2: "N"}, "noise": {2: "N"}, "durations": {2: "N"}},
        out_dir / "dp.onnx",
    )
    print(f"  dp.onnx: {dp_nodes} nodes (folding={folding})")

    flow_nodes, folding = export_shard(
        Flow(model), (torch.randn(1, 192, t), torch.ones(1, 1, t), g),
        ["z_p", "spec_mask", "g"], ["z"],
        {"z_p": {2: "T"}, "spec_mask": {2: "T"}, "z": {2: "T"}},
        out_dir / "flow.onnx",
    )
    print(f"  flow.onnx: {flow_nodes} nodes (folding={folding})")

    dec_nodes, folding = export_shard(
        Dec(model), (torch.randn(1, 192, t), g),
        ["z", "g"], ["audio"],
        {"z": {2: "T"}, "audio": {1: "L"}},
        out_dir / "dec.onnx",
    )
    print(f"  dec.onnx: {dec_nodes} nodes (folding={folding})")

    # Legacy torch.onnx.export restores wrapper.train(True); force eval before parity.
    model.eval()

    # --- Stage parity with deterministic, explicitly injected noise ---
    print("Checking stage parity (PyTorch vs ONNX Runtime)...")
    sess = {
        name: ort.InferenceSession(str(out_dir / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        for name in ("enc_p", "dp", "flow", "dec")
    }
    torch.manual_seed(20261225)
    g = torch.randn(1, 512, 1)
    phone = torch.randint(0, cfg.text_encoder.n_vocab, (1, n))
    phone_lengths = torch.tensor([n], dtype=torch.long)
    bert = torch.randn(1, n, cfg.text_encoder.bert_channels)
    fixed_sdp = torch.randn(1, 2, n)
    fixed_z = torch.randn(1, 192, 160)
    scale, scale_w, length, ratio = 0.6, 0.8, 1.0, 0.5

    orig_randn_like = torch.randn_like

    def deterministic_randn_like(inp, *a, **kw):
        if inp.shape[1] == 2:
            return fixed_sdp.clone()
        return fixed_z[:, :, : inp.shape[2]].clone()

    with torch.no_grad():
        # Reference from the untouched VITSModel.infer with the same noise tensors
        torch.randn_like = deterministic_randn_like
        try:
            infer_audio, infer_attn, infer_mask, _ = model.infer(
                phone, phone_lengths, bert, speaker_embedding=g,
                noise_scale=scale, length_scale=length, noise_scale_w=scale_w, sdp_ratio=ratio,
            )
        finally:
            torch.randn_like = orig_randn_like

        ref_enc = model.enc_p(phone, phone_lengths, bert, g)
        x, x_mask = ref_enc[0], ref_enc[3]
        ref_dur = dp_wrapper(
            x, x_mask, g, fixed_sdp,
            torch.tensor([ratio]), torch.tensor([scale_w]), torch.tensor([length]),
        )
        attn_torch, frame_mask_torch = alignment_from_durations(ref_dur, x_mask)
        t_frames = attn_torch.shape[2]
        m_p_exp = torch.matmul(ref_enc[1], attn_torch.squeeze(1).transpose(1, 2))
        logs_p_exp = torch.matmul(ref_enc[2], attn_torch.squeeze(1).transpose(1, 2))
        z_p = (m_p_exp + fixed_z[:, :, :t_frames] * torch.exp(logs_p_exp) * scale) * frame_mask_torch
        ref_z = model.flow(z_p, frame_mask_torch, g, reverse=True)
        ref_audio = model.dec(ref_z * frame_mask_torch, g)

        parity("wrapper chain vs VITSModel.infer", infer_audio.detach().numpy(), ref_audio.detach().numpy(), atol=1e-4)
        parity("alignment vs VITSModel.infer", infer_attn.detach().numpy(), attn_torch.detach().numpy())
        parity("frame_mask vs VITSModel.infer", infer_mask.detach().numpy(), frame_mask_torch.detach().numpy())
        attn_np, frame_mask_np = alignment_from_durations_np(ref_dur.detach().numpy(), x_mask.detach().numpy())

    ort_enc = sess["enc_p"].run(None, {
        "phone": phone.numpy(), "phone_lengths": phone_lengths.numpy(), "bert": bert.numpy(), "g": g.numpy(),
    })
    for name, ref, got in zip(("x", "m_p", "logs_p", "x_mask"), ref_enc, ort_enc):
        parity(f"enc_p/{name}", ref.detach().numpy(), got)

    ort_dur = sess["dp"].run(None, {
        "x": x.numpy(), "x_mask": x_mask.numpy(), "g": g.numpy(), "noise": fixed_sdp.numpy(),
        "sdp_ratio": np.array([ratio], dtype=np.float32),
        "noise_scale": np.array([scale_w], dtype=np.float32),
        "length_scale": np.array([length], dtype=np.float32),
    })[0]
    parity("dp/durations", ref_dur.detach().numpy(), ort_dur)

    ort_zp = (
        ort_enc[1] @ attn_np.squeeze(1).transpose(0, 2, 1)
        + fixed_z.numpy()[:, :, :t_frames] * np.exp(ort_enc[2] @ attn_np.squeeze(1).transpose(0, 2, 1)) * scale
    ) * frame_mask_np
    parity("z_p", z_p.detach().numpy(), ort_zp)
    ort_z = sess["flow"].run(None, {
        "z_p": ort_zp.astype(np.float32), "spec_mask": frame_mask_np.astype(np.float32), "g": g.numpy(),
    })[0]
    parity("flow", ref_z.detach().numpy(), ort_z)
    ort_audio = sess["dec"].run(None, {"z": (ort_z * frame_mask_np).astype(np.float32), "g": g.numpy()})[0]
    parity("audio (end-to-end)", ref_audio.detach().numpy(), ort_audio, atol=2e-4)

    for path in sorted(out_dir.glob("*.onnx")):
        print(f"  {path.name}: {path.stat().st_size / 1e6:.1f} MB")
    print("All exports and parity checks passed.")


if __name__ == "__main__":
    main()
