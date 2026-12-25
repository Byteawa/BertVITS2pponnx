"""Export ModernBERT-CJE-large's hidden_states[-3] to ONNX with dynamic sequence length.

The original TextFrontend pools hidden_states[-3] (not the final layer), so the
exported graph must return the exact same layer to preserve synthesis timbre.

Run with the OLD project's Python from the old repo root:
  runtime/python/python.exe bertVITS2pponnx/exporter/export_bert.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import onnx
import onnxruntime as ort
from transformers import AutoModel

OLD_ROOT = Path("E:/AIengine/BertVITS2pp")


class BertHiddenState(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        output = self.model(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=True, return_dict=True,
        )
        return output.hidden_states[-3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(OLD_ROOT / "pretrained/ModernBERT-CJE-large"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "models/bert.onnx"))
    args = parser.parse_args()

    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bert_config.json").write_text(json.dumps({
        "hidden_size": int(model.config.hidden_size),
        "max_position_embeddings": int(model.config.max_position_embeddings),
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "hidden_state_index": -3,
    }, indent=2), encoding="utf-8")

    wrapper = BertHiddenState(model).eval()
    torch.manual_seed(0)
    seq = 32
    ids = torch.randint(0, 1000, (1, seq))
    mask = torch.ones(1, seq, dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (ids, mask), str(out_path),
            dynamo=False, opset_version=20,
            input_names=["input_ids", "attention_mask"],
            output_names=["hidden"],
            dynamic_axes={
                "input_ids": {0: "B", 1: "S"},
                "attention_mask": {0: "B", 1: "S"},
                "hidden": {0: "B", 1: "S"},
            },
            do_constant_folding=True,
        )
    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    print(f"bert.onnx (hidden_states[-3]): {len(proto.graph.node)} nodes, {out_path.stat().st_size / 1e6:.1f} MB")

    for length in (16, 64):
        ids = torch.randint(0, 1000, (1, length))
        mask = torch.ones(1, length, dtype=torch.long)
        with torch.no_grad():
            ref = wrapper(ids, attention_mask=mask).numpy()
        got = sess.run(None, {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})[0]
        err = float(np.abs(ref - got).max())
        assert ref.shape == got.shape and err < 2e-3, f"BERT parity failed at S={length}: err={err}"
        print(f"  [OK] S={length}: shape={got.shape}, max_abs_err={err:.3e}")


if __name__ == "__main__":
    main()
