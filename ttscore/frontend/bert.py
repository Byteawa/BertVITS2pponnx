"""BERT tokenization and hidden_states[-3] extraction via ONNX Runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ..config import DEFAULT_MODEL_DIR, find_model_asset
from ..sessions import OnnxSessions


class BertFeatureExtractor:
    """CPU feature extractor matching the original Transformers TextFrontend."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        sessions: OnnxSessions | None = None,
        tokenizer_path: str | Path | None = None,
        shared_dir: str | Path | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
        self.shared_dir = Path(shared_dir).expanduser().resolve() if shared_dir is not None else DEFAULT_MODEL_DIR
        config_path = find_model_asset(self.model_dir, "bert_config.json", self.shared_dir)
        if config_path is None or not config_path.is_file():
            raise FileNotFoundError(
                f"Missing BERT config: searched {self.model_dir} and {self.shared_dir}"
            )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.hidden_size = int(config["hidden_size"])
        self.max_position_embeddings = int(config["max_position_embeddings"])
        if sessions is not None:
            self.sessions = sessions
        else:
            self.sessions = OnnxSessions(
                self.model_dir, shared_dir=self.shared_dir, intra_op_num_threads=intra_op_num_threads,
            )

        if tokenizer_path is not None:
            path = Path(tokenizer_path)
        else:
            path = find_model_asset(self.model_dir, "bert_tokenizer.json", self.shared_dir)
        if path is None or not path.is_file():
            searched = Path(tokenizer_path) if tokenizer_path is not None else self.model_dir
            raise FileNotFoundError(f"Missing BERT tokenizer: {searched}")
        self.tokenizer = Tokenizer.from_file(str(path))
        self.pad_token_id = self.tokenizer.token_to_id("[PAD]")
        if self.pad_token_id is None:
            raise ValueError("BERT tokenizer.json has no [PAD] token")

    def encode(self, text: str) -> dict:
        """Tokenize one segment, returning ids, offset_mapping and special_tokens_mask."""
        encoding = self.tokenizer.encode(text)
        if len(encoding.ids) > self.max_position_embeddings:
            raise ValueError("Text exceeds BERT max_position_embeddings; refusing truncation")
        return {
            "input_ids": encoding.ids,
            "offset_mapping": encoding.offsets,
            "special_tokens_mask": encoding.special_tokens_mask,
        }

    def hidden_batch(self, segments: list[dict]) -> np.ndarray:
        """Run bert.onnx on right-padded segments and return float32 (B, S, hidden_size)."""
        width = max(len(item["input_ids"]) for item in segments)
        ids = np.full((len(segments), width), self.pad_token_id, dtype=np.int64)
        mask = np.zeros((len(segments), width), dtype=np.int64)
        for row, item in enumerate(segments):
            length = len(item["input_ids"])
            ids[row, :length] = item["input_ids"]
            mask[row, :length] = 1
        hidden = self.sessions.run("bert", {"input_ids": ids, "attention_mask": mask})[0]
        return np.asarray(hidden, dtype=np.float32)
