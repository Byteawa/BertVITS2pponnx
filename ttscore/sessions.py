"""ONNX Runtime session management with lazy loading of optional shards."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import DEFAULT_MODEL_DIR, SHARED_SHARDS, find_model_asset

GENERATOR_SHARDS = ("enc_p", "dp", "flow", "dec")
OPTIONAL_SHARDS = ("bert", "reference_encoder")
ALL_SHARDS = GENERATOR_SHARDS + OPTIONAL_SHARDS


class OnnxSessions:
    """Own the InferenceSessions for the exported model shards.

    Generator shards are loaded on construction; optional shards (BERT,
    reference encoder) are loaded on first access and may fall back to the
    base models folder when a fine-tuned model folder does not ship them.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        shared_dir: str | Path | None = None,
        providers: Sequence[str] | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
        self.shared_dir = Path(shared_dir).expanduser().resolve() if shared_dir is not None else DEFAULT_MODEL_DIR
        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        if not self.providers:
            raise ValueError("At least one ONNX Runtime provider is required")
        self.options = ort.SessionOptions()
        if intra_op_num_threads is not None:
            if intra_op_num_threads < 1:
                raise ValueError("intra_op_num_threads must be positive")
            self.options.intra_op_num_threads = intra_op_num_threads
        self._sessions: dict[str, ort.InferenceSession] = {}
        for name in GENERATOR_SHARDS:
            self.load(name)

    @property
    def enc_p(self) -> ort.InferenceSession:
        return self.get("enc_p")

    @property
    def dp(self) -> ort.InferenceSession:
        return self.get("dp")

    @property
    def flow(self) -> ort.InferenceSession:
        return self.get("flow")

    @property
    def dec(self) -> ort.InferenceSession:
        return self.get("dec")

    @property
    def bert(self) -> ort.InferenceSession:
        return self.get("bert")

    @property
    def reference_encoder(self) -> ort.InferenceSession:
        return self.get("reference_encoder")

    def shard_path(self, name: str) -> Path | None:
        """Return the resolved shard file, or None when it is unavailable."""
        if name not in ALL_SHARDS:
            raise ValueError(f"Unknown ONNX shard: {name!r}")
        if name in SHARED_SHARDS:
            return find_model_asset(self.model_dir, f"{name}.onnx", self.shared_dir)
        candidate = self.model_dir / f"{name}.onnx"
        return candidate if candidate.is_file() else None

    def has(self, name: str) -> bool:
        """Check shard availability without creating a session."""
        return self.shard_path(name) is not None

    def load(self, name: str) -> ort.InferenceSession:
        """Create (or replace) a session for one exported shard."""
        if name not in ALL_SHARDS:
            raise ValueError(f"Unknown ONNX shard: {name!r}")
        path = self.shard_path(name)
        if path is None:
            if name in SHARED_SHARDS and self.shared_dir != self.model_dir:
                raise FileNotFoundError(
                    f"Missing ONNX shard: {name}.onnx (searched {self.model_dir} and {self.shared_dir})"
                )
            raise FileNotFoundError(f"Missing ONNX shard: {self.model_dir / f'{name}.onnx'}")
        session = ort.InferenceSession(str(path), sess_options=self.options, providers=self.providers)
        self._sessions[name] = session
        return session

    def get(self, name: str) -> ort.InferenceSession:
        """Return a session, loading optional shards lazily."""
        if name not in self._sessions:
            return self.load(name)
        return self._sessions[name]

    def run(self, name: str, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return self.get(name).run(None, feeds)

    def close(self) -> None:
        self._sessions.clear()

    def __enter__(self) -> OnnxSessions:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
