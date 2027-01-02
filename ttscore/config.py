"""Configuration and shared-asset resolution for exported model directories."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
# Shards that may be shared by fine-tuned models when absent from their own folder.
SHARED_SHARDS = ("bert", "reference_encoder")


def available_cpu_threads() -> int:
    """Logical CPU count used as the upper bound for ONNX Runtime threads."""
    return max(1, os.cpu_count() or 1)


@dataclass(frozen=True)
class ThreadResolution:
    """Validated ONNX Runtime intra-op thread count (``None`` keeps ORT auto)."""

    requested: int | None
    effective: int | None
    available: int
    clamped: bool

    @property
    def log_value(self) -> str:
        return "auto" if self.effective is None else str(self.effective)


def resolve_intra_op_threads(requested: int | None) -> ThreadResolution:
    """Validate a requested thread count; clamp values above the logical CPU count."""
    available = available_cpu_threads()
    if requested is None:
        return ThreadResolution(None, None, available, False)
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ValueError(f"threads must be a positive integer, got {requested!r}")
    effective = min(requested, available)
    return ThreadResolution(requested, effective, available, effective != requested)


def thread_clamp_warning(resolution: ThreadResolution, prefix: str) -> tuple[str, str] | None:
    """Return bilingual warning lines when the thread count was clamped, else None."""
    if not resolution.clamped:
        return None
    zh = (
        f"{prefix} 指定线程数 {resolution.requested} 超过可用逻辑线程数 {resolution.available}，"
        f"已按最大值 {resolution.effective} 启动。"
    )
    en = (
        f"{prefix} requested threads {resolution.requested} exceed available logical CPUs "
        f"{resolution.available}; starting with {resolution.effective}."
    )
    return zh, en


def find_model_asset(directory: str | Path, filename: str, shared_dir: str | Path | None = None) -> Path | None:
    """Resolve a file in a model folder, falling back to the base models folder."""
    primary = Path(directory) / filename
    if primary.is_file():
        return primary
    if shared_dir is not None:
        fallback_dir = Path(shared_dir).expanduser().resolve()
        if fallback_dir != Path(directory).expanduser().resolve():
            fallback = fallback_dir / filename
            if fallback.is_file():
                return fallback
    return None


@dataclass(frozen=True)
class RuntimeConfig:
    """Immutable view of the JSON configs exported alongside the ONNX shards."""

    model_dir: Path
    model: dict
    audio: dict
    speakers: dict[str, str]
    shared_dir: Path = DEFAULT_MODEL_DIR

    @property
    def sample_rate(self) -> int:
        return int(self.audio["sample_rate"])

    @property
    def bert_channels(self) -> int:
        return int(self.model["text_encoder"]["bert_channels"])

    @property
    def latent_channels(self) -> int:
        return int(self.model["text_encoder"]["out_channels"])

    def find_shard(self, name: str) -> Path | None:
        """Resolve one ONNX shard: generator shards stay model-local, shared ones may fall back."""
        filename = f"{name}.onnx"
        if name in SHARED_SHARDS:
            return find_model_asset(self.model_dir, filename, self.shared_dir)
        candidate = self.model_dir / filename
        return candidate if candidate.is_file() else None

    def shard_path(self, name: str) -> Path:
        return self.find_shard(name) or (self.model_dir / f"{name}.onnx")

    def find_asset(self, filename: str) -> Path | None:
        return find_model_asset(self.model_dir, filename, self.shared_dir)


def _read_json(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_config(model_dir: str | Path | None = None, *, shared_dir: str | Path | None = None) -> RuntimeConfig:
    """Load model_config.json, audio_config.json and speakers.json.

    ``shared_dir`` is the base models folder used for assets (BERT, optional
    reference encoder) missing from a fine-tuned model folder.
    """
    directory = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
    shared = Path(shared_dir).expanduser().resolve() if shared_dir is not None else DEFAULT_MODEL_DIR
    model = _read_json(directory / "model_config.json", "model config")
    audio = _read_json(directory / "audio_config.json", "audio config")
    speakers = _read_json(directory / "speakers.json", "speaker map")
    if not isinstance(model, dict) or not isinstance(audio, dict) or not isinstance(speakers, dict):
        raise ValueError("Exported configs must be JSON objects")
    return RuntimeConfig(directory, model, audio, speakers, shared)
