"""Configuration loaded from the exported model directory."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class RuntimeConfig:
    """Immutable view of the JSON configs exported alongside the ONNX shards."""

    model_dir: Path
    model: dict
    audio: dict
    speakers: dict[str, str]

    @property
    def sample_rate(self) -> int:
        return int(self.audio["sample_rate"])

    @property
    def bert_channels(self) -> int:
        return int(self.model["text_encoder"]["bert_channels"])

    @property
    def latent_channels(self) -> int:
        return int(self.model["text_encoder"]["out_channels"])

    def shard_path(self, name: str) -> Path:
        return self.model_dir / f"{name}.onnx"


def _read_json(path: Path, label: str):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_config(model_dir: str | Path | None = None) -> RuntimeConfig:
    """Load model_config.json, audio_config.json and speakers.json."""
    directory = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
    model = _read_json(directory / "model_config.json", "model config")
    audio = _read_json(directory / "audio_config.json", "audio config")
    speakers = _read_json(directory / "speakers.json", "speaker map")
    if not isinstance(model, dict) or not isinstance(audio, dict) or not isinstance(speakers, dict):
        raise ValueError("Exported configs must be JSON objects")
    return RuntimeConfig(directory, model, audio, speakers)
