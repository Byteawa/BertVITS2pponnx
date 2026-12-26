"""Model registry: the base model plus fine-tuned model folders under ``finetuned/``.

Each fine-tuned model is a sub-folder with exported generator shards and configs;
shared assets (BERT and optionally the reference encoder) may fall back to the
base ``models/`` folder.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import DEFAULT_MODEL_DIR, find_model_asset
from .integrity import verify_base_onnx

FINETUNED_DIR = Path(
    os.environ.get("BERTVITS2PP_FINETUNED_DIR") or Path(__file__).resolve().parent.parent / "finetuned"
)
BASE_MODEL_ID = "base"
BASE_DISPLAY_NAME = "基础模型"

REQUIRED_FILES = (
    "model_config.json",
    "audio_config.json",
    "speakers.json",
    "speaker_embeddings.npy",
    "enc_p.onnx",
    "dp.onnx",
    "flow.onnx",
    "dec.onnx",
)
SHARED_BERT_FILES = ("bert.onnx", "bert_config.json", "bert_tokenizer.json")


@dataclass(frozen=True)
class ModelInfo:
    """Validated description of one model folder."""

    id: str
    display_name: str
    description: str
    path: Path
    builtin: bool
    valid: bool
    missing: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    sample_rate: int | None = None
    speaker_count: int | None = None
    speakers: dict[str, str] = field(default_factory=dict)
    reference_audio_supported: bool = False
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "description": self.description,
            "path": str(self.path),
            "builtin": self.builtin,
            "valid": self.valid,
            "missing": list(self.missing),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "sample_rate": self.sample_rate,
            "speaker_count": self.speaker_count,
            "speakers": dict(self.speakers),
            "reference_audio_supported": self.reference_audio_supported,
            "metadata": self.metadata,
        }


def _load_json(path: Path, label: str, errors: list[str]):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"Invalid {label}: {exc}")
        return None
    if not isinstance(data, dict):
        errors.append(f"{label} must be a JSON object")
        return None
    return data


def inspect_model(
    model_id: str,
    path: str | Path,
    *,
    builtin: bool = False,
    shared_dir: str | Path = DEFAULT_MODEL_DIR,
) -> ModelInfo:
    """Validate one model folder and collect metadata for CLI/WebUI listing."""
    folder = Path(path).expanduser().resolve()
    shared = Path(shared_dir).expanduser().resolve()
    missing = tuple(name for name in REQUIRED_FILES if not (folder / name).is_file())
    errors: list[str] = []
    warnings: list[str] = []

    display_name = BASE_DISPLAY_NAME if builtin else model_id
    description = ""
    metadata: dict = {}
    meta_path = folder / "finetune.json"
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            warnings.append(f"Invalid finetune.json: {exc}")
        else:
            if isinstance(loaded, dict):
                metadata = loaded
                name_value = loaded.get("display_name") or loaded.get("name")
                if isinstance(name_value, str) and name_value.strip():
                    display_name = name_value.strip()
                desc_value = loaded.get("description")
                if isinstance(desc_value, str):
                    description = desc_value.strip()
            else:
                warnings.append("finetune.json must be a JSON object")

    model_cfg = _load_json(folder / "model_config.json", "model config", errors)
    audio_cfg = _load_json(folder / "audio_config.json", "audio config", errors)
    speakers_raw = _load_json(folder / "speakers.json", "speaker map", errors)

    sample_rate: int | None = None
    if audio_cfg is not None:
        try:
            sample_rate = int(audio_cfg["sample_rate"])
            if sample_rate <= 0:
                raise ValueError("must be positive")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"Invalid audio config sample_rate: {exc}")

    speaker_count: int | None = None
    emb_path = folder / "speaker_embeddings.npy"
    if emb_path.is_file():
        try:
            emb = np.load(emb_path, allow_pickle=False, mmap_mode="r")
            shape = tuple(emb.shape)
            del emb
            if len(shape) != 2 or shape[0] < 1:
                errors.append(f"speaker_embeddings.npy must have shape (num_speakers, channels), got {shape}")
            else:
                speaker_count = int(shape[0])
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid speaker_embeddings.npy: {exc}")

    speakers: dict[str, str] = {}
    if speakers_raw is not None:
        for key, value in speakers_raw.items():
            if not isinstance(key, str) or not key.strip().isdecimal():
                errors.append(f"Speaker map key {key!r} is not a nonnegative integer ID")
                continue
            if not isinstance(value, str) or not value.strip():
                errors.append(f"Speaker name for ID {key!r} must be a nonempty string")
                continue
            speakers[str(int(key))] = value.strip()
        if len(set(speakers.values())) != len(speakers):
            errors.append("Duplicate speaker names in speaker map")
        if speaker_count is not None:
            out_of_range = sorted(int(key) for key in speakers if not 0 <= int(key) < speaker_count)
            if out_of_range:
                errors.append(
                    f"Speaker map IDs out of range 0..{speaker_count - 1}: {out_of_range}"
                )

    # Shared BERT/reference assets: folder-local wins, otherwise the base models folder.
    for filename, label in (
        ("bert.onnx", "BERT ONNX"),
        ("bert_config.json", "BERT config"),
        ("bert_tokenizer.json", "BERT tokenizer"),
        ("reference_encoder.onnx", "reference encoder ONNX"),
    ):
        if find_model_asset(folder, filename, shared) is None:
            errors.append(f"Missing {label}: {filename} (searched {folder} and {shared})")

    if builtin:
        warnings.extend(verify_base_onnx(folder).warnings)

    bert_config_path = find_model_asset(folder, "bert_config.json", shared)
    if bert_config_path is not None and model_cfg is not None:
        try:
            bert_cfg = json.loads(bert_config_path.read_text(encoding="utf-8"))
            hidden_size = int(bert_cfg["hidden_size"])
            bert_channels = int(model_cfg["text_encoder"]["bert_channels"])
            if hidden_size != bert_channels:
                errors.append(
                    f"BERT hidden_size {hidden_size} does not match model bert_channels {bert_channels}"
                )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"BERT/model config compatibility check failed: {exc}")

    reference_supported = find_model_asset(folder, "reference_encoder.onnx", shared) is not None
    valid = not missing and not errors  # hash mismatches are warnings only
    return ModelInfo(
        id=model_id,
        display_name=display_name,
        description=description,
        path=folder,
        builtin=builtin,
        valid=valid,
        missing=missing,
        errors=tuple(errors),
        warnings=tuple(warnings),
        sample_rate=sample_rate,
        speaker_count=speaker_count,
        speakers=speakers,
        reference_audio_supported=reference_supported,
        metadata=metadata,
    )


def discover_models(
    finetuned_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> list[ModelInfo]:
    """Return the base model first, then every non-hidden folder in finetuned/."""
    base_path = Path(base_dir).expanduser().resolve() if base_dir is not None else DEFAULT_MODEL_DIR
    entries = [inspect_model(BASE_MODEL_ID, base_path, builtin=True, shared_dir=base_path)]
    root = Path(finetuned_dir).expanduser().resolve() if finetuned_dir is not None else FINETUNED_DIR
    if root.is_dir():
        for child in sorted(root.iterdir(), key=lambda item: item.name.lower()):
            if not child.is_dir() or child.name.startswith((".", "_")):
                continue
            entries.append(inspect_model(child.name, child, shared_dir=base_path))
    return entries


def resolve_model(
    name: str | None,
    *,
    finetuned_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> ModelInfo:
    """Resolve a model ID/display name (or None/'base') to a usable model entry."""
    entries = discover_models(finetuned_dir=finetuned_dir, base_dir=base_dir)
    key = (name or "").strip()
    if not key or key.lower() == BASE_MODEL_ID:
        info = entries[0]
    else:
        exact = [entry for entry in entries if entry.id == key]
        if exact:
            info = exact[0]
        else:
            folded = key.casefold()
            matches = [
                entry for entry in entries
                if entry.id.casefold() == folded or entry.display_name.casefold() == folded
            ]
            if not matches:
                available = ", ".join(entry.id for entry in entries if entry.valid) or "(none)"
                raise ValueError(f"Unknown model {name!r}; available: {available}")
            if len(matches) > 1:
                ids = ", ".join(entry.id for entry in matches)
                raise ValueError(f"Model name {name!r} is ambiguous: {ids}")
            info = matches[0]
    if not info.valid:
        details = ", ".join([*info.missing, *info.errors]) or "unknown validation error"
        raise ValueError(f"Model {info.id!r} is not usable ({info.path}): {details}")
    return info
