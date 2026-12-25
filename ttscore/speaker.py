"""Speaker identity resolution and embedding lookup."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DEFAULT_MODEL_DIR


class SpeakerBank:
    """Map speaker IDs/names to the [1, channels, 1] conditioning tensor."""

    def __init__(self, embeddings: np.ndarray, names: dict[str, str] | None = None) -> None:
        array = np.asarray(embeddings, dtype=np.float32)
        if array.ndim != 2 or array.shape[0] < 1:
            raise ValueError(f"Speaker embeddings must have shape (num_speakers, channels), got {array.shape}")
        self.embeddings = array
        self.num_speakers, self.channels = array.shape
        self._names = {name.strip(): int(index) for index, name in (names or {}).items()}
        if len(self._names) != len(names or {}):
            raise ValueError("Duplicate speaker names in speaker map")

    @classmethod
    def from_dir(cls, model_dir: str | Path | None = None) -> SpeakerBank:
        directory = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
        path = directory / "speaker_embeddings.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing speaker embeddings: {path}")
        import json

        names_path = directory / "speakers.json"
        names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.is_file() else {}
        return cls(np.load(path), names)

    def resolve(self, speaker: int | str) -> int:
        if isinstance(speaker, str):
            key = speaker.strip()
            speaker_id = int(key) if key.isdecimal() else self._names.get(key)
        else:
            speaker_id = speaker
        if type(speaker_id) is not int or not 0 <= speaker_id < self.num_speakers:
            raise ValueError(f"Unknown speaker {speaker!r}; expected an ID in 0..{self.num_speakers - 1}")
        return speaker_id

    def embedding(self, speaker: int | str) -> np.ndarray:
        return self.embeddings[self.resolve(speaker)][None, :, None].astype(np.float32)
