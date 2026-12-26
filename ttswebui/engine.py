"""WebUI-owned segmentation, frontend scheduling and streaming strategy."""

from __future__ import annotations

import base64
import binascii
import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ttscore import (
    DEFAULT_SEED,
    FINETUNED_DIR,
    MAX_SEGMENT_CHARS,
    BertVITS2ppCore,
    ModelInfo,
    SynthOptions,
    discover_models,
    plan_segments,
    resolve_model,
)
from ttscore.config import DEFAULT_MODEL_DIR
from ttscore.frontend.text import TextFrontend

REFERENCES_DIR = Path(__file__).resolve().parent.parent / "references"
REFERENCE_AUDIO_SUFFIXES = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")

REFERENCE_AUDIO_NOTICE = "当前模型未导出 reference_encoder.onnx：参考音频克隆不可用，将使用 speaker 编号合成。"
REFERENCE_AUDIO_READY_NOTICE = "已启用参考音频克隆：上传参考音频或从 references 目录选择已有文件即可使用其声线合成；未选择时使用 speaker 编号。"


def reference_notice(supported: bool) -> str:
    return REFERENCE_AUDIO_READY_NOTICE if supported else REFERENCE_AUDIO_NOTICE


def list_reference_files(directory: str | Path | None = None) -> list[dict]:
    """List candidate reference audio files in the project's references folder."""
    root = Path(directory) if directory is not None else REFERENCES_DIR
    if not root.is_dir():
        return []
    files = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in REFERENCE_AUDIO_SUFFIXES:
            files.append({"name": path.name, "size": path.stat().st_size})
    return files


def resolve_reference_file(name: str, directory: str | Path | None = None) -> Path:
    """Resolve a bare filename inside the references folder, rejecting path traversal."""
    root = (Path(directory) if directory is not None else REFERENCES_DIR).resolve()
    if not name or Path(name).name != name:
        raise ValueError("Invalid reference audio name")
    path = (root / name).resolve()
    if path.parent != root or not path.is_file() or path.suffix.lower() not in REFERENCE_AUDIO_SUFFIXES:
        raise ValueError(f"Reference audio not found: {name}")
    return path


@dataclass(frozen=True)
class WebUIOptions:
    speaker: int | str = 0
    language: str = "chinese"
    exclude_languages: tuple[str, ...] = ()
    noise_scale: float = 0.6
    noise_scale_w: float = 0.8
    length_scale: float = 1.0
    sdp_ratio: float = 0.5
    seed: int | None = DEFAULT_SEED
    max_chars: int = MAX_SEGMENT_CHARS
    sentence_pause: float = 0.2
    clause_pause: float = 0.1
    reference_audio: str = field(default="", repr=False)
    reference_pcm16: str = field(default="", repr=False)
    reference_sample_rate: int = 44100

    @classmethod
    def from_payload(cls, payload: dict) -> WebUIOptions:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object")
        speaker = payload.get("speaker", 0)
        if isinstance(speaker, str) and speaker.strip().isdecimal():
            speaker = int(speaker.strip())
        exclude = payload.get("exclude_languages", ())
        if isinstance(exclude, str):
            exclude = tuple(part.strip() for part in exclude.split(",") if part.strip())
        seed = payload.get("seed", DEFAULT_SEED)
        if seed in ("", None):
            seed = None
        return cls(
            speaker=speaker,
            language=str(payload.get("language", "chinese")),
            exclude_languages=tuple(exclude),
            noise_scale=float(payload.get("noise_scale", 0.6)),
            noise_scale_w=float(payload.get("noise_scale_w", 0.8)),
            length_scale=float(payload.get("length_scale", 1.0)),
            sdp_ratio=float(payload.get("sdp_ratio", 0.5)),
            seed=int(seed) if seed is not None else None,
            max_chars=int(payload.get("max_chars", MAX_SEGMENT_CHARS)),
            sentence_pause=float(payload.get("sentence_pause", 0.2)),
            clause_pause=float(payload.get("clause_pause", 0.1)),
            reference_audio=str(payload.get("reference_audio", "")),
            reference_pcm16=str(payload.get("reference_pcm16", "") or ""),
            reference_sample_rate=int(payload.get("reference_sample_rate") or 44100),
        )

    def synth_options(self) -> SynthOptions:
        return SynthOptions(
            noise_scale=self.noise_scale,
            noise_scale_w=self.noise_scale_w,
            length_scale=self.length_scale,
            sdp_ratio=self.sdp_ratio,
            seed=self.seed,
        )


class WebUISynthesizer:
    """Hold WebUI-specific streaming/full synthesis strategy on top of pure core."""

    def __init__(self, model_dir: str | Path | None = None, *, core: BertVITS2ppCore | None = None) -> None:
        self.core = core if core is not None else BertVITS2ppCore(model_dir or DEFAULT_MODEL_DIR)
        self._frontend: TextFrontend | None = None

    @property
    def frontend(self) -> TextFrontend:
        if self._frontend is None:
            self._frontend = TextFrontend(self.core.config.model_dir, sessions=self.core.sessions)
        return self._frontend

    @property
    def reference_audio_supported(self) -> bool:
        return self.core.sessions.has("reference_encoder")

    @property
    def reference_notice(self) -> str:
        return reference_notice(self.reference_audio_supported)

    def _reference_embedding(self, options: WebUIOptions) -> np.ndarray | None:
        if not options.reference_pcm16:
            return None
        if not self.reference_audio_supported:
            raise ValueError(
                "Reference audio cloning requires reference_encoder.onnx in the model folder or base models"
            )
        try:
            raw = base64.b64decode(options.reference_pcm16, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("reference_pcm16 is not valid base64") from exc
        if not raw or len(raw) % 2:
            raise ValueError("reference_pcm16 must contain 16-bit PCM samples")
        waveform = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return self.core.embed_reference(waveform, sample_rate=options.reference_sample_rate)

    def iter_chunks(self, text: str, options: WebUIOptions) -> Iterator[np.ndarray]:
        """Yield float32 waveform chunks (speech + silence) segment by segment."""
        speaker_embedding = self._reference_embedding(options)

        def generate() -> Iterator[np.ndarray]:
            synth = options.synth_options()
            plans = plan_segments(
                text, max_chars=options.max_chars, language=options.language,
                sample_rate=self.core.config.sample_rate,
                sentence_pause=options.sentence_pause, clause_pause=options.clause_pause,
            )
            rows = self.frontend.encode_batch(
                [plan.text for plan in plans], [options.language] * len(plans),
                exclude_languages=options.exclude_languages,
            )
            rng = np.random.default_rng(synth.seed)
            for plan, row in zip(plans, rows, strict=True):
                phones = np.asarray(row["phone_ids"], dtype=np.int64)
                counts = np.asarray(row["bert_word2ph"], dtype=np.int64)
                bert = np.repeat(np.asarray(row["bert_features"], dtype=np.float32), counts, axis=0)
                yield self.core.synthesize_from_features(
                    phones, bert, speaker=options.speaker, speaker_embedding=speaker_embedding,
                    options=synth, rng=rng,
                )
                if plan.pause_samples:
                    yield np.zeros(plan.pause_samples, dtype=np.float32)

        return generate()

    def synthesize(self, text: str, options: WebUIOptions) -> np.ndarray:
        chunks = list(self.iter_chunks(text, options))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        """Drop the frontend and release ONNX Runtime sessions held by this synthesizer."""
        self._frontend = None
        self.core.sessions.close()


class WebUIModelManager:
    """Own the active model and lazily switch between base and fine-tuned models.

    Only one synthesizer (one set of generator sessions) stays in memory so
    switching models does not multiply memory usage. Requests are serialized
    by an internal lock because the active sessions may be replaced between
    them.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        finetuned_dir: str | Path | None = None,
        default_model: str | None = None,
    ) -> None:
        self.base_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
        self.finetuned_dir = (
            Path(finetuned_dir).expanduser().resolve() if finetuned_dir is not None else FINETUNED_DIR
        )
        self._guard = threading.RLock()
        self._synthesizer: WebUISynthesizer | None = None
        self._active: ModelInfo | None = None
        initial = resolve_model(default_model, finetuned_dir=self.finetuned_dir, base_dir=self.base_dir)
        self._default_id = initial.id

    @property
    def default_id(self) -> str:
        return self._default_id

    @property
    def active_id(self) -> str:
        with self._guard:
            return self._active.id if self._active is not None else self._default_id

    def _resolve(self, name: str | None = None) -> ModelInfo:
        target = name if name not in (None, "") else self._default_id
        return resolve_model(target, finetuned_dir=self.finetuned_dir, base_dir=self.base_dir)

    def list_models(self) -> list[dict]:
        entries = discover_models(finetuned_dir=self.finetuned_dir, base_dir=self.base_dir)
        items = []
        for info in entries:
            item = info.to_dict()
            item["reference_notice"] = reference_notice(info.reference_audio_supported)
            items.append(item)
        return items

    def health(self, name: str | None = None) -> dict:
        """Describe a model without loading ONNX sessions."""
        info = self._resolve(name)
        valid_ids = [entry.id for entry in discover_models(
            finetuned_dir=self.finetuned_dir, base_dir=self.base_dir,
        ) if entry.valid]
        return {
            "model": info.id,
            "display_name": info.display_name,
            "model_dir": str(info.path),
            "sample_rate": info.sample_rate,
            "max_segment_chars": MAX_SEGMENT_CHARS,
            "reference_audio_supported": info.reference_audio_supported,
            "reference_dir": str(REFERENCES_DIR),
            "notice": reference_notice(info.reference_audio_supported),
            "finetuned_dir": str(self.finetuned_dir),
            "available_models": valid_ids,
        }

    @contextmanager
    def use(self, name: str | None = None) -> Iterator[tuple[str, WebUISynthesizer]]:
        """Yield the synthesizer for a model, switching and loading it if needed."""
        with self._guard:
            info = self._resolve(name)
            if (
                self._synthesizer is None
                or self._active is None
                or self._active.id != info.id
                or self._active.path != info.path
            ):
                previous = self._synthesizer
                self._synthesizer = None
                self._active = None
                if previous is not None:
                    previous.close()
                    del previous
                    gc.collect()
                self._synthesizer = WebUISynthesizer(info.path)
                self._active = info
            yield self._active.id, self._synthesizer
