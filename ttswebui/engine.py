"""WebUI-owned segmentation, frontend scheduling, synthesis and request queueing."""

from __future__ import annotations

import base64
import binascii
import gc
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterator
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
    blend_reference_embeddings,
    discover_models,
    normalize_reference_weights,
    plan_segments,
    resolve_model,
)
from ttscore.config import (
    DEFAULT_MODEL_DIR,
    available_cpu_threads,
    resolve_intra_op_threads,
)
from ttscore.frontend.text import TextFrontend
from ttscore.integrity import verify_base_onnx, verify_model_onnx
from ttscore.frontend.tokenizer.gpt_sovits_tokenizer import (
    DEFAULT_LANGUAGE_MODEL_PATH,
    model_status,
)

REFERENCES_DIR = Path(__file__).resolve().parent.parent / "references"
REFERENCE_AUDIO_SUFFIXES = (".wav",)
# Reference clips are sent as base64 PCM16; 64 MiB fits several 30-second clips.
MAX_REQUEST_BYTES = 64 * 1024 * 1024

DEFAULT_WORKERS = 2
MAX_WORKERS = 8
DEFAULT_RESIDENT_MODELS = 2
MAX_RESIDENT_MODELS = 8
DEFAULT_CONCURRENCY = 2
MAX_CONCURRENCY = 255
AUTO_SCHEDULE_AGING_SECONDS = 10.0
AUTO_SCHEDULE_MAX_AGING = 4
AUTO_SCHEDULE_MIN_WAIT_BOOST_FOR_UNRESIDENT = 2
AUTO_SCHEDULE_RESIDENT_BONUS = 0.5
WARMUP_TEXT = "你好"
WARMUP_REFERENCE_SECONDS = 0.5

REFERENCE_AUDIO_NOTICE = "当前模型未导出 reference_encoder.onnx：参考音频克隆不可用，将使用 speaker 编号合成。"
REFERENCE_AUDIO_READY_NOTICE = (
    "已启用参考音频克隆：仅支持 WAV，可上传或从 references 目录添加多段参考音频并按权重混合声纹；未添加时使用 speaker 编号。"
)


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
    """Resolve a bare WAV filename inside the references folder, rejecting path traversal."""
    root = (Path(directory) if directory is not None else REFERENCES_DIR).resolve()
    if not name or Path(name).name != name:
        raise ValueError("Invalid reference audio name")
    path = (root / name).resolve()
    if path.parent != root or not path.is_file() or path.suffix.lower() not in REFERENCE_AUDIO_SUFFIXES:
        raise ValueError(f"Reference audio not found: {name}")
    return path


@dataclass(frozen=True)
class ReferenceClip:
    """One reference clip sent by the WebUI as base64 mono PCM16."""

    pcm16: str = field(repr=False)
    sample_rate: int = 44100
    weight: float = 1.0
    name: str = ""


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
    reference_clips: tuple[ReferenceClip, ...] = ()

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

        raw_clips = payload.get("reference_clips")
        clips: list[ReferenceClip] = []
        if raw_clips is not None:
            if not isinstance(raw_clips, list):
                raise ValueError("reference_clips must be a list")
            for index, item in enumerate(raw_clips):
                if not isinstance(item, dict):
                    raise ValueError(f"reference_clips[{index}] must be an object")
                pcm = item.get("pcm16", "")
                if not isinstance(pcm, str) or not pcm:
                    raise ValueError(f"reference_clips[{index}].pcm16 must be a nonempty base64 string")
                try:
                    rate = int(item.get("sample_rate") or 44100)
                    weight = float(item.get("weight", 1.0))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"reference_clips[{index}] has an invalid sample_rate or weight"
                    ) from exc
                clips.append(ReferenceClip(
                    pcm16=pcm,
                    sample_rate=rate,
                    weight=weight,
                    name=str(item.get("name", "") or ""),
                ))
        legacy_pcm = payload.get("reference_pcm16")
        if not clips and isinstance(legacy_pcm, str) and legacy_pcm:
            try:
                rate = int(payload.get("reference_sample_rate") or 44100)
            except (TypeError, ValueError) as exc:
                raise ValueError("reference_sample_rate must be an integer") from exc
            clips.append(ReferenceClip(
                pcm16=legacy_pcm,
                sample_rate=rate,
                weight=1.0,
                name=str(payload.get("reference_audio", "") or ""),
            ))
        if clips:
            try:
                normalize_reference_weights(len(clips), [clip.weight for clip in clips])
            except ValueError as exc:
                raise ValueError(f"Invalid reference_clips weights: {exc}") from exc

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
            reference_clips=tuple(clips),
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
    """Hold WebUI-specific full synthesis strategy on top of pure core."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        core: BertVITS2ppCore | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.intra_op_num_threads = intra_op_num_threads
        self.core = core if core is not None else BertVITS2ppCore(
            model_dir or DEFAULT_MODEL_DIR, intra_op_num_threads=intra_op_num_threads,
        )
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
        if not options.reference_clips:
            return None
        if not self.reference_audio_supported:
            raise ValueError(
                "Reference audio cloning requires reference_encoder.onnx in the model folder or base models"
            )
        embeddings = []
        for index, clip in enumerate(options.reference_clips):
            try:
                raw = base64.b64decode(clip.pcm16, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(f"reference_clips[{index}].pcm16 is not valid base64") from exc
            if not raw or len(raw) % 2:
                raise ValueError(f"reference_clips[{index}].pcm16 must contain 16-bit PCM samples")
            waveform = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            embeddings.append(self.core.embed_reference(waveform, sample_rate=clip.sample_rate))
        return blend_reference_embeddings(
            embeddings, [clip.weight for clip in options.reference_clips]
        )

    def synthesize(self, text: str, options: WebUIOptions) -> np.ndarray:
        """Return the full float32 waveform (speech segments plus inter-segment pauses)."""
        speaker_embedding = self._reference_embedding(options)
        synth = options.synth_options()
        plans = plan_segments(
            text, max_chars=options.max_chars, language=options.language,
            sample_rate=self.core.config.sample_rate,
            sentence_pause=options.sentence_pause, clause_pause=options.clause_pause,
        )
        rng = np.random.default_rng(synth.seed)
        chunks: list[np.ndarray] = []
        for plan in plans:
            row = self.frontend.encode_batch(
                [plan.text], [options.language], exclude_languages=options.exclude_languages,
            )[0]
            phones = np.asarray(row["phone_ids"], dtype=np.int64)
            counts = np.asarray(row["bert_word2ph"], dtype=np.int64)
            bert = np.repeat(np.asarray(row["bert_features"], dtype=np.float32), counts, axis=0)
            chunks.append(self.core.synthesize_from_features(
                phones, bert, speaker=options.speaker, speaker_embedding=speaker_embedding,
                options=synth, rng=rng,
            ))
            if plan.pause_samples:
                chunks.append(np.zeros(plan.pause_samples, dtype=np.float32))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def close(self) -> None:
        """Drop the frontend and release ONNX Runtime sessions held by this synthesizer."""
        self._frontend = None
        self.core.sessions.close()


class ConcurrencyFullError(RuntimeError):
    """Raised when the total in-flight requests have reached the concurrency limit."""


@dataclass(eq=False)
class _Job:
    info: ModelInfo
    key: tuple[str, str]
    arrived_at: float = field(default_factory=time.monotonic)
    event: threading.Event = field(default_factory=threading.Event)
    synthesizer: WebUISynthesizer | None = None
    error: Exception | None = None


class WebUIModelManager:
    """Own resident models and bounded concurrent synthesis with automatic queueing.

    * At most ``concurrency`` requests are accepted at once (running + waiting).
    * At most ``workers`` of them perform inference simultaneously; whenever
      ``concurrency > workers``, the remaining requests wait automatically until
      an inference slot frees up.
    * At most ``resident_models`` models stay loaded; idle models are evicted LRU.
    * By default waiting jobs are dispatched in arrival order (FIFO), skipping a
      head job only when it cannot currently be admitted (e.g. its model needs
      loading while no resident model is idle).
    * With ``auto_schedule=True``, unresident models are considered only once
      their pending count reaches ``max(2, workers)`` or their oldest waiting
      job has aged >= 20s; candidates rank by ``pending + aging + 0.5 resident
      bonus`` so batches drain with fewer model switches without starving
      small queues. If no candidate qualifies (e.g. startup warmup or an empty
      resident cache), dispatch falls back to arrival order so a free slot
      never stalls.
    * Requests beyond ``concurrency`` raise ConcurrencyFullError.
    """

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        finetuned_dir: str | Path | None = None,
        default_model: str | None = None,
        workers: int = DEFAULT_WORKERS,
        resident_models: int = DEFAULT_RESIDENT_MODELS,
        concurrency: int = DEFAULT_CONCURRENCY,
        auto_schedule: bool = False,
        intra_op_num_threads: int | None = None,
        synthesizer_factory: Callable[[Path], WebUISynthesizer] | None = None,
    ) -> None:
        if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
            raise ValueError(f"workers must be an integer between 1 and {MAX_WORKERS}, got {workers!r}")
        if type(resident_models) is not int or not 1 <= resident_models <= MAX_RESIDENT_MODELS:
            raise ValueError(
                f"resident_models must be an integer between 1 and {MAX_RESIDENT_MODELS}, "
                f"got {resident_models!r}"
            )
        if type(concurrency) is not int or not 1 <= concurrency <= MAX_CONCURRENCY:
            raise ValueError(
                f"concurrency must be an integer between 1 and {MAX_CONCURRENCY}, got {concurrency!r}"
            )
        if concurrency < workers:
            raise ValueError(
                f"concurrency ({concurrency}) must be >= workers ({workers})"
            )
        if type(auto_schedule) is not bool:
            raise ValueError(f"auto_schedule must be a bool, got {auto_schedule!r}")
        self.intra_op_num_threads = resolve_intra_op_threads(intra_op_num_threads).effective
        self.base_dir = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
        self.finetuned_dir = (
            Path(finetuned_dir).expanduser().resolve() if finetuned_dir is not None else FINETUNED_DIR
        )
        self.workers = workers
        self.resident_models = resident_models
        self.concurrency = concurrency
        self.auto_schedule = auto_schedule
        self._synthesizer_factory = synthesizer_factory
        self._lock = threading.RLock()
        self._waiting: deque[_Job] = deque()
        self._models: OrderedDict[tuple[str, str], WebUISynthesizer] = OrderedDict()
        self._running_by_model: dict[tuple[str, str], int] = {}
        self._running = 0
        self._last_used_id: str | None = None
        base_integrity = verify_base_onnx(self.base_dir)
        if base_integrity.missing:
            raise ValueError(
                f"Missing base ONNX shard(s) in {self.base_dir}: "
                + ", ".join(base_integrity.missing)
            )
        initial = resolve_model(default_model, finetuned_dir=self.finetuned_dir, base_dir=self.base_dir)
        self._default_id = initial.id

    @property
    def default_id(self) -> str:
        return self._default_id

    @property
    def active_id(self) -> str:
        with self._lock:
            return self._last_used_id if self._last_used_id is not None else self._default_id

    @property
    def loaded_model_ids(self) -> list[str]:
        with self._lock:
            return [key[0] for key in self._models]

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._waiting)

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
        with self._lock:
            loaded = [key[0] for key in self._models]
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
            "concurrency": self.concurrency,
            "workers": self.workers,
            "resident_models": self.resident_models,
            "auto_schedule": self.auto_schedule,
            "intra_op_threads": self.intra_op_num_threads,
            "available_cpu_threads": available_cpu_threads(),
            "loaded_models": loaded,
            "language_model": {
                "path": str(DEFAULT_LANGUAGE_MODEL_PATH),
                "status": model_status(),
            },
            "model_integrity": verify_model_onnx(info.path, shared_dir=self.base_dir).to_dict(),
        }

    def _fail_waiting_locked(self, key: tuple[str, str], error: Exception) -> None:
        remaining: deque[_Job] = deque()
        for job in self._waiting:
            if job.key == key:
                job.error = error
                job.event.set()
            else:
                remaining.append(job)
        self._waiting = remaining

    def _idle_eviction_candidates_locked(self) -> list[tuple[str, str]]:
        return [key for key in self._models if self._running_by_model.get(key, 0) == 0]

    def _can_admit_locked(self, key: tuple[str, str], counts: Counter) -> bool:
        if key in self._models:
            return True
        if len(self._models) < self.resident_models:
            return True
        return bool(self._idle_eviction_candidates_locked())

    def _admit_locked(self, job: _Job, counts: Counter) -> bool:
        """Load the model if needed and hand a waiting job to a free worker slot."""
        target = job.key
        if target not in self._models:
            if len(self._models) >= self.resident_models:
                idle = self._idle_eviction_candidates_locked()
                without_waiting = [key for key in idle if counts.get(key, 0) == 0]
                evicted_key = (without_waiting or idle)[0]
                evicted = self._models.pop(evicted_key)
                self._running_by_model.pop(evicted_key, None)
                evicted.close()
                del evicted
                gc.collect()
            try:
                if self._synthesizer_factory is None:
                    synthesizer = WebUISynthesizer(
                        target[1], intra_op_num_threads=self.intra_op_num_threads,
                    )
                else:
                    synthesizer = self._synthesizer_factory(target[1])
            except Exception as exc:  # model failed to load: fail its queued jobs, keep serving others
                self._fail_waiting_locked(target, exc)
                return False
            self._models[target] = synthesizer
        else:
            self._models.move_to_end(target)
        self._waiting.remove(job)
        self._running += 1
        self._running_by_model[target] = self._running_by_model.get(target, 0) + 1
        job.synthesizer = self._models[target]
        self._last_used_id = target[0]
        job.event.set()
        return True

    def _dispatch_locked(self) -> None:
        """Admit waiting jobs into free worker slots using FIFO or auto scheduling."""
        while self._running < self.workers and self._waiting:
            counts = Counter(job.key for job in self._waiting)
            first_index: dict[tuple[str, str], int] = {}
            oldest_wait: dict[tuple[str, str], float] = {}
            for index, job in enumerate(self._waiting):
                first_index.setdefault(job.key, index)
                wait = time.monotonic() - job.arrived_at
                oldest_wait[job.key] = max(oldest_wait.get(job.key, 0.0), wait)

            if self.auto_schedule:
                boost = {
                    key: min(AUTO_SCHEDULE_MAX_AGING, int(wait // AUTO_SCHEDULE_AGING_SECONDS))
                    for key, wait in oldest_wait.items()
                }
                threshold = max(2, self.workers)
                candidates = [
                    key for key in counts
                    if key in self._models
                    or counts[key] >= threshold
                    or boost[key] >= AUTO_SCHEDULE_MIN_WAIT_BOOST_FOR_UNRESIDENT
                ]
                if not candidates:
                    # Liveness fallback: never leave a free slot with no admissible
                    # job (e.g. startup warmup or a single request on an empty cache).
                    candidates = list(counts)
                candidates.sort(key=lambda key: (
                    -(counts[key] + boost[key] + (AUTO_SCHEDULE_RESIDENT_BONUS if key in self._models else 0.0)),
                    0 if key in self._models else 1,
                    first_index[key],
                ))
                job = None
                for key in candidates:
                    if not self._can_admit_locked(key, counts):
                        continue
                    job = next(j for j in self._waiting if j.key == key)
                    break
            else:
                job = next(
                    (j for j in self._waiting if self._can_admit_locked(j.key, counts)),
                    None,
                )

            if job is None:
                return
            self._admit_locked(job, counts)

    @contextmanager
    def use(self, name: str | None = None) -> Iterator[tuple[str, WebUISynthesizer]]:
        """Queue a request for a model and yield its synthesizer once admitted."""
        info = self._resolve(name)
        key = (info.id, str(info.path))
        job = _Job(info=info, key=key)
        with self._lock:
            if self._running + len(self._waiting) >= self.concurrency:
                raise ConcurrencyFullError(
                    f"Concurrency limit reached ({self.concurrency} requests); please retry later"
                )
            self._waiting.append(job)
            self._dispatch_locked()
        job.event.wait()
        if job.error is not None:
            raise job.error
        synthesizer = job.synthesizer
        if synthesizer is None:
            raise RuntimeError("Request was not scheduled")
        try:
            yield info.id, synthesizer
        finally:
            with self._lock:
                self._running -= 1
                remaining = self._running_by_model.get(key, 1) - 1
                if remaining > 0:
                    self._running_by_model[key] = remaining
                else:
                    self._running_by_model.pop(key, None)
                self._dispatch_locked()

    def warmup(self, name: str | None = None) -> float:
        """Run one short inference on the default model to initialize ONNX sessions.

        Uses the same scheduling path as real requests so the model becomes
        resident before the server starts accepting traffic. Returns elapsed seconds.
        """
        started = time.perf_counter()
        options = WebUIOptions(speaker=0, language="chinese", seed=DEFAULT_SEED)
        with self.use(name) as (_, synthesizer):
            synthesizer.synthesize(WARMUP_TEXT, options)
            if synthesizer.reference_audio_supported:
                rate = synthesizer.core.config.sample_rate
                samples = int(rate * WARMUP_REFERENCE_SECONDS)
                t = np.arange(samples, dtype=np.float32) / rate
                tone = (0.1 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
                synthesizer.core.embed_reference(tone, sample_rate=rate)
        return time.perf_counter() - started
