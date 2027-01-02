"""Pure ONNX Runtime synthesis from encoded phone/BERT features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav
from .config import load_config
from .integrity import verify_model_onnx
from .reference import blend_reference_embeddings, reference_embedding
from .sessions import OnnxSessions
from .speaker import SpeakerBank

DEFAULT_SEED = 20261225


@dataclass(frozen=True)
class SynthOptions:
    """Sampling controls; a fixed seed makes synthesis reproducible."""

    noise_scale: float = 0.6
    noise_scale_w: float = 0.8
    length_scale: float = 1.0
    sdp_ratio: float = 0.5
    seed: int | None = DEFAULT_SEED

    def __post_init__(self) -> None:
        if not np.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("length_scale must be positive and finite")
        if min(self.noise_scale, self.noise_scale_w) < 0:
            raise ValueError("noise scales must be nonnegative")
        if not 0 <= self.sdp_ratio <= 1:
            raise ValueError("sdp_ratio must be between 0 and 1")
        if self.seed is not None and not isinstance(self.seed, int):
            raise ValueError("seed must be an integer or None")


def alignment_from_durations(durations: np.ndarray, text_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build [B, 1, T, N] alignment and [B, 1, T] frame mask from durations."""
    duration = np.asarray(durations, dtype=np.float32)
    mask = np.asarray(text_mask, dtype=np.float32)
    duration = duration * mask
    frame_lengths = np.clip(duration.sum((1, 2)), 1, None).astype(np.int64)
    total = int(frame_lengths.max())
    frame_mask = (np.arange(total)[None, None, :] < frame_lengths[:, None, None]).astype(mask.dtype)
    ends = np.cumsum(duration, axis=-1)[:, :, None, :]  # [B, 1, 1, N]
    frames = np.arange(total)[None, None, :, None]  # [1, 1, T, 1]
    alignment = (
        (frames < ends) & (frames >= ends - duration[:, :, None, :])
    ).astype(mask.dtype)
    alignment = alignment * frame_mask[:, :, :, None] * mask[:, :, None, :]
    return alignment, frame_mask


def expand_prior(stats: np.ndarray, alignment: np.ndarray) -> np.ndarray:
    """Expand [B, C, N] phone stats to [B, C, T] using [B, 1, T, N] alignment."""
    return np.asarray(stats, dtype=np.float32) @ np.asarray(alignment, dtype=np.float32).squeeze(1).transpose(0, 2, 1)


class BertVITS2ppCore:
    """Run the exported generator shards on encoded features."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        sessions: OnnxSessions | None = None,
        speakers: SpeakerBank | None = None,
        options: SynthOptions | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.config = load_config(model_dir)
        self.integrity = verify_model_onnx(self.config.model_dir, shared_dir=self.config.shared_dir)
        if self.integrity.missing:
            raise FileNotFoundError(
                f"Missing ONNX shard(s) for model {self.config.model_dir}: "
                + ", ".join(self.integrity.missing)
            )
        if sessions is not None:
            self.sessions = sessions
        else:
            self.sessions = OnnxSessions(
                self.config.model_dir,
                shared_dir=self.config.shared_dir,
                intra_op_num_threads=intra_op_num_threads,
            )
        self.speakers = speakers if speakers is not None else SpeakerBank.from_dir(self.config.model_dir)
        self.options = options if options is not None else SynthOptions()

    def embed_reference(
        self,
        source: str | Path | bytes | np.ndarray,
        *,
        sample_rate: int | None = None,
    ) -> np.ndarray:
        """Encode a reference WAV/waveform into a [1, 512, 1] speaker embedding."""
        if isinstance(source, np.ndarray):
            if sample_rate is None:
                raise ValueError("sample_rate is required when passing a waveform array")
            waveform, rate = source, int(sample_rate)
        else:
            waveform, rate = read_wav(source)
        return reference_embedding(
            self.sessions, waveform, rate,
            audio_config=self.config.audio,
            target_rate=self.config.sample_rate,
            channels=self.speakers.channels,
        )

    def embed_references(
        self,
        sources: str | Path | bytes | Sequence[str | Path | bytes],
        *,
        weights: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Encode one or more reference WAVs and return their weighted [1, 512, 1] embedding."""
        if isinstance(sources, (str, bytes, Path)):
            items: list[str | Path | bytes] = [sources]
        else:
            items = list(sources)
        embeddings = [self.embed_reference(source) for source in items]
        return blend_reference_embeddings(embeddings, weights)

    def synthesize_from_features(
        self,
        phone_ids: np.ndarray,
        bert_features: np.ndarray,
        speaker: int | str = 0,
        *,
        speaker_embedding: np.ndarray | None = None,
        options: SynthOptions | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Synthesize a mono float32 (samples,) waveform from one encoded segment."""
        opts = options if options is not None else self.options
        phones = np.asarray(phone_ids, dtype=np.int64).reshape(-1)
        features = np.asarray(bert_features, dtype=np.float32)
        if phones.ndim != 1 or phones.size < 1:
            raise ValueError("phone_ids must be a nonempty 1-D array")
        if features.shape != (phones.size, self.config.bert_channels):
            raise ValueError(
                f"bert_features must have shape ({phones.size}, {self.config.bert_channels}), got {features.shape}"
            )
        if speaker_embedding is not None:
            g = np.asarray(speaker_embedding, dtype=np.float32).reshape(1, -1, 1)
            if g.shape[1] != self.speakers.channels:
                raise ValueError(f"speaker_embedding must have {self.speakers.channels} channels")
        else:
            g = self.speakers.embedding(speaker)

        generator = rng if rng is not None else np.random.default_rng(opts.seed)
        n = phones.size
        feed_enc = {
            "phone": phones[None],
            "phone_lengths": np.array([n], dtype=np.int64),
            "bert": features[None],
            "g": g,
        }
        x, m_p, logs_p, x_mask = self.sessions.run("enc_p", feed_enc)
        noise_sdp = generator.standard_normal((1, 2, n), dtype=np.float32)
        durations = self.sessions.run("dp", {
            "x": x,
            "x_mask": x_mask,
            "g": g,
            "noise": noise_sdp,
            "sdp_ratio": np.array([opts.sdp_ratio], dtype=np.float32),
            "noise_scale": np.array([opts.noise_scale_w], dtype=np.float32),
            "length_scale": np.array([opts.length_scale], dtype=np.float32),
        })[0]
        attn, frame_mask = alignment_from_durations(durations, x_mask)
        total = attn.shape[2]
        m_p_exp = expand_prior(m_p, attn)
        logs_p_exp = expand_prior(logs_p, attn)
        noise_z = generator.standard_normal((1, m_p_exp.shape[1], total), dtype=np.float32)
        z_p = (m_p_exp + noise_z * np.exp(logs_p_exp) * opts.noise_scale) * frame_mask
        z = self.sessions.run("flow", {
            "z_p": z_p.astype(np.float32),
            "spec_mask": frame_mask.astype(np.float32),
            "g": g,
        })[0]
        audio = self.sessions.run("dec", {
            "z": (z * frame_mask).astype(np.float32),
            "g": g,
        })[0]
        return np.asarray(audio[0, 0], dtype=np.float32)
