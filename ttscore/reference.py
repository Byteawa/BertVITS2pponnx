"""Reference-audio voice cloning: linear log-spectrogram + ReferenceEncoder ONNX."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .audio import read_wav, resample

MAX_REFERENCE_SECONDS = 30.0


def normalize_reference_weights(count: int, weights: Sequence[float] | None = None) -> list[float]:
    """Validate per-clip reference weights and normalize them to sum to one."""
    if count < 1:
        raise ValueError("Expected at least one reference audio clip")
    if weights is None:
        return [1.0 / count] * count
    values = [float(weight) for weight in weights]
    if len(values) != count:
        raise ValueError(f"Expected {count} reference weights (one per clip), got {len(values)}")
    if any(not math.isfinite(weight) or weight < 0 for weight in values):
        raise ValueError("Reference weights must be finite and nonnegative")
    total = sum(values)
    if total <= 0:
        raise ValueError("Reference weights must have a positive sum")
    return [weight / total for weight in values]


def blend_reference_embeddings(
    embeddings: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Return the normalized weighted sum of [1, channels, 1] reference embeddings."""
    items = [np.asarray(embedding, dtype=np.float32) for embedding in embeddings]
    normalized = normalize_reference_weights(len(items), weights)
    reference = items[0]
    if reference.ndim != 3 or reference.shape[0] != 1 or reference.shape[2] != 1:
        raise ValueError(f"Reference embeddings must have shape (1, channels, 1), got {reference.shape}")
    result = np.zeros(reference.shape, dtype=np.float32)
    for embedding, weight in zip(items, normalized, strict=True):
        if embedding.shape != reference.shape:
            raise ValueError(
                f"Reference embedding shapes differ: {embedding.shape} vs {reference.shape}"
            )
        if weight > 0:
            result += embedding * np.float32(weight)
    return result


def log_linear_spectrogram(waveform: np.ndarray, audio_config: dict) -> np.ndarray:
    """Match old SpecExtractor (torch.stft magnitude + log clamp) using only NumPy.

    Returns float32 [1, frames, n_fft // 2 + 1] ready for reference_encoder.onnx.
    """
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if x.size == 0:
        raise ValueError("Reference audio is empty")
    if not np.isfinite(x).all():
        raise ValueError("Reference audio contains non-finite samples")
    if bool(audio_config.get("center", False)):
        raise ValueError("Unsupported audio config: center=True")
    n_fft = int(audio_config["n_fft"])
    win_length = int(audio_config["win_length"])
    hop_length = int(audio_config["hop_length"])
    pad = int(audio_config.get("pad", 0))
    pad_mode = str(audio_config.get("pad_mode", "reflect"))
    if win_length != n_fft:
        raise ValueError("Unsupported audio config: win_length must equal n_fft")

    if pad > 0:
        if pad_mode == "reflect" and x.size <= pad:
            raise ValueError(f"Reference audio too short (need more than {pad} samples)")
        x = np.pad(x, (pad, pad), mode=pad_mode)
    if x.size < n_fft:
        raise ValueError(f"Reference audio too short (need at least {n_fft} samples)")
    frames = 1 + (x.size - n_fft) // hop_length

    # torch.hann_window defaults to periodic=True.
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length, dtype=np.float32) / win_length)
    framed = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop_length][:frames] * window
    spectrum = np.fft.rfft(framed, n=n_fft, axis=1)
    real = spectrum.real.astype(np.float32)
    imag = spectrum.imag.astype(np.float32)
    magnitude = np.sqrt(real * real + imag * imag + np.float32(1e-6))
    log_spec = np.log(np.maximum(magnitude, np.float32(1e-5))).astype(np.float32)
    return log_spec[None, :, :]


def reference_embedding(
    sessions,
    waveform: np.ndarray,
    sample_rate: int,
    *,
    audio_config: dict,
    target_rate: int,
    channels: int,
) -> np.ndarray:
    """Encode a mono reference waveform into the [1, channels, 1] conditioning tensor."""
    wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        raise ValueError("Reference audio is empty")
    if not np.isfinite(wave).all():
        raise ValueError("Reference audio contains non-finite samples")
    rate = int(sample_rate)
    if rate <= 0:
        raise ValueError("Reference sample rate must be positive")
    if wave.size / rate > MAX_REFERENCE_SECONDS + 1e-6:
        raise ValueError(f"Reference audio must be at most {MAX_REFERENCE_SECONDS:.0f} seconds")
    if rate != target_rate:
        wave = resample(wave, rate, target_rate)
    spec = log_linear_spectrogram(wave, audio_config)
    mask = np.ones((1, spec.shape[1]), dtype=np.float32)
    g = np.asarray(sessions.run("reference_encoder", {"spec": spec, "mask": mask})[0], dtype=np.float32)
    if g.size != int(channels):
        raise RuntimeError(f"reference_encoder returned {g.size} values, expected {channels}")
    return g.reshape(1, int(channels), 1)


def load_reference_embedding(
    core,
    source: str | Path | bytes | np.ndarray,
    *,
    sample_rate: int | None = None,
) -> np.ndarray:
    """Read a WAV path/bytes (or take float samples + sample_rate) and encode it."""
    if isinstance(source, np.ndarray):
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing a waveform array")
        waveform, rate = source, int(sample_rate)
    else:
        waveform, rate = read_wav(source)
    return reference_embedding(
        core.sessions, waveform, rate,
        audio_config=core.config.audio,
        target_rate=core.config.sample_rate,
        channels=core.speakers.channels,
    )
