"""Minimal WAV I/O and resampling using only stdlib + numpy."""

from __future__ import annotations

import struct
import wave
from io import BytesIO
from pathlib import Path

import numpy as np


def read_wav(source: str | Path | bytes, *, target_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Read a PCM WAV as mono float32 (samples,) and its sample rate."""
    stream = BytesIO(source) if isinstance(source, bytes) else Path(source)
    try:
        with wave.open(stream if isinstance(source, bytes) else str(stream), "rb") as wav:
            rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as exc:
        label = "<bytes>" if isinstance(source, bytes) else str(stream)
        raise ValueError(f"Unsupported or invalid WAV file: {label} ({exc})") from exc
    raw = frames
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        bytes24 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = bytes24[:, 0] | (bytes24[:, 1] << 8) | (bytes24[:, 2] << 16)
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        samples = ints.astype(np.float32) / 8388608.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width: {width} bytes")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    elif channels != 1:
        raise ValueError(f"Invalid channel count: {channels}")
    if target_rate is not None and target_rate != rate:
        samples = resample(samples, rate, target_rate)
        rate = target_rate
    return samples.astype(np.float32), rate


def write_wav(path: str | Path, waveform: np.ndarray, sample_rate: int) -> None:
    """Write a mono float32 waveform as 16-bit PCM WAV."""
    data = np.asarray(waveform, dtype=np.float32).reshape(-1)
    pcm = np.clip(data, -1.0, 1.0)
    pcm = np.rint(pcm * 32767.0).astype("<i2")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())


def resample(waveform: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    """Linear-interpolation resampling for mono float32 waveforms."""
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if rate == target_rate:
        return samples
    if rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if samples.size == 0:
        return samples
    ratio = target_rate / rate
    out_len = max(1, int(round(samples.size * ratio)))
    positions = np.arange(out_len, dtype=np.float64) / ratio
    return np.interp(positions, np.arange(samples.size, dtype=np.float64), samples).astype(np.float32)


class StreamingWavWriter:
    """Write a mono 16-bit PCM WAV incrementally when the total length is unknown."""

    _PLACEHOLDER = 0xFFFFFFFF

    def __init__(self, path: str | Path, sample_rate: int) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self.samples = 0
        self._file = destination.open("wb")
        header = (
            b"RIFF" + struct.pack("<I", self._PLACEHOLDER) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, self.sample_rate, self.sample_rate * 2, 2, 16)
            + b"data" + struct.pack("<I", self._PLACEHOLDER)
        )
        self._file.write(header)

    def write(self, waveform: np.ndarray) -> None:
        data = np.asarray(waveform, dtype=np.float32).reshape(-1)
        pcm = np.rint(np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
        self._file.write(pcm.tobytes())
        self.samples += pcm.size

    def close(self) -> None:
        if self._file.closed:
            return
        data_size = self.samples * 2
        if data_size >= self._PLACEHOLDER:
            raise ValueError("Streamed WAV exceeded 4 GB")
        self._file.seek(4)
        self._file.write(struct.pack("<I", 36 + data_size))
        self._file.seek(40)
        self._file.write(struct.pack("<I", data_size))
        self._file.close()

    def __enter__(self) -> StreamingWavWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
