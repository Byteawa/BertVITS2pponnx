"""Encode float32 waveforms into OpenAI speech response formats.

WAV and PCM are generated with only stdlib + numpy. Optional compressed formats
(mp3/opus/aac/flac) use an external ffmpeg executable when one is available.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import numpy as np

from ttscore.audio import resample

PCM_SAMPLE_RATE = 24000
NATIVE_FORMATS = frozenset({"wav", "pcm"})
# name -> (muxer, media_type, requested sample rate or None to keep the model rate)
FORMATS = {
    "mp3": ("mp3", "audio/mpeg", None),
    "opus": ("opus", "audio/ogg", 48000),
    "aac": ("adts", "audio/aac", None),
    "flac": ("flac", "audio/flac", None),
    "wav": ("wav", "audio/wav", None),
    "pcm": ("s16le", "application/octet-stream", PCM_SAMPLE_RATE),
}
LOCAL_FFMPEG = Path(__file__).resolve().parent.parent / "runtime" / "ffmpeg" / "bin"


class AudioEncodingError(ValueError):
    """Raised when a requested output format cannot be produced."""


def find_ffmpeg(explicit: str | None = None) -> str | None:
    """Resolve an optional ffmpeg executable without ever downloading anything."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise AudioEncodingError(f"ffmpeg executable not found: {explicit}")
        return str(path.resolve())
    found = shutil.which("ffmpeg")
    if found:
        return found
    for name in ("ffmpeg.exe", "ffmpeg"):
        candidate = LOCAL_FFMPEG / name
        if candidate.is_file():
            return str(candidate)
    return None


def _pcm16(waveform: np.ndarray) -> bytes:
    data = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return np.rint(data * 32767.0).astype("<i2").tobytes()


def _wav_bytes(waveform: np.ndarray, sample_rate: int) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(_pcm16(waveform))
    return buffer.getvalue()


def encode_audio(
    waveform: np.ndarray,
    sample_rate: int,
    response_format: str,
    *,
    ffmpeg: str | None = None,
) -> tuple[bytes, str]:
    """Return (audio bytes, media type) for the requested response_format."""
    if response_format not in FORMATS:
        raise AudioEncodingError(f"Unsupported response_format: {response_format}")
    data = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if sample_rate <= 0:
        raise AudioEncodingError("Invalid sample rate")

    muxer, media_type, output_rate = FORMATS[response_format]
    rate = output_rate or sample_rate
    samples = resample(data, int(sample_rate), rate) if rate != sample_rate else data

    if response_format == "wav":
        return _wav_bytes(samples, rate), media_type
    if response_format == "pcm":
        return _pcm16(samples), media_type

    executable = find_ffmpeg(ffmpeg)
    if executable is None:
        raise AudioEncodingError(
            f"response_format='{response_format}' requires ffmpeg; "
            "install ffmpeg, pass --ffmpeg, or use 'wav' / 'pcm'"
        )
    command = [
        executable, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "wav", "-i", "pipe:0",
        "-f", muxer, "-ar", str(rate), "pipe:1",
    ]
    try:
        result = subprocess.run(
            command, input=_wav_bytes(samples, rate),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
    except OSError as exc:
        raise AudioEncodingError(f"Failed to run ffmpeg: {exc}") from exc
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise AudioEncodingError(f"ffmpeg failed to encode {response_format}: {detail or 'no output'}")
    return result.stdout, media_type
