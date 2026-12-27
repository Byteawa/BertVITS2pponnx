"""Encode float32 waveforms into OpenAI speech response formats using PyAV.

All six formats (mp3/opus/aac/flac/wav/pcm) are encoded in-process with the
FFmpeg libraries bundled in PyAV, matching the parent project's format mapping.
"""

from __future__ import annotations

from io import BytesIO

import av
import numpy as np

PCM_SAMPLE_RATE = 24000
# name -> (muxer, media_type, requested sample rate or None to keep the model rate)
FORMATS = {
    "mp3": ("mp3", "audio/mpeg", None),
    "opus": ("opus", "audio/ogg", 48000),
    "aac": ("adts", "audio/aac", None),
    "flac": ("flac", "audio/flac", None),
    "wav": ("wav", "audio/wav", None),
    "pcm": ("s16le", "application/octet-stream", PCM_SAMPLE_RATE),
}


class AudioEncodingError(ValueError):
    """Raised when a requested output format cannot be produced."""


def encode_audio(
    waveform: np.ndarray,
    sample_rate: int,
    response_format: str,
) -> tuple[bytes, str]:
    """Return (audio bytes, media type) for the requested response_format."""
    if response_format not in FORMATS:
        raise AudioEncodingError(f"Unsupported response_format: {response_format}")
    data = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if sample_rate <= 0:
        raise AudioEncodingError("Invalid sample rate")

    muxer, media_type, output_rate = FORMATS[response_format]
    rate = output_rate or sample_rate
    # PyAV 19 expects a 2D (channels, samples) array for packed sample formats.
    frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = int(sample_rate)
    buffer = BytesIO()
    try:
        with av.open(buffer, mode="w", format=muxer) as container:
            stream = container.add_stream(container.default_audio_codec, rate=rate)
            stream.cctx.layout = "mono"
            container.mux(stream.encode(frame))
            container.mux(stream.encode())
    except av.AVError as exc:
        raise AudioEncodingError(f"Failed to encode {response_format}: {exc}") from exc
    return buffer.getvalue(), media_type
