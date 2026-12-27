"""OpenAI-compatible /v1 speech server backed by the pure ONNX Runtime core."""

from .audio import AudioEncodingError, encode_audio, find_ffmpeg
from .protocol import ApiError, SpeechRequest, error_body, parse_speech_request

__all__ = [
    "ApiError",
    "AudioEncodingError",
    "SpeechRequest",
    "encode_audio",
    "error_body",
    "find_ffmpeg",
    "parse_speech_request",
]
