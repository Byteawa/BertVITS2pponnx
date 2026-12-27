"""OpenAI-compatible /v1 speech server backed by the pure ONNX Runtime core."""

from .audio import AudioEncodingError, encode_audio
from .protocol import ApiError, SpeechRequest, error_body, parse_speech_request

__all__ = [
    "ApiError",
    "AudioEncodingError",
    "SpeechRequest",
    "encode_audio",
    "error_body",
    "parse_speech_request",
]
