"""OpenAI-compatible speech request validation and error payloads."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass

MAX_INPUT_CHARS = 4096
MIN_SPEED = 0.25
MAX_SPEED = 4.0
MAX_BASE64_BYTES = 64 * 1024 * 1024

ALLOWED_FIELDS = frozenset({
    "model", "input", "voice", "response_format", "speed", "stream_format",
    "language", "exclude_languages", "reference_audio", "reference_weights",
})
REFERENCE_FIELDS = frozenset({"reference_audio", "reference_weights"})
STRICT_ALLOWED_FIELDS = ALLOWED_FIELDS - REFERENCE_FIELDS
RESPONSE_FORMATS = frozenset({"mp3", "opus", "aac", "flac", "wav", "pcm"})
MODEL_ALIASES = frozenset({"", "tts-1", "tts-1-hd", "gpt-4o-mini-tts"})
DEFAULT_VOICES = frozenset({"", "alloy"})


class ApiError(Exception):
    """An OpenAI-style API error with an HTTP status and optional param/code."""

    def __init__(
        self,
        message: str,
        *,
        param: str | None = None,
        status: int = 400,
        code: str | None = None,
        error_type: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.param = param
        self.status = status
        self.code = code
        self.error_type = error_type

    def to_dict(self) -> dict:
        return error_body(self.message, self.param, status=self.status, code=self.code, error_type=self.error_type)


def error_body(
    message: str,
    param: str | None = None,
    *,
    status: int = 400,
    code: str | None = None,
    error_type: str = "invalid_request_error",
) -> dict:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


@dataclass(frozen=True)
class SpeechRequest:
    model: str
    input: str
    voice: str
    response_format: str = "mp3"
    speed: float = 1.0
    stream_format: str = "audio"
    language: str | None = None
    exclude_languages: tuple[str, ...] | None = None
    reference_audio: tuple[bytes, ...] | None = None
    reference_weights: tuple[float, ...] | None = None


def _number(value: object, field: str, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ApiError(f"{field} must be a number", param=field)
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ApiError(f"{field} must be a finite number", param=field)
    if low is not None and result < low:
        raise ApiError(f"{field} must be >= {low}", param=field)
    if high is not None and result > high:
        raise ApiError(f"{field} must be <= {high}", param=field)
    return result


def _decode_reference(value: object, field: str) -> tuple[bytes, ...]:
    items = value if isinstance(value, list) else [value]
    if not items:
        raise ApiError(f"{field} must contain at least one audio clip", param=field)
    decoded: list[bytes] = []
    for index, item in enumerate(items):
        label = f"{field}[{index}]" if isinstance(value, list) else field
        if not isinstance(item, str):
            raise ApiError(f"{label} must be a base64 string", param=label)
        try:
            raw = base64.b64decode(item, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ApiError(f"{label} is not valid base64", param=label) from exc
        if not raw:
            raise ApiError(f"{label} is empty", param=label)
        if len(raw) > MAX_BASE64_BYTES:
            raise ApiError(f"{label} exceeds {MAX_BASE64_BYTES} bytes", param=label)
        decoded.append(raw)
    return tuple(decoded)


def parse_speech_request(payload: object, *, allow_reference: bool = True) -> SpeechRequest:
    """Validate a JSON object against the OpenAI speech request schema.

    With ``allow_reference=False`` (strict mode) the non-standard cloning fields
    ``reference_audio`` / ``reference_weights`` are rejected as unknown inputs.
    """
    if not isinstance(payload, dict):
        raise ApiError("Request body must be a JSON object")
    allowed = ALLOWED_FIELDS if allow_reference else STRICT_ALLOWED_FIELDS
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ApiError(f"Extra inputs are not permitted: {', '.join(unknown)}", param=unknown[0])

    for field in ("model", "input", "voice"):
        if field not in payload:
            raise ApiError(f"Field required: {field}", param=field)
        if not isinstance(payload[field], str):
            raise ApiError(f"{field} must be a string", param=field)

    text = payload["input"]
    if not 1 <= len(text) <= MAX_INPUT_CHARS:
        raise ApiError(
            f"input must be between 1 and {MAX_INPUT_CHARS} characters",
            param="input",
        )

    response_format = payload.get("response_format", "mp3")
    if response_format not in RESPONSE_FORMATS:
        raise ApiError(
            f"response_format must be one of {', '.join(sorted(RESPONSE_FORMATS))}",
            param="response_format",
        )

    speed = _number(payload.get("speed", 1.0), "speed", low=MIN_SPEED, high=MAX_SPEED)

    stream_format = payload.get("stream_format", "audio")
    if stream_format != "audio":
        raise ApiError("Only stream_format='audio' is supported", param="stream_format")

    language = payload.get("language")
    if language is not None and not isinstance(language, str):
        raise ApiError("language must be a string or null", param="language")

    exclude = payload.get("exclude_languages")
    exclude_langs: tuple[str, ...] | None = None
    if exclude is not None:
        if not isinstance(exclude, list) or not all(isinstance(item, str) for item in exclude):
            raise ApiError("exclude_languages must be a list of strings or null", param="exclude_languages")
        exclude_langs = tuple(item.strip() for item in exclude if item.strip())

    raw_refs = payload.get("reference_audio")
    references = _decode_reference(raw_refs, "reference_audio") if raw_refs is not None else None

    raw_weights = payload.get("reference_weights")
    weights: tuple[float, ...] | None = None
    if raw_weights is not None:
        if not isinstance(raw_weights, list):
            raise ApiError("reference_weights must be a list of numbers or null", param="reference_weights")
        weights = tuple(_number(item, f"reference_weights[{index}]") for index, item in enumerate(raw_weights))
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ApiError(
                "reference_weights must be nonnegative with a positive sum",
                param="reference_weights",
            )
        if references is None:
            raise ApiError(
                "reference_weights requires reference_audio",
                param="reference_weights",
            )
        if len(weights) != len(references):
            raise ApiError(
                "reference_weights must have one weight per reference_audio clip",
                param="reference_weights",
            )

    return SpeechRequest(
        model=payload["model"],
        input=text,
        voice=payload["voice"],
        response_format=response_format,
        speed=speed,
        stream_format=stream_format,
        language=language,
        exclude_languages=exclude_langs,
        reference_audio=references,
        reference_weights=weights,
    )
