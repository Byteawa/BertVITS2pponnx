"""/v1 speech request validation: defaults, boundaries, unknown fields and strict mode."""

from __future__ import annotations

import base64
import unittest

from ttsserver.protocol import (
    ALLOWED_FIELDS,
    MAX_BASE64_BYTES,
    MAX_INPUT_CHARS,
    MAX_SPEED,
    MIN_SPEED,
    ApiError,
    SpeechRequest,
    error_body,
    parse_speech_request,
)


def payload(**overrides):
    body = {"model": "tts-1", "input": "hello", "voice": "alloy"}
    body.update(overrides)
    return body


class SpeechRequestParsingTests(unittest.TestCase):
    def assert_api_error(self, value, *, param: str, status: int = 400, contains: str = "") -> ApiError:
        with self.assertRaises(ApiError) as ctx:
            parse_speech_request(value) if not callable(value) else value()
        error = ctx.exception
        self.assertEqual(error.status, status)
        self.assertEqual(error.param, param)
        if contains:
            self.assertIn(contains, error.message)
        return error

    def test_defaults_and_full_fields(self) -> None:
        request = parse_speech_request(payload())
        self.assertIsInstance(request, SpeechRequest)
        self.assertEqual(request.model, "tts-1")
        self.assertEqual(request.input, "hello")
        self.assertEqual(request.voice, "alloy")
        self.assertEqual(request.response_format, "mp3")
        self.assertEqual(request.speed, 1.0)
        self.assertEqual(request.stream_format, "audio")
        self.assertIsNone(request.language)
        self.assertIsNone(request.exclude_languages)
        self.assertIsNone(request.reference_audio)
        self.assertIsNone(request.reference_weights)

        self.assertEqual(ALLOWED_FIELDS, frozenset({
            "model", "input", "voice", "response_format", "speed", "stream_format",
            "language", "exclude_languages", "reference_audio", "reference_weights",
        }))

    def test_required_fields(self) -> None:
        for field in ("model", "input", "voice"):
            body = payload()
            del body[field]
            self.assert_api_error(body, param=field, contains="Field required")
            self.assert_api_error(payload(**{field: 123}), param=field, contains="must be a string")

    def test_non_object_payload(self) -> None:
        self.assert_api_error(["not", "an", "object"], param=None, contains="JSON object")

    def test_unknown_field_rejected(self) -> None:
        error = self.assert_api_error(payload(extra="x"), param="extra", contains="Extra inputs are not permitted")
        self.assertEqual(error.message, "Extra inputs are not permitted: extra")

    def test_input_length_bounds(self) -> None:
        self.assertEqual(parse_speech_request(payload(input="x")).input, "x")
        self.assertEqual(len(parse_speech_request(payload(input="x" * MAX_INPUT_CHARS)).input), MAX_INPUT_CHARS)
        self.assert_api_error(payload(input=""), param="input", contains="between 1 and 4096")
        self.assert_api_error(payload(input="x" * (MAX_INPUT_CHARS + 1)), param="input")

    def test_response_formats(self) -> None:
        for fmt in ("mp3", "opus", "aac", "flac", "wav", "pcm"):
            self.assertEqual(parse_speech_request(payload(response_format=fmt)).response_format, fmt)
        self.assert_api_error(payload(response_format="ogg"), param="response_format", contains="response_format")

    def test_speed_bounds(self) -> None:
        self.assertEqual(parse_speech_request(payload(speed=MIN_SPEED)).speed, MIN_SPEED)
        self.assertEqual(parse_speech_request(payload(speed=MAX_SPEED)).speed, MAX_SPEED)
        self.assert_api_error(payload(speed=0.24), param="speed", contains=">= 0.25")
        self.assert_api_error(payload(speed=4.01), param="speed", contains="<= 4.0")
        self.assert_api_error(payload(speed="fast"), param="speed", contains="must be a number")
        self.assert_api_error(payload(speed=True), param="speed", contains="must be a number")
        self.assert_api_error(payload(speed=float("nan")), param="speed", contains="finite")

    def test_stream_format_and_language_fields(self) -> None:
        self.assert_api_error(payload(stream_format="sse"), param="stream_format", contains="stream_format='audio'")
        self.assertEqual(parse_speech_request(payload(language=None)).language, None)
        self.assertEqual(parse_speech_request(payload(language="chinese")).language, "chinese")
        self.assert_api_error(payload(language=5), param="language", contains="string or null")

        self.assertIsNone(parse_speech_request(payload(exclude_languages=None)).exclude_languages)
        self.assertEqual(
            parse_speech_request(payload(exclude_languages=[" zh ", "en", " "])).exclude_languages,
            ("zh", "en"),
        )
        self.assert_api_error(payload(exclude_languages="zh"), param="exclude_languages")
        self.assert_api_error(payload(exclude_languages=[1]), param="exclude_languages")

    def test_reference_audio_decoding(self) -> None:
        clip = base64.b64encode(b"riff-data").decode("ascii")
        single = parse_speech_request(payload(reference_audio=clip)).reference_audio
        self.assertEqual(single, (b"riff-data",))
        pair = parse_speech_request(payload(reference_audio=[clip, clip])).reference_audio
        self.assertEqual(pair, (b"riff-data", b"riff-data"))
        self.assertIsNone(parse_speech_request(payload(reference_audio=None)).reference_audio)

        self.assert_api_error(payload(reference_audio=[]), param="reference_audio", contains="at least one")
        self.assert_api_error(payload(reference_audio=5), param="reference_audio", contains="base64 string")
        self.assert_api_error(payload(reference_audio=["!!!"]), param="reference_audio[0]", contains="not valid base64")
        self.assert_api_error(payload(reference_audio=""), param="reference_audio", contains="reference_audio is empty")
        from unittest import mock

        with mock.patch("ttsserver.protocol.MAX_BASE64_BYTES", 4):
            too_big = base64.b64encode(b"12345").decode("ascii")
            self.assert_api_error(payload(reference_audio=too_big), param="reference_audio", contains="exceeds 4 bytes")

    def test_reference_weights_validation(self) -> None:
        clip = base64.b64encode(b"a").decode("ascii")
        weights = parse_speech_request(
            payload(reference_audio=[clip, clip], reference_weights=[0.25, 1.0])
        ).reference_weights
        self.assertEqual(weights, (0.25, 1.0))

        self.assertIsNone(parse_speech_request(payload()).reference_weights)
        self.assert_api_error(payload(reference_weights=[1.0]), param="reference_weights", contains="requires reference_audio")
        self.assert_api_error(payload(reference_audio=clip, reference_weights="x"), param="reference_weights")
        self.assert_api_error(payload(reference_audio=[clip, clip], reference_weights=[1.0]), param="reference_weights", contains="one weight per")
        self.assert_api_error(payload(reference_audio=clip, reference_weights=[-1.0]), param="reference_weights", contains="nonnegative")
        self.assert_api_error(payload(reference_audio=clip, reference_weights=[0.0]), param="reference_weights", contains="positive sum")
        self.assert_api_error(payload(reference_audio=clip, reference_weights=["x"]), param="reference_weights[0]")

    def test_strict_mode_rejects_reference_fields_even_when_null(self) -> None:
        clip = base64.b64encode(b"a").decode("ascii")
        for field, value in (
            ("reference_audio", None),
            ("reference_audio", clip),
            ("reference_weights", None),
            ("reference_weights", [1.0]),
        ):
            body = payload(**{field: value})
            with self.assertRaises(ApiError) as ctx:
                parse_speech_request(body, allow_reference=False)
            error = ctx.exception
            self.assertEqual(error.status, 400)
            self.assertEqual(error.param, field)
            self.assertEqual(error.message, f"Extra inputs are not permitted: {field}")

        standard = parse_speech_request(payload(response_format="wav", speed=1.5), allow_reference=False)
        self.assertEqual(standard.response_format, "wav")
        self.assertIsNone(standard.reference_audio)

    def test_error_body_shape(self) -> None:
        error = ApiError("bad field", param="model", code="model_not_found", status=404)
        body = error.to_dict()
        self.assertEqual(body, {
            "error": {
                "message": "bad field",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }
        })
        self.assertEqual(
            error_body("oops"),
            {"error": {"message": "oops", "type": "invalid_request_error", "param": None, "code": None}},
        )


if __name__ == "__main__":
    unittest.main()
