"""PyAV encoding for the six OpenAI response formats."""

from __future__ import annotations

import io
import unittest

import av
import numpy as np

from ttsserver.audio import FORMATS, PCM_SAMPLE_RATE, AudioEncodingError, encode_audio

EXPECTED_MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "application/octet-stream",
}


def make_waveform(rate: int = 44100, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(rate * seconds), dtype=np.float32) / rate
    return (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


class AudioEncodingTests(unittest.TestCase):
    def test_six_formats_headers_and_media_types(self) -> None:
        waveform = make_waveform()
        magics = {
            "opus": b"OggS",
            "flac": b"fLaC",
            "wav": b"RIFF",
        }
        for fmt, media_type in EXPECTED_MEDIA_TYPES.items():
            with self.subTest(fmt=fmt):
                body, got_media = encode_audio(waveform, 44100, fmt)
                self.assertEqual(got_media, media_type)
                self.assertEqual(FORMATS[fmt][1], media_type)
                self.assertGreater(len(body), 100)
                if fmt in magics:
                    self.assertTrue(body.startswith(magics[fmt]), f"{fmt} magic")
                if fmt == "aac":
                    # ADTS sync word (0xFFF) at the start of the first frame.
                    self.assertEqual(body[0], 0xFF)
                    self.assertEqual(body[1] & 0xF0, 0xF0)
                if fmt == "mp3":
                    self.assertTrue(body.startswith(b"ID3") or (body[0] == 0xFF), "mp3 frame/ID3")

    def test_decoded_duration_and_sample_rate(self) -> None:
        rate = 44100
        waveform = make_waveform(rate, 1.0)
        for fmt in ("mp3", "opus", "aac", "flac", "wav"):
            with self.subTest(fmt=fmt):
                body, _ = encode_audio(waveform, rate, fmt)
                with av.open(io.BytesIO(body)) as container:
                    stream = container.streams.audio[0]
                    stream_rate = stream.rate or stream.codec_context.sample_rate
                    samples = sum(frame.samples for frame in container.decode(stream))
                duration = samples / stream_rate
                self.assertAlmostEqual(duration, 1.0, delta=0.2, msg=f"{fmt} duration={duration}")
                if fmt == "opus":
                    self.assertEqual(stream_rate, 48000)
                else:
                    self.assertEqual(stream_rate, rate)

    def test_pcm_is_raw_24k_s16le(self) -> None:
        body, media = encode_audio(make_waveform(), 44100, "pcm")
        self.assertEqual(media, "application/octet-stream")
        self.assertEqual(PCM_SAMPLE_RATE, 24000)
        # Raw mono s16le at 24 kHz: 2 bytes per sample
        self.assertEqual(len(body) % 2, 0)
        seconds = len(body) / (2 * PCM_SAMPLE_RATE)
        self.assertAlmostEqual(seconds, 1.0, delta=0.05)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(AudioEncodingError):
            encode_audio(make_waveform(), 44100, "ogg")
        with self.assertRaises(AudioEncodingError):
            encode_audio(make_waveform(), 0, "wav")
        self.assertIsInstance(AudioEncodingError("x"), ValueError)


if __name__ == "__main__":
    unittest.main()
