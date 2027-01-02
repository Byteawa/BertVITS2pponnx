"""Reference audio mode helpers: mode parsing, reference scanning and >64 warning."""

from __future__ import annotations

import argparse
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from tests._helpers import write_tone_wav, write_wav

from ttsserver.server import (
    AUTO_MODE_MAX_CLIP_WARN,
    ReferenceScan,
    SpeechService,
    _reference_mode,
    _report_reference_scan,
    scan_reference_aliases,
)


class ReferenceModeParsingTests(unittest.TestCase):
    def test_mode_aliases_and_case(self) -> None:
        self.assertEqual(_reference_mode("d"), "default")
        self.assertEqual(_reference_mode(" D "), "default")
        self.assertEqual(_reference_mode("default"), "default")
        self.assertEqual(_reference_mode("a"), "auto")
        self.assertEqual(_reference_mode("AUTO"), "auto")
        self.assertEqual(_reference_mode("s"), "strict")
        self.assertEqual(_reference_mode("Strict"), "strict")

    def test_invalid_mode_rejected(self) -> None:
        with self.assertRaises(argparse.ArgumentTypeError):
            _reference_mode("nope")
        with self.assertRaises(argparse.ArgumentTypeError):
            _reference_mode("")

    def test_service_allow_reference_by_mode(self) -> None:
        dummy = SimpleNamespace()
        for mode, expected in (("default", True), ("auto", True), ("strict", False)):
            service = SpeechService(dummy, reference_mode=mode)
            self.assertEqual(service.allow_reference, expected, mode)
            self.assertEqual(service._reference_aliases, {})


class ReferenceScanTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bv2refscan_")
        self.tmp = Path(self._tmp.name)
        self.refs = self.tmp / "refs"
        self.refs.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_duration_boundaries_and_invalid_files(self) -> None:
        write_wav(self.refs / "short4.wav", 4.0)
        write_wav(self.refs / "short5.wav", 5.0)
        write_wav(self.refs / "good6.wav", 6.0)
        write_tone_wav(self.refs / "tone29.wav", 29.0)
        write_wav(self.refs / "long30.wav", 30.0)
        write_wav(self.refs / "long31.wav", 31.0)
        (self.refs / "broken.wav").write_bytes(b"not a wav")
        (self.refs / "notes.txt").write_text("ignored", encoding="utf-8")
        write_wav(self.refs / ".hidden.wav", 6.0)

        scan = scan_reference_aliases(self.refs, reserved={"base", "tts-1"})

        self.assertEqual([name for name, _ in scan.aliases], ["base-good6", "base-tone29"])
        self.assertTrue(all(path.is_absolute() for _, path in scan.aliases))

        reasons = dict(scan.skipped)
        self.assertIn("too short", reasons["short4.wav"])
        self.assertIn("too short", reasons["short5.wav"])
        self.assertIn("too long", reasons["long30.wav"])
        self.assertIn("too long", reasons["long31.wav"])
        self.assertIn("invalid WAV", reasons["broken.wav"])
        # non-WAV, hidden files are ignored silently (not even reported as skipped)
        self.assertNotIn("notes.txt", reasons)
        self.assertNotIn(".hidden.wav", reasons)

    def test_reserved_names_collide_and_are_skipped(self) -> None:
        write_wav(self.refs / "taken.wav", 6.0)
        write_wav(self.refs / "free.wav", 6.0)
        scan = scan_reference_aliases(self.refs, reserved={"base-TAKEN", "tts-1"})
        self.assertEqual([name for name, _ in scan.aliases], ["base-free"])
        reasons = dict(scan.skipped)
        self.assertIn("alias collision: base-taken", reasons["taken.wav"])

    def test_uppercase_extension_is_accepted(self) -> None:
        write_wav(self.refs / "Voice.WAV", 6.0)
        scan = scan_reference_aliases(self.refs)
        self.assertEqual([name for name, _ in scan.aliases], ["base-Voice"])

    def test_missing_directory_is_empty(self) -> None:
        self.assertEqual(scan_reference_aliases(self.tmp / "missing"), ReferenceScan())
        self.assertEqual(scan_reference_aliases(self.tmp / "missing").alias_names, ())


class ReferenceWarningTests(unittest.TestCase):
    def make_service(self, count: int, skipped=()):
        aliases = tuple((f"base-c{index:02d}", Path(f"c{index:02d}.wav")) for index in range(count))
        return SimpleNamespace(
            reference_mode="auto",
            reference_scan=ReferenceScan(aliases=aliases, skipped=tuple(skipped)),
        )

    def test_more_than_64_clips_prints_bilingual_yellow_warning(self) -> None:
        stream = io.StringIO()
        with redirect_stderr(stream):
            _report_reference_scan(self.make_service(AUTO_MODE_MAX_CLIP_WARN + 1))
        text = stream.getvalue()
        zh = [line for line in text.splitlines() if "不建议这样做" in line]
        en = [line for line in text.splitlines() if "not recommended" in line]
        self.assertEqual(len(zh), 1, text)
        self.assertEqual(len(en), 1, text)
        self.assertIn(f"{AUTO_MODE_MAX_CLIP_WARN + 1} 个可用参考音频", zh[0])
        self.assertIn(f">{AUTO_MODE_MAX_CLIP_WARN}", zh[0])
        self.assertIn(f"{AUTO_MODE_MAX_CLIP_WARN + 1} 个 base 别名", zh[0])
        self.assertIn(f"{AUTO_MODE_MAX_CLIP_WARN + 1} eligible reference clips", en[0])
        self.assertIn(f">{AUTO_MODE_MAX_CLIP_WARN}", en[0])

    def test_exactly_64_clips_does_not_warn(self) -> None:
        stream = io.StringIO()
        with redirect_stderr(stream):
            _report_reference_scan(self.make_service(AUTO_MODE_MAX_CLIP_WARN))
        self.assertEqual(stream.getvalue(), "")

    def test_skipped_files_are_logged_and_non_auto_modes_are_quiet(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            _report_reference_scan(self.make_service(1, skipped=[("bad.wav", "invalid WAV")]))
        self.assertIn("Skipping reference audio bad.wav: invalid WAV", out.getvalue())
        self.assertEqual(err.getvalue(), "")

        for mode in ("default", "strict"):
            service = SimpleNamespace(
                reference_mode=mode,
                reference_scan=ReferenceScan(aliases=(("base-a", Path("a.wav")),), skipped=(("bad.wav", "x"),)),
            )
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                _report_reference_scan(service)
            self.assertEqual(out.getvalue(), "", mode)
            self.assertEqual(err.getvalue(), "", mode)


if __name__ == "__main__":
    unittest.main()
