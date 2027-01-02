"""Thread-count resolution, clamping warnings and pass-through checks."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest import mock

from tests._helpers import make_manager

import ttscore.config as core_config


class ThreadResolutionTests(unittest.TestCase):
    def test_none_keeps_ort_automatic(self) -> None:
        resolution = core_config.resolve_intra_op_threads(None)
        self.assertIsNone(resolution.effective)
        self.assertFalse(resolution.clamped)
        self.assertEqual(resolution.available, core_config.available_cpu_threads())
        self.assertEqual(resolution.log_value, "auto")
        self.assertIsNone(core_config.thread_clamp_warning(resolution, "[CLI]"))

    def test_positive_value_within_capacity_is_used_as_is(self) -> None:
        with mock.patch.object(core_config, "available_cpu_threads", return_value=8):
            resolution = core_config.resolve_intra_op_threads(3)
        self.assertEqual(resolution.effective, 3)
        self.assertFalse(resolution.clamped)
        self.assertEqual(resolution.log_value, "3")
        self.assertIsNone(core_config.thread_clamp_warning(resolution, "[CLI]"))

    def test_exact_capacity_is_not_clamped(self) -> None:
        with mock.patch.object(core_config, "available_cpu_threads", return_value=8):
            resolution = core_config.resolve_intra_op_threads(8)
        self.assertEqual(resolution.effective, 8)
        self.assertFalse(resolution.clamped)

    def test_excess_value_clamps_to_available_with_bilingual_warning(self) -> None:
        with mock.patch.object(core_config, "available_cpu_threads", return_value=8):
            resolution = core_config.resolve_intra_op_threads(32)
        self.assertTrue(resolution.clamped)
        self.assertEqual(resolution.requested, 32)
        self.assertEqual(resolution.effective, 8)
        self.assertEqual(resolution.log_value, "8")
        warning = core_config.thread_clamp_warning(resolution, "[API]")
        self.assertIsNotNone(warning)
        zh, en = warning
        self.assertIn("[API] 指定线程数 32", zh)
        self.assertIn("可用逻辑线程数 8", zh)
        self.assertIn("已按最大值 8 启动", zh)
        self.assertIn("[API] requested threads 32", en)
        self.assertIn("available logical CPUs 8", en)
        self.assertIn("starting with 8", en)

    def test_invalid_values_are_rejected(self) -> None:
        for value in (0, -1, True, False, 1.5, "4"):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    core_config.resolve_intra_op_threads(value)

    def test_available_cpu_threads_is_at_least_one(self) -> None:
        with mock.patch.object(core_config.os, "cpu_count", return_value=None):
            self.assertEqual(core_config.available_cpu_threads(), 1)
        with mock.patch.object(core_config.os, "cpu_count", return_value=0):
            self.assertEqual(core_config.available_cpu_threads(), 1)


class ThreadPassThroughTests(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile
        from pathlib import Path

        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_manager_stores_and_reports_effective_threads(self) -> None:
        with mock.patch.object(core_config, "available_cpu_threads", return_value=4), \
                mock.patch("ttswebui.engine.available_cpu_threads", return_value=4):
            manager, *_ = make_manager(self.tmp, intra_op_num_threads=2)
            self.assertEqual(manager.intra_op_num_threads, 2)
            health = manager.health()
            self.assertEqual(health["intra_op_threads"], 2)
            self.assertEqual(health["available_cpu_threads"], 4)

    def test_manager_clamps_excess_threads(self) -> None:
        with mock.patch.object(core_config, "available_cpu_threads", return_value=4):
            manager, *_ = make_manager(self.tmp / "clamp", intra_op_num_threads=64)
        self.assertEqual(manager.intra_op_num_threads, 4)

    def test_manager_default_and_invalid_threads(self) -> None:
        manager, *_ = make_manager(self.tmp / "auto")
        self.assertIsNone(manager.intra_op_num_threads)
        self.assertIsNone(manager.health()["intra_op_threads"])
        for bad in (0, -2):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    make_manager(self.tmp / f"bad{bad}", intra_op_num_threads=bad)

    def test_cli_parser_accepts_threads(self) -> None:
        from ttscli.main import build_parser

        parser = build_parser()
        self.assertIsNone(parser.parse_args(["hi"]).threads)
        self.assertEqual(parser.parse_args(["hi", "--threads", "3"]).threads, 3)

    def test_cli_warns_and_clamps_before_running(self) -> None:
        import ttscli.main as cli

        stream = io.StringIO()
        with mock.patch.object(core_config, "available_cpu_threads", return_value=2), \
                mock.patch.object(cli, "BertVITS2ppCore", side_effect=ValueError("stop")), \
                redirect_stderr(stream):
            with self.assertRaises(SystemExit):
                # --list-models exits early without touching threads; use a normal run.
                cli.main(["hi", "--threads", "99"])
        output = stream.getvalue()
        # The warning is printed only when stderr is not redirected through a tty;
        # plain text is still written when redirected.
        self.assertIn("指定线程数 99", output)
        self.assertIn("requested threads 99", output)

    def test_server_parsers_expose_threads(self) -> None:
        import argparse

        import ttsserver.server as api_server
        import ttswebui.server as webui_server

        # Patch parse_args to capture the constructed parser without starting a server.
        captured: list[argparse.ArgumentParser] = []
        real_parse_args = argparse.ArgumentParser.parse_args

        def fake_parse(self, args=None, namespace=None):
            captured.append(self)
            raise SystemExit(0)

        with mock.patch.object(argparse.ArgumentParser, "parse_args", fake_parse):
            for module, argv in ((webui_server, []), (api_server, [])):
                with self.assertRaises(SystemExit):
                    module.main(argv)
        for parser in captured:
            option = next((a for a in parser._actions if "--threads" in a.option_strings), None)
            self.assertIsNotNone(option)
            self.assertEqual(option.dest, "threads")
            self.assertIsNone(option.default)


if __name__ == "__main__":
    unittest.main()
