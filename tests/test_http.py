"""HTTP integration on ephemeral ports: /v1 service and WebUI handlers with fake ONNX."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from tests._helpers import FakeSynthesizer, http_request, make_manager, serve, write_tone_wav

from ttsserver.server import scan_reference_aliases, SpeechHandler, SpeechServer, SpeechService
from ttswebui.server import WebUIHandler


class QuietSpeechHandler(SpeechHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


class QuietWebUIHandler(WebUIHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        pass


def make_speech_server(service: SpeechService) -> SpeechServer:
    server = SpeechServer(("127.0.0.1", 0), service)
    server.RequestHandlerClass = QuietSpeechHandler
    return server


def make_webui_server(manager) -> ThreadingHTTPServer:
    handler = type("BoundQuietWebUIHandler", (QuietWebUIHandler,), {"manager": manager})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    return server


def make_service(manager, **overrides) -> SpeechService:
    kwargs = dict(speaker="0", language="auto", api_key="", reference_mode="default")
    kwargs.update(overrides)
    return SpeechService(manager, **kwargs)


def header(headers: dict, name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


class SpeechServerHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bv2http_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_v1_models_structure_and_auto_aliases(self) -> None:
        refs = self.tmp / "refs"
        refs.mkdir()
        clip_path = write_tone_wav(refs / "refclip.wav", 6.0)
        recordings: list = []

        def factory(path):
            return FakeSynthesizer(path, recordings=recordings)

        manager, *_ = make_manager(self.tmp, workers=1, resident_models=2, concurrency=2, factory=factory)
        scan = scan_reference_aliases(refs, reserved={"tts-1", "base", "ft_a", "ft_b"})
        self.assertEqual([name for name, _ in scan.aliases], ["base-refclip"])
        service = make_service(manager, reference_mode="auto", reference_scan=scan)
        server = make_speech_server(service)
        with serve(server) as base:
            status, _, body = http_request(f"{base}/v1/models")
            self.assertEqual(status, 200)
            payload = json.loads(body)
            self.assertEqual(payload["object"], "list")
            data = payload["data"]
            self.assertEqual([item["id"] for item in data], ["tts-1", "base", "ft_a", "ft_b", "base-refclip"])
            for item in data:
                self.assertEqual(item["object"], "model")
                self.assertIsInstance(item["created"], int)
                self.assertEqual(item["owned_by"], "local")
            self.assertEqual(data[-1]["created"], int(clip_path.stat().st_mtime))

            # Alias request injects the mounted reference clip and uses the base model.
            status, headers, body = http_request(
                f"{base}/v1/audio/speech", method="POST",
                payload={"model": "base-refclip", "input": "hi", "voice": "alloy", "response_format": "wav"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(header(headers, "Content-Type"), "audio/wav")
            self.assertTrue(body.startswith(b"RIFF"))
            self.assertEqual(len(recordings), 1)
            model_dir, text, options = recordings[0]
            self.assertEqual(Path(model_dir).name, "models")
            self.assertEqual(text, "hi")
            self.assertEqual(len(options.reference_clips), 1)
            self.assertEqual(options.reference_clips[0].weight, 1.0)
            self.assertEqual(options.reference_clips[0].name, "refclip.wav")

            # Alias plus inline reference fields is rejected.
            status, _, body = http_request(
                f"{base}/v1/audio/speech", method="POST",
                payload={"model": "base-refclip", "input": "hi", "voice": "alloy", "reference_audio": "AAAA"},
            )
            self.assertEqual(status, 400)
            error = json.loads(body)["error"]
            self.assertEqual(error["param"], "reference_audio")
            self.assertIn("already carries its own reference audio", error["message"])
            self.assertEqual(error["type"], "invalid_request_error")

            # reference_weights without reference_audio is still a protocol-level 400.
            status, _, body = http_request(
                f"{base}/v1/audio/speech", method="POST",
                payload={"model": "base-refclip", "input": "hi", "voice": "alloy", "reference_weights": [1.0]},
            )
            self.assertEqual(status, 400)
            self.assertEqual(json.loads(body)["error"]["param"], "reference_weights")

    def test_v1_strict_rejects_reference_fields_and_has_no_aliases(self) -> None:
        manager, *_ = make_manager(self.tmp, workers=1, resident_models=1, concurrency=2)
        service = make_service(manager, reference_mode="strict")
        server = make_speech_server(service)
        with serve(server) as base:
            status, _, body = http_request(f"{base}/v1/models")
            ids = [item["id"] for item in json.loads(body)["data"]]
            self.assertEqual(ids, ["tts-1", "base", "ft_a", "ft_b"])

            for field, value in (("reference_audio", "AAAA"), ("reference_weights", [1.0])):
                status, _, body = http_request(
                    f"{base}/v1/audio/speech", method="POST",
                    payload={"model": "tts-1", "input": "hi", "voice": "alloy", field: value},
                )
                self.assertEqual(status, 400)
                error = json.loads(body)["error"]
                self.assertEqual(error["param"], field)
                self.assertEqual(error["message"], f"Extra inputs are not permitted: {field}")

            status, headers, body = http_request(
                f"{base}/v1/audio/speech", method="POST",
                payload={"model": "tts-1", "input": "hi", "voice": "alloy", "response_format": "wav"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(header(headers, "Content-Type"), "audio/wav")
            self.assertTrue(body.startswith(b"RIFF"))

    def test_v1_auth_errors_and_unknown_routes(self) -> None:
        manager, *_ = make_manager(self.tmp, workers=1, resident_models=1, concurrency=2)
        service = make_service(manager, api_key="secret-key")
        server = make_speech_server(service)
        with serve(server) as base:
            status, _, body = http_request(f"{base}/v1/models")
            self.assertEqual(status, 401)
            error = json.loads(body)["error"]
            self.assertEqual(error["code"], "invalid_api_key")
            self.assertEqual(error["type"], "invalid_request_error")

            status, _, _ = http_request(f"{base}/v1/models", headers={"Authorization": "Bearer wrong"})
            self.assertEqual(status, 401)

            auth = {"Authorization": "Bearer secret-key"}
            status, _, _ = http_request(f"{base}/v1/models", headers=auth)
            self.assertEqual(status, 200)

            status, _, body = http_request(f"{base}/v1/unknown", headers=auth)
            self.assertEqual(status, 404)
            self.assertEqual(json.loads(body)["error"]["code"], "not_found")

            status, _, body = http_request(
                f"{base}/v1/audio/speech", method="POST", headers=auth,
                payload={"model": "missing-model", "input": "hi", "voice": "alloy"},
            )
            self.assertEqual(status, 404)
            self.assertEqual(json.loads(body)["error"]["code"], "model_not_found")

            request = urllib.request.Request(
                f"{base}/v1/audio/speech", data=b"{",
                headers={"Content-Type": "application/json", **auth}, method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(request, timeout=10)
            self.assertEqual(ctx.exception.code, 400)
            error = json.loads(ctx.exception.read())["error"]
            self.assertEqual(error["code"], "invalid_json")

    def test_v1_concurrency_full_returns_429(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def factory(path):
            return FakeSynthesizer(path, enter=entered, release=release)

        manager, *_ = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=1, factory=factory
        )
        server = make_speech_server(make_service(manager))
        result: dict = {}
        with serve(server) as base:
            payload = {"model": "tts-1", "input": "hi", "voice": "alloy", "response_format": "wav"}

            def first_request():
                result["first"] = http_request(f"{base}/v1/audio/speech", method="POST", payload=payload)

            thread = threading.Thread(target=first_request, daemon=True)
            thread.start()
            self.assertTrue(entered.wait(10), "first request never entered synthesis")

            status, _, body = http_request(f"{base}/v1/audio/speech", method="POST", payload=payload)
            self.assertEqual(status, 429)
            self.assertEqual(json.loads(body)["error"]["code"], "concurrency_full")

            release.set()
            thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result["first"][0], 200)


class WebUIHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bv2webhttp_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_webui_health_models_and_synthesize(self) -> None:
        manager, base_dir, _ft_dir, _ = make_manager(
            self.tmp, workers=2, resident_models=2, concurrency=2
        )
        server = make_webui_server(manager)
        with serve(server) as base:
            status, _, body = http_request(f"{base}/api/health")
            self.assertEqual(status, 200)
            health = json.loads(body)
            for key in (
                "model", "model_dir", "reference_audio_supported", "reference_dir",
                "available_models", "concurrency", "workers", "resident_models",
                "auto_schedule", "loaded_models", "language_model", "model_integrity",
            ):
                self.assertIn(key, health)
            self.assertEqual(health["model"], "base")
            self.assertEqual(health["concurrency"], 2)
            self.assertEqual(health["workers"], 2)
            self.assertEqual(health["resident_models"], 2)
            self.assertIs(health["auto_schedule"], False)
            self.assertEqual(health["loaded_models"], [])
            self.assertEqual(Path(health["model_dir"]).resolve(), base_dir.resolve())
            self.assertTrue({"base", "ft_a", "ft_b"} <= set(health["available_models"]))

            status, _, body = http_request(f"{base}/api/models")
            self.assertEqual(status, 200)
            models_payload = json.loads(body)
            self.assertEqual(models_payload["default"], "base")
            self.assertEqual(models_payload["active"], "base")
            self.assertEqual([m["id"] for m in models_payload["models"]], ["base", "ft_a", "ft_b"])
            self.assertTrue(all(m["valid"] for m in models_payload["models"]))

            status, headers, body = http_request(f"{base}/")
            self.assertEqual(status, 200)
            self.assertIn("text/html", header(headers, "Content-Type") or "")
            self.assertTrue(body.startswith(b"<!DOCTYPE html>"))

            status, headers, body = http_request(
                f"{base}/api/synthesize", method="POST",
                payload={"text": "你好", "model": "base", "language": "chinese", "seed": 1},
            )
            self.assertEqual(status, 200)
            self.assertEqual(header(headers, "Content-Type"), "audio/wav")
            self.assertEqual(header(headers, "X-Model-Id"), "base")
            self.assertEqual(header(headers, "X-Sample-Rate"), "44100")
            self.assertTrue(body.startswith(b"RIFF"))

            status, _, body = http_request(
                f"{base}/api/synthesize", method="POST", payload={"text": "你好", "model": "nope"},
            )
            self.assertEqual(status, 400)
            self.assertIn("error", json.loads(body))

            status, _, _ = http_request(f"{base}/api/nope")
            self.assertEqual(status, 404)
            status, _, _ = http_request(f"{base}/api/reference?name=..%2FREADME.md")
            self.assertEqual(status, 404)

    def test_webui_concurrency_full_returns_429(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def factory(path):
            return FakeSynthesizer(path, enter=entered, release=release)

        manager, *_ = make_manager(
            self.tmp, workers=1, resident_models=1, concurrency=1, factory=factory
        )
        server = make_webui_server(manager)
        result: dict = {}
        with serve(server) as base:
            payload = {"text": "你好", "model": "base", "language": "chinese", "seed": 1}

            def first_request():
                result["first"] = http_request(f"{base}/api/synthesize", method="POST", payload=payload)

            thread = threading.Thread(target=first_request, daemon=True)
            thread.start()
            self.assertTrue(entered.wait(10), "first request never entered synthesis")

            status, _, body = http_request(f"{base}/api/synthesize", method="POST", payload=payload)
            self.assertEqual(status, 429)
            self.assertIn("error", json.loads(body))

            release.set()
            thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result["first"][0], 200)
            self.assertEqual(header(result["first"][1], "Content-Type"), "audio/wav")


if __name__ == "__main__":
    unittest.main()
