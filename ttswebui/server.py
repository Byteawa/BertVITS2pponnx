"""Single-page WebUI server using only the Python standard library."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ttscore import FINETUNED_DIR
from ttswebui.engine import (
    DEFAULT_MAX_QUEUE,
    MAX_QUEUE,
    DEFAULT_RESIDENT_MODELS,
    DEFAULT_WORKERS,
    MAX_REQUEST_BYTES,
    MAX_RESIDENT_MODELS,
    MAX_WORKERS,
    REFERENCES_DIR,
    QueueFullError,
    WebUIModelManager,
    WebUIOptions,
    list_reference_files,
    resolve_reference_file,
)

INDEX_PATH = Path(__file__).resolve().parent / "index.html"


class WebUIHandler(BaseHTTPRequestHandler):
    manager: WebUIModelManager

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_not_found(self) -> None:
        """Answer unknown paths and evict stale service workers from older apps on this origin."""
        body = json.dumps({"error": "Not found"}).encode("utf-8")
        self.send_response(404)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Clear-Site-Data", '"cache", "storage", "executionContexts"')
        self.end_headers()
        self.wfile.write(body)

    def _read_payload(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("Invalid request body length")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _handle_reference_file(self, query: str) -> None:
        params = parse_qs(query)
        name = (params.get("name") or [""])[0]
        try:
            path = resolve_reference_file(name)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=404)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path in ("/", "/index.html"):
            body = INDEX_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/health":
            params = parse_qs(parsed.query)
            name = (params.get("model") or [None])[0]
            try:
                payload = self.manager.health(name)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json(payload)
        elif parsed.path == "/api/models":
            self._send_json({
                "dir": str(self.manager.finetuned_dir),
                "base_dir": str(self.manager.base_dir),
                "default": self.manager.default_id,
                "active": self.manager.active_id,
                "models": self.manager.list_models(),
            })
        elif parsed.path == "/api/references":
            self._send_json({"dir": str(REFERENCES_DIR), "files": list_reference_files()})
        elif parsed.path == "/api/reference":
            self._handle_reference_file(parsed.query)
        else:
            self._send_not_found()

    def do_POST(self) -> None:
        if self.path not in ("/api/synthesize", "/api/stream"):
            self._send_not_found()
            return
        try:
            payload = self._read_payload()
            text = payload.get("text", "")
            options = WebUIOptions.from_payload(payload)
            requested = payload.get("model")
            with self.manager.use(requested) as (model_id, synthesizer):
                if self.path == "/api/synthesize":
                    self._handle_full(synthesizer, model_id, text, options)
                else:
                    self._handle_stream(synthesizer, model_id, text, options)
        except QueueFullError as exc:
            message = str(exc)
            if self.path == "/api/stream":
                self._send_json({"type": "error", "message": message}, status=429)
            else:
                self._send_json({"error": message}, status=429)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            message = str(exc)
            if self.path == "/api/stream":
                self._send_json({"type": "error", "message": message}, status=400)
            else:
                self._send_json({"error": message}, status=400)
        except Exception as exc:
            sys.stderr.write(f"Synthesis error: {type(exc).__name__}: {exc}\n")
            try:
                if self.path == "/api/stream":
                    self._send_json({"type": "error", "message": str(exc)}, status=500)
                else:
                    self._send_json({"error": str(exc)}, status=500)
            except OSError:
                pass

    def _handle_full(self, synthesizer, model_id: str, text: str, options: WebUIOptions) -> None:
        waveform = synthesizer.synthesize(text, options)
        rate = synthesizer.core.config.sample_rate
        pcm = np.rint(np.clip(waveform, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        header = (
            b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm))
        )
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(header) + len(pcm)))
        self.send_header("X-Sample-Rate", str(rate))
        self.send_header("X-Model-Id", quote(model_id))
        self.end_headers()
        self.wfile.write(header + pcm)

    def _handle_stream(self, synthesizer, model_id: str, text: str, options: WebUIOptions) -> None:
        chunks = synthesizer.iter_chunks(text, options)
        rate = synthesizer.core.config.sample_rate
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Sample-Rate", str(rate))
        self.send_header("X-Model-Id", quote(model_id))
        self.end_headers()

        def send_event(payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        total = 0
        try:
            for index, chunk in enumerate(chunks):
                pcm = np.rint(np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                total += chunk.size
                send_event({
                    "type": "chunk", "index": index, "samples": chunk.size,
                    "pcm16_base64": base64.b64encode(pcm).decode("ascii"),
                })
            send_event({
                "type": "done", "sample_rate": rate, "samples": total,
                "model": model_id, "notice": synthesizer.reference_notice,
            })
        except OSError:
            return  # client disconnected; stop synthesizing further segments
        except Exception as exc:
            sys.stderr.write(f"Streaming error: {type(exc).__name__}: {exc}\n")
            try:
                send_event({"type": "error", "message": str(exc)})
            except OSError:
                pass


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    model_dir: str | Path | None = None,
    *,
    finetuned_dir: str | Path | None = None,
    default_model: str | None = None,
    workers: int = DEFAULT_WORKERS,
    resident_models: int = DEFAULT_RESIDENT_MODELS,
    max_queue: int = DEFAULT_MAX_QUEUE,
) -> ThreadingHTTPServer:
    manager = WebUIModelManager(
        model_dir=model_dir,
        finetuned_dir=finetuned_dir,
        default_model=default_model,
        workers=workers,
        resident_models=resident_models,
        max_queue=max_queue,
    )
    handler = type("BoundWebUIHandler", (WebUIHandler,), {"manager": manager})
    return ThreadingHTTPServer((host, port), handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BertVITS2pp single-page WebUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-dir", default=None, help="Direct path to the base model directory")
    parser.add_argument(
        "--finetuned-dir", default=str(FINETUNED_DIR),
        help="Folder containing fine-tuned model subfolders (default: finetuned/)",
    )
    parser.add_argument("--model", default=None, help="Initial model ID/display name ('base' or a fine-tuned folder)")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"Maximum concurrent synthesis requests (1..{MAX_WORKERS}, default {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--resident-models", type=int, default=DEFAULT_RESIDENT_MODELS,
        help=(
            f"Maximum models kept loaded in memory (1..{MAX_RESIDENT_MODELS}, "
            f"default {DEFAULT_RESIDENT_MODELS})"
        ),
    )
    parser.add_argument(
        "--max-queue", type=int, default=DEFAULT_MAX_QUEUE,
        help=(
            f"Maximum waiting requests before returning HTTP 429 "
            f"(1..{MAX_QUEUE}, default {DEFAULT_MAX_QUEUE})"
        ),
    )
    args = parser.parse_args(argv)
    try:
        server = create_server(
            args.host, args.port, args.model_dir,
            finetuned_dir=args.finetuned_dir, default_model=args.model,
            workers=args.workers, resident_models=args.resident_models, max_queue=args.max_queue,
        )
    except ValueError as exc:
        raise SystemExit(f"Cannot start WebUI: {exc}") from exc
    print(
        f"WebUI listening on http://{args.host}:{args.port} "
        f"(workers={args.workers}, resident_models={args.resident_models}, max_queue={args.max_queue})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
