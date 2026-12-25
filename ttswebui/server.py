"""Single-page WebUI server using only the Python standard library."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ttscore import MAX_SEGMENT_CHARS
from ttscore.config import DEFAULT_MODEL_DIR
from ttswebui.engine import (
    REFERENCES_DIR,
    WebUIOptions,
    WebUISynthesizer,
    list_reference_files,
    resolve_reference_file,
)

INDEX_PATH = Path(__file__).resolve().parent / "index.html"
MAX_REQUEST_BYTES = 16 * 1024 * 1024


class WebUIHandler(BaseHTTPRequestHandler):
    synthesizer: WebUISynthesizer
    model_dir: Path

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
            self._send_json({
                "model_dir": str(self.model_dir),
                "sample_rate": self.synthesizer.core.config.sample_rate,
                "max_segment_chars": MAX_SEGMENT_CHARS,
                "reference_audio_supported": self.synthesizer.reference_audio_supported,
                "reference_dir": str(REFERENCES_DIR),
                "notice": self.synthesizer.reference_notice,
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
            if self.path == "/api/synthesize":
                self._handle_full(text, options)
            else:
                self._handle_stream(text, options)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            message = str(exc)
            if self.path == "/api/stream":
                self._send_json({"type": "error", "message": message}, status=400)
            else:
                self._send_json({"error": message}, status=400)
        except Exception as exc:
            sys.stderr.write(f"Synthesis error: {type(exc).__name__}: {exc}\n")
            if self.path == "/api/stream":
                try:
                    self._send_json({"type": "error", "message": str(exc)}, status=500)
                except OSError:
                    pass
            else:
                self._send_json({"error": str(exc)}, status=500)

    def _handle_full(self, text: str, options: WebUIOptions) -> None:
        waveform = self.synthesizer.synthesize(text, options)
        pcm = np.rint(np.clip(waveform, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        import struct
        header = (
            b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, self.synthesizer.core.config.sample_rate,
                                    self.synthesizer.core.config.sample_rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm))
        )
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(header) + len(pcm)))
        self.send_header("X-Sample-Rate", str(self.synthesizer.core.config.sample_rate))
        self.end_headers()
        self.wfile.write(header + pcm)

    def _handle_stream(self, text: str, options: WebUIOptions) -> None:
        chunks = self.synthesizer.iter_chunks(text, options)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        rate = self.synthesizer.core.config.sample_rate
        total = 0
        for index, chunk in enumerate(chunks):
            pcm = np.rint(np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            total += chunk.size
            line = json.dumps({
                "type": "chunk", "index": index, "samples": chunk.size,
                "pcm16_base64": base64.b64encode(pcm).decode("ascii"),
            }) + "\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()
        done = json.dumps({
            "type": "done", "sample_rate": rate, "samples": total,
            "notice": self.synthesizer.reference_notice,
        }, ensure_ascii=False) + "\n"
        self.wfile.write(done.encode("utf-8"))
        self.wfile.flush()


def create_server(host: str = "127.0.0.1", port: int = 8080, model_dir: str | Path | None = None) -> ThreadingHTTPServer:
    directory = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
    synthesizer = WebUISynthesizer(directory)
    handler = type("BoundWebUIHandler", (WebUIHandler,), {"synthesizer": synthesizer, "model_dir": directory})
    return ThreadingHTTPServer((host, port), handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BertVITS2pp single-page WebUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args(argv)
    server = create_server(args.host, args.port, args.model_dir)
    print(f"WebUI listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
