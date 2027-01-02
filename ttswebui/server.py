"""Single-page WebUI server using only the Python standard library."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ttscore import FINETUNED_DIR, resolve_intra_op_threads, thread_clamp_warning
from ttscore.integrity import verify_base_onnx
from ttscore.frontend.tokenizer.gpt_sovits_tokenizer import (
    DEFAULT_LANGUAGE_MODEL_PATH,
    model_status,
)
from ttswebui.engine import (
    DEFAULT_CONCURRENCY,
    DEFAULT_RESIDENT_MODELS,
    DEFAULT_WORKERS,
    MAX_CONCURRENCY,
    MAX_REQUEST_BYTES,
    MAX_RESIDENT_MODELS,
    MAX_WORKERS,
    REFERENCES_DIR,
    ConcurrencyFullError,
    WebUIModelManager,
    WebUIOptions,
    list_reference_files,
    resolve_reference_file,
)

INDEX_PATH = Path(__file__).resolve().parent / "index.html"


def language_model_warning() -> str | None:
    """Return a startup warning when the optional auto-mode language model is unusable."""
    status = model_status()
    if status == "ok":
        return None
    path = DEFAULT_LANGUAGE_MODEL_PATH
    if status == "missing":
        return (
            f"[WebUI] 语言识别模型缺失：{path}；"
            "language=auto 将回退到轻量版 lid.176.ftz（识别精度略低）。"
            "运行 `python ttscli/main.py --download-language-model` 下载并校验完整版。"
        )
    return (
        f"[WebUI] 语言识别模型 SHA-256 校验失败：{path}；"
        "已拒绝使用该文件，language=auto 将回退到轻量版 lid.176.ftz（识别精度略低）。"
        "运行 `python ttscli/main.py --download-language-model` 重新下载。"
    )


def report_model_integrity(integrity) -> None:
    """Print red startup warnings for ONNX SHA-256 mismatches (never refuses startup)."""
    for item in integrity.mismatches:
        _write_red_stderr(
            f"[WebUI] 模型 ONNX 文件 SHA-256 校验失败（仅警告，继续使用）："
            f"{item.filename}（{item.path}）；期望 {item.expected}，实际 {item.actual}"
        )


def _is_loopback(host: str) -> bool:
    return host in {"localhost", "::1"} or host.startswith("127.")


def report_public_bind_warning(host: str, port: int) -> None:
    """Warn in red when binding beyond loopback (WebUI has no authentication)."""
    if _is_loopback(host):
        return
    _write_red_stderr(
        f"[WebUI] 警告：正在绑定非本机地址 {host}:{port}，当前 WebUI 无鉴权；"
        "能访问该端口的任何人都可以调用合成接口并查看模型/参考文件信息。"
        "建议仅绑定 127.0.0.1，或通过防火墙 / 带鉴权的反向代理限制访问。"
    )


def _write_colored_stderr(message: str, code: int = 31) -> None:
    """Print a warning in color on a terminal (plain text when stderr is redirected)."""
    if sys.stderr.isatty():
        if os.name == "nt":
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                handle = kernel32.GetStdHandle(-12)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            except Exception:
                pass
        message = f"\x1b[{code}m{message}\x1b[0m"
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def _write_red_stderr(message: str) -> None:
    _write_colored_stderr(message, 31)


def _write_yellow_stderr(message: str) -> None:
    _write_colored_stderr(message, 33)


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
        if self.path != "/api/synthesize":
            self._send_not_found()
            return
        try:
            payload = self._read_payload()
            text = payload.get("text", "")
            options = WebUIOptions.from_payload(payload)
            requested = payload.get("model")
            with self.manager.use(requested) as (model_id, synthesizer):
                self._handle_synthesize(synthesizer, model_id, text, options)
        except ConcurrencyFullError as exc:
            self._send_json({"error": str(exc)}, status=429)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            sys.stderr.write(f"Synthesis error: {type(exc).__name__}: {exc}\n")
            try:
                self._send_json({"error": str(exc)}, status=500)
            except OSError:
                pass

    def _handle_synthesize(self, synthesizer, model_id: str, text: str, options: WebUIOptions) -> None:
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


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    model_dir: str | Path | None = None,
    *,
    finetuned_dir: str | Path | None = None,
    default_model: str | None = None,
    workers: int = DEFAULT_WORKERS,
    resident_models: int = DEFAULT_RESIDENT_MODELS,
    concurrency: int = DEFAULT_CONCURRENCY,
    auto_schedule: bool = False,
    intra_op_num_threads: int | None = None,
) -> ThreadingHTTPServer:
    report_public_bind_warning(host, port)
    manager = WebUIModelManager(
        model_dir=model_dir,
        finetuned_dir=finetuned_dir,
        default_model=default_model,
        workers=workers,
        resident_models=resident_models,
        concurrency=concurrency,
        auto_schedule=auto_schedule,
        intra_op_num_threads=intra_op_num_threads,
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
        help=f"Maximum simultaneous inference requests (1..{MAX_WORKERS}, default {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--resident-models", type=int, default=DEFAULT_RESIDENT_MODELS,
        help=(
            f"Maximum models kept loaded in memory (1..{MAX_RESIDENT_MODELS}, "
            f"default {DEFAULT_RESIDENT_MODELS})"
        ),
    )
    parser.add_argument(
        "--concurrency", type=int, default=DEFAULT_CONCURRENCY,
        help=(
            f"Maximum concurrent requests including auto-queued ones "
            f"(1..{MAX_CONCURRENCY}, must be >= workers, default {DEFAULT_CONCURRENCY})"
        ),
    )
    parser.add_argument(
        "--auto-schedule", action="store_true",
        help="Enable batch-aware automatic model scheduling instead of arrival-order (FIFO) dispatch",
    )
    parser.add_argument(
        "--threads", type=int, default=None, metavar="N",
        help=(
            "ONNX Runtime intra-op threads (positive integer); omit for ORT automatic. "
            "Values above the logical CPU count warn in yellow and start at the logical CPU count"
        ),
    )
    args = parser.parse_args(argv)
    warning = language_model_warning()
    if warning is not None:
        _write_red_stderr(warning)
    try:
        thread_resolution = resolve_intra_op_threads(args.threads)
    except ValueError as exc:
        raise SystemExit(f"Cannot start WebUI: {exc}") from exc
    thread_warning = thread_clamp_warning(thread_resolution, "[WebUI]")
    if thread_warning is not None:
        for line in thread_warning:
            _write_yellow_stderr(line)
    try:
        server = create_server(
            args.host, args.port, args.model_dir,
            finetuned_dir=args.finetuned_dir, default_model=args.model,
            workers=args.workers, resident_models=args.resident_models,
            concurrency=args.concurrency, auto_schedule=args.auto_schedule,
            intra_op_num_threads=thread_resolution.effective,
        )
    except ValueError as exc:
        raise SystemExit(f"Cannot start WebUI: {exc}") from exc
    manager = server.RequestHandlerClass.manager
    report_model_integrity(verify_base_onnx(manager.base_dir))
    try:
        warmup_seconds = manager.warmup()
    except Exception as exc:
        _write_red_stderr(f"[WebUI] ONNX 预热失败，服务未启动：{exc}")
        server.server_close()
        return 1
    print(
        f"WebUI listening on http://{args.host}:{args.port} "
        f"(concurrency={args.concurrency}, workers={args.workers}, "
        f"resident_models={args.resident_models}, "
        f"auto_schedule={'on' if args.auto_schedule else 'off'}, "
        f"threads={thread_resolution.log_value}, warmup={warmup_seconds:.2f}s)",
        flush=True,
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
