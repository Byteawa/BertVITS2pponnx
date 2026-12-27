"""OpenAI-compatible /v1 speech server using only the standard library + ONNX Runtime."""

from __future__ import annotations

import argparse
import base64
import json
import secrets
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttscore.audio import read_wav  # noqa: E402
from ttscore.frontend.tokenizer.gpt_sovits_tokenizer import (  # noqa: E402
    DEFAULT_LANGUAGE_MODEL_PATH,
    model_status,
)
from ttscore.integrity import verify_base_onnx  # noqa: E402
from ttswebui.engine import (  # noqa: E402
    DEFAULT_CONCURRENCY,
    DEFAULT_RESIDENT_MODELS,
    DEFAULT_WORKERS,
    MAX_REQUEST_BYTES,
    ConcurrencyFullError,
    ReferenceClip,
    WebUIModelManager,
    WebUIOptions,
    WebUISynthesizer,
)
from .audio import AudioEncodingError, encode_audio, find_ffmpeg  # noqa: E402
from .protocol import (  # noqa: E402
    DEFAULT_VOICES,
    MODEL_ALIASES,
    ApiError,
    SpeechRequest,
    error_body,
    parse_speech_request,
)


def _red_stderr(message: str) -> None:
    """Write a red warning to stderr (ANSI 31 when attached to a terminal)."""
    stream = sys.stderr
    use_color = hasattr(stream, "isatty") and stream.isatty()
    if use_color and sys.platform == "win32":
        import ctypes
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            use_color = False
    text = f"\x1b[31m{message}\x1b[0m\n" if use_color else f"{message}\n"
    stream.write(text)
    stream.flush()


def _is_loopback(host: str) -> bool:
    return host in {"localhost", "::1"} or host.startswith("127.")


def _pcm16_base64(waveform: np.ndarray) -> str:
    data = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return base64.b64encode(np.rint(data * 32767.0).astype("<i2").tobytes()).decode("ascii")


class SpeechService:
    """Resolve models/voices and run synthesis on top of WebUIModelManager."""

    def __init__(
        self,
        manager: WebUIModelManager,
        *,
        speaker: str = "0",
        language: str = "auto",
        exclude_languages: tuple[str, ...] = (),
        api_key: str = "",
        ffmpeg: str | None = None,
    ) -> None:
        self.manager = manager
        self.default_voice = speaker
        self.language = language
        self.exclude_languages = tuple(exclude_languages)
        self.api_key = api_key
        self.ffmpeg = ffmpeg

    def check_auth(self, authorization: str | None) -> None:
        if not self.api_key:
            return
        supplied = (authorization or "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(supplied, self.api_key):
            raise ApiError("Invalid API key", status=401, code="invalid_api_key")

    def list_models(self) -> dict:
        created = int(time.time())
        data = [{"id": "tts-1", "object": "model", "created": created, "owned_by": "local"}]
        for item in self.manager.list_models():
            if not item.get("valid"):
                continue
            path = Path(item.get("path", ""))
            mtime = int(path.stat().st_mtime) if path.is_file() else created
            data.append({
                "id": item["id"],
                "object": "model",
                "created": mtime,
                "owned_by": "local",
            })
        return {"object": "list", "data": data}

    def _resolve_model(self, model: str) -> str:
        if model in MODEL_ALIASES:
            return self.manager.default_id
        try:
            return self.manager._resolve(model).id
        except (ValueError, FileNotFoundError) as exc:
            raise ApiError(f"Unknown model '{model}'.", param="model", status=404, code="model_not_found") from exc

    def _resolve_voice(self, voice: str, synthesizer: WebUISynthesizer) -> str:
        selected = self.default_voice if voice in DEFAULT_VOICES else voice
        try:
            synthesizer.core.speakers.resolve(selected)
        except ValueError as exc:
            raise ApiError(str(exc), param="voice") from exc
        return selected

    def _reference_clips(self, req: SpeechRequest) -> tuple[ReferenceClip, ...]:
        assert req.reference_audio is not None
        clips: list[ReferenceClip] = []
        for index, raw in enumerate(req.reference_audio):
            waveform, rate = read_wav(raw)
            if waveform.size == 0:
                raise ApiError(
                    f"reference_audio[{index}] contains no samples",
                    param="reference_audio",
                )
            weight = 1.0 if req.reference_weights is None else req.reference_weights[index]
            clips.append(ReferenceClip(
                pcm16=_pcm16_base64(waveform),
                sample_rate=rate,
                weight=weight,
                name=f"reference[{index}]",
            ))
        return tuple(clips)

    def synthesize(self, req: SpeechRequest) -> tuple[bytes, str]:
        model = req.model
        voice = req.voice
        if voice and not voice.startswith("voice:") and ":" in voice:
            model, voice = voice.split(":", 1)
        model_id = self._resolve_model(model)
        language = req.language or self.language
        exclude = req.exclude_languages if req.exclude_languages is not None else self.exclude_languages

        try:
            with self.manager.use(model_id) as (_, synthesizer):
                speaker = self._resolve_voice(voice, synthesizer)
                options = WebUIOptions(
                    speaker=speaker,
                    language=language,
                    exclude_languages=exclude,
                    length_scale=1.0 / req.speed,
                    reference_clips=self._reference_clips(req) if req.reference_audio is not None else (),
                )
                waveform = synthesizer.synthesize(req.input, options)
                sample_rate = synthesizer.core.config.sample_rate
        except ApiError:
            raise
        except ValueError as exc:
            raise ApiError(str(exc)) from exc

        try:
            return encode_audio(waveform, sample_rate, req.response_format, ffmpeg=self.ffmpeg)
        except AudioEncodingError as exc:
            raise ApiError(str(exc), param="response_format", code="unsupported_response_format") from exc


class SpeechServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: SpeechService) -> None:
        self.service = service
        super().__init__(address, SpeechHandler)


class SpeechHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "BertVITS2pp-ONNX"
    server: SpeechServer

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write("[api] %s - %s\n" % (self.address_string(), format % args))
        sys.stderr.flush()

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_audio(self, body: bytes, media_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, error: ApiError) -> None:
        self.close_connection = True
        self._send_json(error.status, error.to_dict())

    def _handle(self, method: str) -> None:
        path = self.path.split("?", 1)[0]
        try:
            service = self.server.service
            service.check_auth(self.headers.get("Authorization"))
            if method == "GET" and path == "/v1/models":
                self._send_json(200, service.list_models())
                return
            if method == "POST" and path == "/v1/audio/speech":
                length_raw = self.headers.get("Content-Length")
                try:
                    length = int(length_raw or "0")
                except ValueError as exc:
                    raise ApiError("Invalid Content-Length") from exc
                if length <= 0 or length > MAX_REQUEST_BYTES:
                    raise ApiError(
                        f"Content-Length must be between 1 and {MAX_REQUEST_BYTES}",
                        status=413 if length > MAX_REQUEST_BYTES else 400,
                    )
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ApiError("Invalid JSON body", code="invalid_json") from exc
                req = parse_speech_request(payload)
                body, media_type = service.synthesize(req)
                self._send_audio(body, media_type)
                return
            raise ApiError(f"Not Found: {method} {path}", status=404, code="not_found")
        except ApiError as exc:
            self._fail(exc)
        except ConcurrencyFullError as exc:
            self._fail(ApiError(str(exc), status=429, code="concurrency_full"))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._fail(ApiError(f"Internal server error: {exc}", status=500, code="internal_error"))

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")


def build_service(args: argparse.Namespace) -> SpeechService:
    ffmpeg = find_ffmpeg(args.ffmpeg)
    excluded = tuple(part.strip() for part in args.exclude_languages if part.strip())
    manager = WebUIModelManager(
        model_dir=args.model_dir,
        finetuned_dir=args.finetuned_dir,
        default_model=args.default_model or None,
        workers=args.workers,
        resident_models=args.resident_models,
        concurrency=args.concurrency,
    )
    return SpeechService(
        manager,
        speaker=args.speaker,
        language=args.language,
        exclude_languages=excluded,
        api_key=args.api_key,
        ffmpeg=ffmpeg,
    )


def _startup_warnings(model_dir: str | None = None) -> None:
    integrity = verify_base_onnx(model_dir)
    for item in integrity.mismatches:
        _red_stderr(
            f"[API] 模型 ONNX 文件 SHA-256 校验失败（仅警告，继续使用）: "
            f"{item.filename} expected={item.expected} actual={item.actual}"
        )
    status = model_status()
    if status != "ok":
        detail = "缺失" if status == "missing" else "SHA-256 校验失败"
        _red_stderr(
            f"[API] 语言识别模型{detail}: {DEFAULT_LANGUAGE_MODEL_PATH}；"
            "language=auto 将警告并回退轻量版 lid.176.ftz，"
            "可用 ttscli/main.py --download-language-model 显式下载校验。"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttsserver", description="OpenAI-compatible /v1 speech server (ONNX)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Listening port (default 8000)")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key; required for non-loopback hosts")
    parser.add_argument("--default-model", default="", help="Default model ID when model is tts-1 or omitted (default base)")
    parser.add_argument("--model-dir", default=None, help="Base model directory (default models)")
    parser.add_argument("--finetuned-dir", default=None, help="Fine-tuned models directory (default finetuned)")
    parser.add_argument("--speaker", default="0", help="Speaker ID or name bound to voice 'alloy' (default 0)")
    parser.add_argument("--language", default="auto", help="Default language or 'auto' (default auto)")
    parser.add_argument("--exclude-languages", nargs="*", default=(), help="Languages excluded in auto mode")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"Maximum simultaneous inference requests (default {DEFAULT_WORKERS})")
    parser.add_argument("--resident-models", type=int, default=DEFAULT_RESIDENT_MODELS,
                        help=f"Resident models (default {DEFAULT_RESIDENT_MODELS})")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"Maximum concurrent requests including auto-queued ones (must be >= workers, default {DEFAULT_CONCURRENCY})")
    parser.add_argument("--ffmpeg", default=None, help="Optional ffmpeg executable for mp3/opus/aac/flac")
    args = parser.parse_args(argv)

    try:
        if not _is_loopback(args.host) and not args.api_key:
            raise ValueError("Refusing to start on a public address without --api-key")
        service = build_service(args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        _red_stderr(f"[API] Cannot start server: {exc}")
        return 1

    _startup_warnings(args.model_dir)
    try:
        warmup_seconds = service.manager.warmup()
    except Exception as exc:
        _red_stderr(f"[API] ONNX 预热失败，服务未启动：{exc}")
        return 1
    formats = "wav, pcm, mp3, opus, aac, flac" if service.ffmpeg else "wav, pcm (pass --ffmpeg for mp3/opus/aac/flac)"
    print(
        f"[API] Serving http://{args.host}:{args.port}/v1 "
        f"(default_model={service.manager.default_id}, speaker={service.default_voice}, "
        f"language={service.language}, concurrency={args.concurrency}, workers={args.workers}, "
        f"warmup={warmup_seconds:.2f}s)",
        flush=True,
    )
    print(f"[API] response_format: {formats}; api_key={'set' if service.api_key else 'disabled'}", flush=True)
    try:
        httpd = SpeechServer((args.host, args.port), service)
    except OSError as exc:
        _red_stderr(f"[API] Cannot bind {args.host}:{args.port}: {exc}")
        return 1
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
