"""OpenAI-compatible /v1 speech server using the standard library, ONNX Runtime and PyAV."""

from __future__ import annotations

import argparse
import base64
import json
import secrets
import sys
import time
import traceback
from collections.abc import Iterable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ttscore.audio import read_wav  # noqa: E402
from ttscore.config import resolve_intra_op_threads, thread_clamp_warning  # noqa: E402
from ttscore.frontend.tokenizer.gpt_sovits_tokenizer import (  # noqa: E402
    DEFAULT_LANGUAGE_MODEL_PATH,
    model_status,
)
from ttscore.integrity import verify_base_onnx  # noqa: E402
from ttscore.reference import MAX_REFERENCE_SECONDS  # noqa: E402
from ttscore.registry import BASE_MODEL_ID  # noqa: E402
from ttswebui.engine import (  # noqa: E402
    DEFAULT_CONCURRENCY,
    DEFAULT_RESIDENT_MODELS,
    DEFAULT_WORKERS,
    MAX_REQUEST_BYTES,
    REFERENCES_DIR,
    ConcurrencyFullError,
    ReferenceClip,
    WebUIModelManager,
    WebUIOptions,
    WebUISynthesizer,
)
from .audio import AudioEncodingError, encode_audio  # noqa: E402
from .protocol import (  # noqa: E402
    DEFAULT_VOICES,
    MODEL_ALIASES,
    ApiError,
    SpeechRequest,
    error_body,
    parse_speech_request,
)

REFERENCE_MODE_ALIASES = {
    "d": "default",
    "default": "default",
    "a": "auto",
    "auto": "auto",
    "s": "strict",
    "strict": "strict",
}
DEFAULT_REFERENCE_MODE = "default"
AUTO_ALIAS_PREFIX = "base-"
MIN_REFERENCE_SECONDS = 5.0
AUTO_MODE_MAX_CLIP_WARN = 64


def _colored_stderr(message: str, code: int) -> None:
    """Write a colored warning to stderr (ANSI ``code`` when attached to a terminal)."""
    stream = sys.stderr
    use_color = hasattr(stream, "isatty") and stream.isatty()
    if use_color and sys.platform == "win32":
        import ctypes
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            use_color = False
    text = f"\x1b[{code}m{message}\x1b[0m\n" if use_color else f"{message}\n"
    stream.write(text)
    stream.flush()


def _red_stderr(message: str) -> None:
    """Write a red warning to stderr (ANSI 31)."""
    _colored_stderr(message, 31)


def _yellow_stderr(message: str) -> None:
    """Write a yellow warning to stderr (ANSI 33)."""
    _colored_stderr(message, 33)


def _reference_mode(value: str) -> str:
    """Normalize --reference-mode values (d/a/s or full words)."""
    key = value.strip().lower()
    if key not in REFERENCE_MODE_ALIASES:
        raise argparse.ArgumentTypeError(
            "reference mode must be one of d, a, s, default, auto, strict"
        )
    return REFERENCE_MODE_ALIASES[key]


def _is_loopback(host: str) -> bool:
    return host in {"localhost", "::1"} or host.startswith("127.")


@dataclass(frozen=True)
class ReferenceScan:
    """Eligible reference WAVs mounted as base aliases in auto mode."""

    aliases: tuple[tuple[str, Path], ...] = ()
    skipped: tuple[tuple[str, str], ...] = ()

    @property
    def alias_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.aliases)


def scan_reference_aliases(
    references_dir: str | Path | None,
    *,
    reserved: Iterable[str] = (),
) -> ReferenceScan:
    """Find ``base-<stem>`` aliases for eligible WAVs in the references folder.

    A clip is eligible when it is a readable PCM WAV strictly longer than
    ``MIN_REFERENCE_SECONDS`` and strictly shorter than ``MAX_REFERENCE_SECONDS``.
    Names colliding with existing models or another alias are skipped.
    """
    root = Path(references_dir) if references_dir is not None else REFERENCES_DIR
    if not root.is_dir():
        return ReferenceScan()
    taken = {name.casefold() for name in reserved}
    aliases: list[tuple[str, Path]] = []
    skipped: list[tuple[str, str]] = []
    for path in sorted(root.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.name.startswith(".") or path.suffix.lower() != ".wav":
            continue
        try:
            waveform, rate = read_wav(path)
        except (OSError, ValueError) as exc:
            skipped.append((path.name, f"invalid WAV ({exc})"))
            continue
        if rate <= 0 or waveform.size == 0:
            skipped.append((path.name, "empty audio"))
            continue
        seconds = waveform.size / rate
        if seconds <= MIN_REFERENCE_SECONDS:
            skipped.append(
                (path.name, f"too short ({seconds:.2f}s <= {MIN_REFERENCE_SECONDS:.0f}s)")
            )
            continue
        if seconds >= MAX_REFERENCE_SECONDS:
            skipped.append(
                (path.name, f"too long ({seconds:.2f}s >= {MAX_REFERENCE_SECONDS:.0f}s)")
            )
            continue
        name = f"{AUTO_ALIAS_PREFIX}{path.stem}"
        key = name.casefold()
        if key in taken:
            skipped.append((path.name, f"alias collision: {name}"))
            continue
        taken.add(key)
        aliases.append((name, path.resolve()))
    return ReferenceScan(tuple(aliases), tuple(skipped))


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
        reference_mode: str = DEFAULT_REFERENCE_MODE,
        reference_scan: ReferenceScan | None = None,
    ) -> None:
        self.manager = manager
        self.default_voice = speaker
        self.language = language
        self.exclude_languages = tuple(exclude_languages)
        self.api_key = api_key
        self.reference_mode = reference_mode
        self.reference_scan = reference_scan or ReferenceScan()
        self._reference_aliases: dict[str, Path] = (
            dict(self.reference_scan.aliases) if reference_mode == "auto" else {}
        )

    @property
    def allow_reference(self) -> bool:
        """Whether inline reference_audio/reference_weights fields are accepted."""
        return self.reference_mode != "strict"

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
        for alias, path in self._reference_aliases.items():
            try:
                mtime = int(path.stat().st_mtime)
            except OSError:
                mtime = created
            data.append({
                "id": alias,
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

    def _alias_clip(self, alias: str, path: Path) -> ReferenceClip:
        try:
            waveform, rate = read_wav(path)
        except (OSError, ValueError) as exc:
            raise ApiError(
                f"Reference audio for model '{alias}' is unavailable: {exc}",
                param="model",
            ) from exc
        if waveform.size == 0:
            raise ApiError(f"Reference audio for model '{alias}' is empty", param="model")
        return ReferenceClip(
            pcm16=_pcm16_base64(waveform),
            sample_rate=rate,
            weight=1.0,
            name=path.name,
        )

    def synthesize(self, req: SpeechRequest) -> tuple[bytes, str]:
        model = req.model
        voice = req.voice
        if voice and not voice.startswith("voice:") and ":" in voice:
            model, voice = voice.split(":", 1)
        alias_clips: tuple[ReferenceClip, ...] = ()
        alias_path = self._reference_aliases.get(model)
        if alias_path is not None:
            if req.reference_audio is not None or req.reference_weights is not None:
                raise ApiError(
                    f"Model '{model}' already carries its own reference audio; "
                    "reference_audio and reference_weights are not allowed with it",
                    param="reference_audio",
                )
            alias_clips = (self._alias_clip(model, alias_path),)
            model = BASE_MODEL_ID
        model_id = self._resolve_model(model)
        language = req.language or self.language
        exclude = req.exclude_languages if req.exclude_languages is not None else self.exclude_languages
        reference_clips = (
            alias_clips
            if alias_clips
            else (self._reference_clips(req) if req.reference_audio is not None else ())
        )

        try:
            with self.manager.use(model_id) as (_, synthesizer):
                speaker = self._resolve_voice(voice, synthesizer)
                options = WebUIOptions(
                    speaker=speaker,
                    language=language,
                    exclude_languages=exclude,
                    length_scale=1.0 / req.speed,
                    reference_clips=reference_clips,
                )
                waveform = synthesizer.synthesize(req.input, options)
                sample_rate = synthesizer.core.config.sample_rate
        except ApiError:
            raise
        except ValueError as exc:
            raise ApiError(str(exc)) from exc

        try:
            return encode_audio(waveform, sample_rate, req.response_format)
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
                req = parse_speech_request(payload, allow_reference=service.allow_reference)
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


def build_service(args: argparse.Namespace, *, intra_op_num_threads: int | None = None) -> SpeechService:
    excluded = tuple(part.strip() for part in args.exclude_languages if part.strip())
    manager = WebUIModelManager(
        model_dir=args.model_dir,
        finetuned_dir=args.finetuned_dir,
        default_model=args.default_model or None,
        workers=args.workers,
        resident_models=args.resident_models,
        concurrency=args.concurrency,
        auto_schedule=args.auto_schedule,
        intra_op_num_threads=intra_op_num_threads,
    )
    scan = ReferenceScan()
    if args.reference_mode == "auto":
        reserved = set(MODEL_ALIASES) | {BASE_MODEL_ID}
        for item in manager.list_models():
            reserved.add(str(item.get("id", "")))
            reserved.add(str(item.get("display_name", "")))
        scan = scan_reference_aliases(args.references_dir, reserved=reserved)
    return SpeechService(
        manager,
        speaker=args.speaker,
        language=args.language,
        exclude_languages=excluded,
        api_key=args.api_key,
        reference_mode=args.reference_mode,
        reference_scan=scan,
    )


def _report_reference_scan(service: SpeechService) -> None:
    """Log skipped reference clips and yellow-warn when auto mode mounts too many."""
    if service.reference_mode != "auto":
        return
    for filename, reason in service.reference_scan.skipped:
        print(f"[API] Skipping reference audio {filename}: {reason}", flush=True)
    count = len(service.reference_scan.aliases)
    if count > AUTO_MODE_MAX_CLIP_WARN:
        _yellow_stderr(
            f"[API] 检测到 {count} 个可用参考音频（>{AUTO_MODE_MAX_CLIP_WARN}），自动挂载将暴露 {count} 个 base 别名，"
            "不建议这样做：请精简 references/ 中的 WAV，或改用默认/强制模式。"
        )
        _yellow_stderr(
            f"[API] {count} eligible reference clips (>{AUTO_MODE_MAX_CLIP_WARN}); auto-mounting exposes "
            f"{count} base aliases, which is not recommended: prune references/ WAVs or use default/strict mode."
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
    parser.add_argument("--auto-schedule", action="store_true",
                        help="Enable batch-aware automatic model scheduling instead of arrival-order (FIFO) dispatch")
    parser.add_argument(
        "--threads", type=int, default=None, metavar="N",
        help=(
            "ONNX Runtime intra-op threads (positive integer); omit for ORT automatic. "
            "Values above the logical CPU count warn in yellow and start at the logical CPU count"
        ),
    )
    parser.add_argument(
        "--reference-mode",
        type=_reference_mode,
        default=DEFAULT_REFERENCE_MODE,
        metavar="{d,a,s,default,auto,strict}",
        help=(
            "Reference audio mode: d/default keeps inline cloning (default); "
            "a/auto mounts eligible references/*.wav (5s < duration < 30s) as base-<name> model aliases; "
            "s/strict accepts the standard OpenAI speech schema only (no cloning fields)"
        ),
    )
    parser.add_argument(
        "--references-dir",
        default=None,
        help="Reference audio folder used by auto mode (default references)",
    )
    args = parser.parse_args(argv)

    try:
        thread_resolution = resolve_intra_op_threads(args.threads)
        if not _is_loopback(args.host) and not args.api_key:
            raise ValueError("Refusing to start on a public address without --api-key")
        service = build_service(args, intra_op_num_threads=thread_resolution.effective)
    except (ValueError, FileNotFoundError, OSError) as exc:
        _red_stderr(f"[API] Cannot start server: {exc}")
        return 1

    thread_warning = thread_clamp_warning(thread_resolution, "[API]")
    if thread_warning is not None:
        for line in thread_warning:
            _yellow_stderr(line)
    _startup_warnings(args.model_dir)
    _report_reference_scan(service)
    try:
        warmup_seconds = service.manager.warmup()
    except Exception as exc:
        _red_stderr(f"[API] ONNX 预热失败，服务未启动：{exc}")
        return 1
    print(
        f"[API] Serving http://{args.host}:{args.port}/v1 "
        f"(default_model={service.manager.default_id}, speaker={service.default_voice}, "
        f"language={service.language}, concurrency={args.concurrency}, workers={args.workers}, "
        f"auto_schedule={'on' if args.auto_schedule else 'off'}, "
        f"threads={thread_resolution.log_value}, "
        f"reference_mode={args.reference_mode}, reference_aliases={len(service.reference_scan.aliases)}, "
        f"warmup={warmup_seconds:.2f}s)",
        flush=True,
    )
    print(f"[API] response_format: mp3 (default), opus, aac, flac, wav, pcm; api_key={'set' if service.api_key else 'disabled'}", flush=True)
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
