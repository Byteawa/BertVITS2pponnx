"""Shared fixtures for the stdlib unittest regression suite.

Everything here builds throwaway model folders and fake synthesizers so the
fast tests never load the real 1.2 GB ONNX models or touch the real
``models/`` and ``references/`` folders.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import threading
import types
import urllib.error
import urllib.request
import wave
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ONNX_FILES = ("enc_p.onnx", "dp.onnx", "flow.onnx", "dec.onnx", "bert.onnx", "reference_encoder.onnx")
GENERATOR_FILES = ("enc_p.onnx", "dp.onnx", "flow.onnx", "dec.onnx")
SHARED_FILES = ("bert.onnx", "bert_config.json", "bert_tokenizer.json", "reference_encoder.onnx")


def write_wav(path: Path, seconds: float, rate: int = 8000, value: int = 64) -> Path:
    """Write a silent mono 16-bit PCM WAV of the requested duration."""
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack("<h", value) * frames)
    return path


def write_tone_wav(path: Path, seconds: float = 6.0, rate: int = 16000, freq: float = 440.0) -> Path:
    """Write a mono 16-bit PCM sine WAV (used as a valid reference clip)."""
    frames = bytearray()
    for index in range(int(seconds * rate)):
        frames += struct.pack("<h", int(6000 * math.sin(2 * math.pi * freq * index / rate)))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    return path


def make_fake_model_dir(folder: Path, *, channels: int = 8) -> Path:
    """Create a model folder that passes registry/integrity checks without real ONNX weights."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model_config.json").write_text(
        json.dumps({"text_encoder": {"bert_channels": channels, "out_channels": 4}}), encoding="utf-8"
    )
    (folder / "audio_config.json").write_text(
        json.dumps({"sample_rate": 44100, "n_fft": 2048, "win_length": 2048, "hop_length": 512}),
        encoding="utf-8",
    )
    (folder / "speakers.json").write_text("{}", encoding="utf-8")
    np.save(folder / "speaker_embeddings.npy", np.zeros((1, channels), dtype=np.float32))
    for name in GENERATOR_FILES:
        (folder / name).write_bytes(b"fake-onnx-" + name.encode())
    (folder / "bert_config.json").write_text(
        json.dumps({"hidden_size": channels, "max_position_embeddings": 128}), encoding="utf-8"
    )
    (folder / "bert_tokenizer.json").write_text("{}", encoding="utf-8")
    (folder / "bert.onnx").write_bytes(b"fake-onnx-bert")
    (folder / "reference_encoder.onnx").write_bytes(b"fake-onnx-reference")
    return folder


def make_fake_finetuned_dir(folder: Path, *, channels: int = 8) -> Path:
    """Create a fine-tuned model folder; BERT and reference encoder fall back to the base folder."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model_config.json").write_text(
        json.dumps({"text_encoder": {"bert_channels": channels, "out_channels": 4}}), encoding="utf-8"
    )
    (folder / "audio_config.json").write_text(json.dumps({"sample_rate": 44100}), encoding="utf-8")
    (folder / "speakers.json").write_text("{}", encoding="utf-8")
    np.save(folder / "speaker_embeddings.npy", np.zeros((1, channels), dtype=np.float32))
    for name in GENERATOR_FILES:
        (folder / name).write_bytes(b"fake-finetuned-" + name.encode())
    return folder


class FakeSynthesizer:
    """Stand-in for WebUISynthesizer: no ONNX, deterministic short waveform."""

    def __init__(
        self,
        model_dir,
        *,
        enter: threading.Event | None = None,
        release: threading.Event | None = None,
        recordings: list | None = None,
        sample_rate: int = 44100,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.closed = False
        self.calls: list[tuple[str, object]] = []
        self.enter = enter
        self.release = release
        self.recordings = recordings
        self.sample_rate = sample_rate
        self.core = types.SimpleNamespace(
            config=types.SimpleNamespace(sample_rate=sample_rate),
            speakers=types.SimpleNamespace(resolve=lambda value: 0),
        )

    @property
    def reference_audio_supported(self) -> bool:
        return False

    @property
    def reference_notice(self) -> str:
        return ""

    def synthesize(self, text, options):
        self.calls.append((text, options))
        if self.recordings is not None:
            self.recordings.append((self.model_dir, text, options))
        if self.enter is not None:
            self.enter.set()
        if self.release is not None:
            self.release.wait(15)
        return np.zeros(2205, dtype=np.float32)

    def close(self) -> None:
        self.closed = True


def make_manager(
    tmp: Path,
    *,
    auto_schedule: bool = False,
    workers: int = 1,
    resident_models: int = 2,
    concurrency: int | None = None,
    intra_op_num_threads: int | None = None,
    factory=None,
):
    """Build a WebUIModelManager on throwaway base/ft_a/ft_b folders with injected synthesizers.

    Returns ``(manager, base_dir, finetuned_dir, instances)`` where ``instances`` records
    every fake synthesizer created by the default factory.
    """
    from ttswebui.engine import WebUIModelManager

    base_dir = make_fake_model_dir(tmp / "models")
    ft_root = tmp / "finetuned"
    ft_root.mkdir(parents=True, exist_ok=True)
    make_fake_finetuned_dir(ft_root / "ft_a")
    make_fake_finetuned_dir(ft_root / "ft_b")
    instances: list[FakeSynthesizer] = []

    def default_factory(path):
        synth = FakeSynthesizer(path)
        instances.append(synth)
        return synth

    manager = WebUIModelManager(
        model_dir=base_dir,
        finetuned_dir=ft_root,
        workers=workers,
        resident_models=resident_models,
        concurrency=concurrency if concurrency is not None else max(workers, 2),
        auto_schedule=auto_schedule,
        intra_op_num_threads=intra_op_num_threads,
        synthesizer_factory=factory or default_factory,
    )
    return manager, base_dir, ft_root, instances


@contextmanager
def serve(server):
    """Run a ThreadingHTTPServer in a background thread and yield its base URL."""
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def http_request(url: str, *, method: str = "GET", payload=None, headers=None, timeout: float = 20.0):
    """Send a JSON HTTP request and return ``(status, headers_dict, body_bytes)``."""
    data = None
    merged = dict(headers or {})
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        merged.setdefault("Content-Type", "application/json")
    request = urllib.request.Request(url, data=data, headers=merged, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()
