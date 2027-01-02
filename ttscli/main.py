"""Synthesize speech from text or precomputed features with the ONNX runtime."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ttscli.engine import CLISynthesizer
from ttscore import (
    DEFAULT_SEED,
    FINETUNED_DIR,
    MAX_SEGMENT_CHARS,
    SynthOptions,
    discover_models,
    normalize_reference_weights,
    resolve_intra_op_threads,
    resolve_model,
    thread_clamp_warning,
)
from ttscore.audio import write_wav
from ttscore.frontend.tokenizer.gpt_sovits_tokenizer import (
    DEFAULT_LANGUAGE_MODEL_PATH,
    download_language_model,
    model_status,
)
from ttscore.pipeline import BertVITS2ppCore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BertVITS2pp ONNX Runtime synthesis")
    parser.add_argument("text", nargs="?", help="Text to synthesize (omit when --features is given)")
    parser.add_argument("-o", "--output", default="workspace/output.wav", help="Output WAV path")
    parser.add_argument("--speaker", default="0", help="Speaker ID or name")
    parser.add_argument("--language", default="chinese", help="Language hint")
    parser.add_argument("--exclude-languages", nargs="*", default=(), help="Languages to exclude in auto mode")
    parser.add_argument("--dictionary", help="Optional pronunciation dictionary JSONL")
    parser.add_argument("--list-models", action="store_true", help="List base and fine-tuned models, then exit")
    parser.add_argument(
        "--download-language-model",
        action="store_true",
        help="Download and SHA-256 verify the full lid.176.bin language model, then exit",
    )
    parser.add_argument(
        "--allow-unverified-language-model",
        action="store_true",
        help="Use the language model even when its SHA-256 does not match (default: warn and fall back to lightweight lid.176.ftz)",
    )
    parser.add_argument(
        "--finetuned-dir", default=str(FINETUNED_DIR),
        help="Folder containing fine-tuned model subfolders (default: finetuned/)",
    )
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--model",
        help="Registered model: 'base' (default) or a folder name / display name under finetuned/",
    )
    model_group.add_argument(
        "--model-dir", default=None, help="Direct path to an exported model directory (overrides --model)",
    )
    parser.add_argument("--features", help="Optional .npz with phone_ids and bert_features (skip frontend)")
    parser.add_argument(
        "--reference-audio",
        nargs="+",
        metavar="WAV",
        help="One or more reference WAVs for voice cloning (PCM 8/16/24/32-bit, each up to 30s)",
    )
    parser.add_argument(
        "--reference-weights",
        nargs="+",
        type=float,
        metavar="WEIGHT",
        help="Relative weight per reference clip, in input order (default: equal weights)",
    )
    parser.add_argument("--noise-scale", type=float, default=0.6)
    parser.add_argument("--noise-scale-w", type=float, default=0.8)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--sdp-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Sampling seed (default {DEFAULT_SEED})")
    parser.add_argument("--max-chars", type=int, default=MAX_SEGMENT_CHARS, help=f"Hard segment cap (<= {MAX_SEGMENT_CHARS})")
    parser.add_argument("--sentence-pause", type=float, default=0.2)
    parser.add_argument("--clause-pause", type=float, default=0.1)
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help=(
            "ONNX Runtime intra-op threads (positive integer); omit for ORT automatic. "
            "Values above the logical CPU count warn in yellow and start at the logical CPU count"
        ),
    )
    return parser


def print_models(finetuned_dir: str) -> None:
    """Print the base model and every fine-tuned model folder with its status."""
    entries = discover_models(finetuned_dir=finetuned_dir)
    print(f"Fine-tuned models folder: {Path(finetuned_dir).expanduser().resolve()}")
    print(f"{'ID':<20} {'NAME':<20} {'SPK':>3} {'REF':<3} {'STATUS':<7} PATH")
    for info in entries:
        spk = "-" if info.speaker_count is None else str(info.speaker_count)
        ref = "yes" if info.reference_audio_supported else "no"
        status = "ok" if info.valid else "invalid"
        print(f"{info.id:<20} {info.display_name:<20} {spk:>3} {ref:<3} {status:<7} {info.path}")
        if info.description:
            print(f"    description: {info.description}")
        if info.missing:
            print(f"    missing: {', '.join(info.missing)}")
        for error in info.errors:
            print(f"    error: {error}")
        for warning in info.warnings:
            print(f"    warning: {warning}")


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


def report_model_integrity(integrity) -> None:
    """Print red startup warnings for ONNX SHA-256 mismatches (never refuses startup)."""
    for item in integrity.mismatches:
        _write_red_stderr(
            f"[CLI] Model ONNX SHA-256 mismatch (warning only, continuing): "
            f"{item.filename} at {item.path} "
            f"(expected {item.expected}, got {item.actual})"
        )


def download_language_model_cli() -> None:
    """Download the full language ID model on explicit request, verifying SHA-256."""
    if model_status() == "ok":
        print(f"Language model already present and verified: {DEFAULT_LANGUAGE_MODEL_PATH}")
        return
    try:
        path = download_language_model()
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc
    print(f"Downloaded and verified language model: {path}")


def resolve_cli_model(args) -> tuple[str, Path]:
    """Map --model-dir / --model to a model label and folder."""
    if args.model_dir is not None:
        return args.model_dir, Path(args.model_dir).expanduser().resolve()
    info = resolve_model(args.model, finetuned_dir=args.finetuned_dir)
    return info.id, info.path


def report_output(
    output: str,
    samples: int,
    sample_rate: int,
    elapsed: float,
    *,
    model: str | None = None,
) -> None:
    """Print output summary with real-time factor (RTF = synthesis time / audio duration)."""
    audio_seconds = samples / sample_rate if sample_rate else 0.0
    rtf = elapsed / audio_seconds if audio_seconds > 0 else math.inf
    realtime = audio_seconds / elapsed if elapsed > 0 else 0.0
    model_part = f", model {model}" if model else ""
    print(
        f"Wrote {output}: {samples} samples ({audio_seconds:.2f}s audio) in {elapsed:.2f}s, "
        f"RTF {rtf:.2f} ({realtime:.2f}x realtime){model_part}"
    )


def validate_reference_args(args) -> None:
    """Reject reference weight options that cannot be matched to reference clips."""
    if args.reference_weights is None:
        return
    if not args.reference_audio:
        raise SystemExit("--reference-weights requires --reference-audio")
    try:
        normalize_reference_weights(len(args.reference_audio), args.reference_weights)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_models:
        print_models(args.finetuned_dir)
        return 0
    if args.download_language_model:
        download_language_model_cli()
        return 0
    if args.text is None and args.features is None:
        raise SystemExit("Provide text or --features")
    validate_reference_args(args)
    try:
        thread_resolution = resolve_intra_op_threads(args.threads)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    thread_warning = thread_clamp_warning(thread_resolution, "[CLI]")
    if thread_warning is not None:
        for line in thread_warning:
            _write_yellow_stderr(line)
    try:
        model_label, model_path = resolve_cli_model(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    options = SynthOptions(
        noise_scale=args.noise_scale,
        noise_scale_w=args.noise_scale_w,
        length_scale=args.length_scale,
        sdp_ratio=args.sdp_ratio,
        seed=args.seed,
    )
    try:
        core = BertVITS2ppCore(
            model_path, options=options, intra_op_num_threads=thread_resolution.effective,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    report_model_integrity(core.integrity)
    try:
        if args.features is not None:
            started = time.perf_counter()
            speaker_embedding = (
                core.embed_references(args.reference_audio, weights=args.reference_weights)
                if args.reference_audio
                else None
            )
            with np.load(args.features) as bundle:
                waveform = core.synthesize_from_features(
                    bundle["phone_ids"], bundle["bert_features"], speaker=args.speaker,
                    speaker_embedding=speaker_embedding, options=options,
                )
            write_wav(args.output, waveform, core.config.sample_rate)
            elapsed = time.perf_counter() - started
            report_output(args.output, waveform.size, core.config.sample_rate, elapsed, model=model_label)
            return 0

        synth = CLISynthesizer(
            model_path, core=core, dictionary_path=args.dictionary,
            allow_unverified_language_model=args.allow_unverified_language_model,
        )
        kwargs = dict(
            speaker=args.speaker, language=args.language, exclude_languages=args.exclude_languages,
            options=options, reference_audio=args.reference_audio, reference_weights=args.reference_weights,
            max_chars=args.max_chars, sentence_pause=args.sentence_pause, clause_pause=args.clause_pause,
        )
        started = time.perf_counter()
        waveform = synth.synthesize(args.text, **kwargs)
        write_wav(args.output, waveform, synth.core.config.sample_rate)
        elapsed = time.perf_counter() - started
        report_output(args.output, waveform.size, synth.core.config.sample_rate, elapsed, model=model_label)
        return 0
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
