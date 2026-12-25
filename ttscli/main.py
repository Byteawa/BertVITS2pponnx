"""Synthesize speech from text or precomputed features with the ONNX runtime."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ttscli.engine import CLISynthesizer
from ttscore import DEFAULT_SEED, MAX_SEGMENT_CHARS, SynthOptions
from ttscore.audio import StreamingWavWriter, write_wav
from ttscore.config import DEFAULT_MODEL_DIR
from ttscore.pipeline import BertVITS2ppCore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BertVITS2pp ONNX Runtime synthesis")
    parser.add_argument("text", nargs="?", help="Text to synthesize (omit when --features is given)")
    parser.add_argument("-o", "--output", default="workspace/output.wav", help="Output WAV path")
    parser.add_argument("--speaker", default="0", help="Speaker ID or name")
    parser.add_argument("--language", default="chinese", help="Language hint")
    parser.add_argument("--exclude-languages", nargs="*", default=(), help="Languages to exclude in auto mode")
    parser.add_argument("--dictionary", help="Optional pronunciation dictionary JSONL")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Directory with exported ONNX models")
    parser.add_argument("--features", help="Optional .npz with phone_ids and bert_features (skip frontend)")
    parser.add_argument("--reference-audio", help="Reference WAV for voice cloning (PCM 8/16/24/32-bit, up to 30s)")
    parser.add_argument("--stream", action="store_true", help="Write WAV incrementally as segments complete")
    parser.add_argument("--noise-scale", type=float, default=0.6)
    parser.add_argument("--noise-scale-w", type=float, default=0.8)
    parser.add_argument("--length-scale", type=float, default=1.0)
    parser.add_argument("--sdp-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Sampling seed (default {DEFAULT_SEED})")
    parser.add_argument("--max-chars", type=int, default=MAX_SEGMENT_CHARS, help=f"Hard segment cap (<= {MAX_SEGMENT_CHARS})")
    parser.add_argument("--sentence-pause", type=float, default=0.2)
    parser.add_argument("--clause-pause", type=float, default=0.1)
    return parser


def report_output(output: str, samples: int, sample_rate: int, elapsed: float, *, streamed: bool = False) -> None:
    """Print output summary with real-time factor (RTF = synthesis time / audio duration)."""
    audio_seconds = samples / sample_rate if sample_rate else 0.0
    rtf = elapsed / audio_seconds if audio_seconds > 0 else math.inf
    realtime = audio_seconds / elapsed if elapsed > 0 else 0.0
    suffix = " (streamed)" if streamed else ""
    print(
        f"Wrote {output}: {samples} samples ({audio_seconds:.2f}s audio) in {elapsed:.2f}s, "
        f"RTF {rtf:.2f} ({realtime:.2f}x realtime){suffix}"
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.text is None and args.features is None:
        raise SystemExit("Provide text or --features")
    options = SynthOptions(
        noise_scale=args.noise_scale,
        noise_scale_w=args.noise_scale_w,
        length_scale=args.length_scale,
        sdp_ratio=args.sdp_ratio,
        seed=args.seed,
    )
    if args.features is not None:
        core = BertVITS2ppCore(args.model_dir, options=options)
        started = time.perf_counter()
        speaker_embedding = core.embed_reference(args.reference_audio) if args.reference_audio else None
        with np.load(args.features) as bundle:
            waveform = core.synthesize_from_features(
                bundle["phone_ids"], bundle["bert_features"], speaker=args.speaker,
                speaker_embedding=speaker_embedding, options=options,
            )
        write_wav(args.output, waveform, core.config.sample_rate)
        elapsed = time.perf_counter() - started
        report_output(args.output, waveform.size, core.config.sample_rate, elapsed)
        return 0

    synth = CLISynthesizer(args.model_dir, dictionary_path=args.dictionary)
    kwargs = dict(
        speaker=args.speaker, language=args.language, exclude_languages=args.exclude_languages,
        options=options, reference_audio=args.reference_audio, max_chars=args.max_chars,
        sentence_pause=args.sentence_pause, clause_pause=args.clause_pause,
    )
    started = time.perf_counter()
    if args.stream:
        with StreamingWavWriter(args.output, synth.core.config.sample_rate) as writer:
            for chunk in synth.iter_chunks(args.text, **kwargs):
                writer.write(chunk)
        elapsed = time.perf_counter() - started
        report_output(args.output, writer.samples, synth.core.config.sample_rate, elapsed, streamed=True)
    else:
        waveform = synth.synthesize(args.text, **kwargs)
        write_wav(args.output, waveform, synth.core.config.sample_rate)
        elapsed = time.perf_counter() - started
        report_output(args.output, waveform.size, synth.core.config.sample_rate, elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
