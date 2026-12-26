"""Pure capability layer for BertVITS2pp ONNX inference.

Core accepts encoded features and returns waveforms; text segmentation and
streaming/full synthesis strategies belong to frontends (CLI, WebUI, server).
"""

from .config import DEFAULT_MODEL_DIR, RuntimeConfig, load_config
from .pipeline import (
    DEFAULT_SEED,
    BertVITS2ppCore,
    SynthOptions,
    alignment_from_durations,
    expand_prior,
)
from .reference import MAX_REFERENCE_SECONDS, log_linear_spectrogram, reference_embedding
from .registry import (
    BASE_MODEL_ID,
    FINETUNED_DIR,
    ModelInfo,
    discover_models,
    inspect_model,
    resolve_model,
)
from .segmentation import MAX_SEGMENT_CHARS, SegmentPlan, plan_segments
from .sessions import GENERATOR_SHARDS, OnnxSessions
from .speaker import SpeakerBank

__all__ = [
    "BASE_MODEL_ID",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_SEED",
    "FINETUNED_DIR",
    "GENERATOR_SHARDS",
    "MAX_REFERENCE_SECONDS",
    "MAX_SEGMENT_CHARS",
    "BertVITS2ppCore",
    "ModelInfo",
    "OnnxSessions",
    "RuntimeConfig",
    "SegmentPlan",
    "SpeakerBank",
    "SynthOptions",
    "alignment_from_durations",
    "discover_models",
    "expand_prior",
    "inspect_model",
    "load_config",
    "log_linear_spectrogram",
    "plan_segments",
    "reference_embedding",
    "resolve_model",
]
