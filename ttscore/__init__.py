"""Pure capability layer for BertVITS2pp ONNX inference.

Core accepts encoded features and returns waveforms; text segmentation and
segment scheduling strategies belong to frontends (CLI, WebUI, server).
"""

from .config import (
    DEFAULT_MODEL_DIR,
    RuntimeConfig,
    ThreadResolution,
    available_cpu_threads,
    load_config,
    resolve_intra_op_threads,
    thread_clamp_warning,
)
from .integrity import (
    ONNX_FILES,
    ONNX_SHA256,
    OnnxIntegrity,
    OnnxMismatch,
    verify_base_onnx,
    verify_model_onnx,
)
from .pipeline import (
    DEFAULT_SEED,
    BertVITS2ppCore,
    SynthOptions,
    alignment_from_durations,
    expand_prior,
)
from .reference import (
    MAX_REFERENCE_SECONDS,
    blend_reference_embeddings,
    log_linear_spectrogram,
    normalize_reference_weights,
    reference_embedding,
)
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
    "ONNX_FILES",
    "ONNX_SHA256",
    "BertVITS2ppCore",
    "ModelInfo",
    "OnnxIntegrity",
    "OnnxMismatch",
    "OnnxSessions",
    "RuntimeConfig",
    "SegmentPlan",
    "SpeakerBank",
    "SynthOptions",
    "ThreadResolution",
    "alignment_from_durations",
    "available_cpu_threads",
    "blend_reference_embeddings",
    "discover_models",
    "expand_prior",
    "inspect_model",
    "load_config",
    "log_linear_spectrogram",
    "normalize_reference_weights",
    "plan_segments",
    "reference_embedding",
    "resolve_intra_op_threads",
    "resolve_model",
    "thread_clamp_warning",
    "verify_base_onnx",
    "verify_model_onnx",
]
