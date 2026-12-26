"""CLI-owned segmentation, frontend scheduling and pause insertion."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from ttscore import BertVITS2ppCore, SynthOptions, plan_segments
from ttscore.config import DEFAULT_MODEL_DIR
from ttscore.frontend.text import TextFrontend


class CLISynthesizer:
    """Hold CLI-specific streaming/full synthesis strategy on top of pure core."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        core: BertVITS2ppCore | None = None,
        dictionary_path=None,
    ) -> None:
        self.core = core if core is not None else BertVITS2ppCore(model_dir or DEFAULT_MODEL_DIR)
        self._frontend: TextFrontend | None = None
        self.dictionary_path = dictionary_path

    @property
    def frontend(self) -> TextFrontend:
        if self._frontend is None:
            self._frontend = TextFrontend(
                self.core.config.model_dir,
                dictionary_path=self.dictionary_path,
                sessions=self.core.sessions,
            )
        return self._frontend

    def iter_chunks(
        self,
        text: str,
        *,
        speaker: int | str = 0,
        language: str = "chinese",
        exclude_languages=(),
        options: SynthOptions | None = None,
        reference_audio: str | Path | Sequence[str | Path] | None = None,
        reference_weights: Sequence[float] | None = None,
        max_chars: int = 75,
        sentence_pause: float = 0.2,
        clause_pause: float = 0.1,
    ) -> Iterator[np.ndarray]:
        """Yield float32 waveform chunks (speech + pause silence) in order."""
        opts = options if options is not None else self.core.options
        if reference_weights is not None and reference_audio is None:
            raise ValueError("reference_weights requires reference_audio")
        speaker_embedding = (
            self.core.embed_references(reference_audio, weights=reference_weights)
            if reference_audio is not None
            else None
        )
        plans = plan_segments(
            text, max_chars=max_chars, language=language,
            sample_rate=self.core.config.sample_rate,
            sentence_pause=sentence_pause, clause_pause=clause_pause,
        )
        rng = np.random.default_rng(opts.seed)
        # Encode each segment just before synthesizing it so --stream writes the
        # first segment without waiting for the whole text's G2P/BERT pass.
        for plan in plans:
            row = self.frontend.encode_batch(
                [plan.text], [language], exclude_languages=exclude_languages,
            )[0]
            phones = np.asarray(row["phone_ids"], dtype=np.int64)
            counts = np.asarray(row["bert_word2ph"], dtype=np.int64)
            bert = np.repeat(np.asarray(row["bert_features"], dtype=np.float32), counts, axis=0)
            yield self.core.synthesize_from_features(
                phones, bert, speaker=speaker, speaker_embedding=speaker_embedding,
                options=opts, rng=rng,
            )
            if plan.pause_samples:
                yield np.zeros(plan.pause_samples, dtype=np.float32)

    def synthesize(self, text: str, **kwargs) -> np.ndarray:
        chunks = list(self.iter_chunks(text, **kwargs))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
