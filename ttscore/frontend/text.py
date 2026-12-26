"""G2P and BERT feature frontend, ported from wrappers/frontend.py without torch."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bert import BertFeatureExtractor
from .tokenizer.gpt_sovits_tokenizer import GptSovitsTokenizer
from .tokenizer.gpt_sovits_tokenizer.text.chinese import Pronunciations
from .tokenizer.sequence import format_phone_ids

from .._utils import LANGUAGES, json_rows
from ..sessions import OnnxSessions


@dataclass(frozen=True)
class _PreparedSegment:
    inputs: dict | None
    groups: list[list[int]]
    phone_counts: list[int]


def _pool_tokens(hidden: np.ndarray, groups: list[list[int]], out: np.ndarray) -> None:
    """Gather single-token units in one copy and average only split units."""
    first = np.array([tokens[0] for tokens in groups], dtype=np.int64)
    out[:] = hidden[first]
    for unit, tokens in enumerate(groups):
        if len(tokens) > 1:
            out[unit] = hidden[tokens].mean(axis=0)


class TextFrontend:
    """Produce phone IDs and BERT features aligned to each phone."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        dictionary_path=None,
        sessions: OnnxSessions | None = None,
        batch_size: int = 32,
        max_batch_tokens: int = 4096,
        allow_unverified_language_model: bool = False,
    ) -> None:
        if batch_size < 1 or max_batch_tokens < 1:
            raise ValueError("batch_size and max_batch_tokens must be positive")
        self.bert = BertFeatureExtractor(model_dir, sessions=sessions)
        self.hidden_size = self.bert.hidden_size
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.frontend = GptSovitsTokenizer(
            fast_mode=True,
            allow_unverified_language_model=allow_unverified_language_model,
        )
        self.reload_dictionary(dictionary_path)

    def reload_dictionary(self, dictionary_path) -> None:
        pronunciations = Pronunciations(json_rows(dictionary_path)) if dictionary_path else None
        self.frontend.pronunciations = pronunciations

    def _prepare_segment(self, alignment) -> _PreparedSegment:
        language, text, counts = alignment.language, alignment.bert_text, alignment.word2ph
        if language not in {"zh", "en", "ja"}:
            return _PreparedSegment(None, [[]], [alignment.phone_count])
        if language in {"en", "ja"}:
            counts = counts[1:-1]
        token_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)] if language == "en" else []
        expected = len(token_spans) if language == "en" else len(text)
        if len(counts) != expected:
            raise ValueError(f"{language} BERT alignment mismatch: {expected} units, {len(counts)} counts")
        if not text:
            return _PreparedSegment(None, [], [])
        encoded = self.bert.encode(text)
        offsets = encoded.pop("offset_mapping")
        specials = encoded.pop("special_tokens_mask")
        if language == "en":
            groups, counts = self._english_alignment(token_spans, counts, offsets, specials)
        else:
            groups = [[] for _ in text]
            for index, ((start, end), special) in enumerate(zip(offsets, specials, strict=True)):
                if not special:
                    for position in range(start, end):
                        groups[position].append(index)
            if any(not indices for indices in groups):
                raise ValueError(f"{language} BERT tokenizer dropped an input character")
        return _PreparedSegment(encoded, groups, counts)

    @staticmethod
    def _english_alignment(token_spans, counts, offsets, specials):
        indices_by_word = [[] for _ in token_spans]
        for index, ((start, end), special) in enumerate(zip(offsets, specials, strict=True)):
            if special:
                continue
            overlaps = [max(0, min(end, b) - max(start, a)) for a, b in token_spans]
            if not overlaps or not max(overlaps):
                raise ValueError("English BERT token could not be mapped back to frontend tokens")
            indices_by_word[max(range(len(overlaps)), key=overlaps.__getitem__)].append(index)
        subword_counts = [0] * len(offsets)
        for count, indices in zip(counts, indices_by_word, strict=True):
            if not indices:
                raise ValueError("English BERT tokenizer dropped an input token")
            quotient, remainder = divmod(count, len(indices))
            for position, index in enumerate(indices):
                subword_counts[index] = quotient + (position < remainder)
        indices = [i for i, special in enumerate(specials) if not special]
        return [[i] for i in indices], [subword_counts[i] for i in indices]

    def prepare(self, text, language, *, exclude_languages=()):
        if language not in (*LANGUAGES, "auto"):
            raise ValueError(f"Unsupported language: {language}")
        tokenized = self.frontend.tokenize(
            text, language=language, exclude_languages=exclude_languages,
            ensure_minimum_phones=False, prepare_alignment=True,
        )
        if not tokenized.phones:
            raise ValueError("Text contains no pronounceable tokens")
        segments = [self._prepare_segment(alignment) for alignment in tokenized.alignments]
        counts = [2 * n for segment in segments for n in segment.phone_counts]
        last = max(i for i, count in enumerate(counts) if count)
        counts[last] -= 1
        counts = [1, *counts, 1]
        ids = format_phone_ids(tokenized.phones)
        if sum(counts) != len(ids):
            raise ValueError("Phone/BERT alignment mismatch")
        return segments, {"bert_word2ph": counts, "phone_ids": ids}

    def _bert_batches(self, jobs: list[tuple[_PreparedSegment, np.ndarray]]):
        """Sort by token width so padding stays small."""
        batch = []
        for segment, dest in sorted(jobs, key=lambda job: len(job[0].inputs["input_ids"])):
            width = len(segment.inputs["input_ids"])
            if batch and (len(batch) == self.batch_size or (len(batch) + 1) * width > self.max_batch_tokens):
                yield batch
                batch = []
            batch.append((segment, dest))
        if batch:
            yield batch

    def encode_prepared(self, prepared) -> list[dict]:
        """Fill [len(phone_ids), hidden_size] features for each prepared row."""
        results, jobs = [], []
        for segments, row in prepared:
            features = np.zeros((len(row["bert_word2ph"]), self.hidden_size), dtype=np.float32)
            row["bert_features"] = features
            results.append(row)
            offset = 1
            for segment in segments:
                end = offset + len(segment.groups)
                if segment.inputs is not None:
                    jobs.append((segment, features[offset:end]))
                offset = end
        for batch in self._bert_batches(jobs):
            hidden = self.bert.hidden_batch([segment.inputs for segment, _ in batch])
            for states, (segment, dest) in zip(hidden, batch, strict=True):
                _pool_tokens(states, segment.groups, dest)
        return results

    def encode_batch(self, texts: Iterable[str], languages: Iterable[str], *, exclude_languages=()) -> list[dict]:
        prepared = [
            self.prepare(text, lang, exclude_languages=exclude_languages)
            for text, lang in zip(texts, languages, strict=True)
        ]
        return self.encode_prepared(prepared)
