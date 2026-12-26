"""Locate, verify and explicitly download the optional full fastText model."""

from __future__ import annotations

import warnings
from functools import cache, lru_cache
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from .resource_paths import DEFAULT_LANGUAGE_MODEL_PATH

LANGUAGE_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
LANGUAGE_MODEL_SHA256 = "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"


class LanguageModelError(ValueError):
    """Raised when the full language identification model is missing or invalid."""


@lru_cache(maxsize=8)
def _digest(path: str, mtime_ns: int, size: int) -> str:
    digest = sha256()
    with Path(path).open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str | None:
    """Return the SHA-256 of a file, or None when it does not exist."""
    target = Path(path).expanduser()
    try:
        stat = target.stat()
        if not target.is_file():
            return None
        return _digest(str(target.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def model_status(path: str | Path = DEFAULT_LANGUAGE_MODEL_PATH) -> str:
    """Return ``missing``, ``mismatch`` or ``ok`` for the full language model."""
    digest = file_sha256(path)
    if digest is None:
        return "missing"
    return "ok" if digest == LANGUAGE_MODEL_SHA256 else "mismatch"


@cache
def lightweight_model_path() -> Path:
    """Return the lightweight lid.176.ftz model bundled with fast_langdetect."""
    import fast_langdetect

    path = Path(fast_langdetect.__file__).parent / "resources" / "lid.176.ftz"
    if not path.is_file():
        raise LanguageModelError(f"Lightweight language identification model not found: {path}")
    return path.resolve()


def resolve_model_path(
    path: str | Path | None = None,
    *,
    allow_unverified: bool = False,
) -> Path:
    """Return the verified full model, or warn and fall back to the lightweight model."""
    target = Path(path if path is not None else DEFAULT_LANGUAGE_MODEL_PATH).expanduser().resolve()
    digest = file_sha256(target)
    if digest is None:
        fallback = lightweight_model_path()
        warnings.warn(
            f"Language identification model not found: {target}. "
            f"Falling back to the lightweight model {fallback} (accuracy may be lower). "
            "Run `python ttscli/main.py --download-language-model` to download and verify "
            "the full lid.176.bin, or place the file at that path.",
            RuntimeWarning,
            stacklevel=2,
        )
        return fallback
    if digest == LANGUAGE_MODEL_SHA256:
        return target
    if allow_unverified:
        warnings.warn(
            f"Language identification model SHA-256 mismatch: {target} "
            f"(expected {LANGUAGE_MODEL_SHA256}, got {digest}); "
            "using it because --allow-unverified-language-model was requested.",
            RuntimeWarning,
            stacklevel=2,
        )
        return target
    fallback = lightweight_model_path()
    if target == fallback:
        return target
    warnings.warn(
        f"Language identification model SHA-256 mismatch: {target} "
        f"(expected {LANGUAGE_MODEL_SHA256}, got {digest}). The file was not used; "
        f"falling back to the lightweight model {fallback} (accuracy may be lower). "
        "Run `python ttscli/main.py --download-language-model` to download and verify "
        "the full lid.176.bin, or pass --allow-unverified-language-model to force using "
        "this file.",
        RuntimeWarning,
        stacklevel=2,
    )
    return fallback


def download_language_model(
    path: str | Path | None = None,
    *,
    url: str = LANGUAGE_MODEL_URL,
    expected_sha256: str = LANGUAGE_MODEL_SHA256,
) -> Path:
    """Download, verify and atomically install the full model. Never called implicitly."""
    destination = Path(path if path is not None else DEFAULT_LANGUAGE_MODEL_PATH).expanduser().resolve()
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            copyfileobj(response, output)
        digest = file_sha256(partial)
        if digest != expected_sha256:
            raise LanguageModelError(
                f"Downloaded language model failed SHA-256 verification: {partial} "
                f"(expected {expected_sha256}, got {digest or 'unreadable'})"
            )
        partial.replace(destination)
    except LanguageModelError:
        raise
    except (OSError, HTTPException) as error:
        raise LanguageModelError(f"Failed to download language model: {error}") from error
    finally:
        partial.unlink(missing_ok=True)
    return destination
