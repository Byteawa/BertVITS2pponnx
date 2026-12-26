"""Shared path resolution and input checks for the exporter scripts.

The scripts live in ``<old-root>/bertVITS2pponnx/exporter``, so both project
roots can be derived from this file's location and invoked from any working
directory. When the projects are laid out differently, pass ``--old-root`` or
set ``BERTVITS2PP_OLD_ROOT`` to the checkout containing ``models/``,
``wrappers/`` and ``tokenizer/``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

EXPORTER_DIR = Path(__file__).resolve().parent
ONNX_ROOT = EXPORTER_DIR.parent
DEFAULT_OLD_ROOT = ONNX_ROOT.parent
DEFAULT_MODELS_DIR = ONNX_ROOT / "models"
DEFAULT_CHECKPOINT = "pretrained/BertVITS2pp/checkpoint.pt"
DEFAULT_BERT_DIR = "pretrained/ModernBERT-CJE-large"
OLD_ROOT_ENV = "BERTVITS2PP_OLD_ROOT"


def pre_parse_old_root(argv: list[str] | None = None) -> str | None:
    """Read --old-root before importing modules from the old project."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--old-root", default=None)
    known, _ = parser.parse_known_args(argv)
    return known.old_root


def resolve_old_root(cli_value: str | None = None) -> Path:
    """Validate the old checkout and put it first on sys.path for its imports."""
    raw = cli_value or os.environ.get(OLD_ROOT_ENV)
    root = Path(raw).expanduser().resolve() if raw else DEFAULT_OLD_ROOT
    missing = [name for name in ("models", "wrappers", "tokenizer") if not (root / name).is_dir()]
    if missing:
        raise SystemExit(
            f"Invalid old BertVITS2pp root: {root} (missing: {', '.join(missing)}).\n"
            f"Pass --old-root <path> or set {OLD_ROOT_ENV} to the checkout that "
            "contains models/, wrappers/ and tokenizer/."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def add_old_root_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--old-root",
        default=None,
        help=f"Old BertVITS2pp checkout (default: {DEFAULT_OLD_ROOT}, or ${OLD_ROOT_ENV})",
    )


def require_file(path: str | Path, label: str, hint: str | None = None) -> Path:
    path = Path(path)
    if not path.is_file():
        message = f"{label} not found: {path}"
        if hint:
            message += f"\n{hint}"
        raise SystemExit(message)
    return path


def require_dir(directory: str | Path, label: str, hint: str | None = None) -> Path:
    directory = Path(directory)
    if not directory.is_dir():
        message = f"{label} directory not found: {directory}"
        if hint:
            message += f"\n{hint}"
        raise SystemExit(message)
    return directory
