"""Small shared helpers: language codes and JSONL dictionary rows."""

from __future__ import annotations

import json
from pathlib import Path

LANGUAGES = ("chinese", "english", "japanese", "korean")


def json_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
