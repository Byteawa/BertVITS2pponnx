"""SHA-256 integrity checks for the exported base ONNX shards.

The six shipped ONNX files have fixed SHA-256 digests. A missing shard refuses
startup; a digest mismatch is warning-only and never blocks startup or use.
Fine-tuned folders may override shards with their own exported weights, so
only files resolved from the base ``models/`` folder are compared against the
built-in digests.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from .config import DEFAULT_MODEL_DIR, SHARED_SHARDS, find_model_asset

ONNX_SHA256: dict[str, str] = {
    "enc_p.onnx": "b9d5352a64236c2d8ae938fc4f078a793ba685655336aa3cd22e031b0c682994",
    "dp.onnx": "1320d5f67440aea7b7cc5886e0729399be68ca1fc790e3721be732110a464a22",
    "flow.onnx": "1e2e8e6938d9e498da8a6d37a95f6383e9e9ac6e8cfeec59156148acd788ee93",
    "dec.onnx": "e91a8366b5bc9c1c8d6b55ffa0ca9206d5ae0c24d912e645683bfc14af5db6f0",
    "bert.onnx": "58e5d9931c4fa00d228fe007d3e3c7af97b63b99d716d2fcf9921e54cc1d46a8",
    "reference_encoder.onnx": "25f33db322caa39edca3f3bede5ef59e1d7561e08fe382e8281a2fdb649dbe5e",
}
ONNX_FILES: tuple[str, ...] = tuple(ONNX_SHA256)


@lru_cache(maxsize=32)
def _digest(path: str, mtime_ns: int, size: int) -> str:
    digest = sha256()
    with Path(path).open("rb") as source:
        while block := source.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def file_sha256(path: str | Path) -> str | None:
    """Return the SHA-256 of a file, or None when it cannot be read."""
    target = Path(path).expanduser()
    try:
        stat = target.stat()
        if not target.is_file():
            return None
        return _digest(str(target.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


@dataclass(frozen=True)
class OnnxMismatch:
    """One ONNX shard whose SHA-256 differs from the built-in digest."""

    filename: str
    path: Path
    expected: str
    actual: str


@dataclass(frozen=True)
class OnnxIntegrity:
    """Result of checking the six ONNX shards relevant to one model folder."""

    model_dir: Path
    missing: tuple[str, ...] = ()
    mismatches: tuple[OnnxMismatch, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.missing and not self.mismatches

    @property
    def warnings(self) -> tuple[str, ...]:
        return tuple(
            f"ONNX SHA-256 mismatch: {item.filename} ({item.path}); "
            f"expected {item.expected}, got {item.actual}"
            for item in self.mismatches
        )

    def to_dict(self) -> dict:
        if self.missing:
            status = "missing"
        elif self.mismatches:
            status = "mismatch"
        else:
            status = "ok"
        return {
            "dir": str(self.model_dir),
            "status": status,
            "missing": list(self.missing),
            "mismatches": [
                {
                    "file": item.filename,
                    "path": str(item.path),
                    "expected": item.expected,
                    "actual": item.actual,
                }
                for item in self.mismatches
            ],
        }


def verify_model_onnx(
    model_dir: str | Path | None = None,
    *,
    shared_dir: str | Path | None = None,
) -> OnnxIntegrity:
    """Check shard existence and base SHA-256 digests for a model folder.

    * A missing shard is recorded in ``missing`` (startup must be refused).
    * Files belonging to the base model folder are compared against
      ``ONNX_SHA256``; mismatches are recorded as warnings.
    * Fine-tuned local overrides are model-specific and are not compared.
    * Shared BERT/reference files resolved from the base folder are compared.
    """
    folder = Path(model_dir).expanduser().resolve() if model_dir is not None else DEFAULT_MODEL_DIR
    shared = Path(shared_dir).expanduser().resolve() if shared_dir is not None else folder
    is_base = folder == shared
    missing: list[str] = []
    mismatches: list[OnnxMismatch] = []

    for filename in ONNX_FILES:
        shard = filename.removesuffix(".onnx")
        if shard in SHARED_SHARDS:
            path = find_model_asset(folder, filename, shared)
            from_base = path is not None and path.parent == shared
        else:
            candidate = folder / filename
            path = candidate if candidate.is_file() else None
            from_base = is_base
        if path is None:
            missing.append(filename)
            continue
        if not (is_base or from_base):
            continue
        actual = file_sha256(path)
        expected = ONNX_SHA256[filename]
        if actual != expected:
            mismatches.append(
                OnnxMismatch(
                    filename=filename,
                    path=path,
                    expected=expected,
                    actual=actual or "unreadable",
                )
            )
    return OnnxIntegrity(folder, tuple(missing), tuple(mismatches))


def verify_base_onnx(base_dir: str | Path | None = None) -> OnnxIntegrity:
    """Check all six ONNX shards inside the base ``models/`` folder."""
    folder = Path(base_dir).expanduser().resolve() if base_dir is not None else DEFAULT_MODEL_DIR
    return verify_model_onnx(folder, shared_dir=folder)
