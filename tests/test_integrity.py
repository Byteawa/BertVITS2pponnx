"""Integrity and model-registry behaviour without real ONNX weights."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from tests._helpers import ONNX_FILES, make_fake_finetuned_dir, make_fake_model_dir

from ttscore.integrity import ONNX_SHA256, file_sha256, verify_base_onnx, verify_model_onnx
from ttscore.registry import inspect_model, resolve_model
from ttswebui.engine import WebUIModelManager


class IntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="bv2integrity_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_shard_is_reported_and_manager_refuses_to_start(self) -> None:
        base = make_fake_model_dir(self.tmp / "models")
        (base / "reference_encoder.onnx").unlink()

        integrity = verify_base_onnx(base)
        self.assertEqual(integrity.missing, ("reference_encoder.onnx",))
        self.assertFalse(integrity.ok)

        with self.assertRaises(ValueError) as ctx:
            WebUIModelManager(model_dir=base, finetuned_dir=self.tmp / "finetuned")
        self.assertIn("reference_encoder.onnx", str(ctx.exception))
        self.assertIn("Missing base ONNX shard", str(ctx.exception))

    def test_mismatch_is_warning_only_and_never_blocks_startup(self) -> None:
        base = make_fake_model_dir(self.tmp / "models")
        integrity = verify_base_onnx(base)
        self.assertEqual(integrity.missing, ())
        self.assertEqual(
            sorted(item.filename for item in integrity.mismatches), sorted(ONNX_FILES)
        )
        self.assertTrue(all(item.expected == ONNX_SHA256[item.filename] for item in integrity.mismatches))

        info = inspect_model("base", base, builtin=True, shared_dir=base)
        self.assertTrue(info.valid)
        self.assertEqual(len(info.warnings), len(ONNX_FILES))
        self.assertTrue(all("SHA-256 mismatch" in warning for warning in info.warnings))

        # Mismatching shards must not prevent construction of the scheduler/manager.
        manager = WebUIModelManager(model_dir=base, finetuned_dir=self.tmp / "finetuned")
        self.assertEqual(manager.default_id, "base")
        self.assertTrue(manager.health()["model_integrity"]["status"] == "mismatch")

    def test_finetuned_local_shards_are_not_compared_but_shared_fallback_is(self) -> None:
        base = make_fake_model_dir(self.tmp / "models")
        ft = make_fake_finetuned_dir(self.tmp / "finetuned" / "ft_a")

        integrity = verify_model_onnx(ft, shared_dir=base)
        self.assertEqual(integrity.missing, ())
        self.assertEqual(
            {item.filename for item in integrity.mismatches},
            {"bert.onnx", "reference_encoder.onnx"},
        )

        # A local copy of a shared asset takes precedence and is not base-hashed.
        (ft / "bert.onnx").write_bytes(b"custom-local-bert")
        integrity = verify_model_onnx(ft, shared_dir=base)
        self.assertEqual({item.filename for item in integrity.mismatches}, {"reference_encoder.onnx"})
        self.assertEqual(
            [item.path for item in integrity.mismatches if item.filename == "reference_encoder.onnx"],
            [base / "reference_encoder.onnx"],
        )

        info = inspect_model("ft_a", ft, shared_dir=base)
        self.assertTrue(info.valid)
        self.assertTrue(info.reference_audio_supported)

    def test_resolve_model_by_id_display_name_and_unknown(self) -> None:
        base = make_fake_model_dir(self.tmp / "models")
        ft_root = self.tmp / "finetuned"
        ft = make_fake_finetuned_dir(ft_root / "ft_a")
        (ft / "finetune.json").write_text('{"display_name": "我的声音"}', encoding="utf-8")

        self.assertEqual(resolve_model("base", finetuned_dir=ft_root, base_dir=base).id, "base")
        self.assertEqual(resolve_model("ft_a", finetuned_dir=ft_root, base_dir=base).id, "ft_a")
        self.assertEqual(resolve_model("我的声音", finetuned_dir=ft_root, base_dir=base).id, "ft_a")
        with self.assertRaises(ValueError):
            resolve_model("missing", finetuned_dir=ft_root, base_dir=base)

    def test_file_sha256(self) -> None:
        path = self.tmp / "blob.bin"
        payload = b"hello regression"
        path.write_bytes(payload)
        self.assertEqual(file_sha256(path), hashlib.sha256(payload).hexdigest())
        self.assertIsNone(file_sha256(self.tmp / "nope.bin"))


if __name__ == "__main__":
    unittest.main()
