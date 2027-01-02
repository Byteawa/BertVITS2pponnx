"""Optional slow checks against the real exported ONNX models (skipped by default).

Enable with:  set BV2_RUN_SLOW=1  (Windows cmd)  or  BV2_RUN_SLOW=1 python -m unittest ...
"""

from __future__ import annotations

import os
import unittest

from tests._helpers import ROOT

RUN_SLOW = os.environ.get("BV2_RUN_SLOW") == "1"


@unittest.skipUnless(RUN_SLOW, "set BV2_RUN_SLOW=1 to run real-model inference checks")
class SlowRealModelTests(unittest.TestCase):
    def test_real_base_model_synthesizes_audio(self) -> None:
        from ttswebui.engine import WebUIOptions, WebUISynthesizer

        models = ROOT / "models"
        if not (models / "enc_p.onnx").is_file():
            self.skipTest("real models/ folder is not present")
        synth = WebUISynthesizer(models)
        try:
            waveform = synth.synthesize("你好", WebUIOptions(seed=20261225))
        finally:
            synth.close()
        self.assertGreater(waveform.size, 0)
        self.assertEqual(waveform.ndim, 1)


if __name__ == "__main__":
    unittest.main()
