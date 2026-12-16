import math
import unittest

from tools.forward_prediction.api import MODELS
from tools.registry import clear_tools, get_tool


@unittest.skipUnless(len(list(MODELS.glob("STEREO_*_augm_model_average_20.pt"))) == 2,
                     "Requires both official STEREO weights")
class ForwardTest(unittest.TestCase):
    def tearDown(self):
        clear_tools()

    def test_batch_and_cache(self):
        api = get_tool("forward_prediction")
        self.assertIs(api, get_tool("forward_prediction", device="cpu"))
        # First input from the official STEREO mixed release.
        text = "CCN(CC)CC.CCOCC.CS(=O)(=O)Cl.OCCCBr"
        first, second = api.predict_batch([text, "CCO.CC(=O)Cl"])
        self.assertEqual(first.product, "CS(=O)(=O)OCCCBr")
        self.assertTrue(first.finished and math.isfinite(first.log_score))
        self.assertEqual(second.raw, api.predict("CCO.CC(=O)Cl").raw)
        self.assertFalse(api.predict(text, max_length=1).finished)
        self.assertEqual(api.predict_batch([]), [])
        for invalid in ("", "C(", "CC>>C", "C O"):
            with self.assertRaises(ValueError):
                api.predict(invalid)

    def test_separated(self):
        api = get_tool("forward_prediction", separated=True)
        self.assertEqual(api.predict("CCO.CC(=O)Cl").product, "CCOC(C)=O")
        ids, unknown = api._encode("CCO", "O")
        self.assertIn(api.ids[">"], ids.tolist())
        self.assertFalse(unknown)
        with self.assertRaises(ValueError):
            api.predict_batch(["CCO"], reagents=[])
