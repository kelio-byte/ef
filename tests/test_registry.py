import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from tools import registry
from tools.edit_flows.api import EditFlowAPI
from tools.edit_flows.inference import CHECKPOINT, DATA, ROOT


class RegistryTest(unittest.TestCase):
    def tearDown(self):
        registry.clear_tools()

    def test_isolated_imports(self):
        subprocess.run([sys.executable, "-B", "-c", """
import sys
from tools.registry import list_tools, get_tool
assert list_tools() == ("edit_flows", "forward_prediction", "molecule_analysis")
assert "torch" not in sys.modules and "rdkit" not in sys.modules
chem = get_tool("molecule_analysis")
assert chem is get_tool("molecule_analysis")
assert chem.parse("CCO").GetNumAtoms() == 3
assert chem.is_valid("CCO") and not chem.is_valid("C(")
assert chem.canonicalize("OCC") == "CCO"
assert chem.components("CC.O") == ("CC", "O")
assert chem.structure("C1CC1")["rings"] == 1
assert "torch" not in sys.modules and "evaluation" not in sys.modules
"""], cwd=ROOT, check=True)

    def test_lazy_registration_and_cache(self):
        factory = Mock(side_effect=lambda **kwargs: object())
        with patch.dict(registry._factories):
            registry.register_tool("test", factory)
            self.assertIn("test", registry.list_tools())
            factory.assert_not_called()
            instance = registry.get_tool("test", a=1, b=2)
            self.assertIs(instance, registry.get_tool("test", b=2, a=1))
            self.assertIsNot(instance, registry.get_tool("test", a=2, b=2))
            self.assertEqual(factory.call_count, 2)
            registry.clear_tools()
            self.assertIsNot(instance, registry.get_tool("test", a=1, b=2))
            with self.assertRaises(ValueError):
                registry.register_tool("test", factory)
        with self.assertRaises(KeyError):
            registry.get_tool("evaluation.metrics")

    @unittest.skipUnless(CHECKPOINT.is_file() and DATA.is_dir(), "Requires local baseline assets")
    def test_editor(self):
        api = registry.get_tool("edit_flows")
        self.assertIsInstance(api, EditFlowAPI)
        self.assertIs(api, registry.get_tool("edit_flows", device="cpu"))
        state = api.initial_state("C O", tokenized=True)
        self.assertEqual(api.advance(state, 1).final_state.step, 1)
