"""Release contract tests without PyTorch or NPU access."""
import importlib.util
from pathlib import Path
import unittest

import xgen_ops
from xgen_ops.env import VARIABLES
from xgen_ops.loader import LIBRARIES


class ReleaseTest(unittest.TestCase):
    def test_package_and_export_surface(self):
        self.assertEqual(xgen_ops.__version__, "0.7.2")
        self.assertEqual(set(VARIABLES), set(LIBRARIES))
        self.assertEqual(len(set(VARIABLES.values())), 8)
        self.assertEqual(len(LIBRARIES), 8)
        self.assertEqual(hasattr(xgen_ops, "residual_norm_affine_quant"), True)
        self.assertEqual(importlib.util.find_spec("xgen_ops.quanta2a_ops") is not None, True)
        self.assertEqual(len(set(xgen_ops.__all__) - {"load_all", "loaded_libraries"}), 10)

    def test_v072_schema(self):
        import ast
        root = Path(xgen_ops.__file__).parent
        module = ast.parse((root / "quanta2a_ops.py").read_text())
        functions = {f.name for f in module.body if isinstance(f, ast.FunctionDef)
                     and not f.name.startswith("_") and f.name != "load_from_path"}
        self.assertEqual(len(functions), 23)
        self.assertNotIn("swiglu_gate_first", functions)
        self.assertIn("post_a2a_unpack_vq_int8v5_uneven", functions)

    def test_project_version(self):
        file = Path(__file__).resolve().parents[1] / "pyproject.toml"
        self.assertIn(f'version = "{xgen_ops.__version__}"', file.read_text().splitlines())
