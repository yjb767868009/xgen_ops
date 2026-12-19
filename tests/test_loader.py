"""No NPU or Torch installation is required for loader contract tests."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from xgen_ops import __version__, loader


class LoaderTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.name = "quanta2a"
        self.entry = loader.LIBRARIES[self.name]
        self.path = self.root / self.entry.path
        self.path.parent.mkdir(parents=True)
        self.path.touch()
        self.manifest = self.root / "build/native.json"
        self.manifest.parent.mkdir()
        self.manifest.write_text(json.dumps({
            "package_version": __version__,
            "libraries": {x.path: "test" for x in loader.LIBRARIES.values()},
        }))
        self.ops = SimpleNamespace(loaded_libraries=set(), load_library=Mock(side_effect=self.register))
        self.namespace = SimpleNamespace()
        setattr(self.ops, self.entry.namespace, self.namespace)
        mocks = [
            patch.dict(sys.modules, torch=SimpleNamespace(ops=self.ops)),
            patch.object(loader, "_root", self.root),
            patch.object(loader, "_loaded", {}),
        ]
        for mock in mocks:
            mock.start()
            self.addCleanup(mock.stop)

    def register(self, path):
        self.ops.loaded_libraries.add(path)
        setattr(self.namespace, self.entry.probe, Mock())

    def test_lazy_import(self):
        subprocess.run([sys.executable, "-c",
                        "import sys, xgen_ops; assert not {'torch','torch_npu','x_base'} & sys.modules.keys()"],
                       check=True)

    def test_concurrent_load_once(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(loader.load, ["quanta2a"] * 16))
        self.assertTrue(all(ns is self.namespace for ns in results))
        self.ops.load_library.assert_called_once_with(str(self.path.resolve()))
        with self.assertRaisesRegex(RuntimeError, "already loaded"):
            loader.load("quanta2a", self.root / "another.so")

    def test_wrong_release_rejected_before_registration(self):
        record = json.loads(self.manifest.read_text())
        record["package_version"] = "0.7.1" if __version__ == "0.7.3" else "0.7.3"
        self.manifest.write_text(json.dumps(record))
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            loader.load(self.name)
        self.ops.load_library.assert_not_called()

    def test_external_registration(self):
        self.register(str(self.path.resolve()))
        self.assertIs(loader.load("quanta2a"), self.namespace)
        self.ops.load_library.assert_not_called()

    def test_prevent_duplicate_namespace(self):
        self.register(str(self.root / "different.so"))
        with self.assertRaisesRegex(RuntimeError, "already registered"):
            loader.load("quanta2a")
        self.ops.load_library.assert_not_called()

    def test_failure_does_not_poison_cache(self):
        with self.assertRaises(FileNotFoundError):
            loader.load("quanta2a", self.root / "missing.so")
        self.assertFalse(loader.loaded_libraries())
        self.assertIs(loader.load("quanta2a"), self.namespace)


if __name__ == "__main__":
    unittest.main()
