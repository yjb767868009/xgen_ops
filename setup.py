"""Use the caller's CANN/Torch environment only during a native build."""
import json
import os
from pathlib import Path
import subprocess
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py
from setuptools.command.editable_wheel import editable_wheel

ROOT = Path(__file__).resolve().parent
NATIVE = os.environ.get("XGEN_BUILD_NPU_FUSION", "1")
if NATIVE not in ("0", "1"):
    raise ValueError("XGEN_BUILD_NPU_FUSION must be 0 or 1")


def build_native():
    if NATIVE == "0":
        return
    env = os.environ.copy()
    # Only the child needs the caller's torch and torch_npu. Leave pip's
    # isolated environment intact for the backend and metadata generation.
    for key in ("PATH", "PYTHONPATH"):
        paths = env.get(key, "").split(os.pathsep)
        keep = [p for p in paths if not any(s.startswith("pip-build-env-") for s in Path(p).parts)]
        if len(keep) != len(paths):
            env.pop("PYTHONNOUSERSITE", None)
            if keep:
                env[key] = os.pathsep.join(keep)
            else:
                env.pop(key)
    env.pop("_PYPROJECT_HOOKS_BACKEND_PATH", None)
    subprocess.run([sys.executable, str(ROOT / "build_native.py")], cwd=ROOT, env=env, check=True)


class Editable(editable_wheel):
    def run(self):
        build_native()
        super().run()


class BuildPy(build_py):
    def run(self):
        if self.editable_mode or NATIVE == "0":
            return super().run()
        build_native()
        super().run()
        source = ROOT / "xgen_ops"
        manifest = Path("build/native.json")
        record = json.loads((source / manifest).read_text())
        for relative in [manifest, *record["libraries"]]:
            dest = Path(self.build_lib) / "xgen_ops" / relative
            self.mkpath(str(dest.parent))
            self.copy_file(str(source / relative), str(dest))


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return NATIVE == "1"


setup(distclass=NativeDistribution, cmdclass={"editable_wheel": Editable, "build_py": BuildPy})
