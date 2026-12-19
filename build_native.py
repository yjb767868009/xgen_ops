"""Build the eight xGen fusion libraries using the active PyTorch environment."""
import argparse
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FUSION = ROOT / "xgen_ops"
from xgen_ops import __version__
from xgen_ops.target import family, fields, has_device_nodes, install_info, select_target


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_details():
    import torch

    spec = util.find_spec("torch_npu")
    if not spec or not spec.origin:
        raise RuntimeError(f"Missing torch_npu in {sys.executable}")
    return dict(torch=str(torch.__version__), torch_npu=metadata.version("torch_npu"),
                torch_abi=int(torch._C._GLIBCXX_USE_CXX11_ABI),
                python=sys.version.split()[0])


def build_identity(cann, soc, profiles):
    files = [Path(__file__), ROOT / "setup.py", ROOT / "pyproject.toml", FUSION / "target.py"]
    for pattern in ("*.h", "cmake/*.cmake", "CMakeLists.txt", "*/CMakeLists.txt",
                    "*/op_extension/*.asc", "*/op_kernel/*.asc", "*/op_kernel/*.h"):
        files.extend(FUSION.glob(pattern))
    info = install_info(cann, "ascend_toolkit_install.info") + install_info(cann, "ascend_ops_install.info")
    return dict(package_version=__version__, family=family(soc), compiler_soc=soc, arch="dav-2201",
                cann_version=sorted({v for p in info for k, v in fields(p) if k == "version"}),
                platform={p.name: sha256(p) for p in profiles + info},
                runtime=runtime_details(), sources={str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)})


def compile_libraries(build, soc):
    subprocess.run(["cmake", "-S", str(FUSION), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                    f"-DPython3_EXECUTABLE={sys.executable}", f"-DSOC_VERSION={soc}"], check=True)
    # CMake's mtime check cannot detect a truncated or replaced binary.
    stamp = build / "libraries.json"
    previous = json.loads(stamp.read_text()) if stamp.is_file() else {}
    for path in build.glob("*/libh3*.so"):
        if sha256(path) != previous.get(str(path.relative_to(build))):
            path.unlink()
    subprocess.run(["cmake", "--build", str(build), "--parallel", os.getenv("BUILD_JOBS", "4"),
                    "--target", "h3_fusion"], check=True)
    libraries = sorted(build.glob("*/libh3*.so"))
    if len(libraries) != 8 or not all(p.stat().st_size for p in libraries):
        raise RuntimeError(f"Expected eight fusion libraries under {build}, got {libraries}")
    outputs = {}
    digests = {}
    for library in libraries:
        dest = FUSION / library.parent.name / "build" / library.name
        dest.parent.mkdir(exist_ok=True)
        digest = sha256(library)
        if not dest.is_file() or sha256(dest) != digest:
            temp = dest.with_suffix(".so.tmp")
            shutil.copy2(library, temp)
            temp.replace(dest)
        digests[str(library.relative_to(build))] = digest
        outputs[str(dest.relative_to(FUSION))] = digest
    stamp.write_text(json.dumps(digests, indent=2) + "\n")
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true", help="Skip the automatic NPU smoke test")
    args = parser.parse_args()
    if sys.platform != "linux" or not os.getenv("ASCEND_HOME_PATH"):
        raise RuntimeError("Source the Linux CANN Toolkit set_env.sh before building xGen NPU fusion")
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    manifest = FUSION / "build/native.json"
    manifest.parent.mkdir(exist_ok=True)
    previous = json.loads(manifest.read_text()) if manifest.is_file() else {}
    manifest.unlink(missing_ok=True)
    online = has_device_nodes()
    if not online:
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    soc, profiles = select_target(cann, online)
    record = build_identity(cann, soc, profiles)
    # Include installation paths in the cache key only. Keep the manifest portable.
    identity = (record, str(cann), sys.executable, util.find_spec("torch").origin, util.find_spec("torch_npu").origin)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    build = ROOT / "build" / "fusion" / key
    outputs = compile_libraries(build, soc)

    def save(status):
        record.update(libraries=outputs, status=status, device_tested=status == "passed")
        with tempfile.NamedTemporaryFile("w", dir=manifest.parent, delete=False) as f:
            json.dump(record, f, indent=2)
            f.write("\n")
        Path(f.name).replace(manifest)
        print(status, soc, manifest, flush=True)

    if (online and args.compile_only and previous.get("status") == "passed"
            and previous.get("libraries") == outputs and all(previous.get(k) == v for k, v in record.items())):
        save("passed")
        return
    save("compiled_without_device_test")
    if online and not args.compile_only:
        subprocess.run([sys.executable, "-m", "xgen_ops.smoke"], check=True)
        save("passed")


if __name__ == "__main__":
    main()
