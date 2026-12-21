"""Register each Torch namespace once, without probing any NPU at import."""
from functools import lru_cache
import json
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from ._version import __version__
from .target import family


class Library(NamedTuple):
    path: str
    namespace: str
    probe: str


LIBRARIES = {
    "swiglu": Library("f1b/build/libh3_swiglu_quant_reuse.so", "h3_phaa_fusion_quant_reuse", "swiglu_quantize"),
    "gate": Library("f2a/build/libh3_gate_residual.so", "h3_phaa_gate_residual", "gate_residual"),
    "norm": Library("f2_nq2/build/libh3_norm_affine_quant2_cached.so", "h3_phaa_nq2_cached", "fused"),
    "rope": Library("f3/build/libh3_partial_rope.so", "h3_phaa_partial_rope", "partial_rope_pair"),
    "layout": Library("f4/build/libh3_phaa_layout_v2.so", "h3_phaa_layout_v2", "pack"),
    "preprocess": Library("f4_preprocess/build/libh3_phaa_preprocess_v2.so", "h3_phaa_preprocess_v2", "run"),
    "merge": Library("f4_merge_quant/build/libh3_merge_quant_v2.so", "h3_phaa_merge_quant_v2", "fused"),
}
_root = Path(__file__).resolve().parent
_loaded = {}
_lock = Lock()


def build_record():
    """Reject stale native builds after switching source versions."""
    record = json.loads((_root / "build/native.json").read_bytes())
    expected = {entry.path for entry in LIBRARIES.values()}
    if record.get("package_version") != __version__ or set(record.get("libraries", {})) != expected:
        raise RuntimeError(f"Native build does not match xgen-ops {__version__}. Reinstall in a clean checkout.")
    return record


@lru_cache(maxsize=None)
def check_device(index):
    """Check the installed build once per NPU. Never called by CPU/Meta dispatch."""
    import torch

    record = build_record()
    compiled = record["compiler_soc"]
    actual = torch.npu.get_device_name(index)
    if family(compiled) != family(actual) or record["family"] != family(actual):
        raise RuntimeError(f"Built for {compiled}, running on {actual}. Rebuild xgen-ops for this device.")


def load(name, path=None):
    """Return the registered namespace. An override is accepted only on first use."""
    if path is None and name in _loaded:
        return _loaded[name][1]
    import torch

    entry = LIBRARIES[name]
    with _lock:
        if name in _loaded:
            previous, ops = _loaded[name]
            if path is not None and previous != Path(path).resolve():
                raise RuntimeError(f"{entry.namespace} is already loaded from {previous}")
            return ops
        if path is None:
            build_record()
        library = (_root / entry.path if path is None else Path(path)).resolve()
        ops = getattr(torch.ops, entry.namespace)
        if hasattr(ops, entry.probe):
            if str(library) not in torch.ops.loaded_libraries:
                raise RuntimeError(f"{entry.namespace} already registered by another library. "
                                   "Use a single build of the operators in this process.")
        else:
            if not library.is_file():
                raise FileNotFoundError(f"Missing {library.name}. Build xgen-ops in a Linux CANN environment.")
            torch.ops.load_library(str(library))
        if not hasattr(ops, entry.probe):
            raise RuntimeError(f"{library.name} did not register {entry.namespace}.{entry.probe}")
        if name == "layout" and not all(hasattr(ops, op) for op in ("back", "merge")):
            raise RuntimeError(f"{library.name} is missing PHAA v2 layout operators")
        _loaded[name] = (library, ops)
        return ops


def load_all():
    for name in LIBRARIES:
        load(name)


def loaded_libraries():
    with _lock:
        return {name: str(item[0]) for name, item in _loaded.items()}
