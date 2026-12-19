"""Register each Torch namespace once, without probing any NPU at import."""
import json
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from ._version import __version__


class Library(NamedTuple):
    path: str
    namespace: str
    probe: str


LIBRARIES = {
    "swiglu": Library("f1b/build/libh3_swiglu_quant_reuse.so", "h3_phaa_fusion_quant_reuse", "swiglu_quantize"),
    "gate": Library("f2a/build/libh3_gate_residual.so", "h3_phaa_gate_residual", "gate_residual"),
    "norm": Library("f2_nq2/build/libh3_norm_affine_quant2_cached.so", "h3_phaa_nq2_cached", "fused"),
    "rope": Library("f3/build/libh3_partial_rope.so", "h3_phaa_partial_rope", "partial_rope_pair"),
    "layout": Library("f4/build/libh3_phaa_layout.so", "h3_phaa_layout", "pack"),
    "preprocess": Library("f4_preprocess/build/libh3_phaa_preprocess.so", "h3_phaa_preprocess", "run"),
    "merge": Library("f4_merge_quant/build/libh3_merge_quant.so", "h3_phaa_merge_quant", "fused"),
    "quanta2a": Library("f5_quanta2a/build/libh3_quanta2a_ops.so", "h3_quanta2a_ops", "qk_rope_quant"),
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
        _loaded[name] = (library, ops)
        return ops


def load_all():
    for name in LIBRARIES:
        load(name)


def loaded_libraries():
    with _lock:
        return {name: str(item[0]) for name, item in _loaded.items()}
