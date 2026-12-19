"""Print verified shell exports for original xGen checkouts using library paths."""
import hashlib
from pathlib import Path
import shlex

from .loader import LIBRARIES, build_record


VARIABLES = {
    "swiglu": "H3_SWIGLU_QUANT_REUSE_LIBRARY",
    "gate": "H3_GATE_RESIDUAL_LIBRARY",
    "norm": "H3_NQ2_CACHED_LIBRARY",
    "rope": "H3_PARTIAL_ROPE_LIBRARY",
    "layout": "H3_PHAA_LAYOUT_LIBRARY",
    "preprocess": "H3_PHAA_PREPROCESS_LIBRARY",
    "merge": "H3_MERGE_QUANT_LIBRARY",
    "quanta2a": "H3_QUANTA2A_OPS_LIBRARY",
}


def exports():
    root = Path(__file__).resolve().parent
    hashes = build_record()["libraries"]
    lines = []
    for key, entry in LIBRARIES.items():
        path = root / entry.path
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[entry.path]:
            raise RuntimeError(f"Library hash mismatch: {path.name}")
        lines.append(f"export {VARIABLES[key]}={shlex.quote(str(path))}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(exports())
