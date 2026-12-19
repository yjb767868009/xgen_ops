"""Implementation limits, independent of task duration or reference count.

Widths are bounded by the current UB/reduction implementations. PHAA geometry
is fixed by the layout kernels. Unsupported calls must use native operators.
"""
import os

SWIGLU_MAX_INNER = 14336
NORM_MAX_WIDTH = 6144
ROPE_HEAD_DIM = 128
ROPE_ROTARY_DIM = 96
PHAA_SP = 4
PHAA_CHUNKS = 7
PHAA_HEADS = 56
PHAA_HEAD_DIM = 128
PHAA_CHUNK_HEADS = 2
MERGE_MAX_SEQUENCE = 1 << 20
MAX_VECTOR_BLOCKS = 64


def get_vector_blocks(device=None) -> int:
    """Return the requested upper bound. The guarded native launch queries the AIV count."""
    value = os.environ.get("H3_NPU_VECTOR_BLOCKS", "").strip()
    if value:
        try:
            limit = int(value)
            if 1 <= limit <= MAX_VECTOR_BLOCKS:
                return limit
        except ValueError:
            pass
    return MAX_VECTOR_BLOCKS
