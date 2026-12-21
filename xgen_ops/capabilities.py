"""Implementation limits, independent of task duration or reference count.

Widths are bounded by the current UB/reduction implementations. PHAA v2 accepts
runtime geometry. The PHAA constants below describe the default layout. Unsupported calls must use native operators.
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
MERGE_MIN_WIDTH = 3072
MERGE_MAX_WIDTH = 14336
MAX_VECTOR_BLOCKS = 40


def get_vector_blocks(device=None) -> int:
    """The v0.7.1 kernels accept between 1 and 40 vector blocks."""
    value = os.environ.get("H3_NPU_VECTOR_BLOCKS", "").strip()
    if value:
        try:
            limit = int(value)
            if 1 <= limit <= MAX_VECTOR_BLOCKS:
                return limit
        except ValueError:
            pass
    return MAX_VECTOR_BLOCKS
