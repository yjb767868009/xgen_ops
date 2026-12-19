"""Ascend C fusion operators. Importing the package never initializes the NPU."""

from ._version import __version__
from .functional import (
    gate_residual,
    merge_back,
    merge_quant,
    norm_affine_quant,
    pack_back,
    pack_qkv,
    partial_rope,
    preprocess,
    residual_norm_affine_quant,
    swiglu_quant,
)
from .loader import load_all, loaded_libraries

__all__ = [
    "gate_residual", "merge_back", "merge_quant", "norm_affine_quant",
    "pack_back", "pack_qkv", "partial_rope", "preprocess",
    "residual_norm_affine_quant", "swiglu_quant", "load_all", "loaded_libraries",
]
