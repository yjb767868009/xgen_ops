"""Inference-only tensor interfaces for the seven lightweight libraries."""
from .capabilities import get_vector_blocks
from .loader import load


def _limit(tensor, blocks):
    return get_vector_blocks(tensor.device) if blocks is None else int(blocks)


def _check(*tensors):
    if any(t.requires_grad for t in tensors):
        raise ValueError("These operators are inference-only. Detach parameters before calling.")


def swiglu_quant(u, *, tile=4096, blocks=None, scale_mode=1):
    """BF16 [B,S,2F] with hidden then gate. Return INT8 [B*S,F] and FP32 row scales."""
    _check(u)
    return load("swiglu").swiglu_quantize(u, tile, _limit(u, blocks), scale_mode)


def gate_residual(residual, branch, gate_table, indices, *, tile=5376, blocks=None):
    """Multiply the branch by an indexed gate, round to BF16, then add the residual."""
    _check(residual, branch, gate_table)
    return load("gate").gate_residual(residual, branch, gate_table, indices, tile, _limit(residual, blocks))


def norm_affine_quant(x, weight, scale, shift, indices, *, eps=1e-5, blocks=None):
    """Apply RMSNorm, indexed affine modulation and per-token quantization."""
    _check(x, weight, scale, shift)
    return load("norm").fused(x, weight, scale, shift, indices, eps, _limit(x, blocks))


def residual_norm_affine_quant(x, branch, gate, weight, scale, shift, indices, *, eps=1e-5, blocks=None):
    """Return the updated BF16 residual, INT8 rows and their FP32 scales."""
    _check(x, branch, gate, weight, scale, shift)
    return load("norm").residual_fused(x, branch, gate, weight, scale, shift, indices, eps, _limit(x, blocks))


def partial_rope(q, k, cos, sin, *, tile_heads=32, blocks=None):
    """Rotate 96 channels of each 128-wide Q/K head using FP32 frequency tables."""
    _check(q, k, cos, sin)
    return load("rope").partial_rope_pair(q, k, cos, sin, tile_heads, _limit(q, blocks))


def pack_qkv(q, k, v, q_send, k_send, v_send, *, tile=64, blocks=None):
    """Write the three SP4 PHAA7 send buffers supplied by the caller."""
    _check(q, k, v, q_send, k_send, v_send)
    load("layout").pack(q, k, v, q_send, k_send, v_send, tile, _limit(q, blocks))


def pack_back(attn, back_send, *, S, L, tile=64, blocks=None):
    """Write a [4,S,1,256] send buffer for L=4*S or L=4*S-1."""
    _check(attn, back_send)
    load("layout").back(attn, back_send, S, L, tile, _limit(attn, blocks))


def merge_back(back_recv, merged, *, tile=64, blocks=None):
    """Merge [7,4,S,1,256] into the caller's [1,S,7168] BF16 buffer."""
    _check(back_recv, merged)
    load("layout").merge(back_recv, merged, tile, _limit(back_recv, blocks))


def preprocess(q, k, v, *, tile=64, blocks=None):
    """Convert two-head BF16 Q/K/V to FP16 and pad the sequence to a multiple of 256."""
    _check(q, k, v)
    return load("preprocess").run(q, k, v, tile, _limit(q, blocks))


def merge_quant(back_recv, *, blocks=None):
    """Merge SP4 PHAA7 outputs and return quantized rows and their scales."""
    _check(back_recv)
    return load("merge").fused(back_recv, _limit(back_recv, blocks))
