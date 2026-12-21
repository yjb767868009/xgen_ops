"""Inference-only tensor interfaces for the seven v0.7.1 libraries."""
from .capabilities import get_vector_blocks
from .loader import check_device, load


def _limit(tensor, blocks):
    return get_vector_blocks(tensor.device) if blocks is None else int(blocks)


def _check(*tensors):
    if any(t.requires_grad for t in tensors):
        raise ValueError("These operators are inference-only. Detach parameters before calling.")
    device = tensors[0].device
    if device.type == "npu":
        check_device(device.index)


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


def partial_rope(q, k, cos, sin, *, tile_heads=32, blocks=None):
    """Rotate 96 channels of each 128-wide Q/K head using FP32 frequency tables."""
    _check(q, k, cos, sin)
    return load("rope").partial_rope_pair(q, k, cos, sin, tile_heads, _limit(q, blocks))


def pack_qkv(q, k, v, q_send, k_send, v_send, *, W=4, P=7, tile=64, blocks=None):
    """Pack [B,S,H,128] into P consecutive [W,S,B,chunk_heads,128] stripes."""
    _check(q, k, v, q_send, k_send, v_send)
    load("layout").pack(q, k, v, q_send, k_send, v_send, W, P, tile, _limit(q, blocks))


def pack_back(attn, back_send, *, S, L, W=4, tile=64, blocks=None):
    """Write [W,S,B,C*128] from [B,C,L,128] and zero up to W-1 padding rows."""
    _check(attn, back_send)
    if back_send.shape[:2] != (W, S) or attn.ndim != 4 or attn.shape[2] != L:
        raise ValueError("Inconsistent return geometry")
    load("layout").back(attn, back_send, tile, _limit(attn, blocks))


def merge_back(back_recv, merged, *, W=4, P=7, tile=64, blocks=None):
    """Merge packed return stripes into the caller's [B,S,H*128] BF16 buffer."""
    _check(back_recv, merged)
    load("layout").merge(back_recv, merged, W, P, tile, _limit(back_recv, blocks))


def preprocess(q, k, v, *, tile=64, blocks=None):
    """Convert [B,C,L,128] BF16 Q/K/V to FP16 and pad the sequence to a multiple of 256."""
    _check(q, k, v)
    return load("preprocess").run(q, k, v, tile, _limit(q, blocks))


def merge_quant(back_recv, *, B=1, S=None, H=56, W=4, P=7, D=128, blocks=None):
    """Merge PHAA stripes into quantized [B*S,H*D] rows and [B*S] scales."""
    _check(back_recv)
    if S is None:
        if back_recv.ndim != 5:
            raise ValueError("Flat packed input requires explicit sequence length S")
        S = back_recv.shape[2]
    return load("merge").fused(back_recv, B, S, H, W, P, D, _limit(back_recv, blocks))
