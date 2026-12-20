"""Check packed SP8 slices on one NPU, without communication or model weights."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


CASES = (
    ("uniform", [1024] * 8, 8192, 8),
    ("uneven", [896, 1152] * 4, 8191, 16),
    ("pad4095", [128, 256, 384, 512, 640, 768, 896, 4608], 4097, 32),
    ("round_up", [32768] * 7 + [31744], 261119, 32),
    ("max", [32768] * 8, 262144, 32),
)


def digest(tensor):
    x = tensor.detach().cpu().contiguous()
    if x.is_floating_point() and not x.isfinite().all():
        raise AssertionError("Non-finite scale")
    return [list(x.shape), str(x.dtype), hashlib.sha256(x.view(torch.uint8).numpy()).hexdigest()]


@torch.inference_mode()
def check(ops, splits, valid, blocks):
    # One head per shard. Each group of 128 rows stores a 32-byte scale record.
    parts, qs, scales = [], [], []
    for length in splits:
        q = torch.randint(-125, 126, (length, 128), dtype=torch.int8)
        scale = torch.rand(length // 128) + 0.1
        extra = torch.zeros(((len(scale) + 3) // 4, 128), dtype=torch.int8)
        extra.view(torch.float32).view(-1, 8)[:len(scale), 0].copy_(scale)
        parts.extend((q, extra))
        qs.append(q)
        scales.append(scale)
    total = sum(splits)
    section = blocks * 128
    padded = ((valid + section - 1) // section) * section
    packed = torch.cat(parts).npu()
    values = torch.randn(total, 128).half().npu()
    qh, carrier, q_scale = ops.post_a2a_unpack_vq_int8v5_uneven(
        packed, values, 1, splits, valid, blocks)
    kh, k_scale = ops.post_a2a_unpack_k_pack_kgroup_uneven(
        packed, 1, splits, 32, out_sq=padded, s_real=valid)
    torch.testing.assert_close(qh.cpu().reshape(total, 128), torch.cat(qs), atol=0, rtol=0)
    torch.testing.assert_close(q_scale.cpu().flatten(), torch.cat(scales), atol=0, rtol=0)
    if kh.shape != (1, 1, padded, 128) or carrier.shape != kh.shape or k_scale.numel() != padded // 128:
        raise AssertionError("Unexpected K or V padding")
    # Only the INT8 payload and scale/mean/bias fields of the FP16 container are defined.
    payload = carrier.view(torch.uint8).flatten()[:padded * 128 + (padded // section) * 1536]
    return [digest(x) for x in (qh, q_scale, payload, kh, k_scale)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="F5 library from the matching upstream build")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(0)
    if args.library:
        torch.ops.load_library(str(args.library.resolve(strict=True)))
        ops = torch.ops.h3_quanta2a_ops
    else:
        from xgen_ops import quanta2a_ops as ops

    results = {}
    for i, (name, splits, valid, blocks) in enumerate(CASES):
        torch.manual_seed(7200 + i)
        results[name] = check(ops, splits, valid, blocks)
        print(name, sum(splits), "valid", valid, flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    if args.reference:
        other = json.loads(args.reference.read_bytes())
        mismatch = sorted(k for k in results.keys() | other.keys() if results.get(k) != other.get(k))
        if mismatch:
            raise AssertionError(f"Output mismatch: {mismatch}")
        print("5/5 packed SP8 shapes exact")


if __name__ == "__main__":
    main()
