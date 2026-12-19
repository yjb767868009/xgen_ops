"""Compare two trees in separate processes, avoiding duplicate torch.ops registrations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def run(root, result):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    source = root / "xgen_ops"
    if not (source / "f1b").is_dir():
        source = root / "x_base/operator/npu_fusion"
    libraries = sorted(source.glob("*/build/libh3*.so"))
    if len(libraries) != 8:
        raise RuntimeError("Specify a clean build tree containing exactly eight default libraries")
    for path in libraries:
        torch.ops.load_library(str(path))
    torch.manual_seed(1234)
    bf = torch.bfloat16

    def sample(*shape, dtype=bf):
        return torch.randn(shape, dtype=torch.float32).to(dtype).npu()

    def digest(t):
        data = t.cpu().contiguous()
        if data.is_floating_point() and not data.isfinite().all():
            raise ValueError("Found non-finite output")
        return [str(data.dtype), list(data.shape), hashlib.sha256(data.view(torch.uint8).numpy()).hexdigest()]

    ops = torch.ops
    fast = ops.h3_quanta2a_ops
    x, y = sample(1, 97, 5376), sample(1, 97, 5376)
    table = sample(3, 5376)
    idx = (torch.arange(97) % 3).npu()
    u = sample(1, 97, 28672)
    w = sample(5376, dtype=torch.float32)
    q, k, v = [sample(1, 1024, 8, 128) for _ in range(3)]
    cos, sin = [sample(1024, 96, dtype=torch.float32) for _ in range(2)]
    weight = sample(128)
    pre = sample(1, 2, 257, 128)
    layout = sample(7, 4, 97, 1, 256)
    out = torch.empty(1, 97, 7168, dtype=bf, device="npu")
    half = sample(1, 129, 8, 64, dtype=torch.float16)
    freq = sample(129, 48, dtype=torch.float32)
    back = sample(8, 7, 97, 128)
    ab = [z.contiguous() for z in back.split([3, 4], dim=1)]
    abc = [z.contiguous() for z in back.split([2, 3, 2], dim=1)]
    qi, ki, vh, scales = fast.qk_rope_quant(q, k, v, weight, weight, cos, sin, 897)
    qa, ka, va, sa = [t.unsqueeze(1) for t in (qi, ki, vh, scales)]
    qs, ks = (sa[:, :, i].contiguous() for i in range(2))
    packed, _ = fast.qk_single_v2_head_slice(q, weight, cos, sin, 8, 0, 1, 897)
    splits = [1024] * 8
    src = sample(1, 17, 56, 128)
    sends = [torch.empty(7, 4, 17, 1, 2, 128, dtype=bf, device="npu") for _ in range(3)]
    attention = sample(1, 2, 67, 128)
    send = torch.empty(4, 17, 1, 256, dtype=bf, device="npu")
    stats = torch.ones(1, 1, 8192, device="npu", dtype=torch.float32)
    raw = sample(1, 1, 8192, 128, dtype=torch.float32)

    def merge():
        ops.h3_phaa_layout.merge(layout, out)
        return out

    def pack():
        ops.h3_phaa_layout.pack(src, src, src, *sends)
        return tuple(sends)

    def pack_back():
        ops.h3_phaa_layout.back(attention, send, 17, 67)
        return send

    def unpack_v5():
        a, carrier, b = fast.post_a2a_unpack_vq_int8v5_uneven(packed, va, 1, splits, 8192, 8)
        # The FP16 carrier stores INT8 payload and eight scale/mean/bias sections.
        # Bytes beyond these fields are unused and have no defined contents.
        return a, carrier.view(torch.uint8).flatten()[:8192 * 128 + 8 * 1536], b

    cases = {
        "swiglu": lambda: ops.h3_phaa_fusion_quant_reuse.swiglu_quantize(u),
        "gate": lambda: ops.h3_phaa_gate_residual.gate_residual(x, y, table, idx),
        "norm": lambda: ops.h3_phaa_nq2_cached.fused(x, w, table, table, idx),
        "res_norm": lambda: ops.h3_phaa_nq2_cached.residual_fused(x, y, table, w, table, table, idx),
        "rope": lambda: ops.h3_phaa_partial_rope.partial_rope_pair(q, k, cos, sin),
        "merge": merge,
        "pack": pack,
        "back": pack_back,
        "merge_quant": lambda: ops.h3_phaa_merge_quant.fused(layout),
        "pre": lambda: ops.h3_phaa_preprocess.run(pre, pre, pre),
        "qk": lambda: fast.qk_rope_quant(q, k, v, weight, weight, cos, sin, 897),
        "unpack": lambda: fast.post_a2a_unpack(qa, ka, va, sa),
        "v_pack": lambda: fast.v_pack_bhsd(v, 897),
        "qk_single": lambda: fast.qk_single_rope_quant(q, weight, cos, sin, 897),
        "qk_v2": lambda: fast.qk_single_v2(q, weight, cos, sin, 897),
        "slice": lambda: fast.qk_single_v2_head_slice(q, weight, cos, sin, 8, 0, 1, 897, 1e-5, 0),
        "unpack_vq": lambda: fast.post_a2a_unpack_vq(qa, va, qs),
        "unpack_k": lambda: fast.post_a2a_unpack_k(ka, ks),
        "pack_vq": lambda: fast.post_a2a_unpack_vq_pack(packed, va, 1024),
        "pack_k": lambda: fast.post_a2a_unpack_k_pack(packed, 1024),
        "pack_vq_split": lambda: fast.post_a2a_unpack_vq_pack_uneven(packed, va, 1, splits),
        "pack_k_split": lambda: fast.post_a2a_unpack_k_pack_uneven(packed, 1, splits),
        "group_k": lambda: fast.post_a2a_unpack_k_pack_kgroup_uneven(packed, 1, splits, 8),
        "int8v5": unpack_v5,
        "fast_norm": lambda: fast.f2bc_fast_norm(x, w, table, table, idx),
        "fast_res": lambda: fast.f2bc_fast_res(x, y, table, w, table, table, idx),
        "fast_swiglu": lambda: fast.swiglu_fast(u),
        "gate_first": lambda: fast.swiglu_gate_first(u),
        "vae": lambda: fast.vae_qknorm_rope_bnsd(half, half, half, freq, freq),
        "sp8": lambda: fast.sp8_merge_quant(back),
        "split": lambda: fast.sp8_merge_quant_split(*ab),
        "split3": lambda: fast.sp8_merge_quant_split3(*abc),
        "send": lambda: fast.finalnorm_o_send(raw, stats, 8, 1024),
        "send_uneven": lambda: fast.finalnorm_o_send_uneven(raw, stats, [896, 1152] * 4),
    }
    report = dict(soc=torch.npu.get_device_name(0), libraries={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in libraries}, outputs={}, api_us={})
    with torch.inference_mode():
        for name, fn in cases.items():
            value = fn()
            tensors = value if isinstance(value, tuple) else (value,)
            report["outputs"][name] = [digest(t) for t in tensors]
            for _ in range(5):
                fn()
            times = []
            for _ in range(20):
                torch.npu.synchronize()
                start = time.perf_counter_ns()
                output = fn()
                torch.npu.synchronize()
                times.append((time.perf_counter_ns() - start) / 1000)
                del output
            report["api_us"][name] = times
    result.write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args.baseline.resolve(), args.output)
        return
    if args.candidate is None:
        parser.error("provide both the baseline and the candidate build directories")
    args.output.mkdir(parents=True, exist_ok=False)
    reference = None
    for i, root in enumerate((args.baseline, args.candidate, args.candidate, args.baseline)):
        target = args.output / f"{i}.json"
        subprocess.run([sys.executable, __file__, "--worker", root, target], check=True)
        outputs = json.loads(target.read_text())["outputs"]
        if reference is None:
            reference = outputs
        mismatch = sorted(k for k in outputs.keys() | reference.keys() if outputs.get(k) != reference.get(k))
        if mismatch:
            raise AssertionError(f"Output bytes differ in round {i}: {mismatch}")
        print(i, root, len(outputs), "cases", sum(map(len, outputs.values())), "outputs", flush=True)


if __name__ == "__main__":
    main()
