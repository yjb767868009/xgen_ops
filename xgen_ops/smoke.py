"""Run one deterministic check per fusion library, including all eight library hashes."""
import hashlib
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from .loader import LIBRARIES, load

ROOT = Path(__file__).resolve().parent


def load_libraries():
    record = json.loads((ROOT / "build/native.json").read_text())
    libs = record["libraries"]
    if set(libs) != {entry.path for entry in LIBRARIES.values()}:
        raise RuntimeError("Expected eight xGen fusion libraries")
    for name, entry in LIBRARIES.items():
        path = ROOT / entry.path
        if hashlib.sha256(path.read_bytes()).hexdigest() != libs[entry.path]:
            raise RuntimeError(f"Library hash mismatch: {path.name}")
        load(name)
    return record["compiler_soc"]


def exact(name, actual, expected):
    for x, y in zip(actual, expected, strict=True):
        x = x.cpu()
        if x.is_floating_point() and not torch.isfinite(x).all():
            raise AssertionError(f"{name}: non-finite output")
        torch.testing.assert_close(x, y, rtol=0, atol=0, msg=lambda m: f"{name}: {m}")
    print(name, "exact", flush=True)


@torch.inference_mode()
def check():
    ops = torch.ops
    bf = torch.bfloat16
    # More rows than AIVs, with a partial last round. Integer patterns have
    # exact BF16 encodings and absmax 127. BF16 SiLU(16) rounds to 16.
    rows = 97
    x = (torch.arange(rows * 128).reshape(1, rows, 128) % 251 - 125).to(bf)
    x[..., 0] = 127
    u = torch.cat((x, torch.full_like(x, 16)), -1)
    q = x[0].to(torch.int8)
    exact("swiglu", ops.h3_phaa_fusion_quant_reuse.swiglu_quantize(u.npu()),
          (q, torch.full((rows,), 16.0)))

    table = torch.ones(1, 128, dtype=bf)
    idx = torch.zeros(rows, dtype=torch.long).npu()
    residual = ops.h3_phaa_gate_residual.gate_residual(x.npu(), x.npu(), table.npu(), idx)
    exact("gate", (residual,), (x + x,))
    # A zero activation leaves only the shift after normalization.
    shift = x[0, :1].contiguous()
    norm = ops.h3_phaa_nq2_cached.fused(torch.zeros_like(x).npu(), table[0].npu(),
                                       table.npu(), shift.npu(), idx)
    exact("norm", norm, (q[:1].expand_as(q), torch.ones(rows)))
    for width in (5696, 5697, 6144):
        zeros = torch.zeros(1, rows, width, dtype=bf).npu()
        ones = torch.ones(1, width, dtype=bf).npu()
        bias = torch.full((1, width), 127, dtype=bf).npu()
        outputs = ops.h3_phaa_nq2_cached.residual_fused(zeros, zeros, ones, ones[0], ones, bias, idx)
        exact(f"norm_{width}", outputs, (torch.zeros(1, rows, width, dtype=bf),
              torch.full((rows, width), 127, dtype=torch.int8), torch.ones(rows)))

    cos = torch.ones(rows, 96)
    pair = ops.h3_phaa_partial_rope.partial_rope_pair(
        x.unsqueeze(2).npu(), (-x).unsqueeze(2).npu(), cos.npu(), torch.zeros_like(cos).npu())
    exact("rope", pair, (x.unsqueeze(2), (-x).unsqueeze(2)))

    packed = x[0, :17].reshape(1, 1, 17, 1, 128).repeat(7, 4, 1, 1, 2)
    packed[:, :, :, :, 1] = torch.arange(28, dtype=bf).reshape(7, 4, 1, 1)
    merged = packed.permute(2, 1, 0, 3, 4).reshape(1, 17, 7168)
    out = torch.empty_like(merged, device="npu")
    ops.h3_phaa_layout.merge(packed.npu(), out)
    exact("layout", (out,), (merged,))
    exact("merge_quant", ops.h3_phaa_merge_quant.fused(packed.npu()),
          (merged[0].to(torch.int8), torch.ones(17)))

    a = x.unsqueeze(1).repeat(1, 2, 1, 1)
    z = torch.zeros_like(a)
    pad = torch.nn.functional.pad(a.half(), (0, 0, 0, 256 - rows))
    exact("preprocess", ops.h3_phaa_preprocess.run(a.npu(), (-a).npu(), z.npu()),
          (pad, -pad, torch.zeros_like(pad)))

    v = torch.arange(384 * 8 * 128).remainder(127).reshape(1, 384, 8, 128).to(bf)
    vh = v.permute(2, 0, 1, 3).half().contiguous()
    vh[:, :, 257:] = 0
    exact("quanta2a", (ops.h3_quanta2a_ops.v_pack_bhsd(v.npu(), 257),), (vh,))


if __name__ == "__main__":
    torch.npu.set_device(0)
    profile = load_libraries()
    check()
    torch.npu.synchronize()
    print("8/8 exact, compiled", profile, "device", torch.npu.get_device_name(0))
