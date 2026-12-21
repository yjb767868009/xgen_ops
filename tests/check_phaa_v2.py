"""Single-device PHAA v2 layout checks. No HCCL or model weights are needed."""
import torch
import torch_npu  # noqa: F401

import xgen_ops as ops


def exact(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    B, S, H, D = 2, 17, 56, 128
    src = (torch.arange(B * S * H * D) % 251 - 125).reshape(B, S, H, D).bfloat16()
    src[:, :, 0, 0] = 127
    inputs = (src, -src, src.flip(2))
    qkv = tuple(t.npu() for t in inputs)
    sends = [torch.empty_like(t).flatten() for t in qkv]
    merged = torch.empty(B, S, H * D, dtype=src.dtype, device="npu")
    count = 0
    for W in (4, 8):
        for P in range(1, H // W + 1):
            ops.pack_qkv(*qkv, *sends, W=W, P=P)
            for x, send in zip(inputs, sends, strict=True):
                chunks = x.reshape(B, S, W, H // W, D).tensor_split(P, dim=3)
                expected = torch.cat([c.permute(2, 1, 0, 3, 4).reshape(-1) for c in chunks])
                exact(send, expected)
            ops.merge_back(sends[0], merged, W=W, P=P)
            exact(merged, src.flatten(2))
            q, scale = ops.merge_quant(sends[0], B=B, S=S, H=H, W=W, P=P)
            exact(q, src.reshape(B * S, H * D).to(torch.int8))
            exact(scale, torch.ones(B * S))
            count += 1
        for pad in range(W):
            L = W * S - pad
            attn = (torch.arange(B * 3 * L * D) % 251 - 125).reshape(B, 3, L, D).bfloat16()
            out = torch.full((W, S, B, 3 * D), 99, dtype=src.dtype, device="npu")
            x = attn.npu()
            ops.pack_back(x, out, W=W, S=S, L=L)
            padded = torch.nn.functional.pad(attn, (0, 0, 0, pad))
            exact(out, padded.permute(2, 0, 1, 3).reshape(out.shape))
            expected = torch.nn.functional.pad(attn.half(), (0, 0, 0, 256 - L))
            for y in ops.preprocess(x, x, x):
                exact(y, expected)
    print(f"PHAA v2 exact: {count} layouts, 12 padding cases")


if __name__ == "__main__":
    main()
