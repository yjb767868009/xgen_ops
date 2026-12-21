"""Opt-in compiled-library Meta contracts; this suite never initializes a device.

Run after building on the target CANN host:
    XGEN_NPU_META=1 python -m unittest discover -s tests -p test_meta.py
"""
import os
import unittest


@unittest.skipUnless(os.environ.get("XGEN_NPU_META") == "1", "requires the compiled target CANN libraries")
class NPUFusionMeta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import torch_npu  # noqa: F401 — register the device without initializing it.

        import xgen_ops as ops
        cls.torch = torch
        cls.ops = ops

    def tensor(self, *shape, dtype=None):
        return self.torch.empty(shape, device="meta", dtype=dtype or self.torch.bfloat16)

    def test_swiglu_and_width_boundary(self):
        q, scale = self.ops.swiglu_quant(self.tensor(2, 17, 96))
        self.assertEqual(q.shape, (34, 48));self.assertEqual(scale.shape, (34,))
        self.assertEqual(q.dtype, self.torch.int8)
        with self.assertRaises(RuntimeError):
            self.ops.swiglu_quant(self.tensor(1, 2, 28674))

    def test_gate_and_norm_contracts(self):
        value = self.tensor(2, 17, 64);table = self.tensor(3, 64)
        indices = self.tensor(17, dtype=self.torch.int64)
        self.assertEqual(self.ops.gate_residual(value, value, table, indices).shape, value.shape)
        q, scale = self.ops.norm_affine_quant(value, self.tensor(64), table, table, indices)
        self.assertEqual(q.shape, (34, 64));self.assertEqual(scale.shape, (34,))
        with self.assertRaises(RuntimeError):
            self.ops.norm_affine_quant(self.tensor(1, 2, 6145), self.tensor(6145), self.tensor(3, 6145),
                                        self.tensor(3, 6145), self.tensor(2, dtype=self.torch.int64))

    def test_rope_pair(self):
        q = self.tensor(2, 17, 3, 128);freq = self.tensor(17, 96, dtype=self.torch.float32)
        result = self.ops.partial_rope(q, q, freq, freq)
        self.assertEqual(tuple(t.shape for t in result), (q.shape, q.shape))

    def test_preprocess_and_merge(self):
        q = self.tensor(1, 2, 4001, 128)
        prepared = self.ops.preprocess(q, q, q)
        self.assertEqual(tuple(t.shape for t in prepared), ((1, 2, 4096, 128),) * 3)
        self.assertTrue(all(t.dtype == self.torch.float16 for t in prepared))
        quantized, scale = self.ops.merge_quant(self.tensor(7, 4, 17, 1, 256))
        self.assertEqual(quantized.shape, (17, 7168));self.assertEqual(scale.shape, (17,))

    def test_layout_and_mutation_schema(self):
        q = self.tensor(1, 17, 56, 128)
        sends = [self.tensor(7, 4, 17, 1, 2, 128) for _ in range(3)]
        self.ops.pack_qkv(q, q, q, *sends)
        back = self.tensor(4, 17, 1, 256)
        self.ops.pack_back(self.tensor(1, 2, 67, 128), back, L=67, S=17)
        self.ops.merge_back(self.tensor(7, 4, 17, 1, 256), self.tensor(1, 17, 7168))
        schema = str(self.torch.ops.h3_phaa_layout_v2.pack._schemas[""])
        self.assertIn("Tensor(a!)", schema);self.assertIn("Tensor(b!)", schema);self.assertIn("Tensor(c!)", schema)

    def test_variable_chunks_and_padding(self):
        q = self.tensor(2, 17, 56, 128)
        sends = [self.tensor(q.numel()) for _ in range(3)]
        for W in (4, 8):
            for P in range(1, 56 // W + 1):
                self.ops.pack_qkv(q, q, q, *sends, W=W, P=P)
                self.ops.merge_back(sends[0], self.tensor(2, 17, 7168), W=W, P=P)
                quant, scale = self.ops.merge_quant(sends[0], B=2, S=17, W=W, P=P)
                self.assertEqual((quant.shape, scale.shape), ((34, 7168), (34,)))
            for pad in range(W):
                length = W * 17 - pad
                x = self.tensor(2, 3, length, 128)
                self.ops.pack_back(x, self.tensor(W, 17, 2, 384), W=W, S=17, L=length)
                self.assertEqual(self.ops.preprocess(x, x, x)[0].shape, (2, 3, 256, 128))

    def test_invalid_layout_and_stride(self):
        flat = self.tensor(17 * 7168)
        with self.assertRaises(ValueError):
            self.ops.merge_quant(flat)
        with self.assertRaises(ValueError):
            self.ops.pack_back(self.tensor(1, 2, 67, 128), self.tensor(4, 17, 1, 256), S=17, L=68)
        for W, P in ((8, 8), (4, 0), (3, 2)):
            with self.assertRaises(RuntimeError):
                self.ops.merge_quant(flat, W=W, P=P, S=17)
        with self.assertRaisesRegex(RuntimeError, "stride overflow"):
            self.ops.merge_quant(self.tensor(1048576 * 7168), S=1048576, W=8, P=4)

    def test_v071_block_limit(self):
        u = self.tensor(1, 97, 256)
        for blocks in (None, 1, 40):
            q, _ = self.ops.swiglu_quant(u, blocks=blocks)
            self.assertEqual(tuple(q.shape), (97, 128))
        for blocks in (0, 41):
            with self.assertRaises(RuntimeError):
                self.ops.swiglu_quant(u, blocks=blocks)

    def test_device_remains_uninitialized(self):
        self.assertFalse(self.torch.npu.is_initialized())

    @classmethod
    def tearDownClass(cls):
        if cls.torch.npu.is_initialized():
            raise AssertionError("Meta contract checks initialized an NPU device")


if __name__ == "__main__":
    unittest.main(verbosity=2)
