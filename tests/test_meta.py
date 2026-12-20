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
        schema = str(self.torch.ops.h3_phaa_layout.pack._schemas[""])
        self.assertIn("Tensor(a!)", schema);self.assertIn("Tensor(b!)", schema);self.assertIn("Tensor(c!)", schema)

    def test_quanta2a_block_limits(self):
        from xgen_ops import quanta2a_ops

        v = self.tensor(1, 384, 8, 128)
        for limit in (None, 1, 64):
            result = quanta2a_ops.v_pack_bhsd(v, 257, blocks=limit)
            self.assertEqual(tuple(result.shape), (8, 1, 384, 128))
            self.assertEqual(result.dtype, self.torch.float16)
        for limit in (0, 65):
            with self.assertRaises(RuntimeError):
                quanta2a_ops.v_pack_bhsd(v, 257, blocks=limit)

    def test_sp8_split_bounds(self):
        from xgen_ops import quanta2a_ops as ops

        def unpack(splits, out_sq=0):
            rows = sum(s + (s // 128 + 3) // 4 for s in splits)
            k = self.tensor(rows, 128, dtype=self.torch.int8)
            return ops.post_a2a_unpack_k_pack_kgroup_uneven(k, 1, splits, 32, out_sq=out_sq)

        for splits in ([1024] * 8, [896, 1152] * 4, [32768] * 8):
            data, scales = unpack(splits)
            self.assertEqual(tuple(data.shape), (1, 1, sum(splits), 128))
            self.assertEqual(tuple(scales.shape), (1, 1, sum(splits) // 128))
        with self.assertRaisesRegex(RuntimeError, "length 8"):
            unpack([4096])
        for splits in ([32768] * 7 + [33792], [129] * 8, [0] * 8, [128] * 7 + [256]):
            with self.assertRaises(RuntimeError):
                unpack(splits)
        with self.assertRaisesRegex(RuntimeError, "262144"):
            unpack([32768] * 8, out_sq=263168)

    def test_video_only_rope_and_swiglu(self):
        from xgen_ops import quanta2a_ops as ops

        self.assertFalse(hasattr(ops, "swiglu_gate_first"))
        q = self.tensor(1, 129, 8, 64, dtype=self.torch.float16)
        freq = self.tensor(129, 48, dtype=self.torch.float32)
        for output in ops.vae_qknorm_rope_bnsd(q, q, q, freq, freq):
            self.assertEqual(tuple(output.shape), (1, 8, 129, 64))
        other = self.tensor(129, 32, dtype=self.torch.float32)
        with self.assertRaises(RuntimeError):
            ops.vae_qknorm_rope_bnsd(q, q, q, other, other)

    def test_device_remains_uninitialized(self):
        self.assertFalse(self.torch.npu.is_initialized())

    @classmethod
    def tearDownClass(cls):
        if cls.torch.npu.is_initialized():
            raise AssertionError("Meta contract checks initialized an NPU device")


if __name__ == "__main__":
    unittest.main(verbosity=2)
